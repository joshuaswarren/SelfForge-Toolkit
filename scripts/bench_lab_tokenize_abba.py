#!/usr/bin/env python3
"""Matched ABBA benchmark for the efficiency-lab tokenize memoization.

``run_ablation`` asks each (budget, arm) cell to re-derive the same token
rows several times: once per batch per epoch, once per nightly probe set
(fast-weight arm), once over the selected traces for the final ``nll_train``
pass, and once over the whole pool for the looped arm's clustering vectors.
Before this PR every derivation re-ran one sha256 per whitespace token per
occurrence; the PR memoizes digests per token and rows per trace content.

The ``ref_*`` functions below carry the pre-PR derivation verbatim. The
workload replays ``run_arm``'s exact call sequence per cell - batch rows in
seeded shuffled chunk order, night-window probe rows, the full-pool vector
pass for the looped arm, the selected-trace ``nll_train`` pass - over a pool
whose completions are real-shaped kernel source (long, highly repetitive
vocabulary, no pre-baked ``token_ids``). Every row emitted on either arm is
compared for parity before any timing is reported.

    python3 scripts/bench_lab_tokenize_abba.py --rounds 5
"""
from __future__ import annotations

import argparse
import hashlib
import random
import statistics
import sys
import time
from pathlib import Path

import importlib.util

# The package __init__ imports the runner (torch); this bench is deliberately
# torch-free - the token layer is stdlib-only - so it loads the three modules
# it needs by path.
_LAB = Path(__file__).resolve().parent.parent / "selfforge" / "efficiency_lab"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"elab_{name}", _LAB / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # @dataclass resolves its own module here
    spec.loader.exec_module(module)
    return module


_arms = _load("arms")
_budgets = _load("budgets")
_traces = _load("traces")

ARMS, Arm = _arms.ARMS, _arms.Arm
nested_plan = _budgets.nested_plan
VerifiedTrace, token_rows, trace_vectors = (
    _traces.VerifiedTrace, _traces.token_rows, _traces.trace_vectors)

SCHEMA = "lab-tokenize-abba/1"

# ---------------------------------------------------------------------------
# verbatim pre-PR derivations (baseline arm)
# ---------------------------------------------------------------------------


def ref_tokenize(text: str, vocab: int) -> list[int]:
    """Pre-PR tokenize: sha256 per token occurrence, no memo."""
    out = []
    for tok in text.split():
        h = int(hashlib.sha256(tok.encode()).hexdigest(), 16) % vocab
        out.append(h)
    return out


def ref_token_rows(traces, vocab: int, seq_len: int, _cache=None) -> list[list[int]]:
    """Pre-PR ``runner._tokens`` row layer: re-derives every row every call."""
    rows = []
    for t in traces:
        ids = list(t.token_ids) if t.token_ids else ref_tokenize(t.completion or t.prompt, vocab)
        if len(ids) < 2:
            h = int(hashlib.sha256(t.id.encode()).hexdigest(), 16)
            ids = [h % vocab, (h + 1) % vocab]
        while len(ids) < seq_len:
            ids = ids + ids[: seq_len - len(ids)]
        rows.append(ids[:seq_len])
    return rows


def ref_trace_vectors(pool, dim: int = 32, _cache=None) -> list[list[float]]:
    """Pre-PR ``runner._vectors`` row layer: re-derives every row every call."""
    rows = []
    for t in pool:
        if t.embedding is not None:
            rows.append(list(t.embedding))
        else:
            v = [0.0] * dim
            for tok in ref_tokenize(t.completion or t.op or t.id, dim):
                v[tok] += 1.0
            rows.append(v)
    return rows


# ---------------------------------------------------------------------------
# workload: the token work one run_ablation issues, per (budget, arm) cell
# ---------------------------------------------------------------------------


def cell_work(impl_rows, impl_vectors, pool, indices, arm: Arm, *,
              batch_size: int, epochs: int, nights: int, steps_total: int,
              vocab: int, seq_len: int, dim: int, cache: dict | None, seed: int) -> list:
    """Replay run_arm's token-derivation calls for one cell; returns every row
    emitted (rows then vectors) for the parity check."""
    emitted: list = []

    def rows_of(order_indices):
        emitted.extend(impl_rows([pool[i] for i in order_indices], vocab, seq_len, cache))

    if arm is Arm.LOOPED_CLUSTER:
        emitted.extend(impl_vectors(pool, dim, cache))
    batches: list[list[int]] = []
    for epoch in range(epochs):
        order = list(indices)
        random.Random(seed + epoch).shuffle(order)
        for s in range(0, len(order), batch_size):
            chunk = order[s:s + batch_size]
            rows_of(chunk)
            batches.append(chunk)
    while len(batches) < steps_total:
        batches.append(batches[len(batches) % max(1, len(batches))])
    if arm is Arm.FAST_WEIGHT:
        n_nights = max(1, min(nights, steps_total))
        per = [steps_total // n_nights + (1 if k < steps_total % n_nights else 0)
               for k in range(n_nights)]
        cursor = 0
        for n_steps in per:
            window = batches[cursor:cursor + n_steps]
            cursor += n_steps
            rows_of(sorted({i for ids in window for i in ids}))   # the night's probe set
    rows_of(indices)                                              # the nll_train pass
    return emitted


def ablation_work(impl_rows, impl_vectors, pool, plans, arms, cfg, cache) -> list:
    """run_ablation's call order: for budget in budgets, for arm in arms."""
    emitted: list = []
    for budget in cfg["budgets"]:
        indices = plans[budget]
        for arm in arms:
            seed = cfg["seed"] * 1_000_003 + int(budget) * 131          # cell_seed
            emitted.extend(cell_work(impl_rows, impl_vectors, pool, indices, arm,
                                     batch_size=cfg["batch_size"], epochs=cfg["epochs"],
                                     nights=cfg["nights"], steps_total=cfg["steps_for"](budget),
                                     vocab=cfg["vocab"], seq_len=cfg["seq_len"], dim=32,
                                     cache=cache, seed=seed))
    return emitted


# ---------------------------------------------------------------------------
# fixture: real-shaped traces (long kernel-source completions, no token_ids)
# ---------------------------------------------------------------------------

_KERNEL_VOCAB = (
    "__global__ void kernel(const float* __restrict__ x, float* __restrict__ y, int n) { "
    "int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { float acc = 0.f; "
    "for (int k = 0; k < 16; ++k) acc += x[i * 16 + k] * y[k]; y[i] = acc; } } "
    "extern __shared__ float tile[]; __syncthreads(); "
).split()


def make_pool(n: int, tokens_per_trace: int, seed: int) -> list[VerifiedTrace]:
    rng = random.Random(seed)
    pool = []
    for i in range(n):
        # real completions recycle a small kernel vocabulary many times over
        toks = [rng.choice(_KERNEL_VOCAB) for _ in range(tokens_per_trace)]
        pool.append(VerifiedTrace(
            id=f"trace-{i:06d}", task_id=f"task-{i % 64:04d}", op="sim_op",
            family="sim", backend="cuda", reward=1.0, speedup=None,
            prompt="", completion=" ".join(toks), tokens=tokens_per_trace))
    return pool


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=int, default=1200)
    parser.add_argument("--tokens-per-trace", type=int, default=400)
    parser.add_argument("--budgets", type=int, nargs="+", default=[100, 400])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--nights", type=int, default=10)
    parser.add_argument("--seq-len", type=int, default=6)
    parser.add_argument("--vocab", type=int, default=32)
    args = parser.parse_args(argv)

    cfg = {"budgets": tuple(sorted(set(args.budgets))), "seed": 0,
           "batch_size": args.batch_size, "epochs": args.epochs, "nights": args.nights,
           "vocab": args.vocab, "seq_len": args.seq_len,
           "steps_for": lambda b: (b + args.batch_size - 1) // args.batch_size * args.epochs}

    pool = make_pool(args.pool, args.tokens_per_trace, seed=11)
    plans = nested_plan(pool, cfg["budgets"], cfg["seed"])

    def baseline_pass():
        return ablation_work(ref_token_rows, ref_trace_vectors, pool, plans, ARMS, cfg, cache=None)

    def memoized_pass():
        return ablation_work(token_rows, trace_vectors, pool, plans, ARMS, cfg, cache={})

    ref = baseline_pass()
    if memoized_pass() != ref:
        print("row parity failed; not a matched pair", file=sys.stderr)
        return 1

    old, new, speedups = [], [], []
    for _ in range(args.rounds):
        t0 = time.perf_counter()
        a = baseline_pass()
        old.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        b = memoized_pass()
        new.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        c = memoized_pass()
        new.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        d = baseline_pass()
        old.append(time.perf_counter() - t0)
        if a != d or b != c or a != b:
            print("row parity failed mid-run; not a matched pair", file=sys.stderr)
            return 1
        speedups.append((old[-2] + old[-1]) / (new[-2] + new[-1]))
    print(f"pool {args.pool} x ~{args.tokens_per_trace} tokens, budgets {args.budgets}, "
          f"{len(ARMS)} arms, epochs {args.epochs}, nights {args.nights}: "
          f"baseline {statistics.median(old):.2f} s vs memoized {statistics.median(new):.2f} s -> "
          f"{statistics.median(speedups):.2f}x matched median "
          f"({args.rounds} ABBA rounds, every emitted row asserted identical)",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
