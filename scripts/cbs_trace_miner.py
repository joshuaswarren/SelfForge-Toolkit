#!/usr/bin/env python3
"""Clean-room Contrastive Beam Search trace-miner, gated on maj@16 (WB #232, #15848).

Implements test-time self-distillation decoding from *Beam Search as
Test-Time Self-Distillation via Counterfactual Contexts* (arXiv:2609.37041)
from the paper's description alone — no reference code:

  Reward (contrastive PMI):  R(q,a) = log pi(a | q, c+) - log pi(a | q, c-)
  per-token:                 r_t(a_t) = log pi(a_t | q, a<t, c+)
                                      - log pi(a_t | q, a<t, c-)
  Gibbs reweighting:         score(a) = log pi_base(a) + lambda * R(q,a)

c+/c- are two fixed question-independent context templates ("excellent
reasoning" vs "flawed reasoning"); the reweighting is *global* — the beam
approximates it because independent per-token ops would ignore future
trajectory quality.

Two modes, both exposed:

  * ``cbs_beam_decode`` — the paper's main method: a width-B beam expanded
    per token, each candidate scored by cumulative base log-prob plus
    ``lambda *`` accumulated contrastive reward. Needs a token-level
    logprob oracle (any object with ``next(question, prefix, context)``
    returning ``{token: logprob}``); tests use a scripted oracle.
  * ``mine_pool`` — the offline re-rank miner (the paper's Best-of-N
    mode): over a pool of already-generated candidates carrying their
    ``seq_logp_base``/``seq_logp_plus``/``seq_logp_minus``, pick
    ``argmax score`` — **matched budget by construction**, the CBS leg
    consumes no more model calls than the 16 maj samples.

Gate discipline (the point of this script): a mined trace is kept *only*
when it genuinely beats matched-budget maj@16 — the CBS pick verifies
against the task's deterministic verifier AND the majority-vote answer of
the same pool does not. Ties, majority-solved tasks, and CBS misses are
all dropped with their reason recorded; nothing is "close enough".

Usage:
    python3 scripts/cbs_trace_miner.py \
        --tasks tasks.jsonl --candidates candidates.jsonl \
        --n 16 --out-dir receipts/cbs-mine
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

SCHEMA = "cbs-trace-mine/1"
DEFAULT_N = 16
DEFAULT_LAMBDA = 1.0
DEFAULT_BEAM = 4

CONTEXTS = ("base", "plus", "minus")


class LogprobOracle(Protocol):
    """Token-level logprob source for the three contexts.

    ``next(question, prefix, context)`` returns ``{token: logprob}`` for the
    continuation of ``prefix`` conditioned on ``question`` under ``context``
    ("base" = no template, "plus"/"minus" = the c+/c- counterfactual
    templates). Any backend that can serve three conditionings — a HF model
    with prompt prefixes, a server exposing per-token logprobs, a scripted
    mock — satisfies this.
    """

    def next(self, question: str, prefix: tuple[str, ...], context: str) -> dict[str, float]:
        ...


# ---------------------------------------------------------------------------
# Answer normalization + majority vote (deterministic, no model calls)
# ---------------------------------------------------------------------------

_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_LAST_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def normalize_answer(text: str) -> str:
    """Comparable answer form: \\boxed{} first, else the last number, else the text."""
    m = _BOXED.search(text)
    if m:
        return m.group(1).strip().lower()
    nums = _LAST_NUM.findall(text)
    if nums:
        return nums[-1].replace(",", "").lower()
    return " ".join(text.strip().lower().split())


def majority_vote(answers: Sequence[str]) -> tuple[str, int]:
    """(winning normalized answer, vote count) over the pool, deterministically."""
    counts = Counter(normalize_answer(a) for a in answers)
    if not counts:
        return "", 0
    top = max(counts.values())
    winners = sorted(a for a, c in counts.items() if c == top)
    return winners[0], top  # deterministic on ties: lexicographically first


# ---------------------------------------------------------------------------
# CBS scoring
# ---------------------------------------------------------------------------

def cbs_score(seq_logp_base: float, seq_logp_plus: float, seq_logp_minus: float,
              lam: float = DEFAULT_LAMBDA) -> float:
    """Gibbs-reweighted score: log pi_base(a) + lambda * (log pi+(a) - log pi-(a))."""
    return seq_logp_base + lam * (seq_logp_plus - seq_logp_minus)


def cbs_beam_decode(
    oracle: LogprobOracle,
    question: str,
    *,
    beam_width: int = DEFAULT_BEAM,
    max_steps: int = 64,
    eos: str = "<eos>",
    lam: float = DEFAULT_LAMBDA,
) -> dict[str, Any]:
    """The paper's beam-search approximation of the Gibbs policy.

    Each step expands every live beam by the oracle's top candidates under
    the base context and adds the per-token contrastive reward
    ``r_t = lp_plus(tok) - lp_minus(tok)`` weighted by ``lam``; the beam
    keeps the top ``beam_width`` by ``base_score + lam * reward``. Finished
    beams (``eos``) stop expanding. Returns the winning trace and the full
    final beam so callers can harvest alternates.
    """
    # (tokens, base_logprob, accumulated contrastive reward)
    live: list[tuple[tuple[str, ...], float, float]] = [((), 0.0, 0.0)]
    done: list[tuple[tuple[str, ...], float, float]] = []
    steps = 0
    while live and steps < max_steps:
        steps += 1
        cands: list[tuple[tuple[str, ...], float, float]] = []
        for prefix, base_lp, rew in live:
            for tok, lp in oracle.next(question, prefix, "base").items():
                # r_t(a_t) = log pi(a_t | q, a<t, c+) - log pi(a_t | q, a<t, c-)
                r = (oracle.next(question, prefix, "plus").get(tok, 0.0)
                     - oracle.next(question, prefix, "minus").get(tok, 0.0))
                entry = (prefix + (tok,), base_lp + lp, rew + r)
                (done if tok == eos else cands).append(entry)
        cands.sort(key=lambda e: e[1] + lam * e[2], reverse=True)
        live = cands[:beam_width]
    done.sort(key=lambda e: e[1] + lam * e[2], reverse=True)
    live.extend(done)
    live.sort(key=lambda e: e[1] + lam * e[2], reverse=True)
    best = live[0]
    return {
        "tokens": list(best[0]),
        "text": "".join(best[0]).replace(eos, ""),
        "base_logprob": best[1],
        "contrastive_reward": best[2],
        "cbs_score": best[1] + lam * best[2],
        "steps": steps,
        "beam": [{"tokens": list(t), "cbs_score": b + lam * r}
                 for t, b, r in live[:beam_width]],
    }


# ---------------------------------------------------------------------------
# Offline mining over a candidate pool, gated on matched-budget maj@16
# ---------------------------------------------------------------------------

def _verify(task: Mapping[str, Any], answer: str, verify_fn) -> bool:
    if verify_fn is not None:
        return bool(verify_fn(task, answer))
    gold = task.get("gold")
    if gold is None:
        raise ValueError(f"task {task.get('task_id')!r}: no 'gold' and no verify_fn")
    return normalize_answer(answer) == normalize_answer(str(gold))


def mine_task(
    task: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    n: int = DEFAULT_N,
    lam: float = DEFAULT_LAMBDA,
    verify_fn=None,
) -> dict[str, Any]:
    """One task: maj@n over the pool vs the CBS-scored pick, strictly gated.

    Candidates need ``answer`` plus ``seq_logp_base``/``seq_logp_plus``/
    ``seq_logp_minus``; optional ``calls`` (model invocations spent, default
    1 each) feeds the matched-budget check — the CBS leg's scoring calls
    must not exceed the maj pool's generation calls.
    """
    pool = list(candidates)[: n or None]
    tid = str(task.get("task_id"))
    if not pool:
        return {"task_id": tid, "outcome": "dropped_no_candidates", "kept": False,
                "pool": 0, "cbs_answer": "", "cbs_normalized": "",
                "cbs_score": None, "cbs_correct": False, "maj_answer": "",
                "maj_normalized": "", "maj_votes": 0, "maj_correct": False,
                "trace": None,
                "budget": {"maj_calls": 0, "cbs_calls": 0, "matched": True}}
    answers = [str(c.get("answer", "")) for c in pool]
    maj_answer, maj_votes = majority_vote(answers)
    maj_ok = _verify(task, maj_answer, verify_fn) if maj_answer else False

    scored = []
    for c in pool:
        lps = (float(c.get("seq_logp_base", 0.0)),
               float(c["seq_logp_plus"]), float(c["seq_logp_minus"]))
        if not all(math.isfinite(v) for v in lps):
            raise ValueError(
                "task %s: candidate %r has a non-finite seq_logp field "
                "(base/plus/minus must all be finite) - the maj gate cannot "
                "score it" % (tid, str(c.get("answer", ""))[:40]))
        scored.append((cbs_score(*lps, lam), c))
    scored.sort(key=lambda e: e[0], reverse=True)
    cbs_score_val, cbs_cand = scored[0]
    cbs_answer = str(cbs_cand.get("answer", ""))
    cbs_ok = _verify(task, cbs_answer, verify_fn)

    maj_calls = 0
    for c in pool:
        v = c.get("calls", 1)
        if isinstance(v, bool) or not isinstance(v, (int, float)) \
                or (isinstance(v, float) and not math.isfinite(v)) or v < 0:
            raise ValueError(
                "task %s: candidate calls must be a finite non-negative "
                "number, got %r" % (tid, v))
        maj_calls += int(v)
    # Re-rank scoring costs one oracle call per candidate (the contrastive
    # forward), so matched budget = candidate count, not generations.
    cbs_calls = len(pool)
    budget_ok = cbs_calls <= maj_calls

    if not budget_ok:
        outcome = "dropped_budget"
    elif cbs_ok and not maj_ok:
        outcome = "kept"
    elif cbs_ok and maj_ok:
        outcome = "dropped_maj_already_solved"
    elif not cbs_ok:
        outcome = "dropped_cbs_wrong"
    else:
        outcome = "dropped"

    return {
        "task_id": tid,
        "outcome": outcome,
        "kept": outcome == "kept",
        "pool": len(pool),
        "cbs_answer": cbs_answer,
        "cbs_normalized": normalize_answer(cbs_answer),
        "cbs_score": cbs_score_val,
        "cbs_correct": cbs_ok,
        "maj_answer": maj_answer,
        "maj_normalized": normalize_answer(maj_answer),
        "maj_votes": maj_votes,
        "maj_correct": maj_ok,
        "trace": cbs_cand.get("trace") or cbs_cand.get("text"),
        "budget": {"maj_calls": maj_calls, "cbs_calls": cbs_calls, "matched": budget_ok},
    }


def mine(
    tasks: Sequence[Mapping[str, Any]],
    candidates_by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    n: int = DEFAULT_N,
    lam: float = DEFAULT_LAMBDA,
    verify_fn=None,
) -> dict[str, Any]:
    """Every task through the gate; the report is the receipt."""
    rows = [mine_task(t, candidates_by_task.get(str(t.get("task_id")), ()),
                      n=n, lam=lam, verify_fn=verify_fn) for t in tasks]
    kept = [r for r in rows if r["kept"]]
    return {
        "schema": SCHEMA,
        "n": n,
        "lambda": lam,
        "tasks": len(rows),
        "kept": len(kept),
        "kept_task_ids": [r["task_id"] for r in kept],
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "rows": rows,
    }


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CBS trace-miner vs maj@16 (#15848, WB #232)")
    ap.add_argument("--tasks", required=True, help="JSONL {task_id, gold}")
    ap.add_argument("--candidates", required=True,
                    help="JSONL {task_id, answer, seq_logp_base, seq_logp_plus, "
                         "seq_logp_minus, trace?, calls?}")
    ap.add_argument("--n", type=int, default=DEFAULT_N)
    ap.add_argument("--lambda", dest="lam", type=float, default=DEFAULT_LAMBDA)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    tasks = load_jsonl(args.tasks)
    pools: dict[str, list[dict[str, Any]]] = {}
    for c in load_jsonl(args.candidates):
        pools.setdefault(str(c.get("task_id")), []).append(c)
    report = mine(tasks, pools, n=args.n, lam=args.lam)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "cbs-mine-report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n")
    with (args.out_dir / "cbs-mine-kept.jsonl").open("w") as f:
        for r in report["rows"]:
            if r["kept"]:
                f.write(json.dumps({"schema": "cbs-trace/1",
                                    "task_id": r["task_id"], "answer": r["cbs_answer"],
                                    "trace": r["trace"], "cbs_score": r["cbs_score"],
                                    "maj_answer": r["maj_answer"]}) + "\n")
    print(json.dumps({"tasks": report["tasks"], "kept": report["kept"],
                      "outcomes": report["outcomes"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
