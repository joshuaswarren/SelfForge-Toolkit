#!/usr/bin/env python3
"""4-key Multi-Needle NTK-4k recall fixture + regression gate (Gen-6 LoopRes/LT2).

Synthetic associative-recall probes at context length 4096 with four keyed
slots — no Hugging Face weights, no network I/O. Use as a pre-train eval gate
for looped / LoopRes checkpoints (HelixLoop arXiv:2612.24497, Workbook #71).

Usage:
    python3 scripts/loopres_recall_gate.py demo
    python3 scripts/loopres_recall_gate.py check \
        --baseline baseline.json --candidate candidate.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SCHEMA = "loopres-recall-gate/1"
NTK_4K_CTX = 4096
DEFAULT_NUM_KEYS = 4
REFUSE = 44
FIXTURE_SCHEMA = "multi-needle-ntk4k/1"


def fixture_content_hash(fixture: "MultiNeedleNTK4KFixture", *, seed: int | None) -> str:
    payload = {
        "schema": FIXTURE_SCHEMA,
        "ctx_len": fixture.ctx_len,
        "seed": seed,
        "tokens": fixture.tokens,
        "needles": [
            {"key_id": n.key_id, "value_id": n.value_id,
             "position": n.position, "label": n.label}
            for n in fixture.needles
        ],
        "query_positions": list(fixture.query_positions),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _fixture_identity(score: dict) -> tuple:
    return (
        score.get("schema"),
        score.get("ctx_len"),
        score.get("seed"),
        score.get("fixture_hash"),
    )


@dataclass(frozen=True)
class Needle:
    key_id: int
    value_id: int
    position: int
    label: str


@dataclass(frozen=True)
class MultiNeedleNTK4KFixture:
    tokens: list[int]
    needles: tuple[Needle, ...]
    query_positions: tuple[int, ...]
    ctx_len: int = NTK_4K_CTX

    def to_dict(self) -> dict:
        return {
            "schema": "multi-needle-ntk4k/1",
            "ctx_len": self.ctx_len,
            "tokens_len": len(self.tokens),
            "needles": [
                {"key_id": n.key_id, "value_id": n.value_id,
                 "position": n.position, "label": n.label}
                for n in self.needles
            ],
            "query_positions": list(self.query_positions),
        }


def build_multi_needle_ntk4k_fixture(
    *,
    rng: random.Random | None = None,
    ctx_len: int = NTK_4K_CTX,
    n_keys: int = DEFAULT_NUM_KEYS,
    vocab_hi: int = 200,
    key_base: int = 210,
    value_base: int = 220,
    shuffle_values: bool = False,
) -> MultiNeedleNTK4KFixture:
    """By default every value is its key plus a constant, so a model that knows
    the pattern scores 4 of 4 without reading the context. ``shuffle_values``
    draws which value goes with which key until no value is left in its default
    place, so that model scores 0. It is off by default because saved receipts
    are compared by the hash of the default prompt."""
    if n_keys != DEFAULT_NUM_KEYS:
        raise ValueError(f"this gate fixes n_keys={DEFAULT_NUM_KEYS}, got {n_keys}")
    if ctx_len < 512:
        raise ValueError(f"ctx_len must be >= 512, got {ctx_len}")
    if vocab_hi > min(key_base, value_base) or abs(key_base - value_base) < n_keys:
        raise ValueError(f"filler ids (below {vocab_hi}), keys (from {key_base}) and values "
                         f"(from {value_base}) must not overlap")
    rng = rng or random.Random(10815)
    tokens = [rng.randrange(3, vocab_hi) for _ in range(ctx_len)]
    span_lo, span_hi = 64, ctx_len - 128
    positions = sorted(rng.sample(range(span_lo, span_hi), n_keys))
    # A needle is two tokens, key then value: a key right after another key
    # would overwrite that key's value and make it impossible to recall.
    while any(b - a < 2 for a, b in zip(positions, positions[1:], strict=False)):
        positions = sorted(rng.sample(range(span_lo, span_hi), n_keys))
    values = [value_base + i for i in range(n_keys)]
    while shuffle_values and any(v == value_base + i for i, v in enumerate(values)):
        rng.shuffle(values)
    needles = []
    for i, pos in enumerate(positions):
        key_id = key_base + i
        val_id = values[i]
        tokens[pos] = key_id
        if pos + 1 < ctx_len:
            tokens[pos + 1] = val_id
        needles.append(Needle(key_id, val_id, pos, label=f"k{i}"))
    query_positions = tuple(ctx_len - 32 + i * 2 for i in range(n_keys))
    for i, n in enumerate(needles):
        qp = query_positions[i]
        if qp < ctx_len:
            tokens[qp] = n.key_id
    return MultiNeedleNTK4KFixture(
        tokens=tokens, needles=tuple(needles), query_positions=query_positions,
        ctx_len=ctx_len)


def score_needle_hits(
    fixture: MultiNeedleNTK4KFixture,
    predicted_value_ids: dict[str, int],
    *,
    seed: int | None = None,
) -> dict:
    hits = []
    for n in fixture.needles:
        pred = predicted_value_ids.get(n.label)
        hits.append(pred == n.value_id)
    return {
        "schema": SCHEMA,
        "ctx_len": fixture.ctx_len,
        "seed": seed,
        "fixture_hash": fixture_content_hash(fixture, seed=seed),
        "n_keys": len(fixture.needles),
        "hits": sum(hits),
        "hit_rate": sum(hits) / len(hits) if hits else 0.0,
        "per_key": {n.label: bool(h) for n, h in zip(fixture.needles, hits)},
    }


def _per_key_hit_stats(per_key: dict) -> tuple[int, float]:
    if not per_key:
        return 0, 0.0
    hits = sum(1 for v in per_key.values() if v == 1)
    return hits, hits / len(per_key)


def recall_regression_gate(
    baseline: dict,
    candidate: dict,
    *,
    min_keys: int = 1,
    tol: float = 1e-9,
) -> dict:
    """Fail-closed if any key recall regresses below baseline. The candidate
    must recall ``min_keys`` keys: 0 against 0 cannot show a regression."""
    id_b = _fixture_identity(baseline)
    id_c = _fixture_identity(candidate)
    fixture_ok = id_b == id_c and all(v is not None for v in id_b)
    fixture_mismatch = None if fixture_ok else {
        "baseline": dict(zip(
            ("schema", "ctx_len", "seed", "fixture_hash"), id_b)),
        "candidate": dict(zip(
            ("schema", "ctx_len", "seed", "fixture_hash"), id_c)),
    }
    b_pk = baseline.get("per_key") or {}
    c_pk = candidate.get("per_key") or {}
    b_keys = set(b_pk.keys())
    c_keys = set(c_pk.keys())
    key_sets_match = b_keys == c_keys and bool(b_keys)

    # JSON receipts: the text "false", NaN and -1 are all truthy, and none is a hit
    regressions: list[dict] = [
        {"key": key, "reason": "not_true_or_false", "receipt": receipt}
        for receipt, per_key in (("baseline", b_pk), ("candidate", c_pk))
        for key, value in per_key.items() if value not in (0, 1)]
    if not key_sets_match:
        regressions.append({
            "key": "*",
            "reason": "key_set_mismatch",
            "only_baseline": sorted(b_keys - c_keys),
            "only_candidate": sorted(c_keys - b_keys),
        })
    else:
        for key, b_hit in b_pk.items():
            if b_hit == 1 and c_pk[key] == 0:
                regressions.append({"key": key, "reason": "regressed"})

    b_hits, b_rate = _per_key_hit_stats(b_pk)
    c_hits, c_rate = _per_key_hit_stats(c_pk)
    rate_ok = c_rate + tol >= b_rate
    keys_ok = c_hits >= min_keys if min_keys else True
    ok = fixture_ok and rate_ok and keys_ok and not regressions
    return {
        "schema": SCHEMA,
        "fixture_match": fixture_ok,
        "fixture_mismatch": fixture_mismatch,
        "key_sets_match": key_sets_match,
        "baseline_hits": b_hits,
        "candidate_hits": c_hits,
        "baseline_hit_rate": b_rate,
        "candidate_hit_rate": c_rate,
        "regressions": regressions,
        "min_keys_required": min_keys,
        "ok": ok,
    }


def perfect_table_from_fixture(fixture: MultiNeedleNTK4KFixture) -> dict[str, int]:
    return {n.label: n.value_id for n in fixture.needles}


def eval_fixture_with_lookup(
    fixture: MultiNeedleNTK4KFixture,
    lookup: dict[str, int],
    *,
    seed: int | None = None,
) -> dict:
    return score_needle_hits(fixture, lookup, seed=seed)


def probe_lt2_model(
    model,
    fixture: MultiNeedleNTK4KFixture,
    *,
    device=None,
    seed: int | None = None,
) -> dict:
    """Greedy next-token at query positions (smoke for looped cores)."""
    import torch

    device = device or torch.device("cpu")
    toks = torch.tensor([fixture.tokens], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(toks)
    pred = {}
    for i, n in enumerate(fixture.needles):
        qpos = fixture.query_positions[i]
        if qpos >= logits.shape[1]:
            pred[n.label] = -1
            continue
        pred[n.label] = int(logits[0, qpos].argmax().item())
    return score_needle_hits(fixture, pred, seed=seed)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd")
    d = sub.add_parser("demo", help="build fixture + print scores")
    d.add_argument("--seed", type=int, default=10815)
    c = sub.add_parser("check", help="regression gate between two score JSON files")
    c.add_argument("--baseline", type=Path, required=True)
    c.add_argument("--candidate", type=Path, required=True)
    c.add_argument("--min-keys", type=int, default=1)
    a = ap.parse_args(argv)
    if a.cmd == "demo":
        fix = build_multi_needle_ntk4k_fixture(rng=random.Random(a.seed))
        perfect = eval_fixture_with_lookup(
            fix, perfect_table_from_fixture(fix), seed=a.seed)
        print(json.dumps({"fixture": fix.to_dict(), "perfect": perfect}, indent=2))
        return 0
    if a.cmd == "check":
        baseline = json.loads(a.baseline.read_text())
        candidate = json.loads(a.candidate.read_text())
        receipt = recall_regression_gate(baseline, candidate, min_keys=a.min_keys)
        print(json.dumps(receipt, indent=2))
        return 0 if receipt["ok"] else REFUSE
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
