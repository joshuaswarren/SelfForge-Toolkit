#!/usr/bin/env python3
"""Frozen-trunk MTP retraining recipe (workbook #188).

rSalone's Tegiwa-JA (Qwen4-35B-A3B) recovered +4.4% to +10.1% tok/s by
retraining ONLY the multi-token-prediction head on ~6,000 of the model's
own answers: the trunk never moves, so model quality cannot drift — only
draft acceptance improves. After a LoRA merge or soup the merged trunk no
longer matches the stock MTP's expectation of it; the same recipe
re-aligns the head. Tegiwa initialized from the newest upstream MTP
checkpoint (not the model's stale one), kept the best checkpoint by
held-out acceptance, and rewrote only the safetensors shards carrying
`mtp.*` tensors.

    mtp_retrain_recipe.py plan --index model.safetensors.index.json \
        --model SelfForge-35B --out mtp-recipe.json
    mtp_retrain_recipe.py shards --index model.safetensors.index.json
    mtp_retrain_recipe.py verify --index model.safetensors.index.json \
        --changed model-00031-of-00033.safetensors model-00032-of-00033.safetensors

`--index` is a safetensors index JSON ({"weight_map": {"name": "shard"}}).
`verify` refuses a landing that touched a shard the plan did not list —
rewriting a trunk shard means the freeze was broken.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCHEMA = "selfforge-mtp-retrain/1"
MTP_PREFIX = "mtp."

# Tegiwa-JA's measured window: Strata ~+10.1% on Japanese, Basalt ~+6%,
# English ~+3%, math ~+2%, code flat; the workbook bounds the transfer at
# +4.4%..+10.1% total throughput.
EVIDENCE_TPS_GAIN_PCT = (4.4, 10.1)
MIN_ANSWER_ROWS = 6000
COVERAGE = ("primary-language", "english", "code", "math")


def is_mtp(name: str) -> bool:
    """HF-style names only: the MTP head lives at `mtp.*`. A `model.mtp.*`
    nesting counts; a substring mention anywhere else does not."""
    return name == "mtp" or name.startswith(MTP_PREFIX) or f".{MTP_PREFIX}" in name


def mtp_parameters(names) -> list[str]:
    out = sorted(n for n in names if is_mtp(n))
    if not out:
        raise ValueError("no mtp.* parameters found — this recipe retrains the MTP head only")
    return out


def load_index(path: Path) -> dict[str, str]:
    data = json.loads(path.read_text())
    wm = data.get("weight_map")
    if not isinstance(wm, dict) or not wm or not all(type(k) is str and type(v) is str for k, v in wm.items()):
        raise ValueError(f"{path}: expected {{\"weight_map\": {{name: shard}}}}")
    return wm


def shard_plan(weight_map: dict[str, str]) -> dict[str, list[str]]:
    """{shard: sorted mtp tensors it carries} — the only shards a landing
    may rewrite. Shards are never partially trusted: a shard named here is
    rewritten whole, a shard not named here must not change at all."""
    plan: dict[str, list[str]] = {}
    for name in mtp_parameters(weight_map):
        plan.setdefault(weight_map[name], []).append(name)
    return {shard: sorted(tensors) for shard, tensors in sorted(plan.items())}


def recipe(model: str, weight_map: dict[str, str] | None = None,
           answer_rows: int = MIN_ANSWER_ROWS) -> dict:
    """The frozen-trunk recipe config. Everything about the run is
    pinned: init from the newest upstream MTP for the trunk family, train
    on the model's own answers only, keep the best held-out acceptance."""
    if answer_rows < MIN_ANSWER_ROWS:
        raise ValueError(f"need at least {MIN_ANSWER_ROWS} own-answer rows (Tegiwa used ~6,000)")
    plan = {
        "schema": SCHEMA,
        "transfer": "workbook-188/tegiwa-frozen-trunk-mtp",
        "target_model": model,
        "init_from": "latest upstream MTP checkpoint for the same trunk family",
        "freeze": {"mode": "all_except", "trainable": MTP_PREFIX + "*"},
        "dataset": {"source": "model-own-answers", "min_rows": answer_rows,
                    "coverage": list(COVERAGE)},
        "checkpointing": {"keep": "best-heldout-draft-acceptance",
                          "early_stop": "held-out acceptance decline"},
        "expected_tps_gain_pct": list(EVIDENCE_TPS_GAIN_PCT),
        "verification": ["acceptance >= upstream-MTP acceptance on held-out own answers",
                         "tok/s A/B on the serving engine (Strata and Basalt measured)",
                         "only shards in shard_plan rewritten"],
    }
    if weight_map is not None:
        tensors = mtp_parameters(weight_map)
        plan["trainable_parameters"] = len(tensors)
        plan["shard_plan"] = shard_plan(weight_map)
    return plan


def changed_shards(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Shards whose MTP payload differs between two index snapshots,
    plus any tensor that moved shards or vanished. Any non-mtp change is
    a freeze violation — caught by verify(), not hidden here."""
    names = set(before) | set(after)
    moved = sorted({after.get(n, "<gone>") for n in names if before.get(n) != after.get(n)})
    return moved


def verify(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Refusals for a landing that broke the freeze: every changed shard
    must be one the plan listed, and no tensor may leave the mtp.* tree."""
    problems = []
    allowed = set(shard_plan(before))
    for shard in changed_shards(before, after):
        if shard not in allowed and shard != "<gone>":
            problems.append(f"shard {shard} changed but carries no mtp.* tensor")
    for name in set(before) | set(after):
        if not is_mtp(name) and before.get(name) != after.get(name):
            problems.append(f"non-mtp tensor {name} changed or moved")
        if is_mtp(name) and name in before and name not in after:
            problems.append(f"mtp tensor {name} dropped")
    return problems


def _dump(plan: dict) -> str:
    return json.dumps(plan, indent=2) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="emit the frozen-trunk MTP recipe JSON")
    p.add_argument("--index", type=Path, required=True, help="model.safetensors.index.json")
    p.add_argument("--model", required=True)
    p.add_argument("--answers", type=int, default=MIN_ANSWER_ROWS,
                   help="own-answer rows to train on")
    p.add_argument("--out", type=Path)
    s = sub.add_parser("shards", help="list the shards a landing may rewrite")
    s.add_argument("--index", type=Path, required=True)
    v = sub.add_parser("verify", help="refuse a landing that touched unplanned shards")
    v.add_argument("--index", type=Path, required=True, help="index BEFORE the rewrite")
    v.add_argument("--after", type=Path, required=True, help="index AFTER the rewrite")
    args = ap.parse_args(argv)

    if args.cmd == "plan":
        wm = load_index(args.index)
        out = recipe(args.model, wm, args.answers)
        text = _dump(out)
        if args.out:
            args.out.write_text(text)
        print(text if not args.out else
              f"{args.out}: {out['trainable_parameters']} mtp.* tensors, "
              f"{len(out['shard_plan'])} shard(s) to rewrite")
    elif args.cmd == "shards":
        print(_dump(shard_plan(load_index(args.index))))
    else:
        problems = verify(load_index(args.index), load_index(args.after))
        for p_ in problems:
            print(f"REFUSED: {p_}", file=sys.stderr)
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
