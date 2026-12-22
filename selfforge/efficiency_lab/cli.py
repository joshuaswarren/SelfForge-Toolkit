"""Command line for the Sample-Efficiency Breakthrough Lab.

    python3 -m selfforge.efficiency_lab --simulate --out-dir runs/efficiency-lab
    python3 -m selfforge.efficiency_lab --plan --pool receipts/gen8-sft.jsonl --budgets 100,500,2000

``--simulate`` runs the toy CPU student over a synthetic verified-trace pool so
the whole harness (budgets, four arms, surprise gate, holdout guard, halting,
clustering, report) executes end to end; its scores are dev-set fit measures,
not benchmark results. ``--plan`` checks a real ``selfforge-gen8-sft/1`` pool
against the budgets and prints the nested plan sizes and the cluster
allocation without training.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .arms import ARMS, Arm
from .budgets import nested_plan
from .clustering import select_budgeted
from .report import render_markdown, to_json
from .runner import LabConfig, run_ablation
from .traces import load_pool, synthetic_pool


def _budgets(text: str) -> tuple[int, ...]:
    out = tuple(int(x) for x in text.split(",") if x.strip())
    if not out or any(b <= 0 for b in out):
        raise argparse.ArgumentTypeError("budgets must be positive integers")
    return out


def _arms(text: str) -> tuple[Arm, ...]:
    try:
        return tuple(Arm(a) for a in text.split(",") if a.strip()) or ARMS
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"unknown arm ({exc})") from exc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="selfforge.efficiency_lab",
                                 description="fixed-budget sample-efficiency ablation harness")
    ap.add_argument("--simulate", type=int, nargs="?", const=2000, metavar="N",
                    help="run the toy CPU student over N synthetic verified traces")
    ap.add_argument("--pool", type=Path, help="JSONL of selfforge-gen8-sft/1 verified traces")
    ap.add_argument("--plan", action="store_true",
                    help="only check the pool against the budgets and print the plan")
    ap.add_argument("--budgets", type=_budgets, default=(100, 500, 2000))
    ap.add_argument("--arms", type=_arms, default=ARMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.1, help="SFT learning rate (toy student)")
    ap.add_argument("--max-loops", type=int, default=3)
    ap.add_argument("--nights", type=int, default=10)
    ap.add_argument("--surprise-gain", type=float, default=0.02)
    ap.add_argument("--halt-eps", type=float, default=0.05)
    ap.add_argument("--clusters", type=int, default=4)
    ap.add_argument("--target", type=float, default=None,
                    help="holdout score for 'traces to target' (simulated runs default to 0.40)")
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args(argv)

    cfg = LabConfig(budgets=args.budgets, arms=args.arms, seed=args.seed, batch_size=args.batch_size,
                    epochs=args.epochs, lr=args.lr, max_loops=args.max_loops, nights=args.nights,
                    surprise_gain=args.surprise_gain, halt_eps=args.halt_eps, clusters=args.clusters,
                    target=args.target)
    try:
        if args.plan:
            if not args.pool:
                ap.error("--plan needs --pool")
            pool = load_pool(args.pool)
            plans = nested_plan(pool, cfg.budgets, cfg.seed)
            report = {"pool": len(pool), "plans": {str(b): len(v) for b, v in plans.items()},
                      "nested": all(set(plans[a]) <= set(plans[b]) for a in cfg.budgets for b in cfg.budgets if a <= b)}
            if Arm.LOOPED_CLUSTER in cfg.arms:
                from .runner import _vectors
                vectors = _vectors(pool)
                for b in cfg.budgets:
                    sel = select_budgeted(plans[b], vectors, b, max(1, min(cfg.clusters, b)), seed=cfg.seed)
                    report[f"clusters@{b}"] = {k: v for k, v in sel.items() if k != "selection"}
            print(json.dumps(report, indent=2))
            return 0
        if args.simulate:
            if args.out_dir is None:
                ap.error("--simulate needs --out-dir")
            cfg.target = cfg.target if cfg.target is not None else 0.40
            pool = synthetic_pool(n=args.simulate, seed=args.seed)
            result = run_ablation(cfg, pool)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / "results.json").write_text(to_json(result), encoding="utf-8")
            (args.out_dir / "report.md").write_text(render_markdown(result), encoding="utf-8")
            print(render_markdown(result))
            return 0
        if args.pool:
            ap.error("training on a real pool needs a real student factory: use --plan to validate the "
                     "budgets, or --simulate to exercise the harness")
    except (ValueError, OSError) as exc:
        print(f"efficiency_lab: {exc}", file=sys.stderr)
        return 2
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
