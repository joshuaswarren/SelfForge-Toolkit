#!/usr/bin/env python3
"""EMA vs raw checkpoint BPB tracker: catch a training-mix overfit early.

For every checkpoint and domain, take the loss (BPB) of the raw checkpoint and
of its EMA (averaged-weights) twin. Early in training raw beats EMA everywhere;
that global lag cancels here. The signal is relative: if raw improves much
faster than EMA on one domain while the other domains do not move apart, the
current mix is fitting that domain's recent data rather than generalizing.

For each checkpoint the per-domain gaps g = bpb_raw - bpb_ema are standardized
against their median and MAD across domains, so a drop that hits every domain
equally is invisible and a single fast-improving domain stands out. (When every
gap but one is identical, MAD is 0 and the mean absolute deviation is used
instead, or the one outlier would be silently ignored.) A domain is
flagged when, for --consecutive checkpoints in a row, its standardized gap
stays below -min-z AND its gap is at least --min-gap BPB better than the
median peer gap. With four domains the z-score alone is too twitchy: the
absolute margin ignores tiny deviations the small sample cannot support.

Inputs (JSONL): {"checkpoint": int, "variant": "ema" | "raw", "domain": str,
"bpb": float > 0}. Every domain needs both variants at every checkpoint.

Exit status: 0 nothing flagged; 1 some domain flagged; 2 bad input.

Not shown: no real SelfForge run has been tracked yet; all thresholds are
defaults to tune on a real run.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

SCHEMA = "ema-domain-tracker/1"
DEFAULT_MIN_Z = 2.5
DEFAULT_MIN_GAP = 0.05
DEFAULT_CONSECUTIVE = 2
DEFAULT_MIN_DOMAINS = 4
DEFAULT_WARMUP = 1
VARIANTS = ("ema", "raw")


def _finite_positive(bpb: Any) -> bool:
    return (isinstance(bpb, (int, float)) and not isinstance(bpb, bool)
            and math.isfinite(bpb) and bpb > 0)


def load_bpb(rows: Iterable[Mapping[str, Any]]) -> tuple[dict[int, dict[str, dict[str, float]]], list[str]]:
    """Rows -> ({checkpoint: {domain: {variant: bpb}}}, sorted domain names)."""
    table: dict[int, dict[str, dict[str, float]]] = defaultdict(dict)
    domains: set[str] = set()
    for row in rows:
        step, variant, domain, bpb = (row.get(f) for f in ("checkpoint", "variant", "domain", "bpb"))
        if type(step) is not int:
            raise ValueError(f"checkpoint must be an integer step, got {step!r}")
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if not isinstance(domain, str) or not domain:
            raise ValueError(f"domain must be a non-empty string, got {domain!r}")
        if not _finite_positive(bpb):
            raise ValueError(f"{domain} at checkpoint {step}: bpb must be finite and > 0, got {bpb!r}")
        if variant in table[step].get(domain, {}):
            raise ValueError(f"{domain}: two {variant} rows for checkpoint {step}")
        table[step].setdefault(domain, {})[variant] = float(bpb)
        domains.add(domain)
    if not table:
        raise ValueError("no BPB rows")
    if len(domains) < DEFAULT_MIN_DOMAINS:
        raise ValueError(f"need at least {DEFAULT_MIN_DOMAINS} domains for a peer baseline, "
                         f"got {sorted(domains)}")
    for step in sorted(table):
        missing = sorted((d, v) for d in domains for v in VARIANTS
                         if v not in table[step].get(d, {}))
        if missing:
            raise ValueError(f"checkpoint {step}: missing {missing[:4]}")
    return dict(table), sorted(domains)


def standardized_gaps(table: Mapping[int, Mapping[str, Mapping[str, float]]]) -> dict[int, dict[str, float]]:
    """Per checkpoint, each domain's (raw - ema) gap as a z-score against its peers."""
    out: dict[int, dict[str, float]] = {}
    for step in sorted(table):
        gaps = {d: table[step][d]["raw"] - table[step][d]["ema"] for d in table[step]}
        med = statistics.median(gaps.values())
        devs = [abs(g - med) for g in gaps.values()]
        scale = 1.4826 * statistics.median(devs)
        if scale == 0 and any(devs):
            # Three identical gaps and one outlier: MAD is 0, so fall back to
            # the mean absolute deviation (1.2533 keeps the normal z scale).
            scale = 1.2533 * statistics.mean(devs)
        out[step] = {d: (g - med) / scale if scale > 0 else 0.0 for d, g in gaps.items()}
    return out


def track(table: Mapping[int, Mapping[str, Mapping[str, float]]], domains: list[str], *,
          min_z: float = DEFAULT_MIN_Z, min_gap: float = DEFAULT_MIN_GAP,
          consecutive: int = DEFAULT_CONSECUTIVE,
          warmup: int = DEFAULT_WARMUP) -> dict[str, Any]:
    """Flag domains whose raw-vs-EMA gap is unusually good for several checkpoints."""
    if min_z <= 0:
        raise ValueError(f"min_z must be > 0, got {min_z}")
    if min_gap < 0:
        raise ValueError(f"min_gap must be >= 0, got {min_gap}")
    if consecutive < 1:
        raise ValueError(f"consecutive must be >= 1, got {consecutive}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    steps = sorted(table)
    if len(steps) < consecutive + warmup:
        raise ValueError(f"need at least {consecutive + warmup} checkpoints, got {len(steps)}")
    zs = standardized_gaps(table)
    flagged: dict[str, dict[str, Any]] = {}
    margins = {d: 0.0 for d in domains}
    for domain in domains:
        run = 0
        for step in steps[warmup:]:
            gaps = {d: table[step][d]["raw"] - table[step][d]["ema"] for d in table[step]}
            med = statistics.median(gaps.values())
            margins[domain] = med - gaps[domain]
            run = run + 1 if zs[step][domain] < -min_z and margins[domain] >= min_gap else 0
            if run >= consecutive:
                flagged[domain] = {"first_flagged": step, "z": zs[step][domain],
                                   "gap_margin": margins[domain]}
                break
    return {
        "schema": SCHEMA,
        "settings": {"min_z": min_z, "min_gap": min_gap,
                     "consecutive": consecutive, "warmup": warmup},
        "checkpoints": steps,
        "domains": domains,
        "z": {str(step): zs[step] for step in steps},
        "flagged": flagged,
    }


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{number}: {e}") from e
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Flag domains where raw checkpoints improve faster than EMA")
    ap.add_argument("--bpb", type=Path, required=True)
    ap.add_argument("--min-z", type=float, default=DEFAULT_MIN_Z)
    ap.add_argument("--consecutive", type=int, default=DEFAULT_CONSECUTIVE)
    ap.add_argument("--warmup", type=int, default=DEFAULT_WARMUP,
                    help="checkpoints at the start to skip (EMA lags everywhere early)")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        table, domains = load_bpb(read_jsonl(args.bpb))
        report = track(table, domains, min_z=args.min_z,
                       consecutive=args.consecutive, warmup=args.warmup)
    except (OSError, ValueError) as e:
        ap.error(str(e))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    watched = report["checkpoints"][args.warmup:]
    print(f"{'domain':20s} z at checkpoints " + " ".join(str(s) for s in watched))
    for domain in domains:
        cells = [f"{report['z'][str(step)][domain]:7.2f}"
                 + ("!" if report["z"][str(step)][domain] < -args.min_z else " ")
                 for step in watched]
        hit = report["flagged"].get(domain)
        print(f"{domain:20s} " + "".join(cells) + (f"  FLAGGED from {hit['first_flagged']}" if hit else ""))
    if report["flagged"]:
        print("raw is improving faster than EMA on: "
              + ", ".join(f"{d} (from checkpoint {r['first_flagged']})" for d, r in report["flagged"].items()))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
