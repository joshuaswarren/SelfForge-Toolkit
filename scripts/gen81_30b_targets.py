#!/usr/bin/env python3
"""Quant targets and eval gate for the SelfForge-30B-Dense Gen-8.1 recipe.

The recipe (docs/selfforge-30b-dense-gen81-recipe.md) trains SelfForge-30B-Dense
through the Gen-8.1 catalyzed pipeline and ships every serving shape the Apple
Silicon tiers care about. This module is the machine-readable half of the
recipe: it declares the six quant targets, verifies built artifacts against
them, and refuses to bless a campaign whose eval ledger is thin or regressed.

    python3 scripts/gen81_30b_targets.py plan
    python3 scripts/gen81_30b_targets.py verify --artifacts out/quant/
    python3 scripts/gen81_30b_targets.py gate --rows eval/ledger.jsonl --baseline eval/baseline.jsonl

Targets (QAD = imatrix-calibrated I-quant builds; see the recipe for why):

  target        kind        ~size   serve tier
  Q8_0          GGUF        28.2 GB M5 Max 64 / Studio 96+ (near-lossless reference)
  NVFP4         MLX pack    15.7 GB mlx-serve runner (harbor-hf-jobs serve_mlx.sh)
  Q4_K_M        GGUF        16.9 GB M5 Max 64 / Studio 96 (the llama.cpp workhorse)
  UD-Q4_K_XL    GGUF        17.5 GB dynamic unsloth build, slightly above Q4_K_M
  QAD-IQ3_XXS   GGUF        11.1 GB M5 Pro/Max 32-48 tier
  QAD-IQ2_XXS   GGUF         8.9 GB M4 Pro/Max 24-32 tier

Sizes are planning bounds derived from the published F16 artifact (55.73 GB)
and the Gen-7 GGUF builds; `verify` accepts a JSON override when a real build
lands outside its window and the recipe says why.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REFUSE = 44
MIN_CLEAN_ROWS = 1200
DEEPSWE = "deep-swe"

# name -> (kind, expected GB, low, high, builder note)
TARGETS = {
    "Q8_0": ("gguf", 28.2, 26.5, 30.5, "llama-quantize Q8_0 against the merged BF16 export"),
    "NVFP4": ("mlx", 15.7, 14.5, 17.0,
              "mlx-lm NVFP4 pack (fp4 blocks + fp8 scales), served by mlx-serve"),
    "Q4_K_M": ("gguf", 16.9, 16.3, 17.6, "llama-quantize Q4_K_M with the calibration imatrix"),
    "UD-Q4_K_XL": ("gguf", 17.5, 16.9, 18.6,
                   "unsloth dynamic Q4_K_XL (UD) layout, imatrix-calibrated"),
    "QAD-IQ3_XXS": ("gguf", 11.1, 10.4, 12.1,
                    "imatrix IQ3_XXS -- the QAD build: calibration-aware I-quant"),
    "QAD-IQ2_XXS": ("gguf", 8.9, 8.2, 9.7,
                    "imatrix IQ2_XXS -- the QAD build: calibration-aware I-quant"),
}


def _fail(message: str) -> int:
    print(json.dumps({"refused": message}))
    return REFUSE


def cmd_plan() -> int:
    print(f"{'target':<12} {'kind':<5} {'~GB':>6}  window  builder")
    for name, (kind, size, low, high, note) in TARGETS.items():
        print(f"{name:<12} {kind:<5} {size:>6.1f}  {low:.1f}-{high:.1f}  {note}")
    print(f"\ngate         clean eval rows >= {MIN_CLEAN_ROWS}, 0 DeepSWE regressions vs baseline")
    return 0


def _load_overrides(path: Path | None) -> dict:
    if path is None:
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"{path}: overrides are not JSON: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{path}: overrides must be an object of target -> GB")
    for name, gigabytes in data.items():
        if isinstance(gigabytes, bool) or not isinstance(gigabytes, (int, float)) \
                or not math.isfinite(gigabytes) or gigabytes <= 0:
            raise ValueError(f"{path}: overrides[{name!r}] must be a positive GB number; got {gigabytes!r}")
    return data


def cmd_verify(artifacts: Path, overrides: Path | None) -> int:
    """Every target needs a built artifact of the right shape inside its window;
    QAD builds additionally need an imatrix provenance sidecar (*.quant.json
    naming the calibration file), or the build is not a QAD build at all."""
    if not artifacts.is_dir():
        return _fail(f"{artifacts}: no such artifacts directory")
    override_gb = _load_overrides(overrides)
    problems = []
    for name, (kind, size, low, high, note) in TARGETS.items():
        expected = float(override_gb.get(name, size))
        if kind == "gguf":
            matches = sorted(artifacts.glob(f"*-{name}.gguf")) + sorted(artifacts.glob(f"{name}/*.gguf"))
            artifact = matches[0] if matches else None
        else:
            matches = sorted(p for p in artifacts.glob(f"*{name.lower()}*") if p.is_dir()) \
                + sorted(p for p in artifacts.glob(f"*{name}*") if p.is_file())
            artifact = matches[0] if matches else None
        if artifact is None:
            problems.append(f"{name}: no artifact matching *{name}* in {artifacts}")
            continue
        members = [artifact] if artifact.is_file() else [p for p in artifact.rglob("*") if p.is_file()]
        actual_gb = sum(f.stat().st_size for f in members) / 1e9
        window_low = min(low, expected * 0.93)
        window_high = max(high, expected * 1.07)
        if not window_low <= actual_gb <= window_high:
            problems.append(
                f"{name}: {artifact.name} is {actual_gb:.2f} GB, outside {window_low:.2f}-"
                f"{window_high:.2f} (expected ~{expected:.1f}; pass --overrides if the "
                "recipe documents a different size)")
        if name.startswith("QAD-"):
            sidecar = artifact.with_suffix(".quant.json") if artifact.is_file() \
                else artifact / "quant.json"
            if not sidecar.is_file():
                problems.append(f"{name}: missing provenance sidecar {sidecar.name} "
                                "(a QAD build records its calibration imatrix)")
            else:
                try:
                    meta = json.loads(sidecar.read_text(encoding="utf-8"))
                except ValueError as error:
                    problems.append(f"{name}: {sidecar.name} is not JSON: {error}")
                    continue
                if not isinstance(meta, dict) or not meta.get("imatrix"):
                    problems.append(f"{name}: {sidecar.name} names no imatrix file")
    if problems:
        return _fail("; ".join(problems))
    print(f"verified {len(TARGETS)} targets in {artifacts}")
    return 0


def read_rows(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except ValueError as error:
                raise ValueError(f"{path} line {number}: not JSON: {error}") from error
    return rows


def _task(row: dict) -> str | None:
    return row.get("task_id") or row.get("pair_id") or row.get("id")


def _reward(row: dict) -> float | None:
    """The row's score, or None when it is not a finite number. A bool is not a
    score: `isinstance(True, int)` holds, and a ledger that wrote booleans
    would otherwise read as a clean 1.0."""
    value = row.get("reward", row.get("score"))
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def clean_rows(rows: list[dict]) -> list[dict]:
    """A row is clean when it passed the hygiene screens: it has a suite and
    task id, a finite reward, and is not flagged contaminated or errored."""
    return [row for row in rows if row.get("suite") and _task(row) and _reward(row) is not None
            and not row.get("contaminated") and not row.get("error")]


def deepswe_scores(rows: list[dict]) -> dict[str, list[float]]:
    """Every usable DeepSWE score, by task."""
    scores: dict[str, list[float]] = {}
    for row in clean_rows(rows):
        if row["suite"] == DEEPSWE:
            scores.setdefault(_task(row), []).append(_reward(row))
    return scores


def deepswe_regressions(candidate_rows: list[dict], baseline_rows: list[dict]) -> list[str]:
    """Paired by task id: a DeepSWE task regresses when the candidate scores
    below the baseline, or ran it and never got a usable score. A contaminated
    row is not an attempt. Tasks only one side ran are not regressions."""
    candidate, baseline = deepswe_scores(candidate_rows), deepswe_scores(baseline_rows)
    attempted = {_task(row) for row in candidate_rows
                 if row.get("suite") == DEEPSWE and not row.get("contaminated")}
    regressions = []
    for task, scores in baseline.items():
        best = max(scores)
        if task in candidate:
            if min(candidate[task]) < best:
                regressions.append(f"{task}: {min(candidate[task])} < baseline {best}")
        elif task in attempted:
            regressions.append(f"{task}: ran without a usable score, baseline {best}")
    return regressions


def cmd_gate(rows_path: Path, baseline_path: Path, min_rows: int) -> int:
    candidate = read_rows(rows_path)
    baseline = read_rows(baseline_path)
    clean = clean_rows(candidate)
    if len(clean) < min_rows:
        return _fail(f"only {len(clean)} clean eval rows, below the {min_rows} floor "
                     f"({len(candidate) - len(clean)} rows failed the hygiene screens)")
    regressions = deepswe_regressions(candidate, baseline)
    if regressions:
        return _fail(f"{len(regressions)} DeepSWE regression(s) vs baseline: "
                     + "; ".join(regressions[:6]))
    ran, reference = deepswe_scores(candidate), deepswe_scores(baseline)
    compared = ran.keys() & reference.keys()
    if not compared:
        return _fail("no DeepSWE task has a usable score in both ledgers, so nothing shows 0 regressions")
    print(json.dumps({
        "gate": "pass",
        "clean_rows": len(clean),
        "min_rows": min_rows,
        "deepswe_rows": sum(map(len, ran.values())),
        "deepswe_compared": len(compared),
        "deepswe_not_run": len(reference) - len(compared),
        "deepswe_regressions": 0,
        "hygiene_screened": len(candidate) - len(clean),
    }))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", help="print the target table and the gate")
    v = sub.add_parser("verify", help="check built artifacts against the targets")
    v.add_argument("--artifacts", required=True, type=Path)
    v.add_argument("--overrides", type=Path, default=None,
                   help="JSON of target -> expected GB, for documented departures")
    g = sub.add_parser("gate", help="eval-ledger gate: clean-row floor + 0 DeepSWE regressions")
    g.add_argument("--rows", required=True, type=Path, help="candidate eval ledger JSONL")
    g.add_argument("--baseline", required=True, type=Path, help="baseline eval ledger JSONL")
    g.add_argument("--min-rows", type=int, default=MIN_CLEAN_ROWS)
    args = ap.parse_args()
    if args.cmd == "plan":
        return cmd_plan()
    if args.cmd == "verify":
        return cmd_verify(args.artifacts, args.overrides)
    return cmd_gate(args.rows, args.baseline, args.min_rows)


if __name__ == "__main__":
    sys.exit(main())
