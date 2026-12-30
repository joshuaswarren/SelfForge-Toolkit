#!/usr/bin/env python3
"""Log one swap's three pass rates against a committed baseline receipt (docs/swap-replay.md).

    python3 scripts/swap_replay_rates.py parity.json rate.json --model Qwen/Qwen2-7B \
        --baseline data/receipts/swap_replay_qwen2_pass_rate_2026-12-29.json --out rates.json

parity.json is the output of selfforge.swap_replay, rate.json that of scripts/replay_upgrade_pack.py,
both from the same pack. Prints a Markdown table. Exit 0: the swap is at parity and no rate is below
the baseline. 1: refused, with the reason on stderr. 2: wrong arguments. 4: a rate fell or parity
missed. The rates score frozen evidence; the swap model is not run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

COMPONENTS = {"workflow_evals": "Workflow evals", "failure_datasets": "Failure datasets",
              "remnic_recall": "Remnic memory recall"}
SCOPE = "Scores the pack's frozen evidence. The swap model was not run, so this is not its accuracy."


def _swap(parity: dict[str, Any], model: str) -> dict[str, Any]:
    for swap in parity["swaps"]:
        if swap["model"] == model:
            return swap
    raise ValueError(f"the parity report has no swap onto {model}")


def pass_counts(parity: dict[str, Any], rate: dict[str, Any], model: str) -> dict[str, tuple[int, int]]:
    """(passed, total) per component. Refuses reports of two packs, and a component with no rows."""
    swap = _swap(parity, model)
    # Older receipts have only one set of counts shared by all swaps.
    failures = swap.get("failures") or parity["failures"]
    memory = swap.get("memory") or parity["memory"]
    if parity["pack"]["manifest_sha256"] != rate["manifest_sha256"]:
        raise ValueError("the parity and pass-rate reports are of different packs")
    counts = {
        "workflow_evals": (rate["aggregate"]["passed"], rate["aggregate"]["cases"]),
        "failure_datasets": (failures["passed"], failures["records"]),
        "remnic_recall": (memory["passed"], memory["probes"]),
    }
    for name, (_, total) in counts.items():
        if not total:
            raise ValueError(f"{name} has nothing to score")
    return counts


def compare(parity: dict[str, Any], rate: dict[str, Any], baseline: dict[str, Any], model: str) -> dict[str, Any]:
    now = pass_counts(parity, rate, model)
    then = pass_counts(baseline["receipt"], baseline["frozen_replay"], model)
    rates = {}
    for name, (passed, total) in now.items():
        base_passed, base_total = then[name]
        if total != base_total:
            raise ValueError(f"{name} has {total} rows; frozen baseline has {base_total}")
        rates[name] = {"passed": passed, "total": total, "pass_rate": passed / total,
                       "baseline_passed": base_passed, "baseline_total": base_total,
                       "baseline_pass_rate": base_passed / base_total,
                       "below_baseline": passed < base_passed}
    swap = _swap(parity, model)
    return {"schema": "selfforge/swap-replay-rates/v1", "model": model, "parity": swap["parity"],
            "rates": rates, "scope": SCOPE,
            "same_pack_as_baseline": rate["manifest_sha256"] == baseline["frozen_replay"]["manifest_sha256"],
            "pass": swap["pass"] and not any(entry["below_baseline"] for entry in rates.values())}


def markdown(result: dict[str, Any]) -> str:
    lines = [f"### {result['model']} swap replay: {'pass' if result['pass'] else 'FAIL'}", "",
             "| Component | Passed | Pass rate | Baseline | Result |", "|---|---|---|---|---|"]
    for name, label in COMPONENTS.items():
        row = result["rates"][name]
        lines.append(f"| {label} | {row['passed']}/{row['total']} | {row['pass_rate']:.2%} "
                     f"| {row['baseline_passed']}/{row['baseline_total']} ({row['baseline_pass_rate']:.2%}) "
                     f"| {'below baseline' if row['below_baseline'] else 'ok'} |")
    lines += ["", f"Replay parity: {result['parity']:.2%}. {result['scope']}"]
    if not result["same_pack_as_baseline"]:
        lines.append("The pack differs from the baseline's.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("parity", type=Path, help="output of selfforge.swap_replay")
    parser.add_argument("rate", type=Path, help="output of scripts/replay_upgrade_pack.py")
    parser.add_argument("--model", required=True, help="the swap to report, as the parity report names it")
    parser.add_argument("--baseline", type=Path, required=True, help="receipt with receipt and frozen_replay blocks")
    parser.add_argument("--out", type=Path, help="also write the result as JSON")
    args = parser.parse_args(argv)
    try:
        parity, rate, baseline = (json.loads(path.read_text()) for path in (args.parity, args.rate, args.baseline))
        result = compare(parity, rate, baseline, args.model)
        if args.out:
            args.out.write_text(json.dumps(result, indent=2) + "\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"refused: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(markdown(result))
    return 0 if result["pass"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
