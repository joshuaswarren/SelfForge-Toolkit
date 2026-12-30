#!/usr/bin/env python3
"""Assert that every failure-dataset record replays under each swapped base model (docs/swap-replay.md).

    python3 scripts/swap_failure_replay.py parity.json \
        --swap meta-llama/Meta-Llama-3-8B --swap Qwen/Qwen2-7B --out failure-replay.json

parity.json is the output of selfforge.swap_replay. Prints a Markdown table with each swap's failure
pass rate next to its workflow and memory recall pass rates. Only the failure rate is asserted here.
Exit 0: every record passes on every swap. 1: refused, with the reason on stderr. 2: wrong arguments.
4: a record failed. The rates score frozen evidence; the swap models are not run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCOPE = "Scores the pack's frozen evidence. No swap model was run, so this is not a model's accuracy."


def _rate(name: str, passed: int, total: int) -> dict[str, Any]:
    if not total:
        raise ValueError(f"{name} has nothing to score")
    return {"passed": passed, "total": total, "pass_rate": passed / total}


def replay(parity: dict[str, Any], models: list[str]) -> dict[str, Any]:
    swaps = {swap["model"]: swap for swap in parity["swaps"]}
    out = []
    for model in models:
        if model not in swaps:
            raise ValueError(f"the parity report has no swap onto {model}")
        swap = swaps[model]
        if not swap.get("failures"):
            raise ValueError(f"the parity report did not replay the failure datasets under {model}")
        failures, memory = swap["failures"], parity["memory"]
        evals = (swap["tokenization"] or {}).get("evals") or parity["evals"]
        if not failures["regraded"]:
            raise ValueError(f"no failure record names a graded case under {model}")
        rates = {"workflow_evals": _rate("workflow_evals", evals["passed"], evals["cases"]),
                 "failure_datasets": _rate("failure_datasets", failures["passed"], failures["records"]),
                 "remnic_recall": _rate("remnic_recall", memory["passed"], memory["probes"])}
        failing = [{"dataset": dataset, **row} for dataset, detail in failures["detail"].items()
                   for row in detail.get("failing", [])]
        out.append({"model": model, "rates": rates, "regraded": failures["regraded"], "failing": failing,
                    "pass": failures["passed"] == failures["records"]})
    return {"schema": "selfforge/swap-failure-replay/v1", "pack_manifest_sha256": parity["pack"]["manifest_sha256"],
            "swaps": out, "scope": SCOPE, "pass": all(swap["pass"] for swap in out)}


def markdown(result: dict[str, Any]) -> str:
    def cell(rate: dict[str, Any]) -> str:
        return f"{rate['passed']}/{rate['total']} ({rate['pass_rate']:.2%})"

    lines = [f"### Failure-dataset replay: {'pass' if result['pass'] else 'FAIL'}", "",
             "| Swap | Failure datasets | Cases re-graded | Workflow evals | Remnic memory recall |",
             "|---|---|---|---|---|"]
    for swap in result["swaps"]:
        rates = swap["rates"]
        lines.append(f"| {swap['model']} | {cell(rates['failure_datasets'])} | {swap['regraded']} "
                     f"| {cell(rates['workflow_evals'])} | {cell(rates['remnic_recall'])} |")
    lines.append("")
    lines += [f"- {swap['model']}: `{row['dataset']}/{row['record']}` failed: {'; '.join(row['reasons'])}"
              for swap in result["swaps"] for row in swap["failing"]]
    return "\n".join([*lines, result["scope"]])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("parity", type=Path, help="output of selfforge.swap_replay")
    parser.add_argument("--swap", action="append", required=True, dest="swaps",
                        help="a swap to assert, as the parity report names it; repeat for several")
    parser.add_argument("--out", type=Path, help="also write the result as JSON")
    args = parser.parse_args(argv)
    try:
        result = replay(json.loads(args.parity.read_text()), args.swaps)
        if args.out:
            args.out.write_text(json.dumps(result, indent=2) + "\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"refused: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(markdown(result))
    return 0 if result["pass"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
