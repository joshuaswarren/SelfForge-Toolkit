#!/usr/bin/env python3
"""Assert that every Remnic recall probe passes under each swapped base model (docs/swap-replay.md).

    python3 scripts/swap_recall_replay.py parity.json \
        --swap meta-llama/Meta-Llama-3-8B --swap Qwen/Qwen2-7B --out recall.json

parity.json is the output of selfforge.swap_replay. Prints a Markdown table of recall pass rates.
Exit 0: every probe passes on every swap. 1: refused, with the reason on stderr. 2: wrong arguments.
4: a probe failed. Recall is a lexical lookup over frozen memories; the swap models are not run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCOPE = "Lexical recall over the pack's frozen memories. No swap model was run."


def replay(parity: dict[str, Any], models: list[str]) -> dict[str, Any]:
    swaps = {swap["model"]: swap for swap in parity["swaps"]}
    out = []
    for model in models:
        if model not in swaps:
            raise ValueError(f"the parity report has no swap onto {model}")
        # Without a tokenizer the swap model is an input to no check, so its recall proves nothing.
        if not swaps[model].get("memory") or not swaps[model]["tokenization"]:
            raise ValueError(f"the parity report did not replay memory recall under {model}")
        memory = swaps[model]["memory"]
        if not memory["probes"]:
            raise ValueError(f"no recall probe ran under {model}")
        failing = [{"snapshot": snapshot, **row} for snapshot, detail in memory["detail"].items()
                   for row in detail.get("failing", [])]
        out.append({"model": model, "passed": memory["passed"], "total": memory["probes"],
                    "pass_rate": memory["passed"] / memory["probes"], "failing": failing,
                    "pass": memory["passed"] == memory["probes"]})
    return {"schema": "selfforge/swap-recall-replay/v1", "pack_manifest_sha256": parity["pack"]["manifest_sha256"],
            "swaps": out, "scope": SCOPE, "pass": all(swap["pass"] for swap in out)}


def markdown(result: dict[str, Any]) -> str:
    lines = [f"### Remnic memory recall under each swap: {'pass' if result['pass'] else 'FAIL'}", "",
             "| Swap | Probes passed | Pass rate |", "|---|---|---|"]
    lines += [f"| {swap['model']} | {swap['passed']}/{swap['total']} | {swap['pass_rate']:.2%} |"
              for swap in result["swaps"]]
    lines.append("")
    for swap in result["swaps"]:
        for row in swap["failing"]:
            changed = row.get("changed_by_tokenizer")
            lines.append(f"- {swap['model']}: `{row['snapshot']}/{row['probe']}` failed: expected {row['expect']}, "
                         f"recalled {row['recalled']}" + (f"; changed by the tokenizer: {changed}" if changed else ""))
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
