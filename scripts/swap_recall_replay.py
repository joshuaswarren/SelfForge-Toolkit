#!/usr/bin/env python3
"""Assert that every Remnic recall probe passes under each swapped base model (docs/swap-replay.md).

    python3 scripts/swap_recall_replay.py parity.json \\
        --swap meta-llama/Meta-Llama-3-8B --swap Qwen/Qwen2-7B \\
        --baseline data/receipts/swap_replay_llama3_to_qwen2_2026-12-29.json --out recall.json

parity.json is the output of selfforge.swap_replay. Prints a Markdown table of recall pass rates.
Exit 0: every probe passes and meets the frozen baseline threshold on every swap. 1: refused, with
the reason on stderr. 2: wrong arguments. 4: a probe failed or fell below baseline. Recall is a
lexical lookup over frozen memories; the swap models are not run.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

SCOPE = "Lexical recall over the pack's frozen memories. No swap model was run."


def _int_counts(memory: dict[str, Any], label: str) -> tuple[int, int]:
    passed, total = memory["passed"], memory["probes"]
    if type(passed) is not int or type(total) is not int:
        raise ValueError(f"{label} counts must be integers")
    if total == 0:
        raise ValueError(f"no recall probe ran under {label} (invalid counts {passed}/{total})")
    if total < 0 or not 0 <= passed <= total:
        raise ValueError(f"{label} has invalid counts {passed}/{total}")
    return passed, total


def baseline_recall(baseline: dict[str, Any], model: str) -> tuple[int, int]:
    """Frozen (passed, total) Remnic recall threshold for `model` from a baseline receipt."""
    receipt = baseline["receipt"] if "receipt" in baseline else baseline
    matches = [entry for entry in receipt["swaps"] if entry["model"] == model]
    if len(matches) != 1:
        raise ValueError(f"needs exactly one baseline swap onto {model}, found {len(matches)}")
    memory = matches[0].get("memory") or receipt["memory"]
    return _int_counts(memory, f"baseline remnic_recall for {model}")


def evaluate_swap_recall(swap: dict[str, Any], model: str,
                         baseline: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate one swap's Remnic memory recall against parity and frozen baseline thresholds."""
    if not isinstance(swap.get("memory"), dict) or not swap.get("tokenization"):
        raise ValueError(f"the parity report did not replay memory recall under {model}")
    memory = swap["memory"]
    passed, total = _int_counts(memory, model)
    pass_rate = passed / total
    for name, value in (("memory.parity", memory.get("parity")), ("memory_parity", swap.get("memory_parity"))):
        if value is not None:
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value != pass_rate):
                raise ValueError(f"{name} under {model} is {value!r}, inconsistent with {passed}/{total}")
    if baseline is not None:
        base_passed, base_total = baseline_recall(baseline, model)
        if total != base_total:
            raise ValueError(f"remnic_recall has {total} probes under {model}; frozen baseline has {base_total}")
    else:
        base_passed, base_total = total, total
    base_rate = base_passed / base_total
    below_baseline = passed < base_passed
    failing = [{"snapshot": snapshot, **row} for snapshot, detail in memory.get("detail", {}).items()
               for row in detail.get("failing", [])]
    return {
        "model": model, "passed": passed, "total": total, "pass_rate": pass_rate, "parity": pass_rate,
        "baseline_passed": base_passed, "baseline_total": base_total, "baseline_pass_rate": base_rate,
        "below_baseline": below_baseline, "failing": failing, "pass": passed == total and not below_baseline,
    }


def replay(parity: dict[str, Any], models: list[str], baseline: dict[str, Any] | None = None) -> dict[str, Any]:
    swaps = {swap["model"]: swap for swap in parity["swaps"]}
    out = []
    for model in models:
        if model not in swaps:
            raise ValueError(f"the parity report has no swap onto {model}")
        out.append(evaluate_swap_recall(swaps[model], model, baseline))
    return {"schema": "selfforge/swap-recall-replay/v1", "pack_manifest_sha256": parity["pack"]["manifest_sha256"],
            "swaps": out, "scope": SCOPE, "pass": all(swap["pass"] for swap in out)}


def markdown(result: dict[str, Any]) -> str:
    lines = [f"### Remnic memory recall under each swap: {'pass' if result['pass'] else 'FAIL'}", "",
             "| Swap | Probes passed | Pass rate | Frozen baseline | Result |", "|---|---|---|---|---|"]
    for swap in result["swaps"]:
        status = "below baseline" if swap["below_baseline"] else ("ok" if swap["pass"] else "FAIL")
        lines.append(f"| {swap['model']} | {swap['passed']}/{swap['total']} | {swap['pass_rate']:.2%} "
                     f"| {swap['baseline_passed']}/{swap['baseline_total']} ({swap['baseline_pass_rate']:.2%}) "
                     f"| {status} |")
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
    parser.add_argument("--baseline", type=Path, help="frozen baseline receipt for Remnic recall thresholds")
    parser.add_argument("--out", type=Path, help="also write the result as JSON")
    args = parser.parse_args(argv)
    try:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
        result = replay(json.loads(args.parity.read_text(encoding="utf-8")), args.swaps, baseline)
        if args.out:
            args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"refused: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(markdown(result))
    return 0 if result["pass"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
