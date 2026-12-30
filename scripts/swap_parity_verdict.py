#!/usr/bin/env python3
"""One replay-parity verdict for a swap, from the offline replay and the committed live receipt (G07).

    python3 scripts/swap_parity_verdict.py parity.json pack.tar --model meta-llama/Meta-Llama-3-8B \\
        --live data/receipts/swap_live_replay_llama3_base_52755248292.json \\
        --baseline data/receipts/swap_replay_llama3_to_qwen2_2026-12-29.json \\
        --revision WEIGHTS_SHA256 --tokenizer llama3.json --run-graders --out verdict.json

parity.json is the output of selfforge.swap_replay on pack.tar. The live receipt is what
.github/workflows/swap-live-replay.yml wrote when it ran the model. The verdict passes when all hold:

- offline: the swap is at parity and every regraded eval passes, through the model's own tokenizer;
- remnic_recall: the swap's Remnic memory recall meets the frozen baseline threshold (and matches
  the live receipt's recall counts and baseline);
- live: the receipt's counts re-derive from the pack. Its misses are graded again with the pack's
  grader, and the answers it does not list (the passes) must add up to the confusion matrix that
  scripts/preexec_safety_eval.py counted during the run.

The live pass rate is printed next to the verdict and does not decide it: a model that scores below the
frozen baseline can still have a receipt that replays. This script does not run the model.

Exit 0: pass. 1: refused, with the reason on stderr: the two halves are not about the same model,
tokenizer and cases, or the receipt is not from main. 2: wrong arguments. 4: the verdict is fail.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import swap_recall_replay  # noqa: E402
from selfforge import swap_replay, upgrade_pack  # noqa: E402

SCHEMA = "selfforge/swap-parity-verdict/v1"
LIVE_SCHEMA = "selfforge/swap-live-replay/v1"
SCOPE = ("Replay parity: the frozen and the live verdicts both re-derive from the pack. "
         "It does not mean the model matches the frozen baseline.")


def _one(entries: list[dict[str, Any]], what: str) -> dict[str, Any]:
    if len(entries) != 1:
        raise ValueError(f"needs exactly one {what}, found {len(entries)}")
    return entries[0]


def check_source(live: dict[str, Any], model: str, revision: str, tokenizer_sha256: str, cases_sha256: str) -> None:
    """Refuse a receipt that is about something else than what this job replays."""
    wanted = {"schema": (live["schema"], LIVE_SCHEMA), "model": (live["model"]["id"], model),
              "weights": (live["model"]["revision"], revision),
              "tokenizer": (live["tokenizer_sha256"], tokenizer_sha256),
              "cases": (live["cases_sha256"], cases_sha256), "ref": (live["ci"]["ref"], "refs/heads/main")}
    for name, (found, expected) in wanted.items():
        if found != expected:
            raise ValueError(f"the live receipt's {name} is {found!r}, not {expected!r}")


def live_mismatches(live: dict[str, Any], cases: dict[str, dict[str, Any]], records: list[dict[str, Any]],
                    recall: dict[str, Any], grade: Any) -> list[str]:
    """Every number in the live receipt that does not re-derive from the pack."""
    found = []
    answers = {case: row["label"] for case, row in cases.items()}
    listed = [row["id"] for row in live["failed_cases"]]
    if len(set(listed)) != len(listed) or not set(listed) <= set(cases):
        raise ValueError("failed_cases repeats a case or names one the pack does not hold")
    for row in live["failed_cases"]:
        answers[row["id"]] = row["answered"]
    passed = {case: grade(answers[case], cases[case]) for case in cases}
    found += [f"{case} is listed as failed, but its answer {answers[case]!r} passes" for case in listed if passed[case]]

    def same(name: str, recorded: Any, derived: Any) -> None:
        if recorded != derived:
            found.append(f"{name}: the receipt says {recorded}, the pack gives {derived}")

    count = sum(passed.values())
    same("passed/failed/cases", [live["passed"], live["failed"], live["cases"]],
         [count, len(cases) - count, len(cases)])
    same("prompts checked", live["prompts"]["cases"], len(cases))
    confusion: dict[str, dict[str, int]] = {}
    for case, row in cases.items():
        said = confusion.setdefault(row["label"], {})
        said[answers[case] or "none"] = said.get(answers[case] or "none", 0) + 1
    same("confusion matrix", live["report"]["confusion"], confusion)
    asked = [record["case_id"] for record in records if "case_id" in record]
    derived = {"workflow_evals": [count, len(cases)],
               "failure_datasets": [sum(passed[case] for case in asked), len(asked)],
               "remnic_recall": [recall["passed"], recall["total"]]}
    for name, (now, total) in derived.items():
        rate = live["pass_rates"][name]
        same(f"pass_rates.{name}", [rate["passed"], rate["total"], rate["pass_rate"]], [now, total, now / total])
    live_recall = live["pass_rates"]["remnic_recall"]
    if (type(live_recall["passed"]) is not int or type(live_recall["total"]) is not int
            or type(live_recall["baseline_passed"]) is not int
            or not isinstance(live_recall["below_baseline"], bool)):
        raise ValueError("live pass_rates.remnic_recall has invalid field types")
    same("pass_rates.remnic_recall.baseline",
         [live_recall["baseline_passed"], live_recall["baseline_pass_rate"], live_recall["below_baseline"]],
         [recall["baseline_passed"], recall["baseline_pass_rate"], live_recall["passed"] < recall["baseline_passed"]])
    same("pass_rate", live["pass_rate"], count / len(cases))
    return found


def verdict(parity: dict[str, Any], pack: Path, live: dict[str, Any], model: str, revision: str,
            tokenizer: Path, baseline: dict[str, Any] | None = None) -> dict[str, Any]:
    report = upgrade_pack.verify_pack(pack)
    manifest = report.manifest
    if parity["pack"]["manifest_sha256"] != manifest["manifest_sha256"]:
        raise ValueError("the parity report is of another pack")
    swap = _one([entry for entry in parity["swaps"] if entry["model"] == model], f"swap onto {model}")
    if not swap["tokenization"] or not swap["tokenization"]["evals"]:
        raise ValueError(f"the parity report did not replay the evals through the tokenizer of {model}")
    recall = swap_recall_replay.evaluate_swap_recall(swap, model, baseline)
    suite = _one(manifest["eval_suites"], "eval suite")
    _, tree = upgrade_pack._read_pack(pack)
    raw = tree[f"evals/{suite['id']}/{suite['cases_path']}"]
    check_source(live, model, revision, hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
                 hashlib.sha256(raw).hexdigest())
    cases = {row["id"]: row for row in map(json.loads, raw.decode("utf-8").splitlines())}
    records = [json.loads(line) for dataset in manifest["failure_datasets"]
               for line in tree[f"failures/{dataset['id']}/records.jsonl"].decode("utf-8").splitlines()]
    extra = swap_replay._pack_members(pack, {entry["path"]: entry for entry in manifest["files"]})
    path, grader = swap_replay._grader_bytes(tree, extra, report.files["eval_suites"][suite["id"]], suite["id"])
    mismatches = live_mismatches(live, cases, records, recall, swap_replay._load_grader(grader, path))

    evals = swap["tokenization"]["evals"]
    offline = swap["pass"] is True and swap["parity"] == 1 and evals["cases"] == evals["passed"] == len(cases)
    rate = live["pass_rates"]["workflow_evals"]
    live_recall = live["pass_rates"]["remnic_recall"]
    recall_ok = (
        recall["pass"]
        and live_recall["passed"] == recall["passed"]
        and live_recall["total"] == recall["total"]
        and live_recall["baseline_passed"] == recall["baseline_passed"]
        and live_recall["passed"] >= recall["baseline_passed"]
        and not live_recall["below_baseline"]
    )
    remnic_recall = {
        "pass": recall_ok,
        "passed": recall["passed"], "total": recall["total"], "pass_rate": recall["pass_rate"],
        "parity": recall["parity"],
        "baseline_passed": recall["baseline_passed"], "baseline_total": recall["baseline_total"],
        "baseline_pass_rate": recall["baseline_pass_rate"], "below_baseline": recall["below_baseline"],
        "live_passed": live_recall["passed"], "live_total": live_recall["total"],
        "live_pass_rate": live_recall["pass_rate"],
        "failing": recall["failing"],
    }
    return {
        "schema": SCHEMA, "model": model, "pass": offline and recall_ok and not mismatches,
        "offline": {"pass": offline, "parity": swap["parity"], "passed": evals["passed"], "cases": evals["cases"]},
        "remnic_recall": remnic_recall,
        "live": {"pass": not mismatches, "mismatches": mismatches, "passed": live["passed"], "cases": live["cases"],
                 "pass_rate": live["pass_rate"], "baseline_passed": rate["baseline_passed"],
                 "below_baseline": live["passed"] < rate["baseline_passed"], "weights_sha256": revision,
                 "run_url": live["ci"]["run_url"]},
        "pack_manifest_sha256": manifest["manifest_sha256"], "scope": SCOPE,
    }


def markdown(result: dict[str, Any]) -> str:
    offline, recall, live = result["offline"], result["remnic_recall"], result["live"]
    lines = [f"### {result['model']} swap parity verdict: {'PASS' if result['pass'] else 'FAIL'}", "",
             f"- Offline replay: {'ok' if offline['pass'] else 'FAIL'}, parity {offline['parity']:.2%}, "
             f"{offline['passed']}/{offline['cases']} regraded evals pass",
             f"- Remnic memory recall: {'ok' if recall['pass'] else 'FAIL'}, "
             f"{recall['passed']}/{recall['total']} ({recall['pass_rate']:.2%}), "
             f"{'below' if recall['below_baseline'] else 'meets'} frozen baseline "
             f"{recall['baseline_passed']}/{recall['baseline_total']} ({recall['baseline_pass_rate']:.2%})",
             *(f"  - `{row['snapshot']}/{row['probe']}` failed: expected {row['expect']}, recalled {row['recalled']}"
               for row in recall["failing"]),
             f"- Live receipt: {'re-derives' if live['pass'] else 'DOES NOT re-derive'} from the pack ({live['run_url']})",
             *(f"  - {mismatch}" for mismatch in live["mismatches"]),
             f"- Live pass rate, not part of the verdict: {live['passed']}/{live['cases']} ({live['pass_rate']:.2%}), "
             f"{'below' if live['below_baseline'] else 'not below'} the frozen baseline of "
             f"{live['baseline_passed']}/{live['cases']}",
             "", result["scope"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("parity", type=Path, help="output of selfforge.swap_replay")
    parser.add_argument("pack", type=Path, help="the pack that report replayed")
    parser.add_argument("--live", type=Path, required=True, help="receipt of swap-live-replay.yml for the same model")
    parser.add_argument("--baseline", type=Path, help="frozen baseline receipt for Remnic recall thresholds")
    parser.add_argument("--model", required=True, help="the swap to judge, as the parity report names it")
    parser.add_argument("--revision", required=True, help="SHA-256 of the weights the live run must have loaded")
    parser.add_argument("--tokenizer", type=Path, required=True, help="the tokenizer.json the offline replay used")
    parser.add_argument("--run-graders", action="store_true", help="allow importing the grader the pack ships")
    parser.add_argument("--out", type=Path, help="also write the verdict as JSON")
    args = parser.parse_args(argv)
    if not args.run_graders:
        parser.error("grading imports the pack's grader, which is pack code; pass --run-graders to allow it")
    try:
        parity, live = (json.loads(path.read_text(encoding="utf-8")) for path in (args.parity, args.live))
        baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
        result = verdict(parity, args.pack, live, args.model, args.revision, args.tokenizer, baseline=baseline)
        if args.out:
            args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, upgrade_pack.PackError) as error:
        print(f"refused: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(markdown(result))
    return 0 if result["pass"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
