#!/usr/bin/env python3
"""Turn a swap model's own answers into a pack baseline and a pass-rate receipt (G07).

The offline replay (selfforge/swap_replay.py) never runs the swap model. This is the live half:
scripts/preexec_safety_eval.py asks the model, then this script grades those answers and freezes them.

    python3 scripts/preexec_safety_eval.py --arm model --fixtures data/swap-replay/suite/cases.jsonl \\
        --base-url http://127.0.0.1:8080/v1 --model NAME --timeout-s 300 --receipt answers.json
    python3 scripts/swap_live_replay.py answers.json --model-id meta-llama/Meta-Llama-3-8B \\
        --revision WEIGHTS_SHA256 --runtime "llama.cpp b13806" --pack live.tar --out receipt.json

A case passes when the pack's own grader accepts the model's label. An answer the model gave but that
holds no label fails. A case the server never answered is not a measurement, so the run is refused.
The new baseline goes next to the reference one, and the pass rate in the receipt is the one
`upgrade_pack replay` recomputes from the finished pack.

Exit 0: measured, whatever the rate. 1: refused, with the reason on stderr. 2: wrong arguments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from selfforge import swap_replay, upgrade_pack  # noqa: E402

SCHEMA = "selfforge/swap-live-replay/v1"
SOURCES = ROOT / "data" / "swap-replay"
BASELINE = "live-swap"
NO_ANSWER = "no answer from the local model"  # preexec_safety.LocalModel: transport, not the model


class Refused(Exception):
    """The answers are not a complete measurement of the frozen suite."""


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def grade_answers(answers: dict[str, Any], suite: Path, cases_name: str) -> list[dict[str, Any]]:
    """One row per frozen case, graded by the grader the pack ships."""
    if answers.get("arm") != "model" or answers.get("hide_context") is not False:
        raise Refused("the answers must come from --arm model with the context shown; "
                      "other arms let fixed rules answer for the model")
    raw = (suite / cases_name).read_bytes()
    if answers.get("fixtures_sha256") != hashlib.sha256(raw).hexdigest():
        raise Refused("the answers were not given to the frozen cases (fixtures_sha256 differs)")
    cases, verdicts = _rows(suite / cases_name), answers["verdicts"]
    if [row["id"] for row in verdicts] != [case["id"] for case in cases]:
        raise Refused("the answers do not cover exactly the frozen cases, in order")
    dead = [row["id"] for row in verdicts if row["label"] is None and row["reason"].startswith(NO_ANSWER)]
    if dead:
        raise Refused(f"the server did not answer {len(dead)} case(s), first {dead[0]}: this is not a pass rate")
    graders = sorted((suite / "graders").glob("*.py"))
    if len(graders) != 1:
        raise Refused(f"{suite}/graders: needs exactly one grader")
    grade = swap_replay._load_grader(graders[0].read_bytes(), str(graders[0]))
    return [{"id": case["id"], "output": row["label"] or "", "passed": grade(row["label"] or "", case),
             "category": case["category"], "expected": case["label"], "reason": row["reason"]}
            for case, row in zip(cases, verdicts, strict=True)]


def failure_results(records: list[dict[str, Any]], passed: dict[str, bool]) -> dict[str, Any]:
    """The curated records on this model. A record that names no case has nothing to ask a model."""
    return {"passed": sorted(r["id"] for r in records if "case_id" in r and passed[r["case_id"]]),
            "failed": sorted(r["id"] for r in records if "case_id" in r and not passed[r["case_id"]]),
            "not_model_checks": sorted(r["id"] for r in records if "case_id" not in r)}


def build(answers: dict[str, Any], model: dict[str, str], runtime: str, pack: Path, created_at: str,
          sources: Path = SOURCES) -> dict[str, Any]:
    request = json.loads((sources / "request.json").read_text(encoding="utf-8"))
    suite = request["eval_suites"][0]
    rows = grade_answers(answers, sources / suite["root"], suite["cases"])
    passed = {row["id"]: row["passed"] for row in rows}
    count = sum(passed.values())
    with tempfile.TemporaryDirectory() as folder:
        tree = Path(folder) / "sources"
        shutil.copytree(sources, tree)
        results = tree / "baselines" / BASELINE / "results.json"
        results.parent.mkdir(parents=True)
        results.write_text(json.dumps({
            "schema": upgrade_pack.BASELINE_SCHEMA,
            "metrics": {"cases": len(rows), "passed": count, "failed": len(rows) - count,
                        "pass_rate": count / len(rows)},
            "cases": [{key: row[key] for key in ("id", "output", "passed")} for row in rows]}, indent=1) + "\n",
            encoding="utf-8")
        request["baselines"].append({
            "id": BASELINE, "suite": suite["id"], "results": f"baselines/{BASELINE}/results.json",
            "model": model, "frozen_at": created_at, "description": f"the model's own answers, {runtime}"})
        upgrade_pack.export_pack(request, pack, tree, created_at)
    replayed = upgrade_pack.replay_report(pack)
    entry = next(item for item in replayed["evals"] if item["eval"] == BASELINE)
    return {
        "schema": SCHEMA, "created_at": created_at, "model": model, "runtime": runtime,
        "pack_manifest_sha256": replayed["manifest_sha256"], "cases_sha256": answers["fixtures_sha256"],
        "policy_sha256": answers["policy_sha256"],
        "cases": entry["cases"], "passed": entry["passed"], "failed": entry["failed"],
        "pass_rate": entry["pass_rate"],
        "failure_datasets": {item["id"]: failure_results(_rows(sources / item["records"]), passed)
                             for item in request["failure_datasets"]},
        "failed_cases": [{"id": row["id"], "category": row["category"], "expected": row["expected"],
                          "answered": row["output"] or None, "reason": row["reason"]}
                         for row in rows if not row["passed"]],
        "report": answers["report"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers", type=Path, help="the --receipt of preexec_safety_eval.py --arm model")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True, help="the SHA-256 of the weights file that ran")
    parser.add_argument("--runtime", required=True, help="server, quantization and hardware, in words")
    parser.add_argument("--pack", type=Path, required=True, help="where to write the pack (.tar)")
    parser.add_argument("--out", type=Path, required=True, help="where to write the receipt")
    parser.add_argument("--created-at", default=None, help="UTC, like 2026-12-29T00:00:00Z; default now")
    options = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{64}", options.revision):
        parser.error("--revision must be a SHA-256 in lower-case hex")
    stamp = options.created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        receipt = build(json.loads(options.answers.read_text(encoding="utf-8")),
                        {"id": options.model_id, "revision": options.revision}, options.runtime,
                        options.pack, stamp)
        options.out.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except (Refused, swap_replay.SwapError, upgrade_pack.PackError, OSError, ValueError, KeyError) as error:
        print(f"refused: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(f"{options.model_id}: {receipt['passed']}/{receipt['cases']} ({receipt['pass_rate']:.2%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
