#!/usr/bin/env python3
"""Judge the five projects' own egress receipts and give one pass/fail verdict.

    python3 tools/airgap_verdict.py DIR [--recorded NAME=FILE] [--out VERDICT.json]
    python3 tools/airgap_verdict.py COMBINED.json [--out VERDICT.json]

DIR holds `<project>.json` for each project, written by that project's own
air-gap audit. The audits name the same facts differently; RECEIPTS says where
each keeps its count and its result.

A project fails if its receipt is missing or unreadable, is of another kind, has
no count (null means "could not count", not zero), counts a call, or says its
audit did not pass. Every receipt is read, so one failure does not hide another.

--recorded takes a project's receipt from FILE instead of DIR, for a project
that cannot run here: Darkhorse is private and this repository's CI is public.
FILE is {"repository", "run_id", "recorded_at", "receipt"}, and the verdict says
that the receipt is recorded and from which run. It fails once it is more than
MAX_AGE_DAYS old.

COMBINED.json is one run of all five, recorded in one file. Each project's
receipt in it is judged by the same rules, and so is the age of the run. It also
fails if a project has no commit or did not pass the shared run
(tools/airgap_stack_smoke.py), or if its totals are not those of a clean run.

This reads receipts and runs nothing. tools/airgap_stack_smoke.py is the run of
the projects together.

Exit codes: 0 all five pass; 1 at least one does not; 2 bad arguments.
"""

import argparse
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import NamedTuple

MAX_AGE_DAYS = 30
COMBINED_SCHEMA = "selfforge-combined-airgap-receipt/1"


class Shape(NamedTuple):
    schema: str | None  # None: this receipt does not name one
    count: str
    result: str
    passed: str | int


RECEIPTS = {
    # SelfForge tools/ci_airgap_smoke.py
    "selfforge": Shape("selfforge-airgap-receipt/1", "outbound_cloud_calls", "verdict", "PASS"),
    # NeuralSplice tools/airgap_smoke.py
    "neuralsplice": Shape(None, "outbound_attempts", "exit", 0),
    # Remnic scripts/airgap-smoke.mjs
    "remnic": Shape("remnic.airgap-egress-receipt", "outboundCalls", "result", "pass"),
    # Darkhorse tools/airgap_smoke.py
    "darkhorse": Shape("darkhorse-airgap-receipt/1", "outbound_cloud_calls", "verdict", "PASS"),
    # Coreglass tools/ci/airgap_audit.py
    "coreglass": Shape("coreglass/airgap-audit-receipt/v1", "external_calls", "verdict", "pass"),
}


def load(path: Path) -> tuple[dict | None, str | None]:
    """The JSON object in `path`, or why there is none."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, f"no receipt at {path}"
    except (OSError, ValueError) as why:
        return None, f"cannot read {path}: {why}"
    return (data, None) if isinstance(data, dict) else (None, f"{path} is not a JSON object")


def judge(receipt: object, shape: Shape) -> tuple[int | None, str | None]:
    """The outbound calls it counts (None: unknown), and why it fails (None: it passes)."""
    if not isinstance(receipt, dict):
        return None, "the receipt is not a JSON object"
    if receipt.get("schema") != shape.schema:
        return None, f"schema is {receipt.get('schema')!r}, not {shape.schema!r}"
    calls = receipt.get(shape.count)
    if type(calls) is not int or calls < 0:  # type(): False == 0
        return None, f"no count: {shape.count} is {calls!r}"
    if calls:
        return calls, f"{calls} outbound call(s)"
    result = receipt.get(shape.result)
    if type(result) is not type(shape.passed) or result != shape.passed:
        return calls, f"its audit did not pass: {shape.result} is {result!r}"
    return calls, None


def recorded_problem(record: dict, now: datetime) -> str | None:
    """Why a recorded receipt cannot stand in for a run, or None if it can."""
    for field, kind in (("repository", str), ("run_id", int), ("recorded_at", str)):
        if type(record.get(field)) is not kind or not record[field]:
            return f"the record does not say where it is from: {field} is {record.get(field)!r}"
    try:
        age = now - datetime.fromisoformat(record["recorded_at"])
    except (TypeError, ValueError):  # TypeError: it has no UTC offset
        return f"recorded_at is not a time with a UTC offset: {record['recorded_at']!r}"
    if age < timedelta(0):
        return f"recorded_at is in the future: {record['recorded_at']}"
    if age > timedelta(days=MAX_AGE_DAYS):
        return f"recorded {age.days} days ago, more than {MAX_AGE_DAYS}: record a newer run"
    return None


def combined_problem(data: dict, now: datetime) -> str | None:
    """Why the file as a whole does not record a clean run of all five, or None if it does."""
    if data.get("schema") != COMBINED_SCHEMA:
        return f"schema is {data.get('schema')!r}, not {COMBINED_SCHEMA!r}"
    problem = recorded_problem(data, now)
    if problem:
        return problem
    clean = {"ci_run_url": f"https://github.com/{data['repository']}/actions/runs/{data['run_id']}",
             "verdict": "PASS", "components_total": len(RECEIPTS), "components_passed": len(RECEIPTS),
             "components_skipped": 0, "outbound_call_count": 0}
    for field, want in clean.items():
        if type(data.get(field)) is not type(want) or data[field] != want:
            return f"{field} is {data.get(field)!r}, not {want!r}"
    return None


def judge_combined(row: object, shape: Shape) -> tuple[int | None, str | None]:
    """As judge(), for one project of a combined receipt: its own audit and its step of the shared run."""
    if not isinstance(row, dict):
        return None, "the combined receipt does not have this project"
    calls, problem = judge(row.get("receipt"), shape)
    if problem:
        return calls, problem
    if not re.fullmatch("[0-9a-f]{40}", str(row.get("commit"))):
        return calls, f"no commit: commit is {row.get('commit')!r}"
    step = row.get("shared_run")
    step_calls = step.get("outbound_cloud_calls") if isinstance(step, dict) else None
    if type(step_calls) is not int or step_calls < 0:
        return None, "the shared run has no count"
    if step_calls:
        return calls + step_calls, f"{step_calls} outbound call(s) in the shared run"
    if step.get("verdict") != "PASS":
        return calls, f"it did not pass the shared run: verdict is {step.get('verdict')!r}"
    return calls, None


def combined_components(path: Path, now: datetime) -> dict:
    data, unread = load(path)
    data = data or {}
    whole = unread or combined_problem(data, now)
    rows = data.get("components")
    source = {"kind": "recorded", **{field: data.get(field) for field in ("repository", "run_id", "recorded_at")}}
    components = {}
    for name, shape in RECEIPTS.items():
        calls, problem = judge_combined(rows.get(name) if isinstance(rows, dict) else None, shape)
        problem = unread or problem or whole
        components[name] = {"verdict": "FAIL" if problem else "PASS", "outbound_cloud_calls": calls,
                            "problem": problem, "source": source}
    return components


def directory_components(directory: Path, recorded: dict[str, Path], now: datetime) -> dict:
    components = {}
    for name, shape in RECEIPTS.items():
        source: dict = {"kind": "recorded" if name in recorded else "this run"}
        calls = None
        data, problem = load(recorded.get(name, directory / f"{name}.json"))
        if data is not None and name in recorded:
            source |= {field: data.get(field) for field in ("repository", "run_id", "recorded_at")}
            calls, problem = judge(data.get("receipt"), shape)
            problem = problem or recorded_problem(data, now)
        elif data is not None:
            calls, problem = judge(data, shape)
        components[name] = {"verdict": "FAIL" if problem else "PASS", "outbound_cloud_calls": calls,
                            "problem": problem, "source": source}
    return components


def verdict(receipts: Path, recorded: dict[str, Path], now: datetime) -> dict:
    components = (combined_components(receipts, now) if receipts.is_file()
                  else directory_components(receipts, recorded, now))
    counts = [row["outbound_cloud_calls"] for row in components.values()]
    return {
        "schema": "selfforge-airgap-verdict/1",
        "verdict": "FAIL" if any(row["problem"] for row in components.values()) else "PASS",
        "outbound_cloud_calls": None if None in counts else sum(counts),
        "components": components,
    }


def table(result: dict) -> str:
    """The verdict as Markdown, for the log and the job summary."""
    calls = result["outbound_cloud_calls"]
    lines = [f"**Air-gapped verdict: {result['verdict']}** ({len(result['components'])} components, "
             f"outbound calls: {'unknown' if calls is None else calls})", "",
             "| Component | Verdict | Outbound calls | Receipt | Problem |", "|---|---|---:|---|---|"]
    for name, row in result["components"].items():
        source, count = row["source"], row["outbound_cloud_calls"]
        origin = source["kind"]
        if source.get("run_id"):
            origin += f" {source['recorded_at']}, {source['repository']} run {source['run_id']}"
        problem = (row["problem"] or "").replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {name} | {row['verdict']} | {'unknown' if count is None else count} | {origin} | {problem} |")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("receipts", type=Path, metavar="DIR|COMBINED.json")
    parser.add_argument("--recorded", action="append", default=[], metavar="NAME=FILE")
    parser.add_argument("--out", type=Path, metavar="VERDICT.json")
    args = parser.parse_args(argv)
    if args.out:
        args.out.unlink(missing_ok=True)  # an interrupted run must not leave an earlier PASS behind
    recorded = {}
    for item in args.recorded:
        name, _, path = item.partition("=")
        if name not in RECEIPTS or not path:
            parser.error(f"--recorded {item}: want NAME=FILE, NAME one of {', '.join(RECEIPTS)}")
        recorded[name] = Path(path)
    if recorded and args.receipts.is_file():
        parser.error("--recorded goes with a directory of receipts, not with a combined one")
    result = verdict(args.receipts, recorded, datetime.now(timezone.utc))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(table(result))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
