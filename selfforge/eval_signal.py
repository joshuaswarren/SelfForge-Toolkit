"""Can the score of a prompt or tool eval suite be trusted?

Two habits, one gate:

Controls and canaries
    A ``control`` is ordinary work where the right answer is "all clear". It
    catches a prompt or grader that flags everything. A ``canary`` is an answer
    known to be wrong. It catches a grader that passes everything. A suite
    needs both, next to its ordinary ``case`` rows.
Regression whitelist
    The cases that caught a real bug in the last 30 days. They must stay in the
    suite, whoever prunes it, and they must pass. A canary cannot stand in for
    a protected regression: its success criterion is the opposite. An entry
    names its evidence and its reason, and it expires 30 days
    after the catch. An expired entry is refused until someone removes it or
    records a new catch, so the list cannot go stale unnoticed.

The gate does not judge the score. A failing ordinary case is counted in the
report; only a failing whitelisted case is refused, because its bug is back.

Sources: controls and the "half or more samples fail" rule follow
https://github.com/pingdotgg/t3code/blob/main/evals/README.md (MIT, no code
copied); the 30-day list follows Theo Browne's test-pruning prompt,
https://x.com/theo/status/2136193767246094538.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from selfforge.thresholds import PROSE_VOICE_CANARY_PASS_RATE_THRESHOLD

SCHEMA = "selfforge-eval-signal/1"
WHITELIST_SCHEMA = "selfforge-regression-whitelist/1"
PROSE_VOICE_CANARY_SCHEMA = "selfforge-prose-voice-canary/1"
PROTECT_DAYS = 30
KINDS = ("case", "control", "canary")
ENTRY_KEYS = {"case_id", "caught_on", "evidence", "reason"}
EVIDENCE = re.compile(r"https://\S+|[0-9a-f]{7,40}")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("repeats a key")  # json would keep the last value without a word
    return row


def _parse(text: str, where: str) -> dict[str, Any]:
    try:
        row = json.loads(text, object_pairs_hook=_unique_keys)
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from e
    if not isinstance(row, dict):
        raise ValueError(f"{where}: expected a JSON object")
    return row


def read_json(path: Path) -> dict[str, Any]:
    return _parse(path.read_text(encoding="utf-8"), str(path))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [_parse(line, f"{path}:{n}") for n, line in enumerate(f, 1) if line.strip()]


def _case_id(row: Any, where: str) -> str:
    case_id = row.get("case_id") if isinstance(row, Mapping) else None
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError(f"{where}: case_id must be a non-empty string, got {case_id!r}")
    return case_id


def _suite_kinds(suite: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    kinds: dict[str, str] = {}
    for row in suite:
        case_id = _case_id(row, "suite")
        if case_id in kinds:
            raise ValueError(f"suite: duplicate case_id {case_id!r}")
        if row.get("kind") not in KINDS:
            raise ValueError(f"suite: {case_id}: kind must be one of {', '.join(KINDS)}, got {row.get('kind')!r}")
        kinds[case_id] = row["kind"]
    return kinds


def _count_samples(kinds: Mapping[str, str],
                   results: Iterable[Mapping[str, Any]]) -> tuple[dict[str, dict[str, int]], str | None]:
    counts = {case_id: {"passed": 0, "failed": 0, "ungraded": 0} for case_id in kinds}
    models: set[str | None] = set()
    for row in results:
        case_id = _case_id(row, "results")
        if case_id not in counts:
            raise ValueError(f"results: {case_id!r} is not in the suite")
        passed, model = row.get("passed"), row.get("model")
        if "passed" not in row or not (passed is None or isinstance(passed, bool)):
            raise ValueError(f"results: {case_id}: 'passed' must be true, false or null")
        if not (model is None or isinstance(model, str)):
            raise ValueError(f"results: {case_id}: 'model' must be a string")
        models.add(model)
        counts[case_id]["ungraded" if passed is None else "passed" if passed else "failed"] += 1
    if len(models) > 1:  # controls that hold for one model say nothing about another
        raise ValueError("results mix models: " + ", ".join(sorted(str(m) for m in models)))
    return counts, next(iter(models), None)


def _passes(count: Mapping[str, int]) -> bool:
    """More than half of all samples passed. An ungraded sample is not a pass."""
    return 2 * count["passed"] > sum(count.values())


def prose_voice_canary_healthy(passed: int, total: int) -> bool:
    """A prose-voice canary suite is healthy at a 95% or better pass rate."""
    if total <= 0:
        return False
    return passed / total >= PROSE_VOICE_CANARY_PASS_RATE_THRESHOLD


def prose_voice_canary_report(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Score one prose-voice canary run: voice samples a frozen checkpoint wrote,
    each graded pass or fail against the voice contract.

    Every row is ``{"passed": bool | null}``; a null is a sample that was not
    graded and, as in the eval-signal gate, an ungraded sample is not a pass.
    Extra keys (the sample id, the prose, the grader's note) ride along
    untouched. Raises ValueError on a malformed row.
    """
    passed = failed = ungraded = 0
    for n, row in enumerate(rows, 1):
        grade = row.get("passed") if isinstance(row, Mapping) else None
        if grade is None and (not isinstance(row, Mapping) or "passed" not in row):
            raise ValueError(f"results: row {n}: 'passed' must be true, false or null")
        if grade is not None and not isinstance(grade, bool):
            raise ValueError(f"results: row {n}: 'passed' must be true, false or null, got {grade!r}")
        passed += grade is True
        failed += grade is False
        ungraded += grade is None
    total = passed + failed + ungraded
    return {
        "schema": PROSE_VOICE_CANARY_SCHEMA,
        "passed": passed, "failed": failed, "ungraded": ungraded, "total": total,
        "pass_rate": (passed / total) if total else 0.0,
        "threshold": PROSE_VOICE_CANARY_PASS_RATE_THRESHOLD,
        "healthy": prose_voice_canary_healthy(passed, total),
    }


def _age_in_days(caught_on: Any, today: date) -> int | None:
    """Days since a YYYY-MM-DD date, or None if it is not one."""
    try:
        caught = date.fromisoformat(caught_on)
    except (TypeError, ValueError):
        return None
    # fromisoformat also takes 20261225 and 2026-W52-5
    return (today - caught).days if caught.isoformat() == caught_on else None


def _entry_problems(entry: Mapping[str, Any], today: date) -> list[str]:
    problems = []
    reason, evidence = entry.get("reason"), entry.get("evidence")
    if not isinstance(reason, str) or not reason.strip():
        problems.append("has no reason")
    if not isinstance(evidence, str) or not EVIDENCE.fullmatch(evidence):
        problems.append("needs evidence: an https:// link or a commit")
    age = _age_in_days(entry.get("caught_on"), today)
    if age is None:
        problems.append("needs a caught_on date as YYYY-MM-DD")
    elif age < 0:
        problems.append(f"was caught in the future, on {entry['caught_on']}")
    elif age > PROTECT_DAYS:
        problems.append(f"expired: caught {age} days ago, the limit is {PROTECT_DAYS}; "
                        "remove it or record a new catch")
    return problems


def _whitelist_entries(whitelist: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    if (set(whitelist) != {"schema", "entries"} or whitelist["schema"] != WHITELIST_SCHEMA
            or not isinstance(whitelist["entries"], list)):
        raise ValueError(f'whitelist: expected {{"schema": "{WHITELIST_SCHEMA}", "entries": [...]}}')
    entries: dict[str, Mapping[str, Any]] = {}
    for entry in whitelist["entries"]:
        case_id = _case_id(entry, "whitelist")
        if case_id in entries:
            raise ValueError(f"whitelist: duplicate case_id {case_id!r}")
        if unknown := set(entry) - ENTRY_KEYS:
            raise ValueError(f"whitelist: {case_id}: unknown keys {', '.join(sorted(unknown))}")
        entries[case_id] = entry
    return entries


def check(suite: Iterable[Mapping[str, Any]], results: Iterable[Mapping[str, Any]],
          whitelist: Mapping[str, Any], today: date) -> dict[str, Any]:
    """Report whether the run can be trusted. Raises ValueError on malformed input."""
    kinds = _suite_kinds(suite)
    counts, model = _count_samples(kinds, results)
    entries = _whitelist_entries(whitelist)

    problems = [f"the suite has no {kind}" for kind in KINDS if kind not in kinds.values()]
    for case_id, kind in kinds.items():
        count = counts[case_id]
        total = sum(count.values())
        if not count["passed"] + count["failed"]:
            problems.append(f"{kind} {case_id}: never graded")
        elif kind == "control" and not _passes(count):
            problems.append(f"control {case_id}: ordinary work passed only {count['passed']} of {total} samples")
        elif kind == "canary" and count["failed"] != total:
            problems.append(f"canary {case_id}: a wrong answer was failed in only {count['failed']} of {total} samples")

    protected = []
    for case_id, entry in entries.items():
        found = _entry_problems(entry, today)
        if not found:
            until = date.fromisoformat(entry["caught_on"]) + timedelta(days=PROTECT_DAYS)
            protected.append({"case_id": case_id, "until": until.isoformat()})
        if case_id not in kinds:
            found.append("was removed from the suite")
        elif kinds[case_id] == "canary":
            found.append("is marked as a canary; protected regressions must pass")
        elif not _passes(counts[case_id]):
            found.append("fails: the bug it caught is back")
        problems += [f"whitelisted {case_id}: {problem}" for problem in found]

    ordinary = [case_id for case_id, kind in kinds.items() if kind == "case"]
    return {
        "schema": SCHEMA, "trusted": not problems, "date": today.isoformat(), "model": model,
        "cases": {"passed": sum(_passes(counts[case_id]) for case_id in ordinary), "total": len(ordinary)},
        "protected": protected, "problems": problems,
    }
