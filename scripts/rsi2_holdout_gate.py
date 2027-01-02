#!/usr/bin/env python3
"""Gate RSI-2 skill and harness promotions on their live PAWL holdout score (G09).

A pull request that touches one of these is a promotion request:

    rsi2/skills/<name>/...              the promoted skill
    rsi2/harnesses/<name>/...           the promoted harness
    rsi2/promotions/skills/<name>.json  its evidence (harnesses/ likewise)

PAWL withholds the artifact from a share of live tasks. The score is the
success rate with it minus the success rate without it, each smoothed as
(passed + 1) / (n + 2). This is the score Remnic's recall holdout uses. CI
recomputes it from the per-task outcomes; a request cannot state its own score.

    promote   score >= threshold
    retire    a newer holdout falls below threshold for the promoted skill, the record
              carries that retirement and the skill's files are gone; the row repeats
              the record under ``retirement``
    reject    any other score < threshold, or the evidence is missing, malformed or
              for other bytes than the ones being promoted; also a regression whose
              record lacks that retirement, which the row still shows under ``retirement``
    hold      too few outcomes in an arm, or outcomes older than max_age_days

``check`` also reads the ledger entry of every skill the change does not touch
and rejects one that is active below the threshold without a retirement, or
whose evidence is missing or for other bytes. Age alone does not block it.

Settings live in configs/rsi2-holdout-gate.json and are read from the base
commit, so a pull request cannot lower the bar it is judged by. A threshold it
raises applies to it at once.

The committed promotion files are the ledger. Run ``request`` again on the
promoted skill with new outcomes to re-evaluate it. If it regressed, ``request``
retires it: it writes the receipt to the ledger, deletes the files in
rsi2/skills/<name>/ and prints the receipt. Commit both. CI verifies the
retirement against the base commit; it does not write to the repository. A
regression whose record lacks the retirement is rejected, so a pull request
cannot carry a regressed skill through as a promotion; its row shows the
retirement CI computed.

CI cannot tell whether the outcomes were really observed. It checks what they
add up to, which bytes they are for and how old they claim to be.

    # write the evidence file; one row per live task in outcomes.jsonl:
    # {"task_id": "t1", "arm": "treatment" | "control", "passed": true,
    #  "at": "2026-12-27T10:00:00Z"}
    python3 scripts/rsi2_holdout_gate.py request --kind skill --name <name> \\
        --outcomes outcomes.jsonl

    # what CI runs
    python3 scripts/rsi2_holdout_gate.py negative-control
    python3 scripts/rsi2_holdout_gate.py check --base origin/main

    # automated PAWL holdout retirement sweep over the active skill pool
    python3 scripts/rsi2_holdout_gate.py retire --outcomes-dir pawl-outcomes/

    # the active pool: skills in the checkout with a ledger entry that is not retired
    python3 scripts/rsi2_holdout_gate.py active

``check`` prints one JSON row per promotion, with the columns of Remnic's
retirement log (timestamp, skill_id, eval_score, threshold, action), and adds
a table to the GitHub step summary. Exit status: 0 no blocked promotions
(including verified retirements); 1 rejected or held; 2 the gate could not run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfforge.eval_signal import read_json, read_jsonl  # noqa: E402

SCHEMA = "selfforge-rsi2-promotion/1"
CONFIG = "configs/rsi2-holdout-gate.json"
ROOT = "rsi2"
DIRS = {"skill": "skills", "harness": "harnesses"}
KINDS = {directory: kind for kind, directory in DIRS.items()}
NAME = re.compile(r"[a-z0-9][a-z0-9._-]*")
ARMS: tuple[str, str] = ("treatment", "control")
REQUEST_KEYS = {"schema", "kind", "name", "artifact_sha256", "outcomes"}
OUTCOME_KEYS = {"task_id", "arm", "passed", "at"}
CLOCK_SKEW = timedelta(minutes=5)


class GateError(Exception):
    """The gate itself cannot run."""


@dataclass(frozen=True)
class Settings:
    threshold: Fraction
    min_samples_per_arm: int
    max_age_days: int


@dataclass(frozen=True)
class Evidence:
    artifact_sha256: str
    passed: Mapping[str, int]
    total: Mapping[str, int]
    oldest: datetime
    newest: datetime


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if done.returncode:
        raise GateError(f"git {args[0]}: {done.stderr.strip()}")
    return done.stdout


def parse_settings(text: str, where: str) -> Settings:
    try:
        raw = json.loads(text)
    except ValueError as e:
        raise GateError(f"{where}: {e}") from e
    keys = {"threshold", "min_samples_per_arm", "max_age_days"}
    if not isinstance(raw, dict) or set(raw) != keys:
        raise GateError(f"{where}: expected exactly the keys {', '.join(sorted(keys))}")
    threshold = raw["threshold"]
    if type(threshold) not in (int, float) or not 0 <= threshold < 1:
        raise GateError(f"{where}: threshold must be a number from 0 up to 1, got {threshold!r}")
    for key in ("min_samples_per_arm", "max_age_days"):
        if type(raw[key]) is not int or raw[key] < 1:
            raise GateError(f"{where}: {key} must be a positive integer, got {raw[key]!r}")
    # Through str so that 0.05 means 5/100 and a score of exactly 5/100 passes.
    return Settings(Fraction(str(threshold)), raw["min_samples_per_arm"], raw["max_age_days"])


def load_settings(repo: Path, base: str) -> Settings:
    if git(repo, "ls-tree", "--name-only", base, "--", CONFIG).strip():
        return parse_settings(git(repo, "show", f"{base}:{CONFIG}"), f"{base}:{CONFIG}")
    # Only the change that introduces the gate has a base without settings.
    try:
        return parse_settings((repo / CONFIG).read_text(encoding="utf-8"), CONFIG)
    except OSError as e:
        raise GateError(str(e)) from e


def effective_settings(base: Settings, own: Settings) -> Settings:
    # A raise applies immediately, but a change cannot lower its own bar.
    return replace(base, threshold=max(base.threshold, own.threshold))


def artifacts(paths: str) -> tuple[list[tuple[str, str]], list[str]]:
    """The (kind, name) pairs NUL-separated paths belong to, and paths that belong to none."""
    targets, strays = set(), []
    for path in filter(None, paths.split("\0")):
        parts = path.split("/")
        if len(parts) == 4 and parts[1] == "promotions" and parts[3].endswith(".json"):
            directory, name = parts[2], parts[3].removesuffix(".json")
        elif len(parts) >= 4:
            directory, name = parts[1], parts[2]
        else:
            directory = name = ""
        if directory in KINDS and NAME.fullmatch(name):
            targets.add((KINDS[directory], name))
        else:
            strays.append(path)
    return sorted(targets), strays


def artifact_files(repo: Path, kind: str, name: str) -> list[str]:
    out = git(repo, "ls-files", "-z", "--cached", "--others", "--exclude-standard",
              "--", f"{ROOT}/{DIRS[kind]}/{name}/")
    return sorted(set(filter(None, out.split("\0"))))


def artifact_sha256(repo: Path, kind: str, name: str, files: Sequence[str] | None = None) -> str:
    prefix = f"{ROOT}/{DIRS[kind]}/{name}/"
    if files is None:
        files = artifact_files(repo, kind, name)
    manifest = {}
    for rel in files:
        path = repo / rel
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{rel}: deleted or not a regular file; a promoted artifact holds regular files only")
        manifest[rel.removeprefix(prefix)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if not manifest:
        raise ValueError(f"{prefix} has no files")
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def request_path(repo: Path, kind: str, name: str) -> Path:
    return repo / ROOT / "promotions" / DIRS[kind] / f"{name}.json"


def active_skills(repo: Path) -> list[str]:
    """The active pool: skills with files in the checkout and a ledger entry that is not retired."""
    names = []
    for directory in sorted((repo / ROOT / DIRS["skill"]).glob("*/")):
        name, path = directory.name, request_path(repo, "skill", directory.name)
        # The receipt excludes the skill even if cleanup was interrupted.
        if not path.is_file() or read_json(path).get("status") == "retired":
            continue
        if any((repo / rel).is_file() for rel in artifact_files(repo, "skill", name)):
            names.append(name)
    return names


def remove_skill(repo: Path, name: str, files: Sequence[str]) -> None:
    """Remove only the files that went into the evaluated digest, not later additions."""
    top = repo / ROOT / DIRS["skill"] / name
    directories = {top}
    for rel in files:
        path = repo / rel
        path.unlink()
        directories.update(p for p in path.parents if top in p.parents)
    for directory in sorted(directories, key=lambda p: len(p.parts), reverse=True):
        if not any(directory.iterdir()):
            directory.rmdir()


def parse_outcome(row: Any, n: int) -> tuple[str, str, bool, datetime]:
    if not isinstance(row, dict) or set(row) != OUTCOME_KEYS:
        raise ValueError(f"outcome {n}: expected exactly the keys {', '.join(sorted(OUTCOME_KEYS))}")
    task_id, arm = row["task_id"], row["arm"]
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError(f"outcome {n}: task_id must be a non-empty string")
    if arm not in ARMS:
        raise ValueError(f"outcome {n}: arm must be treatment or control, got {arm!r}")
    # An ungraded control task counted as a failure would raise the score.
    if not isinstance(row["passed"], bool):
        raise ValueError(f"outcome {n}: passed must be true or false, got {row['passed']!r}")
    try:
        at = datetime.fromisoformat(row["at"])
        if at.tzinfo is None:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError(f"outcome {n}: at must be an ISO 8601 time with a zone, got {row['at']!r}") from None
    return task_id, arm, row["passed"], at


def parse_request(raw: Mapping[str, Any], kind: str, name: str) -> Evidence:
    if set(raw) != REQUEST_KEYS:
        raise ValueError(f"expected exactly the keys {', '.join(sorted(REQUEST_KEYS))}")
    for key, want in (("schema", SCHEMA), ("kind", kind), ("name", name)):
        if raw[key] != want:
            raise ValueError(f"{key} must be {want!r}, got {raw[key]!r}")
    if not isinstance(raw["artifact_sha256"], str):
        raise ValueError("artifact_sha256 must be a string")
    if not isinstance(raw["outcomes"], list) or not raw["outcomes"]:
        raise ValueError("outcomes must be a non-empty list")
    passed, total = dict.fromkeys(ARMS, 0), dict.fromkeys(ARMS, 0)
    seen, times = set(), []
    for n, row in enumerate(raw["outcomes"], 1):
        task_id, arm, ok, at = parse_outcome(row, n)
        if task_id in seen:  # a task is in one arm and counts once
            raise ValueError(f"outcome {n}: task_id {task_id!r} is repeated")
        seen.add(task_id)
        times.append(at)
        total[arm] += 1
        passed[arm] += ok
    return Evidence(raw["artifact_sha256"], passed, total, min(times), max(times))


def sample_shortfall(evidence: Evidence, settings: Settings) -> str | None:
    for arm in ARMS:
        if evidence.total[arm] < settings.min_samples_per_arm:
            return f"{evidence.total[arm]} of {settings.min_samples_per_arm} required {arm} outcomes"
    return None


def holdout_score(evidence: Evidence) -> Fraction:
    treatment, control = (Fraction(evidence.passed[arm] + 1, evidence.total[arm] + 2) for arm in ARMS)
    return treatment - control


def ledger_at(repo: Path, commit: str, path: str, name: str) -> Evidence:
    raw = json.loads(git(repo, "show", f"{commit}:{path}"))
    if not isinstance(raw, dict):
        raise ValueError(f"{commit}:{path}: expected a promotion record")
    if raw.get("status") == "retired":
        raise ValueError(f"skill {name} is retired; not a promotion candidate")
    return parse_request(raw, "skill", name)


def ledger_history(repo: Path, ref: str, path: str) -> Iterator[tuple[str, Settings]]:
    """Ledger changes since the last removal, with the settings in force when each landed."""
    for line in git(repo, "log", "--first-parent", "--format=%H %P", ref, "--", path).splitlines():
        commit, *parents = line.split()
        if not git(repo, "ls-tree", "--name-only", commit, "--", path):
            return
        own = load_settings(repo, commit)
        base = load_settings(repo, parents[0]) if parents else own
        yield commit, effective_settings(base, own)


def promoted_skill(repo: Path, ref: str, kind: str, name: str) -> Evidence | None:
    """The evidence that promoted the skill version active at ref."""
    if kind != "skill":
        return None
    path = request_path(repo, kind, name).relative_to(repo).as_posix()
    return last_pass(repo, path, name, ledger_history(repo, ref, path))


def last_pass(repo: Path, path: str, name: str, history: Iterator[tuple[str, Settings]]) -> Evidence | None:
    active = None
    # Past the latest entry, so that a regression that landed unrecorded can still be retired.
    for commit, settings in history:
        evidence = ledger_at(repo, commit, path, name)
        active = active or evidence.artifact_sha256
        if (evidence.artifact_sha256 == active
                and not sample_shortfall(evidence, settings)
                and holdout_score(evidence) >= settings.threshold):
            return evidence
    return None


def previously_passed(previous: Evidence | None, evidence: Evidence) -> bool:
    # The promotion can be older than max_age_days; only the new holdout has to be fresh.
    return (previous is not None and previous.artifact_sha256 == evidence.artifact_sha256
            and previous.newest < evidence.newest)


def evaluate(evidence: Evidence, previous: Evidence | None, settings: Settings, now: datetime) -> dict[str, Any]:
    row: dict[str, Any] = {
        "timestamp": now.isoformat(timespec="seconds"), "threshold": float(settings.threshold),
        "eval_score": None, "action": "reject",
    }
    if evidence.newest > now + CLOCK_SKEW:
        return {**row, "reason": f"an outcome is dated in the future: {evidence.newest.isoformat()}"}
    for arm in ARMS:
        row[arm] = {"passed": evidence.passed[arm], "total": evidence.total[arm]}
    if shortfall := sample_shortfall(evidence, settings):
        return {**row, "action": "hold", "reason": shortfall}
    score = holdout_score(evidence)
    row["eval_score"] = round(float(score), 6)
    if evidence.oldest < now - timedelta(days=settings.max_age_days):
        return {**row, "action": "hold", "reason":
                f"the oldest outcome is from {evidence.oldest.isoformat()}, "
                f"more than {settings.max_age_days} days ago"}
    if score >= settings.threshold:
        return {**row, "action": "promote", "reason": "holdout score meets the threshold"}
    if previously_passed(previous, evidence):
        receipt = retirement_record(evidence, score, settings)
        return {**row, "action": "retire", "retirement": receipt, "eval_score": receipt["eval_score"],
                "timestamp": receipt["timestamp"], "reason": "promoted skill regressed below the holdout threshold"}
    return {**row, "reason": "holdout score is below the threshold"}


def retirement_record(evidence: Evidence, score: Fraction, settings: Settings) -> dict[str, Any]:
    # Use the evaluation time, not the time of a CI retry.
    return {"status": "retired", "eval_score": float(score), "threshold": float(settings.threshold),
            "timestamp": evidence.newest.astimezone(timezone.utc).isoformat()}


def same_record(record: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    # Plain dict equality would accept false as a score of 0.0.
    return json.dumps(record, sort_keys=True) == json.dumps(expected, sort_keys=True)


def reject_row(kind: str | None, name: str, settings: Settings, now: datetime) -> dict[str, Any]:
    return {"timestamp": now.isoformat(timespec="seconds"), "kind": kind, "skill_id": name,
            "eval_score": None, "threshold": float(settings.threshold), "action": "reject"}


def read_ledger(repo: Path, kind: str, name: str) -> tuple[dict[str, Any], Evidence]:
    """The retirement fields of the checked-out ledger entry, and its evidence."""
    path = request_path(repo, kind, name)
    if not path.exists():
        raise ValueError(f"no holdout evidence at {path.relative_to(repo)}")
    raw = read_json(path)
    record = {key: raw.pop(key) for key in raw.keys() - REQUEST_KEYS}
    evidence = parse_request(raw, kind, name)
    # A retired skill has no files left to hash; its receipt is tied to the promoted version
    # by previously_passed.
    removed = record.get("status") == "retired" and not artifact_files(repo, kind, name)
    if not removed and evidence.artifact_sha256 != artifact_sha256(repo, kind, name):
        raise ValueError("the holdout evidence is for a different version of the artifact")
    return record, evidence


def still_active(name: str) -> str:
    return f"skill is retired but still in the active pool; delete {ROOT}/{DIRS['skill']}/{name}/"


def valid_retirement(repo: Path, name: str, record: Mapping[str, Any], evidence: Evidence) -> bool:
    path = request_path(repo, "skill", name).relative_to(repo).as_posix()
    history = ledger_history(repo, "HEAD", path)
    latest = next(history, None)
    if latest is None:
        return False
    _, settings = latest
    score = holdout_score(evidence)
    return (not sample_shortfall(evidence, settings) and score < settings.threshold
            and same_record(record, retirement_record(evidence, score, settings))
            and previously_passed(last_pass(repo, path, name, history), evidence))


def audit(repo: Path, name: str, settings: Settings, now: datetime) -> dict[str, Any] | None:
    """The row that blocks a skill this change does not touch, or None if it may stay as it is."""
    row = reject_row("skill", name, settings, now)
    try:
        record, evidence = read_ledger(repo, "skill", name)
        if record:
            if not valid_retirement(repo, name, record, evidence):
                return {**row, "reason": "invalid retirement receipt for this skill"}
            if artifact_files(repo, "skill", name):
                return {**row, "reason": still_active(name)}
            return None
    except (OSError, ValueError) as e:
        return {**row, "reason": f"active skill: {e}"}
    if shortfall := sample_shortfall(evidence, settings):
        return {**row, "action": "hold", "reason": shortfall}
    score = holdout_score(evidence)
    if score >= settings.threshold:
        return None
    return {**row, "eval_score": round(float(score), 6), "reason":
            "active skill is below the holdout threshold with no retirement recorded; "
            "retire it with request, or remove it"}


def decide(repo: Path, base: str, kind: str, name: str, settings: Settings, now: datetime) -> dict[str, Any]:
    row = reject_row(kind, name, settings, now)
    path = request_path(repo, kind, name)
    try:
        if (kind == "skill" and path.exists() and not artifact_files(repo, kind, name)
                and not git(repo, "diff", "--name-only", f"{base}...HEAD", "--",
                            path.relative_to(repo).as_posix())):
            # Only the files went. That is how a skill that was retired in place leaves the pool.
            return audit(repo, name, settings, now) or {
                **row, "action": "remove", "reason": "files of a retired skill removed"}
        previous = promoted_skill(repo, base, kind, name)
        if not artifact_files(repo, kind, name) and not path.exists():
            return {**row, "action": "remove", "reason": "artifact removed; nothing to promote"}
        record, evidence = read_ledger(repo, kind, name)
        result = evaluate(evidence, previous, settings, now)
        retirement = result.get("retirement", {})
        if not same_record(record, retirement):
            if retirement:
                # The regression stands whether or not the record carries it. The change stays
                # blocked until it does; the row still logs the retirement CI computed.
                return {**row, **result, "action": "reject", "reason":
                        "promoted skill regressed below the holdout threshold, but the ledger entry "
                        "does not record this retirement; regenerate with request"}
            raise ValueError("unexpected or missing retirement fields; regenerate with request")
        if retirement and artifact_files(repo, kind, name):
            return {**row, **result, "action": "reject", "reason": still_active(name)}
        return {**row, **result}
    except (OSError, ValueError) as e:
        return {**row, "reason": str(e)}


def check(repo: Path, base: str, now: datetime) -> list[dict[str, Any]]:
    own = parse_settings((repo / CONFIG).read_text(encoding="utf-8"), CONFIG)
    settings = effective_settings(load_settings(repo, base), own)
    targets, strays = artifacts(git(
        repo, "diff", "--name-only", "--no-renames", "-z", f"{base}...HEAD", "--", ROOT))
    rows = [decide(repo, base, kind, name, settings, now) for kind, name in targets]
    rows += [{**reject_row(None, path, settings, now),
              "reason": "not part of a named skill, harness or promotion request"} for path in strays]
    present, _ = artifacts(git(repo, "ls-files", "-z", "--", ROOT))
    untouched = [name for kind, name in present if kind == "skill" and (kind, name) not in targets]
    return rows + [row for name in untouched if (row := audit(repo, name, settings, now))]


def summary(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = ["### RSI-2 promotions: PAWL holdout gate", "",
             "| Kind | Name | Holdout score | Threshold | Action | Reason |", "|---|---|---|---|---|---|"]
    for row in rows:
        score = "n/a" if row["eval_score"] is None else f"{row['eval_score']:+.4f}"
        cells = (row["kind"] or "n/a", row["skill_id"], score, f"{row['threshold']:+.4f}", row["action"], row["reason"])
        lines.append("| " + " | ".join(" ".join(c.replace("|", "\\|").split()) for c in cells) + " |")
    return "\n".join(lines) + "\n"


def emit_rows(rows: Sequence[Mapping[str, Any]], empty_message: str) -> int:
    if not rows:
        print(empty_message)
        return 0
    for row in rows:
        print(json.dumps(row))
    if target := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(target, "a", encoding="utf-8") as f:
            f.write(summary(rows))
    return int(any(row["action"] in ("reject", "hold") for row in rows))


def run_check(repo: Path, base: str) -> int:
    rows = check(repo, base, datetime.now(timezone.utc))
    return emit_rows(rows, "no RSI-2 promotion in this change, and no regressed skill is active")


def outcome_files(outcomes_dir: Path) -> list[tuple[str, Path]]:
    if not outcomes_dir.is_dir():
        raise GateError(f"{outcomes_dir}: expected a directory of <skill>.jsonl files")
    entries = []
    for entry in sorted(outcomes_dir.iterdir()):
        if entry.is_symlink() or not entry.is_file() or entry.suffix != ".jsonl":
            raise GateError(f"{entry}: expected regular <skill>.jsonl files only")
        name = entry.name.removesuffix(".jsonl")
        if not NAME.fullmatch(name):
            raise GateError(f"{entry.name}: skill name must match {NAME.pattern}")
        entries.append((name, entry))
    return entries


def present_files(repo: Path, kind: str, name: str) -> list[str]:
    return [rel for rel in artifact_files(repo, kind, name) if (repo / rel).exists() or (repo / rel).is_symlink()]


def already_retired_row(repo: Path, name: str, raw_outcomes: list[Any], settings: Settings,
                        now: datetime) -> dict[str, Any] | None:
    path = request_path(repo, "skill", name)
    if not path.is_file():
        return None
    existing = read_json(path)
    if existing.get("status") != "retired":
        return None
    if present_files(repo, "skill", name):
        raise ValueError(still_active(name))
    if existing.get("outcomes") != raw_outcomes:
        raise ValueError(f"skill {name} is retired; not a promotion candidate")
    record = {key: existing.pop(key) for key in existing.keys() - REQUEST_KEYS}
    evidence = parse_request(existing, "skill", name)
    if not valid_retirement(repo, name, record, evidence):
        previous = promoted_skill(repo, "HEAD", "skill", name)
        expected = evaluate(evidence, previous, settings, now).get("retirement", {})
        if not same_record(record, expected):
            raise ValueError(f"invalid retirement receipt for retired skill {name}")
    return {
        "kind": "skill", "skill_id": name, "timestamp": record["timestamp"],
        "threshold": record["threshold"], "eval_score": record["eval_score"], "action": "retire",
        **{arm: {"passed": evidence.passed[arm], "total": evidence.total[arm]} for arm in ARMS},
        "retirement": record, "removed_files": [],
        "ledger_path": path.relative_to(repo).as_posix(),
        "reason": "promoted skill regressed below the holdout threshold",
    }


def retire_skill(repo: Path, name: str, outcomes: Path, active: set[str], settings: Settings,
                 now: datetime) -> dict[str, Any]:
    row = reject_row("skill", name, settings, now)
    try:
        raw_outcomes = read_jsonl(outcomes)
        if (retired := already_retired_row(repo, name, raw_outcomes, settings, now)) is not None:
            return retired
        if name not in active:
            return {**row, "reason": "skill is not in the active pool"}
        previous = promoted_skill(repo, "HEAD", "skill", name)
        files = artifact_files(repo, "skill", name)
        request = {"schema": SCHEMA, "kind": "skill", "name": name,
                   "artifact_sha256": artifact_sha256(repo, "skill", name, files), "outcomes": raw_outcomes}
        evidence = parse_request(request, "skill", name)
        result = evaluate(evidence, previous, settings, now)
        if result["action"] == "retire":
            ledger = record_request(repo, request, result, files)
            return {"kind": "skill", "skill_id": name, **result, "removed_files": list(files),
                    "ledger_path": ledger.relative_to(repo).as_posix()}
        if result["action"] == "promote":
            ledger = record_request(repo, request, result, files)
            return {"kind": "skill", "skill_id": name, **result,
                    "ledger_path": ledger.relative_to(repo).as_posix()}
        return {"kind": "skill", "skill_id": name, **result}
    except (OSError, ValueError) as e:
        return {**row, "reason": str(e)}


def retire(repo: Path, outcomes_dir: Path, now: datetime) -> list[dict[str, Any]]:
    own = parse_settings((repo / CONFIG).read_text(encoding="utf-8"), CONFIG)
    settings = effective_settings(load_settings(repo, "HEAD"), own)
    entries = outcome_files(outcomes_dir)
    active = set(active_skills(repo))
    rows = [retire_skill(repo, name, path, active, settings, now) for name, path in entries]
    evaluated = {name for name, _ in entries}
    untouched = sorted(active - evaluated)
    return rows + [row for name in untouched if (row := audit(repo, name, settings, now))]


def write_receipts(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = "".join(json.dumps(row) + "\n" for row in rows if row["action"] == "retire")
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(lines, encoding="utf-8")
        staged.replace(path)


def run_retire(repo: Path, outcomes_dir: Path, receipt_out: Path | None = None) -> int:
    rows = retire(repo, outcomes_dir, datetime.now(timezone.utc))
    if receipt_out is not None:
        write_receipts(receipt_out, rows)
    return emit_rows(rows, "no active RSI-2 skills to evaluate")


def _control_git(repo: Path, *args: str) -> None:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull}
    done = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=control", "-c", "user.email=control@example.com",
         "-c", "commit.gpgsign=false", *args],
        capture_output=True, text=True, env=env,
    )
    if done.returncode:
        raise GateError(f"git {args[0]}: {done.stderr.strip()}")


def _control_outcomes(treatment: tuple[int, int], control: tuple[int, int], at: datetime) -> list[dict[str, Any]]:
    iso = at.isoformat()
    return [{"task_id": f"{arm}-{i}", "arm": arm, "passed": i < passed, "at": iso}
            for arm, (passed, total) in (("treatment", treatment), ("control", control))
            for i in range(total)]


def _control_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _control_promote(repo: Path, name: str, rows: list[dict[str, Any]]) -> None:
    _control_write(repo / ROOT / DIRS["skill"] / name / "BODY.md", f"skill {name}\n")
    outcomes = repo.parent / f"{name}.jsonl"
    _control_write(outcomes, "".join(json.dumps(r) + "\n" for r in rows))
    files = artifact_files(repo, "skill", name)
    request = {"schema": SCHEMA, "kind": "skill", "name": name,
               "artifact_sha256": artifact_sha256(repo, "skill", name, files), "outcomes": rows}
    evidence = parse_request(request, "skill", name)
    result = evaluate(evidence, None, load_settings(repo, "HEAD"), datetime.now(timezone.utc))
    if result["action"] != "promote":
        raise GateError(f"negative-control setup: expected {name} to promote, got {result}")
    record_request(repo, request, result, files)


def _verify_negative_controls(tmp_repo: Path, root: Path, passing_new: list[dict[str, Any]],
                              short_new: list[dict[str, Any]], n: int, now: datetime) -> None:
    repromote_dir = root / "repromote"
    _control_write(repromote_dir / "regressed.jsonl", "".join(json.dumps(r) + "\n" for r in passing_new))
    repromote = retire(tmp_repo, repromote_dir, now)
    if repromote[0]["action"] != "reject":
        raise GateError(f"negative-control: retired skill was not excluded: {repromote}")

    short_dir = root / "short"
    _control_write(short_dir / "healthy.jsonl", "".join(json.dumps(r) + "\n" for r in short_new))
    held = retire(tmp_repo, short_dir, now)
    if held[0]["action"] != "hold" or active_skills(tmp_repo) != ["healthy"]:
        raise GateError(f"negative-control: undersampled outcomes did not hold: {held}")

    healthy_ledger = request_path(tmp_repo, "skill", "healthy")
    later = _control_outcomes((0, n), (n, n), now + timedelta(minutes=1))
    _control_write(healthy_ledger, json.dumps({**read_json(healthy_ledger), "outcomes": later}))
    _control_git(tmp_repo, "add", "-A")
    _control_git(tmp_repo, "commit", "-qm", "unrecorded regression")
    blocked = {r["skill_id"]: r for r in check(tmp_repo, "retired", now + timedelta(minutes=1))}
    if blocked["healthy"]["action"] != "reject" or "retirement" not in blocked["healthy"]:
        raise GateError(f"negative-control: unrecorded regression was not blocked with receipt: {blocked}")

    _control_write(healthy_ledger, json.dumps({
        **read_json(healthy_ledger), **blocked["healthy"]["retirement"],
    }))
    _control_git(tmp_repo, "add", "-A")
    _control_git(tmp_repo, "commit", "-qm", "retirement receipt with leftover skill file")
    leftover = {r["skill_id"]: r for r in check(tmp_repo, "retired", now + timedelta(minutes=1))}
    if leftover["healthy"]["action"] != "reject" or "active pool" not in leftover["healthy"]["reason"]:
        raise GateError(f"negative-control: leftover retired skill file was not rejected: {leftover}")


def run_negative_control(repo: Path) -> int:
    """Exercise automated PAWL holdout retirement and every gate block rule in an isolated git repo."""
    settings_text = (repo / CONFIG).read_text(encoding="utf-8")
    settings = parse_settings(settings_text, CONFIG)
    n = max(settings.min_samples_per_arm, 8)
    while Fraction(n, n + 2) < settings.threshold:
        n *= 2
    now = datetime.now(timezone.utc)
    passing_old = _control_outcomes((n, n), (0, n), now - timedelta(days=1))
    passing_new = _control_outcomes((n, n), (0, n), now)
    failing_new = _control_outcomes((0, n), (n, n), now)
    short_new = _control_outcomes((n - 1, n - 1), (0, n), now)

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        tmp_repo = root / "repo"
        tmp_repo.mkdir()
        _control_git(tmp_repo, "init", "-q")
        _control_write(tmp_repo / CONFIG, settings_text)
        _control_git(tmp_repo, "add", "-A")
        _control_git(tmp_repo, "commit", "-qm", "init")
        _control_promote(tmp_repo, "healthy", passing_old)
        _control_promote(tmp_repo, "regressed", passing_old)
        _control_git(tmp_repo, "add", "-A")
        _control_git(tmp_repo, "commit", "-qm", "promote skills")
        _control_git(tmp_repo, "tag", "promoted")
        if active_skills(tmp_repo) != ["healthy", "regressed"]:
            raise GateError("negative-control: promoted skills did not enter active pool")

        outcomes_dir = root / "outcomes"
        _control_write(outcomes_dir / "healthy.jsonl", "".join(json.dumps(r) + "\n" for r in passing_new))
        _control_write(outcomes_dir / "regressed.jsonl", "".join(json.dumps(r) + "\n" for r in failing_new))

        rows = retire(tmp_repo, outcomes_dir, now)
        by_skill = {r["skill_id"]: r for r in rows}
        if (by_skill["healthy"]["action"] != "promote"
                or by_skill["regressed"]["action"] != "retire"
                or active_skills(tmp_repo) != ["healthy"]
                or (tmp_repo / "rsi2/skills/regressed").exists()):
            raise GateError(f"negative-control: automated retirement failed: {rows}")

        repeat = {r["skill_id"]: r for r in retire(tmp_repo, outcomes_dir, now)}
        if (repeat["regressed"]["action"] != "retire"
                or repeat["regressed"]["removed_files"] != []
                or repeat["regressed"]["retirement"] != by_skill["regressed"]["retirement"]):
            raise GateError(f"negative-control: retirement was not idempotent: {repeat}")

        _control_git(tmp_repo, "add", "-A")
        _control_git(tmp_repo, "commit", "-qm", "retire regressed skill")
        _control_git(tmp_repo, "tag", "retired")
        verified = {r["skill_id"]: r for r in check(tmp_repo, "promoted", now)}
        if verified["regressed"]["action"] != "retire" or verified["healthy"]["action"] != "promote":
            raise GateError(f"negative-control: check did not accept verified retirement: {verified}")

        _verify_negative_controls(tmp_repo, root, passing_new, short_new, n, now)

    emit_rows(rows, "no active RSI-2 skills to evaluate")
    print("ok negative-control: automated PAWL retirement and 4 negative controls verified")
    return 0


def record_request(repo: Path, request: Mapping[str, Any], result: Mapping[str, Any],
                   files: Sequence[str]) -> Path:
    """Publish the full ledger entry before removing a retired skill from the pool."""
    path = request_path(repo, request["kind"], request["name"])
    path.parent.mkdir(parents=True, exist_ok=True)
    retirement = result["retirement"] if result["action"] == "retire" else {}
    # A short write must leave the previous promotion and its files intact.
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps({**request, **retirement}, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)
    if retirement:
        remove_skill(repo, request["name"], files)
    return path


def run_request(repo: Path, kind: str, name: str, outcomes: Path) -> int:
    if not NAME.fullmatch(name):
        raise ValueError(f"name must match {NAME.pattern}, got {name!r}")
    settings = load_settings(repo, "HEAD")
    previous = promoted_skill(repo, "HEAD", kind, name)
    files = artifact_files(repo, kind, name)
    request = {"schema": SCHEMA, "kind": kind, "name": name,
               "artifact_sha256": artifact_sha256(repo, kind, name, files), "outcomes": read_jsonl(outcomes)}
    evidence = parse_request(request, kind, name)
    result = evaluate(evidence, previous, settings, datetime.now(timezone.utc))
    path = record_request(repo, request, result, files)
    print(path.relative_to(repo))
    if result["action"] == "retire":
        print(json.dumps({"kind": kind, "skill_id": name, **result}))
    return 0


def run_active(repo: Path) -> int:
    for name in active_skills(repo):
        print(name)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gate RSI-2 promotions on their PAWL holdout score")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check", help="decide every promotion between --base and HEAD")
    p.add_argument("--base", required=True, help="commit or ref the change is compared with")
    sub.add_parser("active", help="list the active skill pool")
    p = sub.add_parser("retire", help="evaluate active skills against live PAWL outcomes and retire regressions")
    p.add_argument("--outcomes-dir", type=Path, required=True, help="directory of <skill>.jsonl PAWL outcome files")
    p.add_argument("--receipt-out", type=Path, default=None, help="optional path to write retirement receipts JSONL")
    sub.add_parser("negative-control", help="verify automated PAWL retirement and gate blocks in a clean git repo")
    p = sub.add_parser("request", help="write the evidence file for one artifact; retire a skill that regressed")
    p.add_argument("--kind", required=True, choices=tuple(DIRS))
    p.add_argument("--name", required=True)
    p.add_argument("--outcomes", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        if args.command == "check":
            return run_check(args.repo, args.base)
        if args.command == "active":
            return run_active(args.repo)
        if args.command == "retire":
            return run_retire(args.repo, args.outcomes_dir, args.receipt_out)
        if args.command == "negative-control":
            return run_negative_control(args.repo)
        return run_request(args.repo, args.kind, args.name, args.outcomes)
    except (GateError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
