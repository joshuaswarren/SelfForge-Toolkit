"""Collect Frontier SFT trajectories with whole-file and targeted edits.

Use the task JSONL and trusted rollout/verify/hint adapters from docs/frontier-sft.md.
Use plan to preview the four tool contracts. With --teacher, export retries a
failed draw once with a temporary diagnostic. Unlike frontier_sft distill, this
trains on the verified assisted turns, not a fresh unassisted replay. Review the
rows for semantic dependence on the removed hint before training.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import replace
from pathlib import Path, PurePosixPath

from scripts import gen8_dataset_hygiene as hygiene
from scripts.gen8_code_similarity import documents

from . import frontier_sft as frontier
from .frontier_sources import COMMIT, text


# Keep the runner's read and test interfaces, but change how it locates and applies edits.
_TARGETED = {
    "write_file": (
        "Search the checkout and apply a unified diff. Run the relevant tests with run_tests.",
        ("search_files", "Find files and matching lines for a regular expression.", ("pattern",)),
        ("apply_patch", "Apply a unified diff relative to the repository root.", ("diff",)),
    ),
    "replace_text": (
        "Locate an exact passage and edit it in place. check_target returns JSON with status and output.",
        ("find_text", "List documents containing a literal string.", ("needle",)),
        ("edit_text", "Replace exactly one occurrence or report a mismatch.", ("document", "before", "after")),
    ),
}
_RESERVED = ("v5hld", "aplhld", "aplknw", "v5cfm", "oacfm", "privateconfirm")


class _Rejected(Exception):
    """Drop one draw without logging any private trajectory text."""


def _contaminated(record):
    for field in frontier._strings(record):
        for doc in documents(field):
            compact = "".join(frontier._words(doc))
            if any(marker in compact for marker in _RESERVED):
                return True
    return bool(hygiene.contamination_hits(record, hygiene.heldout_benches()))


def _payload(messages):
    # JSON escapes and intervening tool IDs can hide a phrase across arguments and results.
    for message in messages:
        yield from documents(message["content"])
        for call in message.get("tool_calls", ()):
            for value in call["function"]["arguments"].values():
                yield from documents(value)


def _source_ok(source):
    # Synthesis checks the source result. Require its provenance, never a caller's `verified` flag.
    common = {"repo", "base_commit", "source_check"}
    if not isinstance(source, dict) or not text(source.get("source_check")):
        return False
    if "kind" in source:
        return (source.keys() == common | {"kind", "sha256"}
                and source["kind"] in ("kernel_patch", "config_diff")
                and text(source["sha256"]) and re.fullmatch(r"[0-9a-f]{64}", source["sha256"]) is not None)
    if "path" in source:
        if not text(source["path"]):
            return False
        path = PurePosixPath(source["path"])
        if path.is_absolute() or ".." in path.parts:
            return False
        common.add("path")
    return (source.keys() == common | {"pr", "merge_commit"}
            and type(source["pr"]) is int and source["pr"] > 0
            and text(source["merge_commit"]) and COMMIT.fullmatch(source["merge_commit"])
            and source["merge_commit"] != source["base_commit"])


def _checked_tasks(tasks):
    for task in tasks:
        if (not isinstance(task, dict) or task.keys() != {"source", "query", "required_checks"}
                or not _source_ok(task["source"])):
            raise ValueError("expected a Frontier task with verified source provenance")
        if _contaminated(task) or frontier._has_hint({"messages": [], "task": task}, ""):
            raise ValueError("contaminated Frontier task")
        yield task


def _schedule(tasks, checkpoint, samples):
    for task, job in frontier._schedule(_checked_tasks(tasks), checkpoint, samples):
        yield task, job
        read, write, check = job["tools"]
        system, search, edit = _TARGETED[write["function"]["name"]]
        yield task, {
            "rollout_id": job["rollout_id"] + ":edit", "checkpoint": checkpoint,
            "checkout": job["checkout"].copy(),
            "messages": [{"role": "system", "content": system}, job["messages"][1].copy()],
            "tools": [deepcopy(read), frontier._tool(*search), frontier._tool(*edit), deepcopy(check)],
        }


def plan(tasks, checkpoint, samples=1):
    """Preview each actual runner request, with equal samples per task and harness."""
    return [job for _, job in _schedule(tasks, checkpoint, samples)]


def _suffix(hint):
    return f"\n\n{frontier.HINT_MARKER}\n{hint}"


def _attempt(task, job, run, verify, hint=""):
    rollout = job
    if hint:
        system, user = job["messages"]
        guided = system | {"content": system["content"] + _suffix(hint)}
        rollout = job | {"rollout_id": job["rollout_id"] + ":hint", "messages": [guided, user]}

    def sample(request, workspace):
        # A Python runner may reuse its response buffers on the next draw.
        return deepcopy(run(request, workspace))

    def grade(request, workspace):
        turns = request["turns"]
        if len(turns) == 1:
            raise _Rejected("invalid_rollout")  # A final answer alone is not a tool trajectory.
        messages = job["messages"] + turns
        row = {"messages": messages, "tools": job["tools"]}
        if _contaminated(row):
            raise _Rejected("contaminated")
        if frontier._has_hint(row | {"payload": " ".join(_payload(messages))}, hint):
            raise _Rejected("hint_leak")
        return verify(request, workspace)

    attempt = frontier._attempt(task, rollout, sample, grade)
    if attempt is None:
        raise _Rejected("invalid_rollout")
    return attempt


def _collect(task, job, run, verify, teacher, hints):
    first = _attempt(task, job, run, verify)
    if not first.failed_checks:
        return first, ""
    if teacher is None:
        raise _Rejected("failed_checks")
    hint = frontier._hint(task, first, teacher)
    if (not hint or len(hint) > 320 or len(hint.splitlines()) != 1 or "```" in hint
            or frontier._has_hint({"messages": [], "hint": hint}, "") or _contaminated({"prompt": hint})):
        raise _Rejected("invalid_hint")
    hints.add(hint)
    repair = _attempt(task, job, run, verify, hint)
    if repair.failed_checks:
        raise _Rejected("guided_failed")
    return repair, hint


def _strip_at_sft(job, attempt, hint, hints):
    if hint:
        # Remove only our exact system suffix. Never redact student turns or tool results.
        system, user = attempt.request["messages"]
        stripped = system | {"content": system["content"].removesuffix(_suffix(hint))}
        attempt = replace(attempt, request=attempt.request | {"messages": [stripped, user]})
    row = frontier.verify_hint_stripped(job, attempt, hint)
    if row is None or not hints:
        return row
    payload = " ".join(_payload(attempt.turns))
    if {"hint", "hints", "hinted", "teacher"}.intersection(frontier._words(payload)):
        return None
    screen = row | {"payload": payload}
    if any(frontier._has_hint(screen, other) for other in hints if other != hint):
        return None
    return row


def export(tasks, checkpoint, samples, run, verify, teacher=None):
    """Grade live workspaces and export only verified, uncontaminated messages and tools."""
    counts = Counter()
    candidates, rows = [], []
    hints = defaultdict(set)
    for task, job in _schedule(tasks, checkpoint, samples):
        source = task["source"]
        known = hints[source["repo"], source["base_commit"], task["query"]]
        try:
            attempt, hint = _collect(task, job, run, verify, teacher, known)
        except _Rejected as exc:
            counts[str(exc)] += 1
        else:
            candidates.append((job, attempt, hint, known))
    # A later sample can reveal a fingerprint in an earlier harness for the same task.
    for job, attempt, hint, known in candidates:
        row = _strip_at_sft(job, attempt, hint, known)
        if row is None:
            counts["hint_leak"] += 1
        else:
            rows.append(row)
            counts["distilled" if hint else "accepted"] += 1
    return rows, dict(counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "export"):
        sub = commands.add_parser(command)
        sub.add_argument("tasks", type=Path)
        sub.add_argument("--checkpoint", required=True)
        sub.add_argument("--samples", type=int, default=1, help="draws per task per harness")
        if command == "export":
            sub.add_argument("--runner", required=True)
            sub.add_argument("--verifier", required=True)
            sub.add_argument("--teacher", help="retry failed checks once and strip the diagnostic before SFT")
    args = parser.parse_args(argv)
    try:
        with args.tasks.open(encoding="utf-8") as stream:
            tasks = (frontier._load(line) for line in stream if line.strip())
            if args.command == "plan":
                rows = plan(tasks, args.checkpoint, args.samples)
            else:
                rows, counts = export(tasks, args.checkpoint, args.samples, frontier._adapter(args.runner, "rollout"),
                                      frontier._adapter(args.verifier, "verify"),
                                      frontier._adapter(args.teacher, "hint") if args.teacher else None)
                print(json.dumps(counts, sort_keys=True), file=sys.stderr)
    except (OSError, TypeError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"trajectory_sft: {exc}", file=sys.stderr)
        return 2
    for row in rows:
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
