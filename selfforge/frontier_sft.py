"""Synthesize, plan and export verified on-policy agent trajectories."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import unicodedata
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.gen8_code_similarity import documents

from .frontier_sources import COMMIT, REPO, check_names, reverse_queries, text
from .reverse_query import check_public

HINT_MARKER = "[FRONTIER_SFT_TEACHER_HINT]"
HARNESS_TEMPLATES = (
    ("Work in the checked-out repository. Verify changes with run_tests.", (
        ("read_file", "Read a repository file.", ("path",)),
        ("write_file", "Write complete text to a repository file.", ("path", "content")),
        ("run_tests", "Run the named verification target.", ("target",)),
    )),
    ("Inspect the project, then implement the requested change. Test results contain status and output.", (
        ("open_text", "Return a document as text.", ("document",)),
        ("replace_text", "Replace a document with the supplied body.", ("document", "body")),
        ("check_target", "Check a named suite; return its status and output.", ("suite",)),
    )),
)


def _tool(name, description, args):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": {p: {"type": "string"} for p in args},
                           "required": list(args), "additionalProperties": False}}}


def _validate_task(task):
    source = task.get("source") if isinstance(task, dict) else None
    if not isinstance(source, dict) or not text(task.get("query")):
        raise ValueError("task needs a source and a query")
    if not REPO.fullmatch(source.get("repo", "")) or not COMMIT.fullmatch(source.get("base_commit", "")):
        raise ValueError("task needs a repository and a pinned checkout commit")
    check_names(task.get("required_checks"))
    _screen(task)


def _schedule(tasks, checkpoint, samples):
    if not text(checkpoint) or type(samples) is not int or samples < 1:
        raise ValueError("checkpoint must be pinned by the runner and samples must be positive")
    check_public(checkpoint)
    for i, task in enumerate(tasks):
        _validate_task(task)
        source = task["source"]
        for sample in range(samples):
            for harness, (system, tools) in enumerate(HARNESS_TEMPLATES):
                yield task, {
                    "rollout_id": f"{i}:{sample}:{harness}", "checkpoint": checkpoint,
                    "checkout": {"repo": source["repo"], "commit": source["base_commit"]},
                    "messages": [{"role": "system", "content": system},
                                 {"role": "user", "content": task["query"]}],
                    "tools": [_tool(*tool) for tool in tools],
                }


def plan(tasks, checkpoint, samples):
    """Every task gets equal coverage of each harness before sampling starts."""
    return [job for _, job in _schedule(tasks, checkpoint, samples)]


def _object_fields(value, fields):
    return isinstance(value, dict) and value.keys() == fields


def _call_id(call, tools):
    if not _object_fields(call, {"id", "type", "function"}) or call["type"] != "function" or not text(call["id"]):
        return None
    function = call["function"]
    if not _object_fields(function, {"name", "arguments"}) or not text(function["name"]):
        return None
    args, name = function["arguments"], function["name"]
    if name not in tools or not _object_fields(args, tools[name]) or not all(isinstance(v, str) for v in args.values()):
        return None
    return call["id"]


def _tool_batch(turn, tools, seen):
    if not _object_fields(turn, {"role", "content", "tool_calls"}) or turn["role"] != "assistant":
        return None
    calls = turn["tool_calls"]
    if not isinstance(turn["content"], str) or not isinstance(calls, list) or not calls:
        return None
    ids = {_call_id(call, tools) for call in calls}
    if None in ids or len(ids) != len(calls) or seen & ids:
        return None
    return ids


def _result_id(turn):
    if (_object_fields(turn, {"role", "content", "tool_call_id"}) and turn["role"] == "tool"
            and isinstance(turn["content"], str) and text(turn["tool_call_id"])):
        return turn["tool_call_id"]
    return None


def _final_answer(turn):
    return _object_fields(turn, {"role", "content"}) and turn["role"] == "assistant" and text(turn["content"])


def _valid_turns(turns, tools):
    if not isinstance(turns, list) or not turns or not _final_answer(turns[-1]):
        return False
    signatures = {t["function"]["name"]: set(t["function"]["parameters"]["required"]) for t in tools}
    pending, seen = set(), set()
    for turn in turns[:-1]:
        if pending:
            reply = _result_id(turn)
            if reply not in pending:
                return False
            pending.remove(reply)
        else:
            pending = _tool_batch(turn, signatures, seen)
            if not pending:
                return False
            seen.update(pending)
    return not pending


@dataclass(frozen=True)
class Attempt:
    request: dict
    turns: list
    failed_checks: list


def _turns(request, receipt):
    if not _object_fields(receipt, {"rollout_id", "checkpoint", "turns"}):
        return None
    if any(receipt[key] != request[key] for key in ("rollout_id", "checkpoint")):
        return None
    turns = receipt["turns"]
    return turns if _valid_turns(turns, request["tools"]) else None


def _attempt(task, job, run, verify):
    # The grader sees the live workspace, but no other rollout can inherit it.
    with TemporaryDirectory(prefix="frontier-sft-") as directory:
        workspace = Path(directory)
        # A runner can reuse its response buffer. Freeze the exact turns being graded.
        turns = deepcopy(_turns(job, run(deepcopy(job), workspace)))
        if turns is None:
            return None
        _screen(turns)
        results = verify(deepcopy({"task": task, "rollout": job, "turns": turns}), workspace)
    required = task["required_checks"]
    if _object_fields(results, set(required)) and all(type(v) is bool for v in results.values()):
        return Attempt(job, turns, [name for name in required if results[name] is False])
    return None


def _words(value):
    normalized = unicodedata.normalize("NFKC", value).casefold()
    visible = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
    return re.findall(r"[^\W_]+", visible)


def _strings(value):
    if isinstance(value, dict):
        yield from value.keys()
        for child in value.values():
            yield from _strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child)
    elif isinstance(value, str):
        yield from documents(value)


def _screen(record):
    for field in _strings(record):
        check_public(field)


def _fingerprints(hint):
    words = _words(hint)
    width = min(len(words), 4)
    return {"".join(words[i:i + width]) for i in range(len(words) - width + 1)} if width else set()


def _has_hint(row, hint):
    denied = _fingerprints(hint) | {"".join(_words(HINT_MARKER))}
    fields = list(_strings(row))
    fields.append(" ".join(fields))
    fields.append(" ".join(m["content"] for m in row["messages"]))
    normalized = ("".join(_words(field)) for field in fields)
    return any(phrase in field for field in normalized for phrase in denied)


def _guided_job(job, hint, suffix=":hint"):
    system, user = job["messages"]
    guided = system | {"content": f"{system['content']}\n\n{HINT_MARKER}\n{hint}"}
    return job | {"rollout_id": job["rollout_id"] + suffix, "messages": [guided, user]}


def verify_hint_stripped(clean_job, attempt, hint=""):
    """Require the original clean context and reject all known hint fingerprints."""
    context = ("messages", "tools", "checkout", "checkpoint")
    if attempt.failed_checks or any(attempt.request[key] != clean_job[key] for key in context):
        return None
    row = {"messages": clean_job["messages"] + attempt.turns, "tools": clean_job["tools"]}
    return None if _has_hint(row, hint) else row


def _hint(task, original, teacher):
    reply = teacher(deepcopy({"task": task, "turns": original.turns,
                              "failed_checks": original.failed_checks,
                              "instruction": "Give a short diagnostic hint, not the solution. "
                                             "Return one JSON string field: hint."}))
    if _object_fields(reply, {"hint"}) and text(reply["hint"]) and _words(reply["hint"]):
        _screen(reply)
        return reply["hint"].strip()
    return None


def _recover(task, job, original, run, verify, teacher):
    hint = _hint(task, original, teacher)
    if hint is None:
        return None, "invalid_hint"
    guided = _attempt(task, _guided_job(job, hint, ":1"), run, verify)
    if guided is None or guided.failed_checks:
        return None, "guided_failed"
    # Never redact and reuse an assisted suffix: it can paraphrase the hint.
    replay = _attempt(task, job | {"rollout_id": job["rollout_id"] + ":2"}, run, verify)
    if replay is None or replay.failed_checks:
        return None, "replay_failed"
    row = verify_hint_stripped(job, replay, hint)
    return (row, "recovered") if row is not None else (None, "hint_leak")


def _select(task, job, run, verify, teacher):
    attempt = _attempt(task, job, run, verify)
    if attempt is None:
        return None, "invalid_rollout"
    if attempt.failed_checks:
        if teacher is not None:
            return _recover(task, job, attempt, run, verify, teacher)
        return None, "failed_checks"
    row = verify_hint_stripped(job, attempt)
    return (row, "accepted") if row is not None else (None, "hint_leak")


def export(tasks, checkpoint, samples, run, verify, teacher=None):
    """Keep only clean, correctly attributed rollouts with exact all-pass grades."""
    rows, counts = [], Counter()
    for task, job in _schedule(tasks, checkpoint, samples):
        row, outcome = _select(task, job, run, verify, teacher)
        counts[outcome] += 1
        if row is not None:
            rows.append(row)
    return rows, dict(counts)


def _child(args, *, request=None, cwd=None):
    result = subprocess.run(args, input=request, cwd=cwd, capture_output=True, text=True, timeout=3600)
    if result.returncode:
        raise ValueError(f"{Path(args[0]).name} failed (status {result.returncode})")
    return result.stdout


def _unique_pairs(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate JSON key")
    return value


def _load(data):
    return json.loads(data, object_pairs_hook=_unique_pairs)


def _adapter(program, operation):
    executable = shutil.which(program)
    if executable is None:
        raise ValueError(f"{operation} adapter is not executable")
    command = [str(Path(executable).absolute()), operation]

    def invoke(request, workspace=None):
        if workspace is not None:
            return _load(_child(command, request=json.dumps(request), cwd=workspace))
        with TemporaryDirectory(prefix="frontier-sft-") as directory:
            return _load(_child(command, request=json.dumps(request), cwd=directory))

    return invoke


def _local_generator(model: Path):
    if not model.is_dir():
        raise ValueError("--model must be a local chat model directory")
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ValueError("--model requires transformers and torch") from exc
    chat = pipeline("text-generation", model=str(model.resolve()), trust_remote_code=False,
                    model_kwargs={"local_files_only": True}, device_map="auto")

    def generate(request):
        data = {"deliverable": request["deliverable"], "seed_prompts": request["seed_prompts"]}
        # Keep template delimiters in untrusted examples out of the chat control stream.
        content = json.dumps(data).replace("<", r"\u003c").replace(">", r"\u003e")
        messages = [{"role": "system", "content": request["instruction"]}, {"role": "user", "content": content}]
        try:
            response = chat(messages, return_full_text=False, max_new_tokens=160, do_sample=True)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError("local query generation failed") from exc
        return _load(response[0]["generated_text"])

    return generate


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    synth = commands.add_parser("synthesize", help="reverse-generate tasks or rollout jobs from verified changes")
    synth.add_argument("manifest", type=Path)
    synth.add_argument("--seeds", required=True, type=Path, help="JSON array of approved style examples")
    writer = synth.add_mutually_exclusive_group(required=True)
    writer.add_argument("--generator", help="trusted query adapter executable")
    writer.add_argument("--model", type=Path, help="local Transformers chat model directory")
    synth.add_argument("--candidates", type=int, default=1, help="maximum queries to sample per change (default: 1)")
    synth.add_argument("--checkpoint", help="emit jobs for both harnesses instead of task rows")
    synth.add_argument("--samples", type=int, help="samples per harness with --checkpoint (default: 1)")
    for command in ("plan", "reject", "distill"):
        sub = commands.add_parser(command)
        sub.add_argument("tasks", type=Path)
        sub.add_argument("--checkpoint", required=True)
        sub.add_argument("--samples", type=int, default=1, help="samples per task per harness")
        if command != "plan":
            sub.add_argument("--runner", required=True)
            sub.add_argument("--verifier", required=True)
        if command == "distill":
            sub.add_argument("--teacher", required=True)
    return parser


def _synthesize(args):
    if args.samples is not None and (args.samples < 1 or args.checkpoint is None):
        raise ValueError("positive --samples requires --checkpoint")
    if args.checkpoint is not None:
        if not text(args.checkpoint):
            raise ValueError("--checkpoint must not be empty")
        check_public(args.checkpoint)
    manifest, seeds = _load(args.manifest.read_text()), _load(args.seeds.read_text())
    generate = _local_generator(args.model) if args.model else _adapter(args.generator, "query")
    tasks, report = reverse_queries(manifest, seeds, generate, lambda cmd: _child(["gh", *cmd]),
                                    candidates=args.candidates)
    if args.checkpoint is None:
        return tasks, report
    jobs = plan(tasks, args.checkpoint, args.samples or 1)
    return jobs, {**report, "rollouts": len(jobs)}


def _dispatch(args):
    if args.command == "synthesize":
        return _synthesize(args)
    tasks = [_load(line) for line in args.tasks.read_text().splitlines() if line.strip()]
    if args.command == "plan":
        return plan(tasks, args.checkpoint, args.samples), None
    teacher = _adapter(args.teacher, "hint") if args.command == "distill" else None
    return export(tasks, args.checkpoint, args.samples, _adapter(args.runner, "rollout"),
                  _adapter(args.verifier, "verify"), teacher)


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        rows, report = _dispatch(args)
    except (OSError, ValueError, TypeError, subprocess.TimeoutExpired) as exc:
        # JSON parse errors and child failures never print private transcript text.
        print(f"frontier_sft: {exc}", file=sys.stderr)
        return 2
    for row in rows:
        print(json.dumps(row))
    if report is not None:
        print(json.dumps(report, sort_keys=True), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
