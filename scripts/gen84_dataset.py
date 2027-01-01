#!/usr/bin/env python3
"""Build Gen-8.4 train.jsonl from exact matches to reviewed, synthetic training cases.

    python scripts/gen84_dataset.py --oracle cases.jsonl --traces logs/*.jsonl --out corpus

The independent oracle is the trust boundary, not a trace's verdict. Each JSONL
case has domain (kernel/systems/agentic), task_id and either prompt + answer or
messages including the final assistant turn. Use only reviewed, non-personal
cases: pattern scanning is a backstop, not an anonymizer. Traces use the same
key with prompt + response (or RSI source) or messages and finish_reason=stop.

Compare the entire chat, including tool interactions, as canonical JSON. Never
execute code, call a judge, or infer hardware performance. Only oracle messages
can be published; no log metadata, raw rejects, task IDs or paths in receipts.
Exit 44 on bad input, an empty result or an existing output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import commontraces_watch as privacy  # noqa: E402
import dataset_rlvr_hygiene_gate as strict  # noqa: E402
import gen8_data_template_hygiene as template  # noqa: E402
import gen8_dataset_hygiene as hygiene  # noqa: E402
import replay_curator as replay  # noqa: E402

SCHEMA = "selfforge-gen84-dataset/1"
DOMAINS = ("kernel", "systems", "agentic")
CONTACT = re.compile(
    r"\b\d{3}-\d{2}-\d{4}\b"
    r"|(?<!\d)\(\d{3}\)[ .-]?\d{3}[ .-]\d{4}(?!\d)"
    r"|(?<!\d)\d{3}[ .-]\d{3}[ .-]\d{4}(?!\d)"
)


def _private(row):
    text = "\n".join(hygiene._leaves(row))
    if "\\" in text:
        # Scan escaped JSON keys as well as values in tool results and fenced text.
        text += "\n" + re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), text.replace(r"\/", "/"))
    text = unicodedata.normalize("NFKC", text)
    return bool(privacy.scan_text(text) or CONTACT.search(text))


def _exact_float(text):
    # Reject distinct decimal inputs that would collapse to the same JSON number.
    value = strict._finite_float(text)
    if Decimal(text) != Decimal(str(value)):
        raise ValueError
    return value


def _canonical(value) -> str:
    # Python container equality would accept true for 1 in tool arguments.
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _key(row):
    domain, task = row.get("domain"), row.get("task_id")
    if domain in DOMAINS and isinstance(task, str) and task.strip():
        return domain, task
    return None


def _pair(prompt, answer):
    return [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]


def _check_call(call):
    # The shared validator has already checked IDs, names, arguments and replies.
    if call.keys() - {"type", "id", "function"} or call.get("type", "function") != "function":
        raise ValueError
    fn = call["function"]
    if fn.keys() != {"name", "arguments"}:
        raise ValueError
    if isinstance(fn["arguments"], str):
        strict.parse_object(fn["arguments"], parse_float=_exact_float)


def _check_calls(message):
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise ValueError
    for call in message["tool_calls"]:
        _check_call(call)


def _check_turn(message, previous):
    role = message.get("role")
    if role not in {None: ("system", "user"), "system": ("user",), "user": ("assistant",),
                    "assistant": ("tool", "user"), "tool": ("tool", "assistant")}[previous]:
        raise ValueError
    allowed = {"role", "content"}
    if role == "tool":
        allowed.add("tool_call_id")
    if role == "assistant" and message.get("tool_calls"):
        allowed.add("tool_calls")
        _check_calls(message)
    elif not template._is_nonempty_str(message.get("content")):
        raise ValueError
    if message.keys() - allowed:
        raise ValueError
    return role


def _reference(row):
    if row.keys() == {"domain", "task_id", "prompt", "answer"}:
        messages = _pair(row["prompt"], row["answer"])
    elif row.keys() == {"domain", "task_id", "messages"}:
        messages = row["messages"]
    else:
        raise ValueError
    chat = {"messages": messages}
    if template.check_parallel_tool_call_row(chat, require_parallel=False):
        raise ValueError
    previous = None
    for message in messages:
        previous = _check_turn(message, previous)
    answer = messages[-1]["content"]
    if not answer.rsplit("</think>", 1)[-1].strip() or replay.answer_problem(answer):
        raise ValueError
    return messages


def load_oracle(path: Path) -> dict:
    cases = {}
    for row in _rows([path]):
        if row is None:
            raise ValueError
        key = _key(row)
        if not key or key in cases or _private(row):
            raise ValueError
        cases[key] = _reference(row)
    if not cases:
        raise ValueError
    return cases


def _incomplete(data):
    return (data.get("error") or data.get("truncated") or data.get("used_reasoning_fallback")
            or data.get("verdict", "pass") != "pass" or data.get("verified", True) is not True
            or data.get("finish_reason", "stop") != "stop")


def _quality(row):
    if _private(row):
        return "private"
    recorded = False
    for data in (row, row.get("meta", {}), row.get("metadata", {})):
        if not isinstance(data, dict) or _incomplete(data):
            return "incomplete"
        if data.get("split", "train") != "train" or data.get("disjoint_from_optbench_v1", True) is not True:
            return "not_train"
        recorded |= "finish_reason" in data
    return None if recorded else "incomplete"


def _attempt(row):
    if "messages" in row:
        if row.keys() & {"prompt", "response", "source"}:
            return None
        return row["messages"]
    answer = row.get("response", row.get("source"))
    if row.get("source", answer) != answer:
        return None
    return _pair(row.get("prompt"), answer)


@cache
def _benches():
    return {"optbench-v5": hygiene.bench_v5(), **hygiene.heldout_benches()}


def verify(row, oracle):
    """Return a fixed rejection reason or None for an exact, trainable match."""
    if problem := _quality(row):
        return problem
    key = _key(row)
    if key not in oracle:
        return "unknown_case"
    messages = oracle[key]
    if _canonical(_attempt(row)) != _canonical(messages):
        return "mismatch"
    if hygiene.contamination_hits({"messages": messages, "trace": row}, _benches()):
        return "contamination"
    return None


def _rows(paths):
    for path in paths:
        with path.open("rb") as stream:
            for line in stream:
                if line.strip():
                    try:
                        yield strict.parse_object(line.decode(), parse_float=_exact_float)
                    except (ValueError, InvalidOperation, RecursionError):
                        yield None


def filter_traces(paths, oracle, stream):
    """First verified copy wins across all shards, task IDs and domains."""
    kept = Counter(dict.fromkeys(DOMAINS, 0))
    dropped = Counter()
    seen = set()
    digest = hashlib.sha256()
    for row in _rows(paths):
        problem = "malformed" if row is None else verify(row, oracle)
        if problem:
            dropped[problem] += 1
            continue
        messages = oracle[_key(row)]
        key = hashlib.sha256(_canonical(messages).encode()).digest()
        if key in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(key)
        line = (_canonical({"domain": row["domain"], "messages": messages}) + "\n").encode()
        stream.write(line)
        digest.update(line)
        kept[row["domain"]] += 1
    return {"schema": SCHEMA, "read": kept.total() + dropped.total(), "kept": kept,
            "dropped": dropped, "corpus_sha256": digest.hexdigest()}


def build(traces, oracle_path, out):
    if out.exists():
        return {"refused": "output_exists"}
    try:
        oracle = load_oracle(oracle_path)
    except (ValueError, InvalidOperation, RecursionError):
        return {"refused": "invalid_oracle"}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)
        with (stage / "train.jsonl").open("wb") as stream:
            report = filter_traces(traces, oracle, stream)
        if not report["kept"].total():
            return {**report, "refused": "no_verified_rows"}
        (stage / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        stage.rename(out)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--traces", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = build(args.traces, args.oracle, args.out)
    except (OSError, ValueError, RecursionError):
        report = {"refused": "input_or_output_error"}
    print(json.dumps(report, sort_keys=True))
    return 44 if "refused" in report else 0


if __name__ == "__main__":
    raise SystemExit(main())
