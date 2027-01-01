#!/usr/bin/env python3
"""Replay curator and trace quality filter: raw model traces -> labeled replay rows (WB #295).

``gen81_recipe_gate.py assemble`` needs 30% general replay that the base model wrote itself. The gate reads the
labels of a row and cannot know whether they are true. This tool sets the labels, each one from a field of the trace:

  replay_source  base-self-generated  the trace names the model given with --base-model
  replay_kind    general              a prompt and an answer that are not about kernels
                 kernel               a kernel answer that passed its verifier

It writes ``general.jsonl`` for ``gen81_recipe_gate.py assemble --replay`` and ``kernel.jsonl`` for
``gen81_train.py task --retained``. The gate refuses kernel rows as replay, so the two cannot be mixed up.

    python3 scripts/replay_curator.py --base-model NAME --traces attempts.jsonl general.jsonl --out curated/

Exit 0 when rows were written, 44 when none were, with one JSON object on stdout. Stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import zlib
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import commontraces_watch as privacy  # noqa: E402
import eval_integrity_gate as integrity  # noqa: E402
import gen5_dataset as g5  # noqa: E402
import gen8_data_template_hygiene as template  # noqa: E402
import gen8_dataset_hygiene as hygiene  # noqa: E402

SCHEMA = "selfforge-replay-curator/1"
REFUSE = 44
GENERAL = template.GENERAL_REPLAY_KIND
KERNEL = "kernel"
KINDS = (GENERAL, KERNEL)
# A backstop for loops that end with "stop". On 2,738 RSI-3 answers of 400 or more characters, every answer that shrinks
# below 0.12 of its size is a loop, and the most regular one that passed its verifier shrinks to 0.31. Milder loops
# reach 0.18, but there an honest table or unrolled code is possible too.
LOOP_CHARS = 400
LOOP_RATIO = 0.12
KERNEL_FIELDS = ("family", "kernel_family", "backend", "target_arch")
KERNEL_TEXT = re.compile(
    r"@triton\.jit|\btriton\.language\b|\bload_inline\b|__global__|\bkernel void\b|<metal_\w+>|#version \d{3}|\bGLSL\b"
    r"|\bdef forward\(|\b(?:GPU|CUDA|PyTorch|Triton|Metal|MLX|Vulkan|compute) (?:kernel|shader)s?\b", re.IGNORECASE)
KEEP = ("id", "task_id", "task", "trace_id", "family", "turn", "proposer_quant")

# WB #354 gate 7: providers inject summarized-thinking heartbeats into long generations
# (Anthropic "thinking"/"redacted_thinking"/"signature_delta" blocks, OpenAI "reasoning"
# items with "summary_text" deltas, and the same events as SSE ``data:`` lines). The
# blocks repeat boilerplate, so a raw answer compresses like a loop. They are provider
# scaffolding, never the model's words: strip them before the compressibility check.
_HEARTBEAT_TYPES = frozenset({
    "thinking", "redacted_thinking", "thinking_delta", "signature_delta",
    "reasoning", "reasoning_summary_delta", "reasoning_text", "summary_text"})
_HEARTBEAT_TAG = re.compile(
    r"<(thinking|thinking_delta|signature|redacted_thinking)>.*?</\1>", re.DOTALL)
_HEARTBEAT_JSON_HEAD = re.compile(
    r'\{\s*"type"\s*:\s*"(?:' + "|".join(sorted(_HEARTBEAT_TYPES)) + r')"')
_SSE_DATA = re.compile(r"^[ \t]*data:[ \t]*(\{.*)$", re.MULTILINE)


def strip_thinking_heartbeats(text: str) -> str:
    """The answer text minus provider summarized-thinking heartbeats.

    Three recorded shapes are removed: tagged sections (``<thinking>...</thinking>``),
    SSE ``data:`` lines whose JSON names a heartbeat block type, and embedded JSON
    objects of a heartbeat type. Text that only *looks* like a heartbeat but does not
    parse is left alone — a block we cannot prove is provider scaffolding is kept.
    """
    text = _HEARTBEAT_TAG.sub("", text)

    def _sse(match: re.Match) -> str:
        try:
            obj = json.loads(match.group(1))
        except ValueError:
            return match.group(0)
        inner = obj.get("delta", {}) if isinstance(obj, dict) else {}
        heartbeat = (isinstance(obj, dict) and isinstance(inner, dict)
                     and (obj.get("type") in _HEARTBEAT_TYPES or inner.get("type") in _HEARTBEAT_TYPES))
        return "" if heartbeat else match.group(0)

    text = _SSE_DATA.sub(_sse, text)
    decoder, out, pos = json.JSONDecoder(), [], 0
    while True:
        m = _HEARTBEAT_JSON_HEAD.search(text, pos)
        if m is None:
            out.append(text[pos:])
            break
        try:
            obj, end = decoder.raw_decode(text, m.start())
        except ValueError:
            obj, end = None, m.end()
        if isinstance(obj, dict) and obj.get("type") in _HEARTBEAT_TYPES:
            out.append(text[pos:m.start()])
            pos = end
        else:
            out.append(text[pos:m.end()])
            pos = m.end()
    return "".join(out)


class Refused(ValueError):
    """There is nothing to write, or no safe place to write it."""


def messages_of(row: Mapping[str, Any]) -> list[Any] | None:
    """The conversation as recorded, or None. A missing prompt is never made up."""
    if isinstance(row.get("messages"), list):
        return row["messages"]
    # In an attempt row ``source`` is the answer. Elsewhere it often names a data set.
    answer = row.get("source") if "verdict" in row else row.get("response")
    if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
        return None
    return [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": answer or ""}]


def kind_of(row: Mapping[str, Any], messages: Sequence[Any]) -> str:
    """``kernel`` for anything that looks like kernel work. A label that the row already has does not count."""
    text = "\n".join(hygiene._leaves(messages))
    return KERNEL if any(row.get(key) for key in KERNEL_FIELDS) or KERNEL_TEXT.search(text) else GENERAL


def answer_problem(answer: str) -> str | None:
    if answer.rfind("<think>") > answer.rfind("</think>"):
        return "the think block is not closed"
    data = strip_thinking_heartbeats(answer).encode()
    if len(data) >= LOOP_CHARS and len(zlib.compress(data, 9)) < LOOP_RATIO * len(data):
        return "the answer repeats itself"
    return None


def trace_problem(row: Mapping[str, Any], base_model: str) -> str | None:
    """Why this trace is not good enough to train on, or None."""
    meta = row["meta"] if isinstance(row.get("meta"), dict) else {}
    if row.get("error") or meta.get("error"):
        return "the request failed"
    model = row.get("model") or row.get("proposer_model")
    if not model:
        return "model not recorded"
    if model != base_model:
        return "written by another model"
    if row.get("split", "train") != "train" or row.get("disjoint_from_optbench_v1") is False:
        return "not a training split"
    messages = messages_of(row)
    if messages is None:
        return "prompt not recorded"
    if g5.episode_problem(messages) or not all(isinstance(m["content"], str) for m in messages):
        return "not a chat that ends with an answer"
    finish = row.get("finish_reason") or meta.get("finish_reason")
    if finish != "stop":
        return f"stopped by {finish}" if finish else "finish reason not recorded"
    if meta.get("used_reasoning_fallback"):
        return "the answer was taken from the reasoning"
    if problem := answer_problem(messages[-1]["content"]):
        return problem
    kernel = kind_of(row, messages) == KERNEL
    if row.get("verdict", None if kernel else "pass") != "pass":
        return "did not pass a verifier"
    if kernel:
        # Plain PyTorch cannot beat a compiled baseline, but a replay row only claims to be correct.
        found = {f["kind"] for f in integrity.check_candidate(dict(row))["findings"]} - {"eager_wrapper"}
        if found:
            return f"integrity: {', '.join(sorted(found))}"
    if privacy.scan_text("\n".join(hygiene._leaves(messages))):
        return "private data"
    return None


def replay_row(row: Mapping[str, Any], base_model: str) -> dict[str, Any]:
    """The labeled row of a trace that ``trace_problem`` passed."""
    messages = messages_of(row)
    return {"messages": messages, "replay": True, "replay_source": template.GENERAL_REPLAY_SOURCE,
            "replay_kind": kind_of(row, messages), "model": base_model,
            **{key: row[key] for key in KEEP if isinstance(row.get(key), (str, int))}}


def _jsonl(rows: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(row) + "\n" for row in rows)


def screen(rows: Sequence[dict[str, Any]], kind: str) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Drop duplicates and benchmark text, with the benchmarks that the recipe gate uses.

    General rows also lose near duplicates, as they would in the gate. Kernel prompts share a long contract, so
    that check would drop most of the correct kernels for looking alike.
    """
    benches = {"optbench-v5": hygiene.bench_v5(), "optbench-v5h": hygiene.bench_v5h(),
               "optbench-apple-heldout": hygiene.bench_apple_heldout()}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rows.jsonl"
        path.write_text(_jsonl(rows))
        checked = hygiene.run_hygiene([path], benches, near_dedup=kind == GENERAL)
    return checked["clean"], Counter(q["reason"] for q in checked["quarantine"])


def curate(traces: Sequence[Path], base_model: str, out: Path) -> dict[str, Any]:
    """Write ``<kind>.jsonl`` for each kind that has rows, and ``report.json``. Write nothing on a refusal."""
    if out.exists():
        raise Refused(f"{out} exists already")
    dropped: Counter[str] = Counter()
    models: Counter[str] = Counter()
    kept: dict[str, list[dict[str, Any]]] = {kind: [] for kind in KINDS}
    inputs, read = {}, 0
    for path in traces:
        data = path.read_bytes()
        inputs[str(path)] = hashlib.sha256(data).hexdigest()
        for line in data.split(b"\n"):
            if not line.strip():
                continue
            read += 1
            try:
                row = json.loads(line)
            except ValueError:  # a log that is still being written can end in half a line
                row = None
            if not isinstance(row, dict):
                dropped["not a JSON object"] += 1
                continue
            models[str(row.get("model") or row.get("proposer_model"))] += 1
            problem = trace_problem(row, base_model)
            if problem:
                dropped[problem] += 1
            else:
                labeled = replay_row(row, base_model)
                kept[labeled["replay_kind"]].append(labeled)
    for kind in KINDS:
        kept[kind], lost = screen(kept[kind], kind)
        dropped.update({f"{kind}: {reason}": count for reason, count in lost.items()})
    report = {"schema": SCHEMA, "base_model": base_model, "read": read,
              "kept": {kind: {"rows": len(rows), "distinct_prompts": len({_jsonl(r["messages"][:-1]) for r in rows})}
                       for kind, rows in kept.items()},
              "dropped": dict(dropped.most_common()), "models": dict(models.most_common()), "inputs": inputs}
    if not any(kept.values()):
        raise Refused(f"no usable rows. Dropped: {report['dropped']}. Models: {report['models']}")
    files = {f"{kind}.jsonl": _jsonl(rows).encode() for kind, rows in kept.items() if rows}
    report["files"] = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=out.parent))
    try:
        for name, data in files.items():
            (work / name).write_bytes(data)
        (work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        os.chmod(work, 0o755)  # mkdtemp makes it private
        os.rename(work, out)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Raw model traces -> labeled general and kernel replay rows")
    ap.add_argument("--traces", type=Path, nargs="+", required=True, help="JSONL: RSI-3 attempts or prompt/response logs")
    ap.add_argument("--base-model", required=True, help="the model to be trained, exactly as the traces name it")
    ap.add_argument("--out", type=Path, required=True, help="new directory")
    args = ap.parse_args(argv)
    try:
        report = curate(args.traces, args.base_model, args.out)
    except (OSError, ValueError) as error:
        print(json.dumps({"refused": str(error)}))
        return REFUSE
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
