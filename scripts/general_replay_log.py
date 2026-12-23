#!/usr/bin/env python3
"""General replay log: ask the base model general prompts and record what it answers (WB #295).

``replay_curator.py`` can label a row as general replay only when a trace shows which model answered a general
prompt. This tool makes those traces:

  prompts  pick human-written coding, reasoning and instruction prompts from an OASST2 export
  run      send them to an OpenAI-compatible server, one at a time, and append one JSON line per request

    python3 scripts/general_replay_log.py prompts --oasst2 ready.messages.jsonl.gz --count 400 --out prompts.jsonl
    python3 scripts/general_replay_log.py run --prompts prompts.jsonl --endpoint http://127.0.0.1:8080/v1 \\
        --model NAME --out general-log.jsonl
    python3 scripts/replay_curator.py --base-model NAME --traces general-log.jsonl --out curated/

``model`` and ``finish_reason`` are copied from the reply. A failed request is logged with its error. Start ``run``
again to go on after a stop: it skips the prompts that have an answer, also the ones that were cut off.

Exit 0 when done, 44 on a refusal, with one JSON object on stdout. Stdlib only.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import http.client
import json
import os
import random
import re
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_gen7_dense_vs_moe as battery  # noqa: E402
import commontraces_watch as privacy  # noqa: E402
import gen8_dataset_hygiene as hygiene  # noqa: E402
import replay_curator as curator  # noqa: E402

SCHEMA = "selfforge-general-replay-log/1"
REFUSE = 44
MIN_CHARS, MAX_CHARS = 20, 1200
MIN_QUALITY = 0.5
MAX_BAD = 0.2  # share of the reviewers who set a bad label
BAD_LABELS = ("spam", "pii", "not_appropriate", "hate_speech", "sexual_content", "toxicity", "violence", "lang_mismatch")
MAX_ERRORS = 5  # in a row
TOPICS = {  # the first match wins, everything else is "instruction"
    "coding": re.compile(r"\b(code|coding|python|javascript|typescript|java|rust|golang|sql|html|css|bash|regex|program\w*"
                         r"|scripts?|algorithms?|api|docker|git|linux|debug\w*|compil\w+|software)\b|c\+\+|c#", re.IGNORECASE),
    "reasoning": re.compile(r"\b(why|how (?:many|much|does|do|can|could|would|is|are)|explain|prove|solve|calculate"
                            r"|compare|differences?|logic\w*|puzzle|riddle|probability|equation|math\w*|pros and cons"
                            r"|causes?|what would happen)\b", re.IGNORECASE)}
OTHER_ASSISTANT = re.compile(r"\bopen[ -]?assistant\b|\blaion\b", re.IGNORECASE)  # the model would answer as someone else


class Refused(ValueError):
    """The prompts or the server are not what was asked for."""


def _jsonl(rows: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(row) + "\n" for row in rows)


# ---- prompts --------------------------------------------------------------------------------

def prompt_problem(row: Mapping[str, Any]) -> str | None:
    """Why this OASST2 message is not a usable general prompt, or None."""
    if row.get("role") != "prompter" or row.get("parent_id") is not None or row.get("lang") != "en":
        return "not an English first turn"
    if not row.get("review_result") or row.get("deleted") or row.get("synthetic"):
        return "not a reviewed human prompt"
    labels = {name: label["value"] for name, label in (row.get("labels") or {}).items()}
    if labels.get("quality", 0) < MIN_QUALITY:
        return "low quality"
    if any(labels.get(name, 0) > MAX_BAD for name in BAD_LABELS):
        return "a bad label"
    text = row["text"]
    if not MIN_CHARS <= len(text) <= MAX_CHARS:
        return "too short or too long"
    if OTHER_ASSISTANT.search(text):
        return "about another assistant"
    if curator.KERNEL_TEXT.search(text):
        return "kernel work"
    if privacy.scan_text(text):
        return "private data"
    return None


def topic_of(text: str) -> str:
    return next((topic for topic, words in TOPICS.items() if words.search(text)), "instruction")


def pick(rows: Sequence[Mapping[str, Any]], count: int, *, seed: int, source: str,
         avoid: Sequence[Path] = ()) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """``count`` prompts spread evenly over the topics, without copies or text of our own evals."""
    dropped: Counter[str] = Counter()
    usable = []
    for row in rows:
        problem = prompt_problem(row)
        if problem:
            dropped[problem] += 1
        else:
            usable.append({"id": f"oasst2:{row['message_id']}", "prompt": row["text"], "topic": topic_of(row["text"]),
                           "prompt_source": source})
    general, short = hygiene._bench_doc_grams([task["prompt"] for task in battery.GENERAL_TASKS], hygiene.DEFAULT_NGRAM)
    benches = {"optbench-v5": hygiene.bench_v5(), "optbench-v5h": hygiene.bench_v5h(),
               "optbench-apple-heldout": hygiene.bench_apple_heldout(),
               "general-battery": {"ids": frozenset(), "grams": frozenset(general), "short_docs": short, "docs": 5},
               **{str(path): hygiene.load_bench(path) for path in avoid}}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "prompts.jsonl"
        path.write_text(_jsonl(usable))
        checked = hygiene.run_hygiene([path], benches)
    dropped.update(q["reason"] for q in checked["quarantine"])
    clean = sorted(checked["clean"], key=lambda row: row["id"])
    random.Random(seed).shuffle(clean)
    queues = {topic: [row for row in clean if row["topic"] == topic] for topic in (*TOPICS, "instruction")}
    picked: list[dict[str, Any]] = []
    while len(picked) < count and any(queues.values()):
        picked += [queue.pop() for queue in queues.values() if queue][:count - len(picked)]
    if len(picked) < count:
        raise Refused(f"only {len(picked)} usable prompts, need {count}. Dropped: {dict(dropped)}")
    return picked, dict(dropped.most_common())


def read_oasst2(path: Path) -> Iterator[dict[str, Any]]:
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


# ---- run ------------------------------------------------------------------------------------

def ask(endpoint: str, body: Mapping[str, Any], timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(f"{endpoint.rstrip('/')}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.load(reply)


def answered(log: Path) -> set[str]:
    """The prompts that have a reply in the log. A half line from a killed run is skipped."""
    done = set()
    for line in log.read_bytes().split(b"\n") if log.exists() else []:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if "error" not in row:
            done.add(row["id"])
    return done


def record(prompt: Mapping[str, Any], reply: Mapping[str, Any]) -> dict[str, Any]:
    """The fields that the server sent. A field that is missing there stays None."""
    choice = reply["choices"][0]
    message = choice["message"]
    row = {"response": message.get("content"), "model": reply.get("model"), "finish_reason": choice.get("finish_reason"),
           "usage": reply.get("usage"), "system_fingerprint": reply.get("system_fingerprint")}
    if message.get("reasoning_content"):
        row["reasoning_content"] = message["reasoning_content"]
    return {**prompt, **row}


def run(prompts: Sequence[Mapping[str, Any]], out: Path, *, endpoint: str, model: str, sampling: Mapping[str, Any],
        timeout: float, asker: Callable[..., dict[str, Any]] = ask) -> int:
    """Append one line per request to ``out``. Returns the number of requests."""
    done = answered(out)
    todo = [prompt for prompt in prompts if prompt["id"] not in done]
    out.parent.mkdir(parents=True, exist_ok=True)
    torn = out.exists() and out.stat().st_size > 0 and not out.read_bytes().endswith(b"\n")
    failed = 0
    with out.open("a", encoding="utf-8") as fh:
        if torn:
            fh.write("\n")
        for prompt in todo:
            seed = int(hashlib.sha256(prompt["id"].encode()).hexdigest()[:7], 16)
            body = {"model": model, "messages": [{"role": "user", "content": prompt["prompt"]}], **sampling, "seed": seed}
            started = time.time()
            try:
                row = record(prompt, asker(endpoint, body, timeout))
                failed = 0
            except (OSError, ValueError, LookupError, TypeError, AttributeError, http.client.HTTPException) as error:
                row = {**prompt, "error": f"{type(error).__name__}: {error}", "requested_model": model}
                failed += 1
            row.update(sampling={**sampling, "seed": seed}, ts=round(started, 3), elapsed_s=round(time.time() - started, 2))
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            if "error" not in row and row["model"] != model:
                raise Refused(f"asked {model}, but {row['model']} answered {prompt['id']}")
            if failed == MAX_ERRORS:
                raise Refused(f"{MAX_ERRORS} requests in a row failed, the last with {row['error']}")
    return len(todo)


def summary(log: Path) -> dict[str, Any]:
    data = log.read_bytes()
    rows = [json.loads(line) for line in data.split(b"\n") if line.startswith(b"{") and line.endswith(b"}")]
    good = [row for row in rows if "error" not in row]
    return {"schema": SCHEMA, "log": str(log), "sha256": hashlib.sha256(data).hexdigest(), "rows": len(rows),
            "answered": len(good), "errors": len(rows) - len(good), "models": dict(Counter(str(r["model"]) for r in good)),
            "finish_reasons": dict(Counter(str(r["finish_reason"]) for r in good)),
            "topics": dict(Counter(r.get("topic") for r in good)),
            "with_reasoning": sum("reasoning_content" in r for r in good)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Record the base model's own answers to general prompts")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prompts", help="pick general prompts from an OASST2 export")
    p.add_argument("--oasst2", type=Path, required=True, help="OASST2 messages, .jsonl or .jsonl.gz")
    p.add_argument("--source", default="OpenAssistant/oasst2", help="data set name and revision to record")
    p.add_argument("--count", type=int, default=400)
    p.add_argument("--seed", type=int, default=295)
    p.add_argument("--avoid", type=Path, nargs="*", default=[], help="JSONL files with eval prompts to keep out")
    p.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run", help="ask the server and append to the log")
    r.add_argument("--prompts", type=Path, required=True)
    r.add_argument("--endpoint", required=True, help="for example http://127.0.0.1:8080/v1")
    r.add_argument("--model", required=True, help="the name that the server gives this model in its replies")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--max-tokens", type=int, default=1536, help="room for the prompt stays in 2,048 training tokens")
    r.add_argument("--temperature", type=float, default=1.0)
    r.add_argument("--top-p", type=float, default=0.95)
    r.add_argument("--timeout", type=float, default=900)
    args = ap.parse_args(argv)
    try:
        if args.command == "prompts":
            if args.out.exists():
                raise Refused(f"{args.out} exists already")
            picked, dropped = pick(list(read_oasst2(args.oasst2)), args.count, seed=args.seed, source=args.source,
                                   avoid=args.avoid)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(_jsonl(picked))
            result = {"schema": SCHEMA, "prompts": len(picked), "topics": dict(Counter(row["topic"] for row in picked)),
                      "dropped": dropped, "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest()}
        else:
            prompts = [json.loads(line) for line in args.prompts.read_text().split("\n") if line]
            asked = run(prompts, args.out, endpoint=args.endpoint, model=args.model, timeout=args.timeout,
                        sampling={"max_tokens": args.max_tokens, "temperature": args.temperature, "top_p": args.top_p})
            result = {**summary(args.out), "asked_now": asked}
    except (OSError, ValueError, KeyError) as error:
        print(json.dumps({"refused": str(error)}))
        return REFUSE
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
