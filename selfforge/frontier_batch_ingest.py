"""Offline Anthropic Messages and OpenAI Batch results -> SelfForge chat and answer-only SFT.

Join the original requests by custom_id, never by position. Verification is structural,
privacy, holdout and syntax screening, not execution or a sparse-logit rollout receipt.

    python -m selfforge.frontier_batch_ingest wave1_results.jsonl \\
        --requests wave1_requests.jsonl --out-dir runs/wave1

Use text-only requests with unique IDs across files. Only end_turn, stop or
completed assistant replies qualify. Python and JSON fences must parse;
unknown fences are rejected. Plain prose needs no code. Exact input, line
and dataset hashes are in manifest.json. sft.jsonl keeps chat messages;
distill-sft-35b.jsonl and distill-sft-12b.jsonl contain rendered examples
(12B omits chats with a system turn). Exit 44 publishes nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import unicodedata
import warnings
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import dataset_rlvr_hygiene_gate as gate
from scripts import gen8_dataset_hygiene as hygiene
from scripts.prepare_corpus import norm_text
from selfforge import distill_export
from selfforge.reverse_query import check_public

SCHEMA = "selfforge-frontier-batch-ingest/1"
REFUSE = 44


class _Drop(ValueError):
    """Only fixed reason codes may reach the rejection histogram."""


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _line(row):
    return (json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def _read(path, hashes):
    data = path.read_bytes()
    hashes.append(_sha(data))
    if not data.strip():
        raise ValueError("empty input")
    return data


def _rows(data):
    for number, raw in enumerate(io.BytesIO(data), 1):
        if not raw.strip():
            continue
        try:
            row = gate._parse_row("batch", number, raw.decode("utf-8"))
        except ValueError:
            row = None
        yield row, _sha(raw)


def _key(row):
    key = row.get("custom_id")
    if not isinstance(key, str) or not key.strip():
        raise _Drop("invalid_id")
    return key


def _requests(paths, hashes):
    index = {}
    for path in paths:
        for row, digest in _rows(_read(path, hashes)):
            if row is None or _key(row) in index:
                raise ValueError("invalid request file or ambiguous custom_id")
            index[row["custom_id"]] = row, digest
    return index


def _blocks(parts, allowed, ignore=()):
    if not isinstance(parts, list):
        raise _Drop("invalid_content")
    texts = []
    for part in parts:
        if not isinstance(part, dict):
            raise _Drop("invalid_content")
        if part.get("type") in ignore:
            continue
        if part.get("type") not in allowed or not isinstance(part.get("text"), str):
            raise _Drop("invalid_content")
        texts.append(part["text"])
    return "".join(texts)


def _assistant(message):
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise _Drop("invalid_response")
    if any(message.get(k) is not None for k in ("refusal", "tool_calls", "function_call", "audio")):
        raise _Drop("invalid_response")
    return message.get("content")


def _output(items):
    if isinstance(items, list) and all(isinstance(m, dict) for m in items):
        match [m for m in items if m.get("type") != "reasoning"]:
            case [{"type": "message", "status": "completed"} as message]:
                return _blocks(_assistant(message), ("output_text",))
    raise _Drop("invalid_response")


def _openai(response):
    match response:
        case {"status_code": 200, "body": dict() as body}:
            if body.get("error") is not None or body.get("status", "completed") != "completed":
                raise _Drop("provider_error")
            match body:
                case {"choices": [{"finish_reason": "stop", "message": message}]} if "output" not in body:
                    return "chat", _assistant(message)
                case {"status": "completed", "output": items} if "choices" not in body:
                    if body.get("incomplete_details") is None:
                        return "responses", _output(items)
            raise _Drop("invalid_response")
    raise _Drop("provider_error")


def _answer(row):
    if row.get("error") is not None or ("result" in row) == ("response" in row):
        raise _Drop("provider_error")
    if "response" in row:
        return _openai(row["response"])
    match row["result"]:
        case {"type": "succeeded", "message": {"stop_reason": "end_turn"} as message} as result:
            if result.get("error") is None:
                return "anthropic", _blocks(_assistant(message), ("text",), ("thinking", "redacted_thinking"))
    raise _Drop("provider_error")


def _body(request, api):
    envelopes = request.keys() & {"params", "body"}
    if not envelopes:
        return request
    field = "params" if api == "anthropic" else "body"
    if envelopes != {field} or not isinstance(request[field], dict):
        raise _Drop("invalid_request")
    endpoint = {"chat": "/v1/chat/completions", "responses": "/v1/responses", "anthropic": "/v1/messages"}[api]
    if request.get("url", endpoint) != endpoint or request.get("method", "POST") != "POST":
        raise _Drop("invalid_request")
    if ("input" if api == "responses" else "messages") not in request[field]:
        raise _Drop("invalid_request")
    return request[field]


def _turns(request, api):
    body = _body(request, api)
    fields = body.keys() & {"input", "messages", "prompt"}
    if len(fields) != 1 or body.get("previous_response_id") is not None:
        raise _Drop("invalid_request")
    field = fields.pop()
    turns = body[field]
    if field != "messages" and isinstance(turns, str):
        turns = [{"role": "user", "content": turns}]
    if not isinstance(turns, list) or not turns:
        raise _Drop("invalid_request")
    system = body.get("instructions" if api == "responses" else "system")
    if system is not None:
        turns = [{"role": "system", "content": system}, *turns]
    return turns


_UNSAFE = re.compile(
    r"<\||\|>|</?(?:think(?:ing)?|analysis|reasoning|redacted_thinking|signature|bos|eos|s)\b|"
    r"\[/?INST\]|-----BEGIN [A-Z ]*PRIVATE KEY|\bsk-(?:ant-|proj-)[\w-]+|\bbearer\s+\S|"
    r'''(?<![a-z0-9])(?:api[_-]?key|secret(?:_access_key)?|password|token|authorization)["']?\s*[:=]\s*\S''', re.I)


def _public(text):
    if not isinstance(text, str) or not text.strip():
        raise _Drop("invalid_content")
    try:
        for doc in hygiene.code.documents(text):
            visible = unicodedata.normalize("NFKC", doc)
            if _UNSAFE.search(visible) or any(unicodedata.category(c) in ("Cc", "Cf", "Cs")
                                              and c not in "\t\r\n" for c in visible):
                raise _Drop("unsafe_text")
            check_public(visible)
    except (ValueError, RecursionError):
        raise _Drop("unsafe_text") from None
    return text


def _prompt_message(turn):
    if not isinstance(turn, dict) or turn.get("tool_calls") or turn.get("function_call"):
        raise _Drop("invalid_request")
    content = turn.get("content")
    if isinstance(content, list):
        content = _blocks(content, ("text", "input_text"))
    return {"role": turn.get("role"), "content": _public(content)}


def _messages(request, api, answer):
    messages = []
    expected = "user"
    for turn in _turns(request, api):
        message = _prompt_message(turn)
        role = message["role"]
        if role == expected:
            expected = "assistant" if role == "user" else "user"
        elif messages or role != "system":
            raise _Drop("invalid_request")
        messages.append(message)
    if expected != "assistant":
        raise _Drop("invalid_request")
    messages.append({"role": "assistant", "content": _public(answer)})
    return messages


def _render(messages, source, families):
    sft = _line({"messages": messages})
    source["sft_sha256"] = _sha(sft)
    trace = {"messages": messages[:-1], "response": messages[-1]["content"],
             "teacher": {"model": source["provider"]}, "trace_id": source["result_sha256"],
             "trace_sha256": source["sft_sha256"]}
    yield "sft.jsonl", sft
    for family, config in families.items():
        if family == "SelfForge-12B" and messages[0]["role"] == "system":
            continue  # Gemma cannot render system instructions; never silently remove one.
        name = f"distill-sft-{distill_export._family_slug(family)}.jsonl"
        yield name, _line(distill_export.export_row(trace, family, config))


def _holdout_docs(row):
    if "messages" in row:
        messages = row["messages"]
        if not isinstance(messages, list) or not messages:
            raise ValueError("invalid holdout messages")
        for message in messages:
            match message:
                case {"content": str() as text}:
                    yield text
                case _:
                    raise ValueError("invalid holdout message")
    for field in row.keys() & {*hygiene._TEXT_KEYS, "question", "input"}:
        if not isinstance(row[field], str):
            raise ValueError("invalid holdout field")
        yield row[field]


def _holdout(path, hashes):
    data = _read(path, hashes)
    ids, docs = set(), []
    if path.suffix == ".txt":
        docs.append(data.decode())
    else:
        for row, _ in _rows(data):
            if not row:
                raise ValueError("invalid holdout")
            row_ids = set(hygiene.row_ids(row))
            if "custom_id" in row:
                row_ids.add(_key(row).strip().lower())
            parts = list(_holdout_docs(row))
            if not (row_ids or parts) or not all(part.strip() for part in parts):
                raise ValueError("empty holdout row")
            ids.update(row_ids)
            docs.extend(parts)
    return hygiene._benchmark(ids, [unicodedata.normalize("NFKC", d) for d in docs], hygiene.DEFAULT_NGRAM)


def _screen(messages, request, result, benches, seen):
    if any(split != "train" for row in (request, result) for split in gate._values(row, "split")):
        raise _Drop("contamination")
    ids = hygiene.row_ids(request) | hygiene.row_ids(result)
    probe = {"messages": messages, "task_id": result["custom_id"], "ids": [{"id": k} for k in sorted(ids)]}
    if hygiene.contamination_hits(probe, benches):
        raise _Drop("contamination")
    key = tuple((m["role"], norm_text(unicodedata.normalize("NFKC", m["content"]))) for m in messages)
    if key in seen:
        raise _Drop("duplicate")
    seen.add(key)


_PYTHON = re.compile(r"(?m)^[ \t]*(?:(?:async\s+def|def|class|import|from\s+\S+\s+import)\s+"
                     r"|print\(|[a-zA-Z_]\w*\s*=(?!=))")
_FENCE = re.compile(r"(?m)^[ \t]*(`{3,}|~{3,})([^\n]*)$")


def _snippets(answer):
    fences = list(_FENCE.finditer(answer))
    if len(fences) % 2:
        raise _Drop("syntax")
    if not fences and _PYTHON.search(answer):
        yield "python", answer
    for start, end in zip(fences[::2], fences[1::2]):
        if start[1] != end[1] or end[2].strip():
            raise _Drop("syntax")
        yield start[2].strip().lower(), answer[start.end():end.start()]


def _syntax(answer):
    checks = []
    try:
        for lang, code in _snippets(answer):
            if not code.strip():
                raise _Drop("syntax")
            if lang in ("", "python", "python3", "py"):
                compile(code, "<batch>", "exec", dont_inherit=True)
                checks.append("python")
            elif lang == "json":
                json.loads(code, object_pairs_hook=gate._strict_object, parse_constant=gate._finite_float,
                           parse_float=gate._finite_float)
                checks.append("json")
            else:
                raise _Drop("syntax")
    except (SyntaxError, ValueError, OverflowError, RecursionError):
        raise _Drop("syntax") from None
    return checks


def _candidate(result, index, digest, benches, seen):
    if result is None:
        raise _Drop("invalid_json")
    key = _key(result)
    if key not in index:
        raise _Drop("missing_request")
    if index[key] is None:
        raise _Drop("duplicate_id")
    request, request_digest = index[key]
    api, answer = _answer(result)
    messages = _messages(request, api, answer)
    # The Python parser can issue warnings including source text, even without execution.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        checks = [lang for m in messages if m["role"] == "assistant" for lang in _syntax(m["content"])]
        _screen(messages, request, result, benches, seen)
    index[key] = None  # Consume the join only after the first passing result.
    return messages, {"provider": "anthropic" if api == "anthropic" else "openai", "syntax": checks,
                      "request_sha256": request_digest, "result_sha256": digest}


def _publish(out_dir, files, report):
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent) as temp:
        staging = Path(temp)
        for name, lines in files.items():
            data = b"".join(lines)
            (staging / name).write_bytes(data)
            report["files"][name] = {"rows": len(lines), "sha256": _sha(data)}
        (staging / "manifest.json").write_bytes(_line(report))
        staging.rename(out_dir)


def ingest(results: Sequence[Path], requests: Sequence[Path], out_dir: Path, *,
           holdouts: Sequence[Path] = ()) -> dict:
    """Publish a new directory atomically. Digests cover exact bytes including line endings."""
    if out_dir.exists():
        raise ValueError("output already exists")
    inputs = {"requests": [], "results": [], "holdouts": []}
    index = _requests(requests, inputs["requests"])
    benches = hygiene.heldout_benches().copy()
    for i, path in enumerate(holdouts):
        benches[f"holdout-{i}"] = _holdout(path, inputs["holdouts"])
    families = distill_export._families()
    seen, kept = set(), []
    rejected = Counter()
    files = defaultdict(list)
    for path in results:
        for result, digest in _rows(_read(path, inputs["results"])):
            try:
                messages, source = _candidate(result, index, digest, benches, seen)
            except _Drop as exc:
                rejected[str(exc)] += 1
                continue
            for name, line in _render(messages, source, families):
                files[name].append(line)
            kept.append(source)
    report = {"schema": SCHEMA, "ok": bool(kept), "inputs": inputs, "files": {}, "rows": kept,
              "read": len(kept) + rejected.total(), "accepted": len(kept), "rejected": dict(rejected),
              "benches": {name: bench["grams_sha256"] for name, bench in benches.items()}}
    if kept:
        _publish(out_dir, files, report)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", type=Path, help="Anthropic or OpenAI result JSONL")
    parser.add_argument("--requests", required=True, action="append", type=Path,
                        help="original request JSONL or custom_id + prompt rows (repeatable; IDs must be unique)")
    parser.add_argument("--holdout", action="append", type=Path, default=[],
                        help="additional JSONL or .txt benchmark (repeatable; both OptBench holdouts always on)")
    parser.add_argument("--out-dir", required=True, type=Path, help="new directory for datasets and manifest.json")
    args = parser.parse_args(argv)
    try:
        report = ingest(args.results, args.requests, args.out_dir, holdouts=args.holdout)
    except (OSError, ValueError, RecursionError):
        print(json.dumps({"schema": SCHEMA, "ok": False, "error": "invalid input or output unavailable"}))
        return REFUSE
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, sort_keys=True))
    return 0 if report["ok"] else REFUSE


if __name__ == "__main__":
    raise SystemExit(main())
