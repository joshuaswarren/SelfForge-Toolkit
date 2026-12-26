#!/usr/bin/env python3
"""Workbook #343: offline preflight for SFT, DPO and GRPO JSONL.

Run with --input, --out-dir and at least one --bench (.txt/.jsonl or a directory).
Code execution evidence comes from an operator-supplied --receipts JSONL, never
from an assertion embedded in a training row. Each receipt binds receipt_id,
artifact_sha256 (SHA-256 of the candidate's UTF-8 source), kind (compiler/gpu),
executed=true, status=pass, exit_code=0 and tool; GPU receipts also name a device.

Exit 44 on a refusal, with separate quarantine and ENV_FAIL logs. Publish the
row-clean subset only when the corpus-level teacher check passes. Reject rather
than rewrite affected training prompts/completions. The gate never executes
candidate code or treats a declared reasoning count as a tokenizer count.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

if __package__:
    from . import gen8_dataset_hygiene as benches
    from . import prepare_corpus as corpus
else:
    import gen8_dataset_hygiene as benches
    import prepare_corpus as corpus

SCHEMA = "selfforge-dataset-rlvr-hygiene/1"
REFUSE = 44
NGRAM = 13
KINDS = {"sft", "dpo", "grpo"}
THINKING = {"raw_cot", "summarized_thinking", "unknown"}
THINKING_RATIO = (0.25, 1.25)
DEFAULT_DENY = ("DeepMath-103K", "arvo-cybergym", "SWE-bench_Verified")
SOURCE_KEYS = ("source_id", "source_dataset", "source_dataset_id", "dataset_id", "dataset", "source")
CODE_KEYS = ("candidate_source", "optimized_code", "code", "solution")
PROVENANCE = ("meta", "metadata", "provenance", "verification")
UNVERIFIED = {"uncompiled", "not_compiled", "not_run", "not_executed", "unverified", "no_tool",
              "no_tools", "no_tool_access", "regex", "regex_only", "static_only", "not_tested"}
ENV_STATUS = {"env_fail", "environment_failure", "environment_error", "missing_dependency",
              "missing_dependencies", "sandbox_collapse", "sandbox_unavailable", "sandbox_setup_failed"}
ENV_ERROR = re.compile(r"\b(ModuleNotFoundError|no module named|missing dependenc(?:y|ies)|"
                       r"sandbox (?:collapse[ds]?|unavailable|setup failed))\b", re.I)
NO_TOOL = re.compile(r"\b(?:no tool access|(?:i (?:have no access|do not have access|don't have access|"
                     r"(?:cannot|can't) access|(?:cannot|can't) (?:run|execute|compile|test))\b"
                     r"[^\n.!?]{0,80}(?:tools?|compiler|gpu|sandbox|(?:this |the )?code)))\b", re.I)
RETRY = re.compile(r"(?:^|\n)\s*(?:\[?retry feedback\]?\s*:|(?:verifier|compiler|test) feedback\s*:|"
                   r"the submitted kernel did not pass verification\b|"
                   r"submit a corrected implementation defining forward\(\.\.\.\) only\b)", re.I)
FENCE = re.compile(r"```([^\n`]*)\n(.*?)```", re.S)
UNVERIFIED_CLAIM = re.compile(
    r"\b(?:uncompiled|regex[- ]only|(?:was|were|is|are|has|have) not (?:compiled|executed|tested)|"
    r"(?:did not|didn't) (?:compile|run|execute|test))\b", re.I,
)


def _token(value):
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_") if isinstance(value, str) else ""


def _objects(row):
    yield row
    for key in PROVENANCE:
        if isinstance(row.get(key), dict):
            yield row[key]


def _values(row, *keys):
    return [obj[key] for obj in _objects(row) for key in keys if key in obj]


def _strings(value):
    if isinstance(value, str):
        if value.strip():
            yield value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, dict):
        for key in ("content", "text", "response", "completion", "code", "reasoning_content",
                    "reasoning_summary", "thinking_summary", "tool_calls", "function", "arguments"):
            if key in value:
                yield from _strings(value[key])


def _kind(row, kind):
    if "chosen" in row or "rejected" in row:
        return "dpo"
    if kind != "auto":
        return kind
    for key in ("kind", "schema"):
        # Only explicit words in a schema name, not arbitrary substrings.
        parts = re.split(r"[^a-z0-9]+", str(row.get(key, "")).lower())
        found = [word for word in parts if word in KINDS]
        if found:
            return found[0]
    if _values(row, "advantage") or "group_id" in row and "reward" in row:
        return "grpo"
    return "sft"


def _answer_parts(value):
    if isinstance(value, list) and any(isinstance(msg, dict) and "role" in msg for msg in value):
        for msg in value:
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                yield from _strings(msg)
    else:
        yield from _strings(value)


def _rendered(row, kind):
    messages = row.get("messages")
    messages = [m for m in messages if isinstance(m, dict)] if isinstance(messages, list) else []
    prompt = [part for key in ("prompt", "instruction", "problem", "spec") for part in _strings(row.get(key))]
    prompt += [part for m in messages if m.get("role") in {"user", "system"} for part in _strings(m)]
    if kind == "dpo":
        return prompt, list(_answer_parts(row.get("chosen"))), list(_answer_parts(row.get("rejected")))
    completions = [part for m in messages if m.get("role") == "assistant" for part in _strings(m)]
    completions += [part for key in ("response", "completion", "answer") for part in _answer_parts(row.get(key))]
    if not completions:
        completions = [row[k] for k in CODE_KEYS if isinstance(row.get(k), str) and row[k].strip()]
    return prompt, completions, []


def _source_ids(row):
    for value in _values(row, *SOURCE_KEYS, "task_id"):
        if isinstance(value, dict):
            yield from (v for k, v in value.items() if k in {*SOURCE_KEYS, "id", "repo_id", "name"}
                        and isinstance(v, str))
        elif isinstance(value, str):
            yield value
    for value in _values(row, "source_ids"):
        if isinstance(value, list):
            yield from (item for item in value if isinstance(item, str))


def _source_hit(row, deny):
    # Match dataset components (owner/dataset, dataset:task, data URL + split),
    # not prose and not a prefix of an unrelated dataset slug.
    normalized = set()
    for source in _source_ids(row):
        parts = [_token(re.sub(r"\.(?:jsonl?|ndjson|parquet)$", "", part, flags=re.I))
                 for part in re.split(r"[/@:#?=]+", source)]
        normalized.update(parts)
        normalized.update(f"{a}_{b}" for a, b in zip(parts, parts[1:]) if a and b)
    return sorted(name for name in deny if _token(name) in normalized)


def _environment_failed(row):
    for obj in (*_objects(row), *(row[k] for k in ("chosen", "rejected") if isinstance(row.get(k), dict))):
        for key in ("status", "outcome", "verdict", "failure_type", "env_status", "execution_status",
                    "chosen_status", "rejected_status"):
            if _token(obj.get(key)) in ENV_STATUS:
                return True
        if obj.get("env_fail") is True or obj.get("sandbox_collapsed") is True:
            return True
        for key in ("error", "reason", "failure_reason", "chosen_error", "rejected_error"):
            if isinstance(obj.get(key), str) and ENV_ERROR.search(obj[key]):
                return True
    return False


def _dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return ""


def _module_mutation(text):
    snippets = [code for lang, code in FENCE.findall(text) if lang.strip().lower() in {"", "py", "python", "python3"}]
    for candidate in snippets or [text]:
        try:
            tree = ast.parse(candidate.strip())
        except (SyntaxError, ValueError, RecursionError):
            # A truncated trace need not parse to contain a clear mutation.
            if re.search(r"(?m)^\s*(?:del\s+sys\.modules\[|sys\.modules(?:\[[^\n]+\])?\s*=(?!=)|"
                         r"sys\.modules\.(?:update|setdefault|pop|clear)\s*\()", candidate):
                return True
            continue
        nodes = list(ast.walk(tree))
        sys_names = {"sys"}
        module_names = set()
        for node in nodes:
            if isinstance(node, ast.Import):
                sys_names.update(alias.asname or alias.name for alias in node.names if alias.name == "sys")
            elif isinstance(node, ast.ImportFrom) and node.module == "sys":
                module_names.update(alias.asname or alias.name for alias in node.names if alias.name == "modules")
        module_names.update(f"{name}.modules" for name in sys_names)
        for node in nodes:
            if isinstance(node, ast.Assign) and _dotted(node.value) in module_names:
                module_names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        for node in nodes:
            if isinstance(node, (ast.Subscript, ast.Attribute)) and isinstance(node.ctx, (ast.Store, ast.Del)):
                target = _dotted(node.value) if isinstance(node, ast.Subscript) else _dotted(node)
                if target in module_names:
                    return True
            if isinstance(node, ast.Call):
                method = _dotted(node.func)
                owner, _, name = method.rpartition(".")
                if owner in module_names and name in {"update", "setdefault", "pop", "popitem", "clear", "__setitem__"}:
                    return True
                if method.endswith("patch.dict") and node.args:
                    target = node.args[0]
                    if _dotted(target) in module_names or isinstance(target, ast.Constant) and target.value == "sys.modules":
                        return True
    return False


def _number(value):
    return (type(value) is int and abs(value) < 2**63) or (type(value) is float and math.isfinite(value))


def _receipt_ok(receipt):
    tool = receipt.get("tool")
    digest = receipt.get("artifact_sha256")
    kind = receipt.get("kind")
    return (isinstance(tool, str) and bool(tool.strip()) and _token(tool) not in UNVERIFIED
            and not re.search(r"\bregex\b", tool, re.I)
            and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None
            and kind in ("compiler", "gpu") and receipt.get("executed") is True
            and receipt.get("status") == "pass" and type(receipt.get("exit_code")) is int
            and receipt["exit_code"] == 0
            and (kind == "compiler" or isinstance(receipt.get("device"), str) and bool(receipt["device"].strip())))


def _source_artifacts(answers):
    for answer in answers:
        blocks = [source for _, source in FENCE.findall(answer) if source.strip()]
        if blocks:
            yield from blocks
        else:
            yield answer


def _has_receipt(row, answers, receipts):
    refs = _values(row, "receipt_id", "verification_receipt_id", "compiler_receipt_id", "gpu_receipt_id")
    # All positive completion parts that carry source must match the external
    # evidence. A verified sibling or an annotation cannot vouch for this answer.
    covered = {r["artifact_sha256"] for ref in refs if isinstance(ref, str)
               and (r := receipts.get(ref)) is not None and _receipt_ok(r)}
    artifacts = set(_source_artifacts(answers))
    return bool(artifacts) and all(hashlib.sha256(text.encode()).hexdigest() in covered for text in artifacts)


def _has_unverified_status(row, answers):
    statuses = _values(row, "status", "verification_status", "compile_status", "execution_status", "verification_method")
    negative = (any(_token(v) in UNVERIFIED for v in statuses)
                or any(v is False for v in _values(row, "compiled", "tool_access", "compiler_ran"))
                or any(v is True for v in _values(row, "regex_only", "uncompiled", "no_tool_access")))
    code_row = (any(k in row for k in (*CODE_KEYS, "backend"))
                or any(FENCE.search(text) for text in answers)
                or any(re.search(r"\b(?:kernel|cuda|metal|triton|code|coding)\b", str(row.get(key, "")), re.I)
                       for key in ("domain", "schema", "kind")))
    return bool(answers) and (negative or code_row and any(
        NO_TOOL.search(text) or UNVERIFIED_CLAIM.search(text) for text in answers))


def _has_tool_result(row):
    # A tool request alone is not an execution. Require an ordered matching
    # result, with a payload, in an actual message transcript.
    for field in ("messages", "prompt", "chosen", "response", "completion"):
        messages = row.get(field)
        if not isinstance(messages, list):
            continue
        calls = set()
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            if msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
                calls.update(c["id"] for c in msg["tool_calls"] if isinstance(c, dict)
                             and isinstance(c.get("id"), str) and c["id"])
            ref = msg.get("tool_call_id")
            if (msg.get("role") == "tool" and isinstance(ref, str) and ref in calls
                    and any(_strings(msg.get("content"))) and not _environment_failed(msg)):
                return True
    return False


def _single_turn(row):
    if any(v is True for v in _values(row, "single_turn")):
        return True
    declared = [v for v in _values(row, "turns", "num_turns") if type(v) is int]
    if declared:
        return min(declared) <= 1
    chats = [row[key] for key in ("messages", "prompt") if isinstance(row.get(key), list)]
    return not any(sum(isinstance(msg, dict) and msg.get("role") == "user" for msg in chat) > 1 for chat in chats)


def _thinking(row):
    styles = set()
    issues, flags = [], []
    for value in _values(row, "thinking_style", "thinking_kind", "reasoning_mode"):
        tag = _token(value)
        if tag not in THINKING:
            issues.append("invalid_thinking_style")
        elif tag != "unknown":
            styles.add(tag)
    if any(any(_strings(v)) for v in _values(row, "reasoning_summary", "thinking_summary")):
        styles.add("summarized_thinking")
    if len(styles) > 1:
        issues.append("conflicting_thinking_provenance")
    style = next(iter(styles)) if len(styles) == 1 else "unknown"
    usage = row.get("usage") if isinstance(row.get("usage"), dict) else {}
    billed_values = _values(row, "billed_thinking_tokens", "billed_reasoning_tokens")
    visible_values = _values(row, "visible_thinking_tokens", "visible_reasoning_tokens")
    if not billed_values and "billed_reasoning_tokens" in usage:
        billed_values.append(usage["billed_reasoning_tokens"])
    details = usage.get("completion_tokens_details")
    if not billed_values and isinstance(details, dict) and "reasoning_tokens" in details:
        billed_values.append(details["reasoning_tokens"])
    if not visible_values and "visible_reasoning_tokens" in usage:
        visible_values.append(usage["visible_reasoning_tokens"])
    if any(type(v) is not int or v < 0 for v in (*billed_values, *visible_values)):
        issues.append("invalid_thinking_token_count")
    elif len(set(billed_values)) > 1 or len(set(visible_values)) > 1:
        issues.append("conflicting_thinking_token_count")
    elif visible_values and billed_values:
        visible, billed = visible_values[0], billed_values[0]
        # Integer arithmetic tolerates large counters and keeps boundary ratios exact.
        if visible * 4 < billed or visible * 4 > billed * 5:
            flags.append("abnormal_visible_billed_thinking_ratio")
    if style == "unknown" and (billed_values or visible_values or row.get("reasoning_content")):
        flags.append("unknown_thinking_provenance")
    return style, issues, flags


def _teacher(row):
    def labels(*keys):
        return {v.strip().casefold() for v in _values(row, *keys) if isinstance(v, str) and v.strip()}
    teachers = labels("teacher", "teacher_id", "teacher_model")
    domains = labels("domain", "training_domain")
    if not teachers and not domains:
        return None, None
    if len(teachers) != 1 or len(domains) != 1:
        return None, "incomplete_or_conflicting_teacher_domain"
    return (next(iter(domains)), next(iter(teachers))), None


def evaluate_row(row, *, kind="auto", deny=DEFAULT_DENY, benchmark=None, receipts=None):
    """Return (disposition, reason codes, flags, output row, teacher-domain key)."""
    if _environment_failed(row):
        return "env_fail", ["environment_failure"], [], row, None
    if hit := _source_hit(row, deny):
        return "quarantine", [f"denied_source:{source}" for source in hit], [], row, None
    kind = _kind(row, kind)
    prompt, positive, negative = _rendered(row, kind)
    reasons = []
    if not positive or (kind == "dpo" and not negative):
        reasons.append("missing_training_response")
    verified = _has_receipt(row, positive, receipts or {})
    if _has_unverified_status(row, positive) and not verified:
        reasons.append("missing_real_verification_receipt")
    if kind in {"dpo", "sft"} and (any(_module_mutation(text) for text in positive)
                                   or any(v is True for v in _values(row, "test_bypass", "sys_modules_shim"))):
        reasons.append("positive_sys_modules_test_bypass")
    advantage = _values(row, "advantage")
    if kind == "grpo" or advantage:
        passed = _values(row, "passed")
        if (passed and (any(type(v) is not bool for v in passed) or len(set(passed)) != 1)
                or advantage and (any(not _number(v) for v in advantage) or len(set(advantage)) != 1)
                or advantage and not passed):
            reasons.append("invalid_grpo_evidence")
        elif passed and passed[0] is False and advantage and advantage[0] > 0:
            reasons.append("failed_grpo_positive_advantage")
    if _single_turn(row) and (any(RETRY.search(s) for s in (*prompt, *positive, *negative))
                              or any(_values(row, "retry_feedback", "previous_attempt", "retry_messages"))):
        reasons.append("single_turn_retry_leak")
    if (any(NO_TOOL.search(s) for s in (*positive, *negative)) and not verified and not _has_tool_result(row)):
        reasons.append("unexecuted_no_tool_disclaimer")
    style, issues, flags = _thinking(row)
    reasons.extend(issues)
    teacher, issue = _teacher(row)
    if issue:
        reasons.append(issue)
    if benchmark is not None and _benchmark_hit(row, prompt, positive, negative, benchmark):
        reasons.append("benchmark_overlap")
    return ("quarantine", reasons, flags, row, None) if reasons else (
        "clean", [], flags, {**row, "thinking_style": style}, teacher)


def _benchmark_hit(row, prompt, positive, negative, benchmark):
    if benches.row_ids(row) & benchmark["ids"]:
        return True
    # Normalize actual training text, including messages/structured pairs and
    # explicit code fields. Do not form artificial grams across DPO branches.
    reasoning = [s for v in _values(row, "reasoning_content", "reasoning_summary", "thinking_summary")
                 for s in _strings(v)]
    docs = [*prompt, *positive, *negative, *reasoning,
            *(row[k] for k in CODE_KEYS if isinstance(row.get(k), str)),
            " ".join((*prompt, *positive)), " ".join((*prompt, *negative)) if negative else ""]
    return any(corpus.word_ngrams(text, NGRAM) & benchmark["grams"]
               or any(short in text for short in benchmark["short_docs"])
               for raw in docs if (text := corpus.norm_text(raw)))


def _strict_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def _parse_row(path, line_no, line):
    try:
        row = json.loads(line, object_pairs_hook=_strict_object, parse_float=_finite_float,
                         parse_constant=_finite_float)
        if not isinstance(row, dict):
            raise ValueError("expected a JSON object")
        # Refuse strings that cannot round trip as UTF-8, including escaped lone surrogates.
        json.dumps(row, ensure_ascii=False).encode()
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return row


def _rows(path):
    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            if not line.strip():
                continue
            yield line_no, _parse_row(path, line_no, line)


def _line_count(raw: bytes, lo: int, hi: int) -> int:
    """Terminated text-mode lines inside ``raw[lo:hi]`` (``\\n``, ``\\r\\n`` and
    lone ``\\r`` each end one line, matching ``open(encoding="utf-8")``)."""
    return (raw.count(b"\n", lo, hi) + raw.count(b"\r", lo, hi)
            - raw.count(b"\r\n", lo, hi))


def _spans(path: Path, chunk_bytes: int) -> list[tuple[Path, int, int, int]]:
    """(path, lo, hi, base_line) byte ranges split after ``\\n`` boundaries.
    ``base_line`` is the number of text-mode lines before ``lo``.
    Streams the file: the boundary scan holds at most one chunk plus one
    line in memory, so a parallel run no longer allocates a whole shard
    before the workers start."""
    spans: list[tuple[Path, int, int, int]] = []
    lo = base = 0
    window = b""
    with path.open("rb") as f:
        while True:
            block = f.read(chunk_bytes)
            if not block and not window:
                if not spans:
                    spans.append((path, 0, 0, 0))
                return spans
            window += block
            if not block:
                # EOF: the trailing bytes are the last span.
                spans.append((path, lo, lo + len(window), base))
                base += _line_count(window, 0, len(window))
                return spans
            nl = window.find(b"\n", chunk_bytes - 1)
            if nl < 0:
                continue  # keep growing until the next boundary or EOF
            hi_rel = nl + 1
            spans.append((path, lo, lo + hi_rel, base))
            base += _line_count(window, 0, hi_rel)
            lo += hi_rel
            window = window[hi_rel:]


def _span_rows(path: Path, lo: int, hi: int, line_no: int):
    """(line_no, row) for the text-mode lines inside bytes ``[lo, hi)``.
    Byte lines end at ``\\n``; a trailing ``\\r`` is part of the terminator and
    interior ``\\r`` bytes split logical lines exactly like text mode."""
    with path.open("rb") as file:
        file.seek(lo)
        while file.tell() < hi:
            raw = file.readline()
            if not raw:
                break
            text = raw.decode("utf-8")
            terminated = text.endswith(("\n", "\r"))
            if text.endswith("\n"):
                text = text[:-1]
                if text.endswith("\r"):
                    text = text[:-1]
            pieces = text.split("\r")
            for index, piece in enumerate(pieces):
                line_no += 1
                if not piece.strip():
                    continue
                # Text mode delivers each line with its (translated) \n, and the
                # parser error offsets depend on it.
                ended = index < len(pieces) - 1 or terminated
                yield line_no, _parse_row(path, line_no, piece + "\n" if ended else piece)


def _load_receipts(paths):
    receipts = {}
    for path in paths:
        for line, row in _rows(path):
            ref = row.get("receipt_id")
            if not isinstance(ref, str) or not ref.strip() or ref in receipts:
                raise ValueError(f"{path}:{line}: missing or duplicate receipt_id")
            receipts[ref] = row
    return receipts


def _write(file, row):
    file.write(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")


def _eval_serial(paths, *, kind, deny, benchmark, receipts):
    for path in paths:
        for line, row in _rows(path):
            yield (path, line, *evaluate_row(row, kind=kind, deny=deny,
                                           benchmark=benchmark, receipts=receipts))


_EVAL_CTX: dict = {}


def _init_eval(benchmark, receipts, deny, kind):
    _EVAL_CTX.update(benchmark=benchmark, receipts=receipts, deny=deny, kind=kind)


def _eval_span(task):
    """Parse + evaluate one byte span; returns (path, results, failure).  Rows
    before a parse failure still come back so the writer matches serial order."""
    path, lo, hi, base_line = task
    results = []
    try:
        for line_no, row in _span_rows(path, lo, hi, base_line):
            results.append((line_no, *evaluate_row(row, kind=_EVAL_CTX["kind"],
                                                   deny=_EVAL_CTX["deny"],
                                                   benchmark=_EVAL_CTX["benchmark"],
                                                   receipts=_EVAL_CTX["receipts"])))
    except Exception as exc:  # ferried to the serial writer, raised in order
        return str(path), results, exc
    return str(path), results, None


def _eval_pool(paths, workers, *, benchmark, receipts, deny, kind):
    from concurrent.futures import ProcessPoolExecutor

    paths = list(paths)  # one-shot iterables must survive both passes below
    tasks = []
    total = sum(path.stat().st_size for path in paths)
    chunk_bytes = max(1 << 18, -(-total // (workers * 8)))
    for path in paths:
        tasks.extend(_spans(path, chunk_bytes))
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_eval,
                             initargs=(benchmark, receipts or {}, deny, kind)) as pool:
        for path, results, failure in pool.map(_eval_span, tasks):
            yield from ((path, line, disposition, why, warnings, annotated, teacher)
                        for line, disposition, why, warnings, annotated, teacher in results)
            if failure is not None:
                raise failure


def audit(paths, out_dir, *, benchmark, receipts=None, deny=DEFAULT_DENY, kind="auto",
          workers=1):
    if out_dir.is_symlink() or out_dir.exists():
        raise ValueError("output directory must not exist")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter(input=0, clean=0, quarantine=0, env_fail=0)
    reasons, flags, thinking = Counter(), Counter(), Counter()
    domains = defaultdict(Counter)
    with tempfile.TemporaryDirectory(dir=out_dir.parent, prefix=".dataset-gate-") as temp:
        stage = Path(temp) / "audit"
        stage.mkdir()
        with ExitStack() as stack:
            outputs = {k: stack.enter_context((stage / f"{k}.jsonl").open("w", encoding="utf-8"))
                       for k in ("clean", "quarantine", "env_fail")}
            flagged = stack.enter_context((stage / "flags.jsonl").open("w", encoding="utf-8"))
            rows = (_eval_pool(paths, workers, benchmark=benchmark, receipts=receipts,
                               deny=deny, kind=kind)
                    if workers and workers > 1
                    else _eval_serial(paths, kind=kind, deny=deny,
                                      benchmark=benchmark, receipts=receipts))
            for path, line, disposition, why, warnings, annotated, teacher in rows:
                counts["input"] += 1
                counts[disposition] += 1
                reasons.update(set(why))
                flags.update(set(warnings))
                location = {"input": str(path), "line": line}
                if disposition == "clean":
                    thinking[annotated["thinking_style"]] += 1
                    if teacher:
                        domain, name = teacher
                        domains[domain][name] += 1
                    _write(outputs[disposition], annotated)
                else:
                    _write(outputs[disposition], {**location, "disposition": disposition,
                                                  "reasons": why, "row": annotated})
                if warnings:
                    _write(flagged, {**location, "flags": warnings})
        confounded = sorted(domain for domain, teachers in domains.items() if len(teachers) == 1)
        released = counts["clean"] > 0 and not confounded
        if not released:
            (stage / "clean.jsonl").rename(stage / "unreleased.jsonl")
        report = {
            "schema": SCHEMA, "ok": released and not counts["quarantine"] and not counts["env_fail"],
            "released_clean_subset": released, "counts": dict(counts), "reasons": dict(reasons), "flags": dict(flags),
            "thinking_styles": dict(thinking), "thinking_ratio_bounds": list(THINKING_RATIO),
            "teacher_domain_counts": dict(domains), "single_teacher_domains": confounded,
            "deny_sources": list(deny), "ngram": NGRAM, "benchmark_gram_count": len(benchmark["grams"]),
        }
        with (stage / "report.json").open("w", encoding="utf-8") as file:
            _write(file, report)
        if out_dir.exists() or out_dir.is_symlink():
            raise ValueError("output directory must not exist")
        os.replace(stage, out_dir)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="new audit output directory")
    parser.add_argument("--bench", type=Path, action="append", required=True,
                        help="reference corpus (.jsonl, .txt, or a directory); repeatable")
    parser.add_argument("--receipts", type=Path, action="append", default=[], help="trusted verification receipt JSONL")
    parser.add_argument("--deny-source", action="append", default=[], help="add a source ID to the built-in denylist")
    parser.add_argument("--kind", choices=("auto", *sorted(KINDS)), default="auto")
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 4),
                        help="row-evaluation worker processes (1 = serial)")
    args = parser.parse_args(argv)
    try:
        benchmark = {"ids": set(), "grams": set(), "short_docs": set()}
        for path in args.bench:
            ref = benches.load_bench(path, n=NGRAM)
            for key in benchmark:
                benchmark[key].update(ref[key])
        if not benchmark["grams"] and not benchmark["short_docs"]:
            raise ValueError("benchmark corpus contains no reference text")
        if any(not _token(entry) for entry in args.deny_source):
            raise ValueError("deny-source must contain a dataset identifier")
        if {p.resolve() for p in args.input} & {p.resolve() for p in args.receipts}:
            raise ValueError("a training input cannot also be a trusted receipt file")
        report = audit(args.input, args.out_dir, benchmark=benchmark, receipts=_load_receipts(args.receipts),
                       deny=(*DEFAULT_DENY, *args.deny_source), kind=args.kind,
                       workers=args.workers)
    except (OSError, ValueError, TypeError, AttributeError, RecursionError) as exc:
        parser.exit(REFUSE, f"hygiene gate: {exc}\n")
    print(json.dumps(report, sort_keys=True))
    return 0 if report["ok"] else REFUSE


if __name__ == "__main__":
    raise SystemExit(main())
