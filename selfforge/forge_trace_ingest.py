"""Ingest verified passing `forge-trace-harvest` traces into `corpus.jsonl` and `provenance.json` (Goal G53).

Reads one or more JSONL trace files (or directories of `*.jsonl`) emitted by the
`forge-trace-harvest` job, validates each row fail-closed, screens for secrets,
private data, and held-out benchmark contamination, deduplicates by canonical
content SHA-256 against existing rows and within the batch, and atomically
appends accepted rows to `corpus.jsonl` while updating `provenance.json` in
lockstep.

    python3 scripts/forge_trace_ingest.py traces.jsonl --out-dir data/forge-corpus
    python3 scripts/forge_trace_ingest.py --verify --out-dir data/forge-corpus

Exit 0 on success, 44 on refused inputs or inconsistent/corrupt corpus state.
Stdlib plus in-repo SelfForge hygiene modules only.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts import commontraces_watch as privacy
from scripts import dataset_rlvr_hygiene_gate as gate
from scripts import gen8_dataset_hygiene as hygiene

SCHEMA = "selfforge-forge-trace-ingest/1"
CORPUS_FILENAME = "corpus.jsonl"
PROVENANCE_FILENAME = "provenance.json"
REFUSE = 44

ALLOWED_ROLES = frozenset({"system", "user", "assistant", "tool", "developer", "function"})
PASS_STATUSES = frozenset({"pass", "passed", "verified", "merged", "green"})
ALLOWED_FINISH_REASONS = frozenset({"stop", "end_turn"})

_FAIL_STATUS_RE = re.compile(
    r"^(?:fail|failed|failure|error|errored|rejected|red|refused|aborted|"
    r"cancelled|canceled|ci_cancelled|unverified|in_flight|blocked|gone|"
    r"pending|sent|skipped|timeout)\b",
    re.IGNORECASE,
)

_REDACTED_URL_PASS = re.compile(r"://[^/\s:@]+:\[REDACTED(?::[A-Za-z0-9_]+)?\]@")

_UNSAFE_TEXT = re.compile(
    r"<\||\|>|"
    r"</?(?:think(?:ing)?|analysis|reasoning|redacted_thinking|signature|bos|eos|s)\b|"
    r"\[/?INST\]|"
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY|"
    r"\b(?:sk-(?:ant-|proj-|live-)|hf_|glpat-|gldt-|glrt-|glsoat-|glcbt-)[\w-]{6,}|"
    r"\b(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)(?:\.\d{1,3}){2}\b|"
    r"\.(?:internal|lan|local|home\.arpa)\b|"
    r"\bbearer\s+(?!\[REDACTED(?::[A-Za-z0-9_]+)?\](?:[\s'\",;}\])]|$))\S|"
    r"""(?<![a-z0-9])(?:api[_-]?key|secret(?:_access_key)?|password|passwd|"""
    r"""access[_-]?token|client[_-]?secret|authorization)["']?\s*"""
    r"""(?>(?::\s*(?:str|bytes|string)\s*=|:=|=>|[:=])\s*)"""
    r"""(?!(?:(?P<q>['"])(?:(?:bearer|basic|token)\s+)?\[REDACTED(?::[A-Za-z0-9_]+)?\](?P=q)|"""
    r"""(?:(?:bearer|basic|token)\s+)?\[REDACTED(?::[A-Za-z0-9_]+)?\])(?:[\s'",;}\])]|$))\S""",
    re.IGNORECASE,
)


class TraceValidationError(ValueError):
    """A single trace row failed validation and must not enter the corpus."""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        super().__init__(detail or reason)


class IngestRefused(ValueError):
    """Input or existing output state cannot be safely processed."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_line(row: Mapping[str, Any]) -> bytes:
    return (json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _is_explicit_false(value: Any) -> bool:
    if value is False:
        return True
    if isinstance(value, int) and not isinstance(value, bool):
        return value == 0
    if isinstance(value, str):
        return value.strip().lower() in ("false", "0", "no")
    return False


def _has_failure_signal(mapping: Mapping[str, Any]) -> bool:
    for key in ("verified", "tests_passed", "success", "ok"):
        if key in mapping and _is_explicit_false(mapping[key]):
            return True
    if mapping.get("error"):
        return True
    for key in ("exit_code", "returncode"):
        if key in mapping and mapping[key] is not None:
            val = mapping[key]
            if isinstance(val, bool) or val not in (0, "0"):
                return True
    for key in ("status", "outcome", "state", "verdict"):
        val = mapping.get(key)
        if isinstance(val, str) and _FAIL_STATUS_RE.match(val.strip()):
            return True
    reward = mapping.get("reward")
    if isinstance(reward, (int, float)) and not isinstance(reward, bool):
        return reward < 0
    return isinstance(reward, str) and reward.strip().startswith("-")


def _is_excluded(row: Mapping[str, Any], meta: Mapping[str, Any] | None) -> bool:
    scopes = (row, meta) if meta is not None else (row,)
    return any(
        scope.get(flag) is True
        for scope in scopes
        for flag in ("off_the_record", "private", "exclude_from_training")
    )


def _verification_evidence(row: Mapping[str, Any]) -> str:
    if row.get("verified") is True:
        return "verified"
    if row.get("tests_passed") is True:
        return "tests_passed"
    for key in ("verdict", "status", "outcome"):
        val = row.get(key)
        if isinstance(val, str):
            norm = val.strip().lower()
            if norm in PASS_STATUSES:
                return f"{key}:{norm}"
    raise TraceValidationError("unverified")


def _check_finish_reason(row: Mapping[str, Any], meta: Mapping[str, Any] | None) -> None:
    finish = row.get("finish_reason")
    if finish is None and meta is not None:
        finish = meta.get("finish_reason")
    if finish is None:
        return
    if not isinstance(finish, str) or finish.strip().lower() not in ALLOWED_FINISH_REASONS:
        raise TraceValidationError("truncated")


def _has_privacy_leak(text: str) -> bool:
    for finding in privacy.scan_text(text):
        if finding["kind"] == "url_password":
            span = text[finding["start"] : finding["end"]]
            # forge-trace-harvest scrubs URL passwords in place to ://user:[REDACTED]@
            if _REDACTED_URL_PASS.fullmatch(span):
                continue
        return True
    return False


def _check_safe_text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TraceValidationError("invalid_payload")
    try:
        docs = list(hygiene.code.documents(value))
    except (ValueError, RecursionError):
        raise TraceValidationError("unsafe_text") from None
    for doc in docs:
        visible = unicodedata.normalize("NFKC", doc)
        if any(unicodedata.category(ch) in ("Cc", "Cf", "Cs") and ch not in "\t\r\n" for ch in visible):
            raise TraceValidationError("unsafe_text")
        if _has_privacy_leak(visible) or _UNSAFE_TEXT.search(visible):
            raise TraceValidationError("unsafe_text")
    return value


def _clean_messages(raw_messages: Any) -> list[dict[str, str]]:
    if not isinstance(raw_messages, list) or not raw_messages:
        raise TraceValidationError("invalid_payload")
    cleaned: list[dict[str, str]] = []
    for item in raw_messages:
        if not isinstance(item, Mapping):
            raise TraceValidationError("invalid_payload")
        role = item.get("role")
        if not isinstance(role, str) or role not in ALLOWED_ROLES:
            raise TraceValidationError("invalid_payload")
        content = _check_safe_text(item.get("content"))
        cleaned.append({"role": role, "content": content})
    return cleaned


def _clean_contrastive_branch(raw_branch: Any) -> list[dict[str, str]]:
    if isinstance(raw_branch, str):
        return [{"role": "assistant", "content": _check_safe_text(raw_branch)}]
    cleaned = _clean_messages(raw_branch)
    if not any(m["role"] == "assistant" for m in cleaned):
        raise TraceValidationError("invalid_payload")
    return cleaned


def _normalize_payload(row: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, str]]]:
    if "messages" in row:
        messages = _clean_messages(row["messages"])
        if "chosen" in row or "rejected" in row:
            chosen = _clean_contrastive_branch(row.get("chosen"))
            rejected = _clean_contrastive_branch(row.get("rejected"))
            if not any(m["role"] == "user" for m in messages):
                raise TraceValidationError("invalid_payload")
            normalized = {
                "messages": messages,
                "chosen": chosen,
                "rejected": rejected,
                "verified": True,
            }
            return normalized, [*messages, *chosen, *rejected]
        if not any(m["role"] == "user" for m in messages) or not any(m["role"] == "assistant" for m in messages):
            raise TraceValidationError("invalid_payload")
        return {"messages": messages, "verified": True}, messages

    prompt = next((row[k] for k in ("prompt", "instruction", "task") if k in row and row[k] is not None), None)
    response = next((row[k] for k in ("response", "output", "solution") if k in row and row[k] is not None), None)
    if prompt is None or response is None:
        raise TraceValidationError("invalid_payload")
    messages = [
        {"role": "user", "content": _check_safe_text(prompt)},
        {"role": "assistant", "content": _check_safe_text(response)},
    ]
    return {"messages": messages, "verified": True}, messages


def _check_contamination(
    row: Mapping[str, Any],
    all_messages: list[dict[str, str]],
    benches: Mapping[str, Any] | None,
) -> None:
    if any(split != "train" for split in gate._values(row, "split")):
        raise TraceValidationError("contamination")
    if not benches:
        return
    ids = hygiene.row_ids(row)
    probe = {"messages": all_messages, "ids": [{"id": k} for k in sorted(ids)]}
    if hygiene.contamination_hits(probe, benches):
        raise TraceValidationError("contamination")


def validate_trace(
    row: Mapping[str, Any],
    *,
    benches: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Validate and normalize one trace row; raises TraceValidationError if inadmissible."""
    raw_meta = row.get("meta")
    if raw_meta is not None and not isinstance(raw_meta, Mapping):
        raise TraceValidationError("invalid_payload")
    meta = raw_meta if isinstance(raw_meta, Mapping) else None

    if _is_excluded(row, meta):
        raise TraceValidationError("excluded")
    if _has_failure_signal(row) or (meta is not None and _has_failure_signal(meta)):
        raise TraceValidationError("failed")

    evidence = _verification_evidence(row)
    _check_finish_reason(row, meta)
    normalized, all_messages = _normalize_payload(row)
    _check_contamination(row, all_messages, benches)
    return normalized, evidence


def _load_holdout(path: Path) -> dict[str, Any]:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise IngestRefused(f"cannot read holdout {path.name}: {exc}") from None
    if not data.strip():
        raise IngestRefused(f"empty holdout {path.name}")
    ids: set[str] = set()
    docs: list[str] = []
    if path.suffix == ".txt":
        docs.append(data.decode("utf-8"))
    else:
        for lineno, raw in enumerate(io.BytesIO(data), 1):
            if not raw.strip():
                continue
            try:
                row = gate._parse_row("holdout", lineno, raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                raise IngestRefused(f"invalid holdout {path.name}:{lineno}: {exc}") from None
            ids.update(hygiene.row_ids(row))
            if isinstance(row.get("messages"), list):
                for msg in row["messages"]:
                    if isinstance(msg, Mapping) and isinstance(msg.get("content"), str) and msg["content"].strip():
                        docs.append(msg["content"])
            for key in row.keys() & {*hygiene._TEXT_KEYS, "question", "input"}:
                if isinstance(row[key], str) and row[key].strip():
                    docs.append(row[key])
    return hygiene._benchmark(ids, [unicodedata.normalize("NFKC", d) for d in docs], hygiene.DEFAULT_NGRAM)


def _expand_inputs(trace_paths: Sequence[Path | str]) -> list[Path]:
    if not trace_paths:
        raise IngestRefused("at least one trace input path is required")
    files: list[Path] = []
    seen: set[Path] = set()
    for raw in trace_paths:
        path = Path(raw).expanduser()
        if not path.exists():
            raise IngestRefused(f"input path does not exist: {path.name}")
        candidates = [path] if path.is_file() else (sorted(path.rglob("*.jsonl")) if path.is_dir() else [])
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved not in seen:
                seen.add(resolved)
                files.append(candidate)
    if not files:
        raise IngestRefused("no JSONL trace files found in inputs")
    return files


def _read_corpus_lines(raw_corpus: bytes) -> list[bytes]:
    if not raw_corpus:
        return []
    if not raw_corpus.endswith(b"\n"):
        raise IngestRefused("corpus.jsonl does not end with a newline")
    lines = raw_corpus.splitlines(keepends=True)
    for idx, line in enumerate(lines, 1):
        try:
            parsed = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise IngestRefused(f"corpus.jsonl line {idx} is invalid JSON: {exc}") from None
        if not isinstance(parsed, dict):
            raise IngestRefused(f"corpus.jsonl line {idx} is not a JSON object")
    return lines


def verify_corpus_provenance(out_dir: Path) -> dict[str, Any]:
    """Verify `corpus.jsonl` and `provenance.json` exist, parse cleanly, and match 1-to-1."""
    corpus_path = Path(out_dir) / CORPUS_FILENAME
    prov_path = Path(out_dir) / PROVENANCE_FILENAME
    if not corpus_path.is_file() or not prov_path.is_file():
        raise IngestRefused("both corpus.jsonl and provenance.json must exist")
    try:
        raw_corpus = corpus_path.read_bytes()
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        raise IngestRefused(f"unreadable corpus or provenance: {exc}") from None

    if not isinstance(prov, dict) or prov.get("schema") != SCHEMA:
        raise IngestRefused("provenance.json has missing or unsupported schema")
    lines = _read_corpus_lines(raw_corpus)
    expected_sha = _sha(raw_corpus)
    if prov.get("corpus_sha256") != expected_sha:
        raise IngestRefused("provenance.json corpus_sha256 does not match corpus.jsonl")
    entries = prov.get("entries")
    if (
        not isinstance(entries, list)
        or type(prov.get("corpus_rows")) is not int
        or prov["corpus_rows"] != len(lines)
        or len(entries) != len(lines)
    ):
        raise IngestRefused("provenance.json entries do not match corpus.jsonl row count")

    seen: set[str] = set()
    for idx, (line, entry) in enumerate(zip(lines, entries), 1):
        if not isinstance(entry, dict):
            raise IngestRefused(f"provenance.json entry {idx} is not an object")
        digest = _sha(line)
        if entry.get("content_sha256") != digest:
            raise IngestRefused(f"provenance.json entry {idx} digest does not match corpus.jsonl line {idx}")
        if digest in seen:
            raise IngestRefused(f"duplicate content_sha256 at line {idx}")
        seen.add(digest)
        if type(entry.get("source_line")) is not int or entry["source_line"] < 1:
            raise IngestRefused(f"provenance.json entry {idx} has invalid source_line")
        source_sha = entry.get("source_sha256")
        if not isinstance(source_sha, str) or len(source_sha) != 64:
            raise IngestRefused(f"provenance.json entry {idx} has invalid source_sha256")
        ver = entry.get("verification")
        if not isinstance(ver, dict) or ver.get("passed") is not True:
            raise IngestRefused(f"provenance.json entry {idx} lacks passed=true verification")
    return {
        "schema": SCHEMA,
        "ok": True,
        "corpus_rows": len(lines),
        "corpus_sha256": expected_sha,
    }


def _load_existing_state(out_dir: Path) -> tuple[bytes | None, list[bytes], dict[str, Any] | None]:
    corpus_path = out_dir / CORPUS_FILENAME
    prov_path = out_dir / PROVENANCE_FILENAME
    has_corpus = corpus_path.exists()
    has_prov = prov_path.exists()
    if not has_corpus and not has_prov:
        return None, [], None
    if has_corpus != has_prov:
        raise IngestRefused("existing output dir has only one of corpus.jsonl / provenance.json")
    verify_corpus_provenance(out_dir)
    raw_corpus = corpus_path.read_bytes()
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    return raw_corpus, raw_corpus.splitlines(keepends=True), prov


def _stage_file_0600(directory: Path, name: str, data: bytes) -> Path:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=str(directory))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        return tmp_path
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_commit_pair(
    out_dir: Path,
    corpus_bytes: bytes,
    prov_bytes: bytes,
    prior_corpus: bytes | None,
) -> None:
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    corpus_path = out_dir / CORPUS_FILENAME
    prov_path = out_dir / PROVENANCE_FILENAME

    corpus_tmp = _stage_file_0600(out_dir, CORPUS_FILENAME, corpus_bytes)
    prov_tmp: Path | None = None
    corpus_swapped = False
    try:
        prov_tmp = _stage_file_0600(out_dir, PROVENANCE_FILENAME, prov_bytes)
        os.replace(corpus_tmp, corpus_path)
        corpus_swapped = True
        os.chmod(corpus_path, 0o600)
        os.replace(prov_tmp, prov_path)
        os.chmod(prov_path, 0o600)
    except BaseException:
        if corpus_swapped:
            if prior_corpus is None:
                corpus_path.unlink(missing_ok=True)
            else:
                rollback_tmp = _stage_file_0600(out_dir, CORPUS_FILENAME, prior_corpus)
                os.replace(rollback_tmp, corpus_path)
                os.chmod(corpus_path, 0o600)
        corpus_tmp.unlink(missing_ok=True)
        if prov_tmp is not None:
            prov_tmp.unlink(missing_ok=True)
        raise


def _merge_unique(existing: Iterable[str], incoming: Iterable[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for item in (*existing, *incoming):
        if item not in seen:
            seen.add(item)
            merged.append(item)
    return merged


def ingest_traces(
    trace_paths: Sequence[Path | str],
    out_dir: Path,
    *,
    holdouts: Sequence[Path] = (),
    check_holdouts: bool = True,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Validate passing forge-trace-harvest traces and atomically append to corpus.jsonl + provenance.json."""
    target_dir = Path(out_dir)
    files = _expand_inputs(trace_paths)
    prior_corpus, existing_lines, prior_prov = _load_existing_state(target_dir)

    benches: dict[str, Any] = hygiene.heldout_benches().copy() if check_holdouts else {}
    for idx, holdout_path in enumerate(holdouts):
        benches[f"holdout-{idx}"] = _load_holdout(Path(holdout_path))

    seen_hashes = {_sha(line) for line in existing_lines}
    stamp = (now or datetime.now(UTC)).astimezone(UTC).isoformat(timespec="seconds")

    new_lines: list[bytes] = []
    new_entries: list[dict[str, Any]] = []
    input_digests: list[str] = []
    rejected: Counter[str] = Counter()
    read_count = 0
    duplicates = 0

    for file_path in files:
        try:
            raw_bytes = file_path.read_bytes()
        except OSError as exc:
            raise IngestRefused(f"cannot read input {file_path.name}: {exc}") from None
        source_sha = _sha(raw_bytes)
        input_digests.append(source_sha)
        for lineno, raw_line in enumerate(io.BytesIO(raw_bytes), 1):
            if not raw_line.strip():
                continue
            read_count += 1
            try:
                row = gate._parse_row("trace", lineno, raw_line.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                rejected["invalid_json"] += 1
                continue
            try:
                normalized, evidence = validate_trace(row, benches=benches)
            except TraceValidationError as exc:
                rejected[exc.reason] += 1
                continue
            encoded = _canonical_line(normalized)
            content_sha = _sha(encoded)
            if content_sha in seen_hashes:
                duplicates += 1
                continue
            seen_hashes.add(content_sha)
            new_lines.append(encoded)
            new_entries.append({
                "content_sha256": content_sha,
                "source_line": lineno,
                "source_sha256": source_sha,
                "verification": {
                    "evidence": evidence,
                    "ingested_at": stamp,
                    "passed": True,
                },
            })

    all_lines = [*existing_lines, *new_lines]
    corpus_bytes = b"".join(all_lines)
    corpus_sha = _sha(corpus_bytes)

    if prior_prov is not None and not new_lines:
        return {
            "schema": SCHEMA,
            "ok": True,
            "sources_scanned": len(input_digests),
            "read": read_count,
            "appended": 0,
            "duplicates": duplicates,
            "rejected": dict(rejected),
            "corpus_rows": len(all_lines),
            "corpus_sha256": corpus_sha,
        }

    prior_entries = list(prior_prov["entries"]) if prior_prov is not None else []
    prior_sources = list(prior_prov.get("source_files") or ()) if prior_prov is not None else []
    prior_runs = int(prior_prov.get("ingest_runs") or 0) if prior_prov is not None else 0
    created_at = str(prior_prov["created_at"]) if prior_prov is not None else stamp

    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "corpus_file": CORPUS_FILENAME,
        "provenance_file": PROVENANCE_FILENAME,
        "corpus_rows": len(all_lines),
        "corpus_sha256": corpus_sha,
        "created_at": created_at,
        "last_ingested_at": stamp,
        "ingest_runs": prior_runs + 1,
        "source_files": _merge_unique(prior_sources, input_digests),
        "entries": [*prior_entries, *new_entries],
        "last_run": {
            "sources_scanned": len(input_digests),
            "read": read_count,
            "appended": len(new_lines),
            "duplicates": duplicates,
            "rejected": dict(rejected),
        },
    }
    prov_bytes = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    _atomic_commit_pair(target_dir, corpus_bytes, prov_bytes, prior_corpus)

    return {
        "schema": SCHEMA,
        "ok": True,
        "sources_scanned": len(input_digests),
        "read": read_count,
        "appended": len(new_lines),
        "duplicates": duplicates,
        "rejected": dict(rejected),
        "corpus_rows": len(all_lines),
        "corpus_sha256": corpus_sha,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="*", type=Path, help="forge-trace-harvest JSONL file(s) or directory")
    parser.add_argument("--out-dir", required=True, type=Path, help="directory holding corpus.jsonl and provenance.json")
    parser.add_argument("--holdout", action="append", type=Path, default=[], help="additional holdout JSONL/.txt (repeatable)")
    parser.add_argument("--no-holdouts", action="store_true", help="skip built-in OptBench holdout screening")
    parser.add_argument("--verify", action="store_true", help="verify corpus.jsonl and provenance.json consistency only")
    args = parser.parse_args(argv)
    try:
        if args.verify:
            if args.traces:
                raise IngestRefused("--verify does not accept trace input paths")
            report = verify_corpus_provenance(args.out_dir)
        else:
            report = ingest_traces(
                args.traces,
                args.out_dir,
                holdouts=args.holdout,
                check_holdouts=not args.no_holdouts,
            )
    except (IngestRefused, OSError, ValueError) as exc:
        print(json.dumps({"schema": SCHEMA, "ok": False, "error": str(exc)}, sort_keys=True))
        return REFUSE
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
