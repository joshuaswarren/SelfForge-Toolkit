#!/usr/bin/env python3
"""Offline Servil Ch. 5 audit primitives. Run with --help for the CLI.

Partition a Git unified diff, reconcile a disposition ledger against the
original finding IDs, or replay a review's finish reasons. No model calls
are made. Chunk sizes are bytes, including any repeated file headers.
"""

from __future__ import annotations

import argparse
from enum import Enum
from io import BytesIO
from itertools import pairwise
import json
from pathlib import Path
import re
import sys


MAX_CHUNK_BYTES = 120 * 1024
STATUSES = frozenset({"FIXED", "REFUTED-AT-SOURCE", "ACCEPTED-LIMIT"})
_FILE_START = re.compile(rb"^diff ", re.MULTILINE)
_HUNK_START = re.compile(rb"^@@", re.MULTILINE)
_HUNK_HEADER = re.compile(rb"@@ -[0-9]+(?:,([0-9]+))? \+[0-9]+(?:,([0-9]+))? @@(?: .*)?\r?\n?")
_TEXT_HEADER = re.compile(rb"^(?:---|\+\+\+) ", re.MULTILINE)


class AuditError(ValueError):
    """An input cannot be safely audited."""


def _check_hunk(hunk: bytes, file_label: str) -> None:
    lines = BytesIO(hunk)
    match = _HUNK_HEADER.fullmatch(lines.readline())
    if not match:
        raise AuditError(f"{file_label}: invalid unified hunk header")
    try:
        old, new = (int(count) if count is not None else 1 for count in match.groups())
    except ValueError as exc:
        raise AuditError(f"{file_label}: invalid hunk line count") from exc
    if not (old or new):
        raise AuditError(f"{file_label}: empty hunk")
    after_body_line = False
    for line in lines:
        prefix = line[:1]
        if prefix == b"\\" and after_body_line and line.rstrip(b"\r\n") == b"\\ No newline at end of file":
            after_body_line = False
            continue
        if prefix not in (b" ", b"-", b"+"):
            raise AuditError(f"{file_label}: unexpected hunk line")
        old -= prefix != b"+"
        new -= prefix != b"-"
        if old < 0 or new < 0:
            raise AuditError(f"{file_label}: hunk exceeds its declared line counts")
        after_body_line = True
    if old or new:
        raise AuditError(f"{file_label}: incomplete hunk (missing {old} old / {new} new lines)")


def partition_diff(diff: bytes, max_bytes: int = MAX_CHUNK_BYTES) -> list[bytes]:
    """Pack whole hunks in source order; repeat the file header when needed.

    Input is uncolored, ordinary ``git diff`` bytes (not a combined/word
    diff). A metadata-only file or Git binary patch stays in one chunk.
    An indivisible hunk plus its header above the limit raises AuditError;
    the caller must narrow/regenerate the diff instead of cutting the hunk.
    """
    if type(max_bytes) is not int or not 1 <= max_bytes <= MAX_CHUNK_BYTES:
        raise AuditError(f"max_bytes must be an integer in [1, {MAX_CHUNK_BYTES}]")
    if not isinstance(diff, bytes):
        raise AuditError("diff must be bytes")
    if not diff:
        return []
    files = [m.start() for m in _FILE_START.finditer(diff)]
    if not files or files[0] != 0:
        raise AuditError("expected a Git diff starting with a 'diff --git' header")
    files.append(len(diff))

    chunks = []
    current = bytearray()
    for start, end in zip(files, files[1:]):
        block = diff[start:end]
        label = block[:240].split(b"\n", 1)[0].decode("utf-8", errors="replace")
        if not block.startswith(b"diff --git "):
            raise AuditError(f"unsupported file header: {label}")
        starts = [m.start() for m in _HUNK_START.finditer(block)]
        if not starts and _TEXT_HEADER.search(block):
            raise AuditError(f"{label}: text diff has file markers but no hunks")
        # A block with no text hunks is itself the only indivisible record.
        starts = starts or [len(block)]
        header = block[:starts[0]]
        needs_header = True
        for left, right in pairwise([*starts, len(block)]):
            size = right - left
            if len(header) + size > max_bytes:
                raise AuditError(f"{label}: indivisible hunk or file record needs {len(header) + size} bytes "
                                 f"including its header (limit {max_bytes}); narrow or regenerate the diff")
            hunk = block[left:right]
            if hunk:
                _check_hunk(hunk, label)
            if len(current) + size + (len(header) if needs_header else 0) > max_bytes:
                chunks.append(bytes(current))
                current.clear()
                needs_header = True
            if needs_header:
                current.extend(header)
                needs_header = False
            current.extend(hunk)
    if current:
        chunks.append(bytes(current))
    return chunks


def _ref(value: object) -> bool:
    return bool(value) and isinstance(value, str) and value.isprintable() and not any(c.isspace() for c in value)


def validate_ledger(ledger: object, expected_ids: object) -> None:
    """Require exactly one disposition per original finding, with evidence refs.

    Schema: {"findings": [{"id": str, "status": str, "evidence_refs": [str]}]}.
    The expected IDs are a separate JSON array from the original audit, not
    from the dispositions. Evidence refs are nonempty opaque identifiers
    such as a commit/path/line or a test receipt; this does not resolve them.
    """
    if not isinstance(expected_ids, list) or not all(_ref(i) for i in expected_ids):
        raise AuditError("expected finding IDs must be an array of nonblank identifiers")
    expected = set(expected_ids)
    if len(expected) != len(expected_ids):
        raise AuditError("duplicate ID in expected findings")
    if not isinstance(ledger, dict) or ledger.keys() != {"findings"} or not isinstance(ledger["findings"], list):
        raise AuditError("ledger must be an object containing only a findings array")
    seen = set()
    for index, entry in enumerate(ledger["findings"]):
        if not isinstance(entry, dict) or entry.keys() != {"id", "status", "evidence_refs"}:
            raise AuditError(f"findings[{index}] must contain exactly id, status and evidence_refs")
        finding_id = entry["id"]
        if not _ref(finding_id):
            raise AuditError(f"findings[{index}].id must be a nonblank identifier")
        if finding_id in seen:
            raise AuditError(f"duplicate disposition for {finding_id}")
        if finding_id not in expected:
            raise AuditError(f"unexpected finding ID {finding_id}")
        seen.add(finding_id)
        status = entry["status"]
        if not isinstance(status, str) or status not in STATUSES:
            raise AuditError(f"{finding_id}: invalid disposition status {status!r}")
        refs = entry["evidence_refs"]
        if not isinstance(refs, list) or not refs or not all(_ref(r) for r in refs):
            raise AuditError(f"{finding_id}: evidence_refs must be a nonempty array of references")
        if len(refs) != len(set(refs)):
            raise AuditError(f"{finding_id}: duplicate evidence reference")
    if expected - seen:
        raise AuditError(f"missing dispositions for {', '.join(sorted(expected - seen))}")


class RecoveryAction(str, Enum):
    REVIEW = "review"
    RETRY_COMPACT = "retry-compact"
    RETRY_SPLIT = "retry-split"
    COMPLETE = "complete"
    EXHAUSTED = "exhausted"
    FAILED = "failed"


def recovery_action(finish_reasons: list[str | None] | tuple[str | None, ...]) -> RecoveryAction:
    """Replay ordered finish reasons for one review: initial call + two retries.

    Discard each truncated result. Try a more compact response at the same
    review scope first, then split into smaller whole-hunk review requests
    without dropping coverage. Only `stop` completes the transport step;
    callers must still cover all chunks and validate dispositions. Other
    or missing finish reasons never count as success.
    """
    if not isinstance(finish_reasons, (list, tuple)) or len(finish_reasons) > 3:
        raise AuditError("recovery history must contain at most three finish reasons")
    action = RecoveryAction.REVIEW
    after_length = (RecoveryAction.RETRY_COMPACT, RecoveryAction.RETRY_SPLIT, RecoveryAction.EXHAUSTED)
    for index, reason in enumerate(finish_reasons):
        if action not in (RecoveryAction.REVIEW, RecoveryAction.RETRY_COMPACT, RecoveryAction.RETRY_SPLIT):
            raise AuditError("finish reason recorded after terminal recovery state")
        if reason == "length":
            action = after_length[index]
        elif reason == "stop":
            action = RecoveryAction.COMPLETE
        else:
            action = RecoveryAction.FAILED
    return action


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise AuditError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _invalid_constant(constant):
    raise AuditError(f"invalid JSON constant {constant}")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object,
                      parse_constant=_invalid_constant)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    partition = commands.add_parser("partition", help="write bounded patch chunks into a new directory")
    partition.add_argument("diff", type=Path)
    partition.add_argument("out_dir", type=Path, help="must not already exist")
    partition.add_argument("--max-bytes", type=int, default=MAX_CHUNK_BYTES)
    ledger = commands.add_parser("validate-ledger", help="reconcile findings with the original IDs")
    ledger.add_argument("ledger", type=Path)
    ledger.add_argument("expected_ids", type=Path, help="JSON array of original finding IDs")
    recovery = commands.add_parser("recovery", help="replay finish reasons and emit the next action")
    recovery.add_argument("finish_reasons", nargs="*", metavar="FINISH_REASON")
    args = parser.parse_args(argv)
    try:
        if args.command == "partition":
            chunks = partition_diff(args.diff.read_bytes(), args.max_bytes)
            args.out_dir.mkdir()  # publish nothing on invalid input; do not reuse stale chunks
            manifest = []
            for index, chunk in enumerate(chunks, 1):
                name = f"chunk-{index:06}.diff"
                (args.out_dir / name).write_bytes(chunk)
                manifest.append({"file": name, "bytes": len(chunk)})
            result = {"chunks": manifest}
        elif args.command == "validate-ledger":
            expected = _read_json(args.expected_ids)
            validate_ledger(_read_json(args.ledger), expected)
            result = {"valid": True, "findings": len(expected)}
        else:
            action = recovery_action(args.finish_reasons)
            print(json.dumps({"action": action.value}))
            return 2 if action in (RecoveryAction.FAILED, RecoveryAction.EXHAUSTED) else 0
    except (ValueError, OSError, RecursionError) as exc:
        print(f"servil-audit: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
