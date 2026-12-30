"""Fail-closed unit verifier for CUDA/Metal teacher-rollout traces.

The verifier is deliberately local and deterministic.  It checks the serialized
unit-trace contract used before teacher rollouts are admitted to training:

* the teacher is the 594B Inkling 2 Small model;
* the producing target is explicitly CUDA or Metal;
* every generated token has a sparse logit row containing that token;
* sparse indices and values are well formed and finite; and
* the logits payload and complete trace still match their SHA-256 receipts.

The threat model is accidental corruption in rollout storage or transport, not
an adversary allowed to recompute receipts.  Semantic validation remains
fail-closed even when a malformed row is resealed.  No GPU, network service, or
teacher checkpoint is needed to audit an artifact, so the same verifier runs in
CPU CI while accepting traces produced by either backend.

Trace contract (one JSON object)::

    {
      "schema": "selfforge-teacher-rollout/1",
      "trace_id": "teacher-0001",
      "teacher": {
        "model": "accounts/fireworks/models/inkling-2-small-594b",
        "parameter_count": 594000000000
      },
      "target": {"backend": "cuda", "arch": "sm_89"},   # or metal
      "vocab_size": 262144,
      "tokens": [1200, 44],
      "logits": [
        {"indices": [12, 1200], "values": [-1.25, 8.5]},
        {"indices": [44, 900], "values": [7.0, -2.0]}
      ],
      "logits_sha256": "...",
      "trace_sha256": "..."
    }

Rows use top-k/probe logits rather than a dense `[tokens, vocab]` tensor: a
594B teacher vocabulary makes dense serialization wasteful, while the sampled
token plus its probe head is enough for rollout auditing.  Indices in each row
must be strictly increasing; that makes the canonical digest independent of map
ordering.

Use as a library with :func:`verify_teacher_rollout`, or as a CLI::

    python3 -m selfforge.teacher_rollout_verifier traces.jsonl

The CLI accepts one JSON object or JSONL and exits 0 only when every trace is
accepted.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

SCHEMA = "selfforge-teacher-rollout/1"
REPORT_SCHEMA = "selfforge-teacher-rollout-verify/1"
INKLING_2_SMALL_594B_MODEL = "accounts/fireworks/models/inkling-2-small-594b"
TEACHER_PARAMETER_COUNT = 594_000_000_000
SUPPORTED_TARGETS = frozenset({"cuda", "metal"})
# Sparse indices and the vocabulary size are packed as uint64, but a teacher
# vocabulary above 2**32 is outside every supported rollout format. Keeping a
# much smaller semantic bound means hostile integers are rejected before the
# canonical encoder ever has to pack them.
MAX_VOCAB_SIZE = 2**32
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_LOGITS_DOMAIN = b"selfforge-sparse-logits\x00v1\x00"
_CUDA_ARCH_MARKER = re.compile(
    r"(?:\bsm[_-]?\d+\b|\bcompute[_-]?\d+\b|\bnvidia\b|\bcuda\b|\brtx\b|\ba100\b|\bh100\b|\bl4\b)",
    re.IGNORECASE,
)
_METAL_ARCH_MARKER = re.compile(r"(?:\bapple\b|\bmetal\b|\bagx\b|\bm[1-9]\d*\b)", re.IGNORECASE)


@dataclass(frozen=True)
class VerificationFinding:
    """One machine-actionable validation failure."""

    code: str
    detail: str
    path: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "detail": self.detail, "path": self.path}


@dataclass(frozen=True)
class VerificationReport:
    """Result for one trace. ``accepted`` is true only with zero findings."""

    trace_id: str
    target: str | None
    token_count: int
    logit_rows: int
    vocab_size: int | None
    findings: tuple[VerificationFinding, ...]

    @property
    def accepted(self) -> bool:
        return not self.findings

    @property
    def ok(self) -> bool:
        return self.accepted

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "target": self.target,
            "accepted": self.accepted,
            "token_count": self.token_count,
            "logit_rows": self.logit_rows,
            "vocab_size": self.vocab_size,
            "findings": [finding.to_dict() for finding in self.findings],
        }

    def require(self) -> None:
        """Raise ``ValueError`` unless this trace was accepted."""
        if not self.accepted:
            codes = ", ".join(f.code for f in self.findings)
            raise ValueError(f"teacher rollout {self.trace_id!r} failed verification: {codes}")


def _finding(code: str, detail: str, path: str) -> VerificationFinding:
    return VerificationFinding(code, detail, path)


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_number(value: Any) -> bool:
    return type(value) in (int, float)


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def _canonical_float(value: int | float) -> bytes:
    """IEEE-754 little-endian binary64 representation of a JSON number."""
    return struct.pack("<d", float(value))


def validate_sparse_logits(
    logits: Any, vocab_size: Any
) -> tuple[tuple[tuple[tuple[int, float], ...], ...] | None, list[VerificationFinding]]:
    """Validate sparse logit rows and return canonical ``(index, value)`` rows.

    Rows are canonical only when indices strictly increase.  Validation is
    independent of digest comparison so semantic corruption is still refused if
    a caller mistakenly reseals a bad trace.
    """
    findings: list[VerificationFinding] = []
    if not _is_int(vocab_size) or vocab_size < 1:
        findings.append(_finding(
            "vocab_size_type", "vocab_size must be a positive integer", "vocab_size"
        ))
        vocab = 0
    elif vocab_size > MAX_VOCAB_SIZE:
        findings.append(_finding(
            "vocab_size_range",
            f"vocab_size must be at most {MAX_VOCAB_SIZE}",
            "vocab_size",
        ))
        vocab = 0
    else:
        vocab = vocab_size

    if not isinstance(logits, list) or not logits:
        findings.append(_finding(
            "logits_type", "logits must be a non-empty list of sparse rows", "logits"
        ))
        return None, findings

    normalized: list[tuple[tuple[int, float], ...]] = []
    for row_index, row in enumerate(logits):
        path = f"logits[{row_index}]"
        if not isinstance(row, dict) or set(row) != {"indices", "values"}:
            findings.append(_finding(
                "logit_row_type",
                "each sparse logit row must contain exactly indices and values",
                path,
            ))
            continue
        indices = row["indices"]
        values = row["values"]
        if (
            not isinstance(indices, list)
            or not isinstance(values, list)
            or not indices
            or len(indices) != len(values)
        ):
            findings.append(_finding(
                "logit_row_length",
                "indices and values must be non-empty lists of equal length",
                path,
            ))
            continue

        row_ok = True
        previous = -1
        canonical_indices: list[int] = []
        canonical_values: list[float] = []
        for column, (index, value) in enumerate(zip(indices, values)):
            item_path = f"{path}.indices[{column}]"
            if not _is_int(index):
                findings.append(_finding(
                    "logit_index_type", "logit indices must be integers", item_path
                ))
                row_ok = False
                continue
            if vocab and not 0 <= index < vocab:
                findings.append(_finding(
                    "logit_index_range",
                    f"logit index {index} is outside vocab_size {vocab}",
                    item_path,
                ))
                row_ok = False
            if index <= previous:
                findings.append(_finding(
                    "logit_index_order",
                    "logit indices must be unique and strictly increasing",
                    item_path,
                ))
                row_ok = False
            previous = index
            canonical_indices.append(index)

            value_path = f"{path}.values[{column}]"
            if not _is_number(value):
                findings.append(_finding(
                    "logit_value_type", "logit values must be JSON numbers", value_path
                ))
                row_ok = False
                continue
            try:
                numeric = float(value)
            except OverflowError:
                findings.append(_finding(
                    "nonfinite_logit",
                    "logit values must be finite and representable as binary64",
                    value_path,
                ))
                row_ok = False
                continue
            if not math.isfinite(numeric):
                findings.append(_finding(
                    "nonfinite_logit", "logit values must be finite", value_path
                ))
                row_ok = False
            canonical_values.append(numeric)
        if row_ok:
            normalized.append(tuple(zip(canonical_indices, canonical_values)))

    if findings:
        return None, findings
    return tuple(normalized), findings


def logits_sha256(logits: Sequence[dict[str, Any]], vocab_size: int) -> str:
    """Canonical SHA-256 of validated sparse logit rows.

    Numeric values are encoded as little-endian IEEE-754 binary64, so JSON
    spacing and object insertion order cannot change the digest while a single
    bit flip in a logit always does.
    """
    rows, findings = validate_sparse_logits(list(logits), vocab_size)
    if rows is None:
        detail = "; ".join(f"{f.path}: {f.detail}" for f in findings)
        raise ValueError(f"cannot digest invalid sparse logits: {detail}")
    digest = hashlib.sha256()
    digest.update(_LOGITS_DOMAIN)
    digest.update(struct.pack("<QQ", vocab_size, len(rows)))
    for row in rows:
        digest.update(struct.pack("<Q", len(row)))
        for index, value in row:
            digest.update(struct.pack("<Q", index))
            digest.update(_canonical_float(value))
    return digest.hexdigest()


def trace_sha256(trace: dict[str, Any]) -> str:
    """Canonical SHA-256 of a trace with its top-level ``trace_sha256`` omitted."""
    payload = {key: value for key, value in trace.items() if key != "trace_sha256"}
    try:
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"trace is not canonical strict JSON: {exc}") from exc
    return hashlib.sha256(encoded).hexdigest()


def seal_teacher_rollout(trace: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy with fresh ``logits_sha256`` and ``trace_sha256`` receipts."""
    sealed = copy.deepcopy(trace)
    sealed["logits_sha256"] = logits_sha256(
        sealed.get("logits"), sealed.get("vocab_size")
    )
    sealed["trace_sha256"] = trace_sha256(sealed)
    return sealed


def _teacher_findings(trace: dict[str, Any]) -> list[VerificationFinding]:
    teacher = trace.get("teacher")
    if not isinstance(teacher, dict):
        return [_finding("teacher_type", "teacher must be an object", "teacher")]
    findings: list[VerificationFinding] = []
    if teacher.get("model") != INKLING_2_SMALL_594B_MODEL:
        findings.append(_finding(
            "teacher_model",
            f"teacher model must be {INKLING_2_SMALL_594B_MODEL}",
            "teacher.model",
        ))
    parameter_count = teacher.get("parameter_count", teacher.get("parameters"))
    parameters_billions = teacher.get("parameters_billions")
    if parameter_count is None and type(parameters_billions) is int and parameters_billions == 594:
        parameter_count = TEACHER_PARAMETER_COUNT
    if not _is_int(parameter_count) or parameter_count != TEACHER_PARAMETER_COUNT:
        findings.append(_finding(
            "teacher_parameter_count",
            "teacher parameter_count must be exactly 594000000000",
            "teacher.parameter_count",
        ))
    return findings


def _target(trace: dict[str, Any]) -> tuple[str | None, list[VerificationFinding]]:
    raw = trace.get("target")
    arch: Any = None
    if isinstance(raw, str):
        backend = raw
        arch = trace.get("arch")
    elif isinstance(raw, dict):
        backend = raw.get("backend", trace.get("backend"))
        arch = raw.get("arch", trace.get("arch"))
    else:
        backend = trace.get("backend")
    findings: list[VerificationFinding] = []
    if not isinstance(backend, str) or backend not in SUPPORTED_TARGETS:
        findings.append(_finding(
            "target_backend",
            "target backend must be exactly 'cuda' or 'metal'",
            "target.backend",
        ))
        backend = backend if isinstance(backend, str) else None
    if not isinstance(arch, str) or not arch.strip():
        findings.append(_finding(
            "target_arch", "target arch must be a non-empty string", "target.arch"
        ))
    elif backend in SUPPORTED_TARGETS:
        cuda_arch = bool(_CUDA_ARCH_MARKER.search(arch))
        metal_arch = bool(_METAL_ARCH_MARKER.search(arch))
        if (backend == "cuda" and metal_arch and not cuda_arch) or (
            backend == "metal" and cuda_arch and not metal_arch
        ):
            findings.append(_finding(
                "target_arch_backend",
                "target arch names a different accelerator family than target backend",
                "target.arch",
            ))
    return backend, findings


def _tokens(trace: dict[str, Any], vocab_size: Any) -> tuple[list[int], list[VerificationFinding]]:
    tokens = trace.get("tokens")
    if not isinstance(tokens, list) or not tokens:
        return [], [_finding("tokens_type", "tokens must be a non-empty list", "tokens")]
    findings: list[VerificationFinding] = []
    for index, token in enumerate(tokens):
        path = f"tokens[{index}]"
        if not _is_int(token):
            findings.append(_finding("token_type", "token ids must be integers", path))
        elif token < 0 or (_is_int(vocab_size) and token >= vocab_size):
            findings.append(_finding(
                "token_range", "token ids must lie inside the teacher vocabulary", path
            ))
    return [token for token in tokens if _is_int(token)], findings


def verify_teacher_rollout(trace: Any) -> VerificationReport:
    """Verify one CUDA or Metal 594B teacher-rollout trace.

    The function never throws for a malformed trace shape; every validation
    failure is represented in the returned report.  Programmer errors in the
    verifier itself are intentionally not hidden.
    """
    if not isinstance(trace, dict):
        return VerificationReport(
            trace_id="", target=None, token_count=0, logit_rows=0, vocab_size=None,
            findings=(_finding("trace_type", "trace must be a JSON object", "$"),),
        )

    trace_id_value = trace.get("trace_id")
    trace_id = trace_id_value if isinstance(trace_id_value, str) else ""
    target, findings = _target(trace)
    vocab_size = trace.get("vocab_size")
    tokens, token_findings = _tokens(trace, vocab_size)
    findings.extend(token_findings)

    if trace.get("schema") != SCHEMA:
        findings.append(_finding(
            "schema", f"schema must be {SCHEMA}", "schema"
        ))
    if not isinstance(trace_id_value, str) or not trace_id_value.strip():
        findings.append(_finding(
            "trace_id", "trace_id must be a non-empty string", "trace_id"
        ))
    findings.extend(_teacher_findings(trace))

    rows, logit_findings = validate_sparse_logits(trace.get("logits"), vocab_size)
    findings.extend(logit_findings)
    logits_value = trace.get("logits")
    row_count = len(logits_value) if isinstance(logits_value, list) else 0
    if rows is not None and len(rows) != len(tokens):
        findings.append(_finding(
            "logits_length",
            f"logit row count {len(rows)} does not match token count {len(tokens)}",
            "logits",
        ))
    elif rows is not None:
        for row_index, (token, row) in enumerate(zip(tokens, rows)):
            if token not in dict(row):
                findings.append(_finding(
                    "sampled_token_missing",
                    "the sampled token must be present in its sparse logit row",
                    f"logits[{row_index}].indices",
                ))

    supplied_logits_sha = trace.get("logits_sha256")
    if not _valid_sha256(supplied_logits_sha):
        findings.append(_finding(
            "logits_sha256_type",
            "logits_sha256 must be a lowercase 64-character hex digest",
            "logits_sha256",
        ))
    elif rows is not None:
        try:
            actual_logits_sha = logits_sha256(trace.get("logits"), vocab_size)
        except ValueError:
            actual_logits_sha = None
        if actual_logits_sha != supplied_logits_sha:
            findings.append(_finding(
                "logits_sha256_mismatch",
                "serialized logits do not match their SHA-256 receipt",
                "logits_sha256",
            ))

    supplied_trace_sha = trace.get("trace_sha256")
    if not _valid_sha256(supplied_trace_sha):
        findings.append(_finding(
            "trace_sha256_type",
            "trace_sha256 must be a lowercase 64-character hex digest",
            "trace_sha256",
        ))
    else:
        try:
            actual_trace_sha = trace_sha256(trace)
        except ValueError:
            actual_trace_sha = None
        if actual_trace_sha != supplied_trace_sha:
            findings.append(_finding(
                "trace_sha256_mismatch",
                "trace does not match its canonical SHA-256 receipt",
                "trace_sha256",
            ))

    # Stable, deterministic finding order independent of incidental insertion order.
    deduped = tuple(dict.fromkeys(findings))
    return VerificationReport(
        trace_id=trace_id,
        target=target,
        token_count=len(tokens),
        logit_rows=row_count,
        vocab_size=vocab_size if _is_int(vocab_size) else None,
        findings=deduped,
    )


def _object_without_duplicate_keys(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_traces(path: Path) -> list[Any]:
    """Load one JSON trace object or a JSONL trace stream without accepting duplicates."""
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if not stripped:
        raise ValueError(f"{path}: empty trace file")
    if stripped.startswith("{"):
        try:
            # A single object may be pretty-printed. JSONL rows also start with
            # '{', so only fall through when the whole document has extra data.
            return [json.loads(text, object_pairs_hook=_object_without_duplicate_keys)]
        except json.JSONDecodeError as exc:
            if exc.msg != "Extra data":
                raise ValueError(f"{path}: invalid JSON at line {exc.lineno}: {exc.msg}") from exc
    traces = []
    try:
        for line in text.splitlines():
            if line.strip():
                traces.append(json.loads(
                    line, object_pairs_hook=_object_without_duplicate_keys
                ))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON at line {exc.lineno}: {exc.msg}") from exc
    if not traces:
        raise ValueError("no JSONL rows")
    return traces


def verify_file(path: Path) -> list[VerificationReport]:
    """Verify every trace in one JSON/JSONL file."""
    return [verify_teacher_rollout(trace) for trace in load_traces(path)]


def _summary(reports: Sequence[VerificationReport]) -> dict[str, Any]:
    accepted = sum(report.accepted for report in reports)
    return {
        "schema": REPORT_SCHEMA,
        "ok": bool(reports) and accepted == len(reports),
        "traces": len(reports),
        "accepted": accepted,
        "rejected": len(reports) - accepted,
        "results": [report.to_dict() for report in reports],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", type=Path, nargs="+", help="JSON object or JSONL trace files")
    args = parser.parse_args(argv)
    reports: list[VerificationReport] = []
    try:
        for path in args.paths:
            reports.extend(verify_file(path))
    except (OSError, ValueError) as exc:
        print(json.dumps({"schema": REPORT_SCHEMA, "ok": False, "error": str(exc)},
                         sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps(_summary(reports), indent=2, sort_keys=True))
    return 0 if reports and all(report.accepted for report in reports) else 1


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
