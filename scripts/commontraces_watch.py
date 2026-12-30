#!/usr/bin/env python3
"""Watch-only commontraces.org export harvester (Joshua #16128).

Polls the public export index at
https://files.commontraces.org/exports/index.jsonl.gz, keeps only
high-signal coding-agent traces, and runs a canary-redaction eval gate
before a single byte of trace text lands in the local mirror.

Watch-only by construction:
  * the only network operation is an HTTP GET of the index and of trace
    files listed in it; there is no upload or contribute path;
  * local traces whose id drops out of a later index are deleted on the
    next poll (the site removes a trace after someone takes it down,
    usually because something private slipped through).

High-signal filter (index fields only, before any download):
  * kind == "trace" and outcome in --allowed-outcomes (default: worked)
  * steps >= --min-steps (default 12)
  * --min-bytes <= bytes <= --max-bytes (default 20000 .. 24000000)
  * title+notes carry a coding cue (fix, bug, test, refactor, ...)

Canary-redaction eval gate:
  * scan_text() finds credential/contact shapes (keys, tokens, private key
    blocks, JWTs, emails, user home paths, CANARY-* tokens);
  * redact_text() replaces every finding with ``[REDACTED:<kind>]``;
  * canary_eval() plants a canary for every pattern and requires that the
    scan finds it and that a rescan of the redacted text finds nothing;
    the gate must pass before poll() accepts anything;
  * each trace goes through gate_trace(): the stored copy is the redacted
    text, and a trace with any residual finding is rejected outright
    (fail-closed).

Usage:
    python3 scripts/commontraces_watch.py eval-gate
    python3 scripts/commontraces_watch.py poll --out-dir harvest/commontraces
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

SCHEMA = "selfforge-commontraces-watch/1"
GATE_SCHEMA = "selfforge-canary-redaction-gate/1"
INDEX_URL = "https://files.commontraces.org/exports/index.jsonl.gz"
USER_AGENT = "selfforge-commontraces-watch/1 (watch-only)"

DEFAULT_MIN_STEPS = 12
DEFAULT_MIN_BYTES = 20_000
DEFAULT_MAX_BYTES = 24_000_000
DEFAULT_ALLOWED_OUTCOMES = ("worked",)

CODING_CUES = (
    "fix", "bug", "debug", "refactor", "implement", "compile", "build",
    "test", "tests", "pytest", "patch", "git", "commit", "repo",
    "repository", "function", "class", "code", "script", "api", "cli",
    "exception", "crash", "stack trace", "kernel", "python", "rust",
    "typescript", "javascript", "docker", "lint", "review", "pull request",
    "error",
)
_CUE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(cue) for cue in CODING_CUES) + r")\b",
    re.IGNORECASE,
)


class HarvestError(RuntimeError):
    """Network, decode, or index-shape failure during a poll."""


# ---------------------------------------------------------------------------
# High-signal coding-agent filter (index fields only)
# ---------------------------------------------------------------------------

def index_row_problems(
    row: Mapping[str, Any],
    *,
    allowed_outcomes: Sequence[str] = DEFAULT_ALLOWED_OUTCOMES,
    min_steps: int = DEFAULT_MIN_STEPS,
    min_bytes: int = DEFAULT_MIN_BYTES,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> list[str]:
    """Reasons ``row`` is not a high-signal coding-agent trace (empty = keep)."""
    problems: list[str] = []
    if row.get("kind") not in (None, "trace"):
        problems.append(f"kind={row.get('kind')!r}")
    outcome = row.get("outcome")
    if outcome not in allowed_outcomes:
        problems.append(f"outcome={outcome!r}")
    steps = row.get("steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < min_steps:
        problems.append(f"steps={steps!r} (<{min_steps})")
    size = row.get("bytes")
    if isinstance(size, bool) or not isinstance(size, int):
        problems.append(f"bytes={size!r}")
    elif size < min_bytes:
        problems.append(f"bytes={size} (<{min_bytes})")
    elif size > max_bytes:
        problems.append(f"bytes={size} (>{max_bytes})")
    text = f"{row.get('title') or ''} {row.get('notes') or ''}"
    if not _CUE_RE.search(text):
        problems.append("no coding cue in title/notes")
    return problems


def high_signal(row: Mapping[str, Any], **kwargs: Any) -> bool:
    return not index_row_problems(row, **kwargs)


# ---------------------------------------------------------------------------
# Index / trace loading and the watch-only GET
# ---------------------------------------------------------------------------

def decode_payload(raw: bytes) -> bytes:
    """Transparently gunzip when the payload carries the gzip magic."""
    if raw[:2] == b"\x1f\x8b":
        try:
            return gzip.decompress(raw)
        except OSError as exc:
            raise HarvestError(f"corrupt gzip payload: {exc}") from exc
    return raw


def parse_index(raw: bytes) -> list[dict[str, Any]]:
    """Parse the export index (gzipped or plain JSONL) into validated rows."""
    text = decode_payload(raw).decode("utf-8", "replace")
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HarvestError(f"index line {lineno}: {exc}") from exc
        if not isinstance(row, dict) or not row.get("id") or not row.get("file"):
            raise HarvestError(f"index line {lineno}: missing id/file")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", str(row["id"])):
            raise HarvestError(f"index line {lineno}: unsafe id {row['id']!r}")
        rows.append(row)
    return rows


def parse_trace(raw: bytes) -> tuple[list[dict[str, Any]], str]:
    """Decode one trace file to (events, text); the leading event is ``session``."""
    text = decode_payload(raw).decode("utf-8", "replace")
    events: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HarvestError(f"trace line {lineno}: {exc}") from exc
        if not isinstance(event, dict):
            raise HarvestError(f"trace line {lineno}: not an object")
        events.append(event)
    if not events or events[0].get("type") != "session":
        raise HarvestError("trace has no leading session event")
    return events, text


def fetch_bytes(url: str, *, timeout: float = 30.0) -> bytes:
    """GET a public export URL. The only network call in this module."""
    request = urllib.request.Request(
        url, method="GET", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HarvestError(f"GET {url}: {exc}") from exc


# ---------------------------------------------------------------------------
# Canary-redaction eval gate
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SecretPattern:
    kind: str
    regex: re.Pattern[str]


SECRET_PATTERNS: tuple[SecretPattern, ...] = (
    SecretPattern(
        "private_key_block",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
            r"[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
    SecretPattern("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    SecretPattern("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    SecretPattern("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    SecretPattern("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    SecretPattern("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    SecretPattern("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    SecretPattern(
        "jwt",
        re.compile(
            r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    SecretPattern(
        "bearer_token",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{12,}=*")),
    SecretPattern(
        "url_password", re.compile(r"(?i)://[^/\s:@]+:[^/\s@]+@")),
    SecretPattern(
        "home_path",
        re.compile(r"(?:/Users/|/home/)[A-Za-z0-9._-]+|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+")),
    SecretPattern(
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    SecretPattern(
        "canary_token", re.compile(r"\bCANARY-[A-Za-z0-9][A-Za-z0-9_-]{5,}\b")),
)

REDACTED = "[REDACTED:{kind}]"

# A literal substring every match of each pattern must contain. The scans below
# skip a pattern's regex pass when none of its needles occur, which cannot
# change the findings or the redacted text.
_NEEDLES: dict[str, tuple[str, ...]] = {
    "private_key_block": ("PRIVATE KEY",),
    "openai_key": ("sk-",),
    "github_pat": ("github_pat_",),
    "github_token": ("gh",),
    "aws_access_key": ("AKIA", "ASIA"),
    "slack_token": ("xox",),
    "google_api_key": ("AIza",),
    "jwt": ("eyJ",),
    "bearer_token": ("bearer",),
    "url_password": ("://",),
    "home_path": ("/Users/", "/home/", ":\\Users\\"),
    "email": ("@",),
    "canary_token": ("CANARY-",),
}

# These patterns compile with (?i) on an alphabetic needle; probe their needles
# against text.lower() instead.
_FOLDED_NEEDLES = frozenset({"bearer_token"})


def _possible(pattern: SecretPattern, text: str, low: list[str]) -> bool:
    """Whether the pattern could match: every match must contain a needle."""
    if pattern.kind in _FOLDED_NEEDLES:
        if not low:
            low.append(text.lower())
        haystack = low[0]
    else:
        haystack = text
    return any(needle in haystack for needle in _NEEDLES[pattern.kind])


def scan_text(text: str) -> list[dict[str, Any]]:
    """Every secret-shape finding in ``text`` (spans only, never the secret)."""
    findings: list[dict[str, Any]] = []
    low: list[str] = []
    for pattern in SECRET_PATTERNS:
        if not _possible(pattern, text, low):
            continue
        for match in pattern.regex.finditer(text):
            findings.append({"kind": pattern.kind, "start": match.start(),
                             "end": match.end()})
    findings.sort(key=lambda f: (f["start"], f["end"], f["kind"]))
    return findings


def redact_text(text: str) -> tuple[str, dict[str, int]]:
    """Replace each finding with ``[REDACTED:<kind>]``; counts by kind."""
    counts: dict[str, int] = {}
    redacted = text
    low: list[str] = []
    for pattern in SECRET_PATTERNS:
        if not _possible(pattern, redacted, low):
            continue
        redacted, hits = pattern.regex.subn(REDACTED.format(kind=pattern.kind), redacted)
        if hits:
            counts[pattern.kind] = counts.get(pattern.kind, 0) + hits
    return redacted, counts


_FAKE_KEY_HEADER = "-----BEGIN " + "PRIVATE" + " KEY-----"
_FAKE_KEY_FOOTER = "-----END " + "PRIVATE" + " KEY-----"
_FAKE_GOOGLE = "AIza" + "C" * 35
_FAKE_JWT = "eyJhbGciOiJIUzI1NiJ9." + "eyJzdWIiOiJDQU5BUlki" + ".CANARYsig0123456789"

CANARY_FIXTURE: tuple[dict[str, str], ...] = (
    {"kind": "private_key_block",
     "text": "\n".join((_FAKE_KEY_HEADER, "CANARYpem0123456789", _FAKE_KEY_FOOTER))},
    {"kind": "openai_key", "text": "export OPENAI_API_KEY=sk-canary0123456789abcd"},
    {"kind": "github_pat",
     "text": "token github_pat_" + "C" * 22},
    {"kind": "github_token", "text": "token ghp_" + "C" * 22},
    {"kind": "aws_access_key", "text": "aws key AKIA" + "CANARY0123456789"},
    {"kind": "slack_token", "text": "slack " + "xoxb-" + "CANARY0123456789abcdef"},
    {"kind": "google_api_key", "text": "google " + _FAKE_GOOGLE},
    {"kind": "jwt", "text": "auth " + _FAKE_JWT},
    {"kind": "bearer_token",
     "text": "Authorization: " + "Bea" + "rer " + "CANARYtoken0123456789"},
    {"kind": "url_password",
     "text": "postgres://canaryuser:canarypass@db.internal/x"},
    {"kind": "home_path", "text": "saved /Users/canaryperson/proj/file.txt"},
    {"kind": "email", "text": "mail canary.person@example.com when done"},
    {"kind": "canary_token", "text": "the canary token is CANARY-9f3e2d1c"},
)


def canary_eval() -> dict[str, Any]:
    """Plant one canary per pattern; detection and redaction must both hold."""
    checks: list[dict[str, Any]] = []
    for case in CANARY_FIXTURE:
        kind, text = case["kind"], case["text"]
        detected = kind in {finding["kind"] for finding in scan_text(text)}
        redacted, counts = redact_text(text)
        residual = scan_text(redacted)
        checks.append({
            "kind": kind,
            "detected": detected,
            "redacted_clean": not residual,
            "residual": len(residual),
            "redactions": counts.get(kind, 0),
        })
    passed = all(c["detected"] and c["redacted_clean"] for c in checks)
    return {
        "schema": GATE_SCHEMA,
        "gate": "canary-redaction",
        "passed": passed,
        "cases": len(checks),
        "checks": checks,
    }


def gate_trace(text: str) -> tuple[dict[str, Any], str]:
    """Gate one trace body: redact, rescan, fail closed on any residual."""
    findings = scan_text(text)
    counts = dict(sorted(Counter(finding["kind"] for finding in findings).items()))
    redacted, redactions = redact_text(text)
    residual = scan_text(redacted)
    receipt = {
        "passed": not residual,
        "findings": counts,
        "redactions": redactions,
        "residual": len(residual),
    }
    return receipt, redacted


# ---------------------------------------------------------------------------
# Poll: index -> filter -> fetch -> gate -> local mirror
# ---------------------------------------------------------------------------

def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def _load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema": SCHEMA, "accepted": {}}
    try:
        state = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise HarvestError(f"unreadable state {path}: {exc}") from exc
    if not isinstance(state, dict) or not isinstance(state.get("accepted"), dict):
        raise HarvestError(f"bad state shape in {path}")
    return state


def _same_origin(index_url: str, file_url: str) -> bool:
    return urlsplit(index_url).netloc == urlsplit(file_url).netloc


def run_poll(
    out_dir: Path,
    *,
    index_url: str = INDEX_URL,
    fetch: Callable[[str], bytes] | None = None,
    now: float | None = None,
    allowed_outcomes: Sequence[str] = DEFAULT_ALLOWED_OUTCOMES,
    min_steps: int = DEFAULT_MIN_STEPS,
    min_bytes: int = DEFAULT_MIN_BYTES,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_new: int | None = None,
) -> dict[str, Any]:
    """One watch-only poll; returns the receipt and updates the local mirror."""
    if fetch is None:
        fetch = fetch_bytes
    gate = canary_eval()
    if not gate["passed"]:
        failed = [c["kind"] for c in gate["checks"]
                  if not (c["detected"] and c["redacted_clean"])]
        raise HarvestError(f"canary-redaction eval gate failed: {failed}")

    raw_index = fetch(index_url)
    index_sha256 = hashlib.sha256(raw_index).hexdigest()
    rows = parse_index(raw_index)

    out_dir = Path(out_dir)
    state_path = out_dir / "state.json"
    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    state = _load_state(state_path)
    accepted: dict[str, dict[str, Any]] = dict(state["accepted"])

    index_by_id = {str(row["id"]): row for row in rows}

    # Watch-only mirror discipline: a trace that left the index goes away.
    pruned: list[str] = []
    for trace_id in sorted(set(accepted) - set(index_by_id)):
        trace_file = traces_dir / f"{trace_id}.jsonl"
        trace_file.unlink(missing_ok=True)
        accepted.pop(trace_id, None)
        pruned.append(trace_id)

    filter_kwargs = {
        "allowed_outcomes": allowed_outcomes,
        "min_steps": min_steps,
        "min_bytes": min_bytes,
        "max_bytes": max_bytes,
    }
    high_signal_ids = {str(row["id"]) for row in rows
                       if high_signal(row, **filter_kwargs)}
    candidates = [row for row in rows
                  if str(row["id"]) in high_signal_ids
                  and str(row["id"]) not in accepted]
    candidates.sort(key=lambda row: (row.get("published") or 0, str(row["id"])))
    if max_new is not None:
        candidates = candidates[:max_new]

    accepted_new: list[str] = []
    rejected: list[dict[str, Any]] = []
    fetched = 0
    polled_at = now if now is not None else time.time()

    for row in candidates:
        trace_id = str(row["id"])
        file_url = str(row["file"])
        if not _same_origin(index_url, file_url):
            rejected.append({"id": trace_id, "reason": "file url is off-origin"})
            continue
        try:
            raw_trace = fetch(file_url)
            fetched += 1
            events, text = parse_trace(raw_trace)
        except HarvestError as exc:
            rejected.append({"id": trace_id, "reason": f"fetch/parse: {exc}"})
            continue
        gate_receipt, sanitized = gate_trace(text)
        if not gate_receipt["passed"]:
            rejected.append({
                "id": trace_id,
                "reason": "canary-redaction gate residual",
                "residual": gate_receipt["residual"],
            })
            continue
        (traces_dir / f"{trace_id}.jsonl").write_text(sanitized)
        accepted[trace_id] = {
            "id": trace_id,
            "url": row.get("url"),
            "file": file_url,
            "title": row.get("title"),
            "harness": row.get("harness"),
            "model": row.get("model"),
            "outcome": row.get("outcome"),
            "steps": row.get("steps"),
            "bytes": row.get("bytes"),
            "published": row.get("published"),
            "events": len(events),
            "redactions": gate_receipt["redactions"],
            "accepted_at": polled_at,
        }
        accepted_new.append(trace_id)

    state.update({
        "schema": SCHEMA,
        "index_url": index_url,
        "index_sha256": index_sha256,
        "polled_at": polled_at,
        "accepted": accepted,
        "rejected": rejected,
    })
    _write_json(state_path, state)

    receipt = {
        "schema": SCHEMA,
        "index_url": index_url,
        "index_sha256": index_sha256,
        "polled_at": polled_at,
        "index_rows": len(rows),
        "high_signal": len(high_signal_ids),
        "already_accepted": len(set(accepted) & set(index_by_id)) - len(accepted_new),
        "new_candidates": len(candidates),
        "traces_fetched": fetched,
        "accepted_new": accepted_new,
        "pruned": pruned,
        "rejected": rejected,
        "gate": {"name": "canary-redaction", "passed": gate["passed"],
                 "cases": gate["cases"]},
        "totals": {
            "accepted": len(accepted),
            "traces_on_disk": len(list(traces_dir.glob("*.jsonl"))),
        },
    }
    _write_json(out_dir / "receipt.json", receipt)
    return receipt


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Watch-only commontraces.org export harvester (#16128)")
    sub = parser.add_subparsers(dest="command", required=True)

    gate_cmd = sub.add_parser(
        "eval-gate", help="run the canary-redaction eval gate")
    gate_cmd.add_argument("--out", type=Path, help="write the gate receipt JSON here")

    poll_cmd = sub.add_parser(
        "poll", help="poll the export index, fetch high-signal traces, run the gate")
    poll_cmd.add_argument("--out-dir", type=Path, required=True)
    poll_cmd.add_argument("--index-url", default=INDEX_URL)
    poll_cmd.add_argument("--min-steps", type=int, default=DEFAULT_MIN_STEPS)
    poll_cmd.add_argument("--min-bytes", type=int, default=DEFAULT_MIN_BYTES)
    poll_cmd.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    poll_cmd.add_argument("--max-new", type=int, default=None)

    args = parser.parse_args(argv)
    if args.command == "eval-gate":
        gate = canary_eval()
        if args.out:
            _write_json(args.out, gate)
        print(json.dumps({"gate": gate["gate"], "passed": gate["passed"],
                          "cases": gate["cases"]}))
        return 0 if gate["passed"] else 1

    try:
        receipt = run_poll(
            args.out_dir,
            index_url=args.index_url,
            min_steps=args.min_steps,
            min_bytes=args.min_bytes,
            max_bytes=args.max_bytes,
            max_new=args.max_new,
        )
    except HarvestError as exc:
        print(f"commontraces-watch: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "index_rows": receipt["index_rows"],
        "high_signal": receipt["high_signal"],
        "accepted_new": receipt["accepted_new"],
        "pruned": receipt["pruned"],
        "rejected": len(receipt["rejected"]),
        "gate_passed": receipt["gate"]["passed"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
