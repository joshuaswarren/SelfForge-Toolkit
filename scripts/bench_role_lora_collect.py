#!/usr/bin/env python3
"""ABBA bench: role_lora._collect serial+ungated vs fork-pool+needle-gated.

Serial arm: the pre-PR `_collect` loop verbatim, with `secret_scan.redact_text`
monkeypatched to the pre-PR 13-pass version — the full old path.
Fast arm: `_collect(workers=0)` (auto fork pool) over the needle-gated scans.
Parity of rows/dropped/redacted is asserted every round.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import commontraces_watch as secret_scan  # noqa: E402
import role_lora as rl  # noqa: E402

SOURCES, ITEMS_PER_SOURCE = 6, 150
ROUNDS = 8

LOG = ("job 17 failed: tests/test_io.py::test_seek timed out after 30 s on "
       "runner-4; full log https://ci.internal.example/builds/8841 tail saved "
       "to /home/jdawn/runs/8841.log, contact omar.khan@example.com — the agent "
       "retried github checkout twice before the io flush landed\n"
       + "step %4d: ok, kernel probes at 12.4 ms, io-wait 0.3%%, rss stable\n" * 18 % tuple(range(18)))
TRIAGE = {"action": "fix", "severity": "p1",
          "evidence": "tests/test_io.py::test_seek timed out"}
FINE = {"verdict": "ok", "kind": "none", "evidence": ""}


def _ref_redact(text):  # verbatim pre-PR redact_text
    counts = {}
    redacted = text
    for pattern in secret_scan.SECRET_PATTERNS:
        redacted, hits = pattern.regex.subn(
            secret_scan.REDACTED.format(kind=pattern.kind), redacted)
        if hits:
            counts[pattern.kind] = counts.get(pattern.kind, 0) + hits
    return redacted, counts


def _ref_collect(role, sources, max_chars):  # verbatim pre-PR _collect
    rows, dropped, redacted = [], Counter(), Counter()
    for kind, path in sources:
        for item in rl.READERS[kind](Path(path), role, max_chars):
            try:
                if isinstance(item, str):
                    raise rl.Refused(item)
                rows.append(rl._row(role, item, kind, max_chars, redacted))
            except rl.Refused as why:
                dropped[str(why)] += 1
    return rows, dropped, redacted


def _trace(n, role="triage", target=None, extra_msgs=()):
    body = json.dumps(target if target is not None else TRIAGE)
    return {"schema": rl.TRACE_SCHEMA, "trace_id": f"t{n}", "task_id": f"task-{n}",
            "role": role, "verified_by": "ci verify",
            "messages": [{"role": "user", "content": f"{LOG} run {n}"},
                         {"role": "assistant", "content": f"triaging run {n} now"},
                         *extra_msgs,
                         {"role": "user", "content": f"verdict for run {n}?"}],
            "target": body}


def _corpus(root: Path) -> list[tuple[str, Path]]:
    sources = []
    n = 0
    for s in range(SOURCES):
        rows = []
        for _ in range(ITEMS_PER_SOURCE):
            n += 1
            rows.append(_trace(n))
            if n % 17 == 0:  # refused: last turn not user
                rows.append({**_trace(90000 + n),
                             "messages": [{"role": "assistant", "content": "no"}]})
            if n % 23 == 0:  # refused: another role
                rows.append(_trace(91000 + n, role="sentinel", target=FINE))
            if n % 29 == 0:  # secret in the context
                rows.append({**_trace(92000 + n),
                             "messages": [{"role": "user", "content":
                                           f"{LOG} leaked key sk-canary{n:016d}"}]})
        path = root / f"traces-{s}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        sources.append(("trace", path))
    return sources


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="role_lora_bench_"))
    sources = _corpus(root)
    max_chars = 8000
    old_redact = secret_scan.redact_text
    times = {"serial": [], "pooled": []}
    for r in range(ROUNDS):
        for arm in ("serial", "pooled") if r % 2 == 0 else ("pooled", "serial"):
            t0 = time.perf_counter()
            if arm == "serial":
                secret_scan.redact_text = _ref_redact
                try:
                    got = _ref_collect("triage", sources, max_chars)
                finally:
                    secret_scan.redact_text = old_redact
            else:
                got = rl._collect("triage", sources, max_chars, workers=0)
            times[arm].append(time.perf_counter() - t0)
            if arm == "serial":
                ref = got
            else:
                assert got[0] == ref[0], "rows differ"
                assert dict(got[1]) == dict(ref[1]), "dropped differs"
                assert dict(got[2]) == dict(ref[2]), "redacted differs"
    a = sum(times["serial"]) / len(times["serial"]) * 1e3
    b = sum(times["pooled"]) / len(times["pooled"]) * 1e3
    print(f"serial {a:.1f} ms  pooled {b:.1f} ms  speedup {a / b:.2f}x"
          f"  ({ROUNDS} rounds, parity asserted, {len(ref[0])} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
