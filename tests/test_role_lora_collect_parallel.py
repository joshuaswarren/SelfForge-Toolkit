"""Parity tests for the needle-gated secret scans in commontraces_watch and the
fork-pool row collection in role_lora: findings, redactions, row order, drops
and counters must be identical to the serial multi-pass implementation."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import commontraces_watch as cw  # noqa: E402
import role_lora as rl  # noqa: E402

from collections import Counter  # noqa: E402


# Verbatim pre-PR scan_text / redact_text / _collect as the reference.
def _ref_scan(text):
    findings = []
    for pattern in cw.SECRET_PATTERNS:
        for match in pattern.regex.finditer(text):
            findings.append({"kind": pattern.kind, "start": match.start(),
                             "end": match.end()})
    findings.sort(key=lambda f: (f["start"], f["end"], f["kind"]))
    return findings


def _ref_redact(text):
    counts, redacted = {}, text
    for pattern in cw.SECRET_PATTERNS:
        redacted, hits = pattern.regex.subn(cw.REDACTED.format(kind=pattern.kind), redacted)
        if hits:
            counts[pattern.kind] = counts.get(pattern.kind, 0) + hits
    return redacted, counts


def _ref_collect(role, sources, max_chars):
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


TEXTS = [c["text"] for c in cw.CANARY_FIXTURE] + [
    "Authorization: Bea" + "rer " + "x" * 40 + " ends the header",
    "see https://u:p@h.example/x and /home/jd/x.py mail a.b@example.com " + "sk-" + "k" * 20,
    "token ghp_" + "a" * 30 + " AKIA" + "B" * 16 + " xoxb-" + "1" * 12
    + " eyJ" + "a" * 12 + "." + "b" * 12 + "." + "c" * 12,
    "win path C:\\Users\\jdoe\\file.txt then " + "CANARY-zzzzzz in the footer",
    "overlapping github_pat_" + "g" * 22 + " inside https://u:pw@host/p with an email q@w.io",
    "clean prose with no secrets at all, just words and numbers 42 1337",
    "",
    "a" * 5000,
]


def test_every_pattern_has_a_needle():
    assert set(cw._NEEDLES) == {p.kind for p in cw.SECRET_PATTERNS}


def test_every_canary_fires_its_needle():
    # If a needle missed its kind's canary the gate would silently skip the scan.
    for case in cw.CANARY_FIXTURE:
        needles = cw._NEEDLES[case["kind"]]
        haystack = case["text"].lower() if case["kind"] in cw._FOLDED_NEEDLES else case["text"]
        assert any(n in haystack for n in needles), case["kind"]


def test_scan_text_matches_reference():
    for text in TEXTS:
        assert cw.scan_text(text) == _ref_scan(text), text[:60]


def test_redact_text_matches_reference():
    for text in TEXTS:
        assert cw.redact_text(text) == _ref_redact(text), text[:60]


def _traces(path, n, secret_every=29):
    LOG = ("job 17 failed: tests/test_io.py::test_seek timed out after 30 s; "
           "log https://ci.e/x at /home/jd/run.log by omar@x.com")
    triage = {"action": "fix", "severity": "p1",
              "evidence": "tests/test_io.py::test_seek timed out"}
    rows = []
    for i in range(n):
        content = LOG + (f" leaked sk-canary{i:016d}" if secret_every and i % secret_every == 0 else "")
        rows.append({"schema": rl.TRACE_SCHEMA, "trace_id": f"t{i}", "task_id": f"task-{i}",
                     "role": "triage", "verified_by": "ci",
                     "messages": [{"role": "user", "content": content}],
                     "target": json.dumps(triage)})
    rows.append({"schema": rl.TRACE_SCHEMA, "trace_id": "b", "task_id": "b", "role": "triage",
                 "verified_by": "ci", "messages": [{"role": "assistant", "content": "x"}],
                 "target": json.dumps(triage)})
    rows.append({"schema": rl.TRACE_SCHEMA, "trace_id": "r", "task_id": "r", "role": "sentinel",
                 "verified_by": "ci", "messages": [{"role": "user", "content": "x"}],
                 "target": json.dumps({"verdict": "ok", "kind": "none", "evidence": ""})})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_collect_pool_matches_serial(tmp_path):
    src = _traces(tmp_path / "t.jsonl", 90)
    ref = _ref_collect("triage", [("trace", src)], 8000)
    for workers in (1, 4, 0):
        rows, dropped, redacted = rl._collect("triage", [("trace", src)], 8000, workers=workers)
        assert rows == ref[0]
        assert dict(dropped) == dict(ref[1])
        assert dict(redacted) == dict(ref[2])


def test_row_order_is_source_order(tmp_path):
    src = _traces(tmp_path / "t.jsonl", 90, secret_every=0)
    rows, _, _ = rl._collect("triage", [("trace", src)], 8000, workers=4)
    assert [r["task_id"] for r in rows] == [f"task-{i}" for i in range(90)]


def test_redactions_counted_on_refused_rows(tmp_path):
    src = _traces(tmp_path / "t.jsonl", 4)
    ref = _ref_collect("triage", [("trace", src)], 100)
    assert ref[1]["longer than the role's context"] == 4
    assert ref[2]["home_path"] == 4  # every row redacts before the length refusal
    for workers in (1, 4):
        _, dropped, redacted = rl._collect("triage", [("trace", src)], 100, workers=workers)
        assert dict(redacted) == dict(ref[2])
        assert dict(dropped) == dict(ref[1])


def test_small_corpus_stays_serial():
    assert rl._pool_width(0, 10) == 1
    assert rl._pool_width(1, 5000) == 1
    assert rl._pool_width(0, 5000) >= 1
    assert rl._pool_width(3, 5000) == 3
