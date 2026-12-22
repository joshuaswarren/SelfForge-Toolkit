"""Watch-only commontraces.org export harvester + canary-redaction gate (#16128)."""
import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
import commontraces_watch as cw  # noqa: E402

INDEX_URL = cw.INDEX_URL
TRACE_BASE = "https://files.commontraces.org/traces"


def _row(trace_id="t1", **overrides):
    row = {
        "id": trace_id,
        "kind": "trace",
        "title": "Fix crash in parser",
        "notes": "",
        "outcome": "worked",
        "harness": "codex",
        "model": "gpt-6.3-astra",
        "steps": 40,
        "pictures": 0,
        "bytes": 30_000,
        "published": 100,
        "url": f"https://commontraces.org/item/{trace_id}",
        "file": f"{TRACE_BASE}/{trace_id}.jsonl.gz",
        "feedback": [],
    }
    row.update(overrides)
    return row


def _index_bytes(rows):
    return gzip.compress(
        ("\n".join(json.dumps(r) for r in rows) + "\n").encode())


def _trace_bytes(events):
    return ("\n".join(json.dumps(e) for e in events) + "\n").encode()


def _session(name="Fix crash"):
    return {"type": "session", "harness": "codex", "id": "s1",
            "name": name, "model": "gpt-6.3-astra"}


class FakeBucket:
    """In-memory files.commontraces.org: GET-only fetcher + call log."""

    def __init__(self, rows, files):
        self.rows = rows
        self.files = files
        self.calls = []

    def __call__(self, url):
        self.calls.append(url)
        if url == INDEX_URL:
            return _index_bytes(self.rows)
        if url not in self.files:
            raise cw.HarvestError(f"GET {url}: 404")
        return self.files[url]

    def fetch_count(self, prefix):
        return sum(1 for url in self.calls if url.startswith(prefix))


# ---------------------------------------------------------------------------
# index parsing
# ---------------------------------------------------------------------------

def test_parse_index_reads_gzip_and_plain_jsonl():
    rows = [_row("t1"), _row("t2", outcome="unsure")]
    payload = "\n".join(json.dumps(r) for r in rows) + "\n"
    parsed = cw.parse_index(gzip.compress(payload.encode()))
    assert [r["id"] for r in parsed] == ["t1", "t2"]
    assert [r["id"] for r in cw.parse_index(payload.encode())] == ["t1", "t2"]


def test_parse_index_rejects_bad_lines_and_unsafe_ids():
    with pytest.raises(cw.HarvestError):
        cw.parse_index(b"{not json}\n")
    with pytest.raises(cw.HarvestError):
        cw.parse_index(b'{"id": "ok"}\n')
    with pytest.raises(cw.HarvestError):
        cw.parse_index(b'{"id": "../evil", "file": "https://x/y"}\n')


def test_parse_trace_requires_leading_session_event():
    events, text = cw.parse_trace(_trace_bytes([_session()]))
    assert events[0]["type"] == "session"
    assert "Fix crash" in text
    gz_events, _ = cw.parse_trace(gzip.compress(_trace_bytes([_session()])))
    assert gz_events[0]["type"] == "session"
    with pytest.raises(cw.HarvestError):
        cw.parse_trace(_trace_bytes([{"type": "message"}]))
    with pytest.raises(cw.HarvestError):
        cw.parse_trace(b"{broken\n")


# ---------------------------------------------------------------------------
# high-signal filter
# ---------------------------------------------------------------------------

def test_high_signal_accepts_a_worked_coding_trace():
    assert cw.index_row_problems(_row()) == []
    assert cw.high_signal(_row())


@pytest.mark.parametrize("overrides, needle", [
    ({"outcome": "unsure"}, "outcome"),
    ({"outcome": "partly"}, "outcome"),
    ({"outcome": "failed"}, "outcome"),
    ({"steps": 11}, "steps"),
    ({"bytes": 19_999}, "bytes"),
    ({"bytes": 24_000_001}, "bytes"),
    ({"title": "write a poem about the sea", "notes": ""}, "coding cue"),
    ({"kind": "feedback"}, "kind"),
])
def test_high_signal_rejects_low_signal_rows(overrides, needle):
    problems = cw.index_row_problems(_row(**overrides))
    assert any(needle in p for p in problems), problems


def test_high_signal_reads_notes_for_the_coding_cue():
    row = _row(title="tidy up the workspace", notes="refactor the CLI script")
    assert cw.high_signal(row)


# ---------------------------------------------------------------------------
# canary-redaction eval gate
# ---------------------------------------------------------------------------

def test_fixture_covers_every_secret_pattern():
    fixture_kinds = {case["kind"] for case in cw.CANARY_FIXTURE}
    pattern_kinds = {pattern.kind for pattern in cw.SECRET_PATTERNS}
    assert fixture_kinds == pattern_kinds


def test_canary_eval_passes_for_every_planted_canary():
    gate = cw.canary_eval()
    assert gate["passed"] is True
    assert gate["cases"] == len(cw.CANARY_FIXTURE)
    for check in gate["checks"]:
        assert check["detected"], check
        assert check["redacted_clean"], check
        assert check["redactions"] >= 1, check


def test_canary_eval_fails_when_a_pattern_is_missing(monkeypatch):
    monkeypatch.setattr(
        cw, "SECRET_PATTERNS",
        tuple(p for p in cw.SECRET_PATTERNS if p.kind != "openai_key"))
    gate = cw.canary_eval()
    assert gate["passed"] is False
    missed = {c["kind"] for c in gate["checks"] if not c["detected"]}
    assert "openai_key" in missed


def test_scan_and_redact_remove_secrets_and_leave_clean_text():
    dirty = ("Authorization: " + "Bea" + "rer " + "CANARYtoken0123456789 and "
             "key sk-canary0123456789abcd and mail canary.person@example.com")
    kinds = {finding["kind"] for finding in cw.scan_text(dirty)}
    assert {"bearer_token", "openai_key", "email"} <= kinds
    redacted, counts = cw.redact_text(dirty)
    assert counts["openai_key"] == 1
    assert "sk-canary0123456789abcd" not in redacted
    assert "canary.person@example.com" not in redacted
    assert "[REDACTED:openai_key]" in redacted
    assert cw.scan_text(redacted) == []


def test_gate_trace_reports_findings_and_returns_redacted_copy():
    dirty = "export OPENAI_API_KEY=sk-canary0123456789abcd"
    receipt, sanitized = cw.gate_trace(dirty)
    assert receipt["passed"] is True
    assert receipt["findings"] == {"openai_key": 1}
    assert receipt["redactions"] == {"openai_key": 1}
    assert receipt["residual"] == 0
    assert "sk-canary0123456789abcd" not in sanitized
    clean_receipt, clean_text = cw.gate_trace("nothing here")
    assert clean_receipt == {"passed": True, "findings": {},
                             "redactions": {}, "residual": 0}
    assert clean_text == "nothing here"


def test_gate_trace_fails_closed_when_redaction_leaves_residue(monkeypatch):
    monkeypatch.setattr(cw, "redact_text", lambda text: (text, {}))
    receipt, _ = cw.gate_trace("key sk-canary0123456789abcd here")
    assert receipt["passed"] is False
    assert receipt["residual"] > 0
    assert receipt["findings"] == {"openai_key": 1}


# ---------------------------------------------------------------------------
# poll lifecycle
# ---------------------------------------------------------------------------

def _clean_trace():
    return _trace_bytes([
        _session("Add tests for the CLI"),
        {"type": "message", "message": {"role": "user", "content": "add tests"}},
    ])


def _dirty_trace():
    return _trace_bytes([
        _session("Fix crash in parser"),
        {"type": "message", "message": {
            "role": "assistant",
            "content": "export OPENAI_API_KEY=sk-canary0123456789abcd",
        }},
    ])


def test_run_poll_accepts_gated_traces_and_writes_redacted_mirror(tmp_path):
    rows = [_row("t1"), _row("t2", published=50, title="Add tests for the CLI"),
            _row("t3", steps=2)]
    bucket = FakeBucket(rows, {
        f"{TRACE_BASE}/t1.jsonl.gz": _dirty_trace(),
        f"{TRACE_BASE}/t2.jsonl.gz": gzip.compress(_clean_trace()),
    })
    receipt = cw.run_poll(tmp_path, fetch=bucket, now=1000.0)

    assert receipt["index_rows"] == 3
    assert receipt["high_signal"] == 2
    assert set(receipt["accepted_new"]) == {"t1", "t2"}
    assert receipt["rejected"] == []
    assert receipt["pruned"] == []
    assert receipt["gate"] == {"name": "canary-redaction", "passed": True,
                               "cases": len(cw.CANARY_FIXTURE)}

    stored_t1 = (tmp_path / "traces" / "t1.jsonl").read_text()
    assert "[REDACTED:openai_key]" in stored_t1
    assert "sk-canary0123456789abcd" not in stored_t1
    stored_t2 = (tmp_path / "traces" / "t2.jsonl").read_text()
    assert stored_t2 == _clean_trace().decode()

    state = json.loads((tmp_path / "state.json").read_text())
    assert state["accepted"]["t1"]["redactions"] == {"openai_key": 1}
    assert state["accepted"]["t1"]["events"] == 2
    assert state["polled_at"] == 1000.0

    # No raw secret anywhere under the mirror, only the redacted copy.
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert "sk-canary0123456789abcd" not in path.read_text()
    assert bucket.fetch_count(f"{TRACE_BASE}/t1.jsonl.gz") == 1
    assert bucket.fetch_count(f"{TRACE_BASE}/t2.jsonl.gz") == 1
    assert bucket.fetch_count(f"{TRACE_BASE}/t3.jsonl.gz") == 0


def test_run_poll_is_incremental_on_a_second_poll(tmp_path):
    rows = [_row("t1"), _row("t2", title="Add tests for the CLI")]
    files = {f"{TRACE_BASE}/t1.jsonl.gz": _dirty_trace(),
             f"{TRACE_BASE}/t2.jsonl.gz": _clean_trace()}
    first = cw.run_poll(tmp_path, fetch=FakeBucket(rows, files), now=1000.0)
    assert len(first["accepted_new"]) == 2

    bucket = FakeBucket(rows, files)
    second = cw.run_poll(tmp_path, fetch=bucket, now=2000.0)
    assert second["accepted_new"] == []
    assert second["already_accepted"] == 2
    assert second["traces_fetched"] == 0
    assert bucket.fetch_count(TRACE_BASE) == 0
    assert bucket.calls == [INDEX_URL]


def test_run_poll_prunes_traces_dropped_from_the_index(tmp_path):
    rows = [_row("t1"), _row("t2", title="Add tests for the CLI")]
    files = {f"{TRACE_BASE}/t1.jsonl.gz": _dirty_trace(),
             f"{TRACE_BASE}/t2.jsonl.gz": _clean_trace()}
    cw.run_poll(tmp_path, fetch=FakeBucket(rows, files), now=1000.0)

    new_rows = [_row("t2", title="Add tests for the CLI"),
                _row("t3", title="Refactor the build script")]
    new_files = dict(files)
    new_files[f"{TRACE_BASE}/t3.jsonl.gz"] = _clean_trace()
    third = cw.run_poll(tmp_path, fetch=FakeBucket(new_rows, new_files), now=3000.0)

    assert third["pruned"] == ["t1"]
    assert third["accepted_new"] == ["t3"]
    assert not (tmp_path / "traces" / "t1.jsonl").exists()
    assert (tmp_path / "traces" / "t3.jsonl").exists()
    assert third["totals"] == {"accepted": 2, "traces_on_disk": 2}
    state = json.loads((tmp_path / "state.json").read_text())
    assert set(state["accepted"]) == {"t2", "t3"}


def test_run_poll_rejects_bad_traces_and_off_origin_files(tmp_path):
    rows = [
        _row("t1"),
        _row("t2", file="https://evil.example.com/x.jsonl.gz"),
        _row("t3"),
    ]
    bucket = FakeBucket(rows, {
        f"{TRACE_BASE}/t1.jsonl.gz": b"{broken json\n",
        f"{TRACE_BASE}/t3.jsonl.gz": _clean_trace(),
    })
    receipt = cw.run_poll(tmp_path, fetch=bucket, now=1000.0)

    assert receipt["accepted_new"] == ["t3"]
    reasons = {r["id"]: r["reason"] for r in receipt["rejected"]}
    assert "fetch/parse" in reasons["t1"]
    assert reasons["t2"] == "file url is off-origin"
    assert not (tmp_path / "traces" / "t1.jsonl").exists()
    assert bucket.fetch_count("https://evil.example.com") == 0


def test_run_poll_refuses_when_the_canary_gate_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(cw, "canary_eval", lambda: {
        "gate": "canary-redaction", "passed": False, "cases": 1,
        "checks": [{"kind": "openai_key", "detected": False,
                    "redacted_clean": False}],
    })
    calls = []

    def fake_fetch(url):
        calls.append(url)
        return b""

    with pytest.raises(cw.HarvestError):
        cw.run_poll(tmp_path, fetch=fake_fetch)
    assert calls == []
    assert not (tmp_path / "state.json").exists()


# ---------------------------------------------------------------------------
# watch-only GET
# ---------------------------------------------------------------------------

class _FakeResponse:
    def __init__(self, body):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_fetch_bytes_issues_only_a_get(monkeypatch):
    seen = []

    def fake_urlopen(request, timeout=None):
        seen.append(request)
        return _FakeResponse(b"payload")

    monkeypatch.setattr(cw.urllib.request, "urlopen", fake_urlopen)
    assert cw.fetch_bytes(INDEX_URL) == b"payload"
    assert len(seen) == 1
    assert seen[0].get_method() == "GET"
    assert any(cw.USER_AGENT in (value or "")
               for value in seen[0].headers.values())


def test_fetch_bytes_wraps_url_errors(monkeypatch):
    def boom(request, timeout=None):
        raise cw.urllib.error.URLError("network down")

    monkeypatch.setattr(cw.urllib.request, "urlopen", boom)
    with pytest.raises(cw.HarvestError):
        cw.fetch_bytes(INDEX_URL)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_eval_gate_writes_receipt_and_exits_zero(tmp_path, capsys):
    out = tmp_path / "gate.json"
    assert cw.main(["eval-gate", "--out", str(out)]) == 0
    gate = json.loads(out.read_text())
    assert gate["passed"] is True
    assert gate["cases"] == len(cw.CANARY_FIXTURE)
    printed = json.loads(capsys.readouterr().out)
    assert printed == {"gate": "canary-redaction", "passed": True,
                       "cases": len(cw.CANARY_FIXTURE)}


def test_cli_poll_runs_and_returns_harvest_error_exit_code(tmp_path, monkeypatch, capsys):
    rows = [_row("t1")]
    bucket = FakeBucket(rows, {f"{TRACE_BASE}/t1.jsonl.gz": _clean_trace()})
    monkeypatch.setattr(cw, "fetch_bytes", bucket)
    assert cw.main(["poll", "--out-dir", str(tmp_path / "out")]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["accepted_new"] == ["t1"]
    assert (tmp_path / "out" / "receipt.json").exists()

    def broken(url):
        raise cw.HarvestError("offline")

    monkeypatch.setattr(cw, "fetch_bytes", broken)
    assert cw.main(["poll", "--out-dir", str(tmp_path / "out2")]) == 2
    assert "commontraces-watch: offline" in capsys.readouterr().err
