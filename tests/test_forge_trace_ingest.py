"""Unit tests for SelfForge-Toolkit forge-trace-harvest ingestion (Goal G53)."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from scripts import prepare_corpus
from selfforge import forge_trace_ingest as ingest_mod

ROOT = Path(__file__).resolve().parents[1]
T0 = datetime(2027, 1, 1, 8, 0, 0, tzinfo=UTC)
T1 = datetime(2027, 1, 1, 9, 0, 0, tzinfo=UTC)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_jsonl(path: Path, rows: list[object]) -> Path:
    lines = [
        row if isinstance(row, str) else json.dumps(row, ensure_ascii=False)
        for row in rows
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def _passing_flat(prompt: str = "Explain Python generators.", response: str = "Generators yield lazily.", **extra):
    return {"prompt": prompt, "response": response, "verified": True, **extra}


def _passing_chat(user: str = "How do I sort a list?", assistant: str = "Use sorted() or list.sort().", **extra):
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "verified": True,
        **extra,
    }


def test_ingests_verified_passing_variants_and_writes_matching_provenance(tmp_path):
    traces = _write_jsonl(
        tmp_path / "harvest.jsonl",
        [
            _passing_flat(),
            _passing_chat(),
            {"instruction": "Define a set.", "output": "An unordered collection of unique items.", "tests_passed": True},
            {"task": "Reverse a string.", "solution": "Use s[::-1].", "verdict": "pass", "finish_reason": "stop"},
            {"prompt": "Check dict lookup.", "response": "Average O(1).", "status": "passed"},
            {"prompt": "Merge record.", "response": "Applied patch cleanly.", "outcome": "merged"},
            {
                "messages": [{"role": "user", "content": "Compare tuple vs list."}],
                "chosen": [{"role": "assistant", "content": "Tuples are immutable; lists are mutable."}],
                "rejected": [{"role": "assistant", "content": "They are identical."}],
                "verified": True,
            },
            # Contrastive pair in darkhorse/forge/traces.py string chosen/rejected shape
            {
                "messages": [{"role": "user", "content": "How should I sort without mutating?"}],
                "chosen": "Use sorted(items).",
                "rejected": "Use items.sort().",
                "verified": True,
            },
        ],
    )
    out_dir = tmp_path / "corpus_out"
    report = ingest_mod.ingest_traces([traces], out_dir, now=T0)

    assert report["schema"] == ingest_mod.SCHEMA
    assert report["ok"] is True
    assert report["read"] == 8
    assert report["appended"] == 8
    assert report["duplicates"] == 0
    assert report["rejected"] == {}
    assert report["corpus_rows"] == 8

    corpus_path = out_dir / "corpus.jsonl"
    prov_path = out_dir / "provenance.json"
    assert corpus_path.is_file()
    assert prov_path.is_file()
    assert stat.S_IMODE(corpus_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(prov_path.stat().st_mode) == 0o600

    raw_corpus = corpus_path.read_bytes()
    lines = raw_corpus.splitlines(keepends=True)
    assert len(lines) == 8

    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    assert prov["schema"] == ingest_mod.SCHEMA
    assert prov["corpus_file"] == "corpus.jsonl"
    assert prov["provenance_file"] == "provenance.json"
    assert prov["corpus_rows"] == 8
    assert prov["corpus_sha256"] == _sha(raw_corpus)
    assert prov["source_files"] == [_sha(traces.read_bytes())]
    assert len(prov["entries"]) == 8

    for idx, (line, entry) in enumerate(zip(lines, prov["entries"]), start=1):
        assert entry["content_sha256"] == _sha(line)
        assert entry["source_sha256"] == _sha(traces.read_bytes())
        assert entry["source_line"] == idx
        assert entry["verification"]["passed"] is True
        assert entry["verification"]["ingested_at"] == T0.isoformat(timespec="seconds")

    # No raw input path leaked into corpus.jsonl or provenance.json
    assert str(tmp_path) not in corpus_path.read_text(encoding="utf-8")
    assert str(tmp_path) not in prov_path.read_text(encoding="utf-8")

    # Every emitted row is consumable by SelfForge-Toolkit prepare_corpus.py
    parsed_rows = list(prepare_corpus.rows_from(corpus_path))
    assert len(parsed_rows) == 8
    assert parsed_rows[-1]["chosen"] == [{"role": "assistant", "content": "Use sorted(items)."}]
    assert parsed_rows[-1]["rejected"] == [{"role": "assistant", "content": "Use items.sort()."}]
    for row in parsed_rows:
        msgs = prepare_corpus.row_to_messages(row)
        assert msgs is not None and len(msgs) >= 2

    verified = ingest_mod.verify_corpus_provenance(out_dir)
    assert verified["ok"] is True
    assert verified["corpus_rows"] == 8


def test_rejects_failing_unverified_truncated_excluded_and_malformed_traces(tmp_path):
    traces = _write_jsonl(
        tmp_path / "mixed.jsonl",
        [
            # Failing signals (even when paired with verified=True)
            {"prompt": "p1", "response": "r1", "verified": False},
            {"prompt": "p2", "response": "r2", "verified": True, "tests_passed": False},
            {"prompt": "p3", "response": "r3", "verified": True, "exit_code": 1},
            {"prompt": "p4", "response": "r4", "verified": True, "returncode": 2},
            {"prompt": "p5", "response": "r5", "verified": True, "error": "AssertionError"},
            {"prompt": "p6", "response": "r6", "verified": True, "status": "failed"},
            {"prompt": "p7", "response": "r7", "verified": True, "outcome": "SENT FLAGGED"},
            {"prompt": "p8", "response": "r8", "verified": True, "verdict": "fail"},
            {"prompt": "p9", "response": "r9", "verified": True, "reward": -0.5},
            {"prompt": "p10", "response": "r10", "verified": True, "meta": {"exit_code": 1}},
            {"prompt": "p11", "response": "r11", "verified": True, "ok": False},
            # Unverified (missing positive verification proof)
            {"prompt": "u1", "response": "r1"},
            {"messages": [{"role": "user", "content": "u2"}, {"role": "assistant", "content": "r2"}]},
            {"prompt": "u3", "response": "r3", "verified": "true"},
            {
                "messages": [{"role": "user", "content": "u4"}],
                "chosen": [{"role": "assistant", "content": "good"}],
                "rejected": [{"role": "assistant", "content": "bad"}],
            },
            # Truncated pass
            {"prompt": "t1", "response": "cut off", "verdict": "pass", "finish_reason": "length"},
            {"prompt": "t2", "response": "cut off", "verified": True, "meta": {"finish_reason": "max_tokens"}},
            # Privacy / opt-out exclusions
            _passing_flat("e1", "r1", off_the_record=True),
            _passing_flat("e2", "r2", private=True),
            _passing_flat("e3", "r3", exclude_from_training=True),
            _passing_flat("e4", "r4", meta={"off_the_record": True}),
            # Malformed JSON / payloads
            "not json at all",
            "[]",
            '{"prompt": "dup", "prompt": "dup2", "response": "r", "verified": true}',
            '{"prompt": "nan", "response": "r", "verified": true, "score": NaN}',
            {"prompt": "   ", "response": "r", "verified": True},
            {"messages": [{"role": "user", "content": "only user"}], "verified": True},
            {"messages": [{"role": "unknown_role", "content": "hi"}, {"role": "assistant", "content": "yo"}], "verified": True},
            {"messages": [{"role": "user", "content": "hi"}], "chosen": [], "rejected": [{"role": "assistant", "content": "x"}], "verified": True},
            # One clean verified passing row
            _passing_flat("Explain context managers.", "They manage setup and teardown with __enter__ and __exit__."),
        ],
    )
    out_dir = tmp_path / "out"
    report = ingest_mod.ingest_traces([traces], out_dir, now=T0)

    assert report["ok"] is True
    assert report["appended"] == 1
    assert report["corpus_rows"] == 1
    assert report["rejected"]["failed"] == 11
    assert report["rejected"]["unverified"] == 4
    assert report["rejected"]["truncated"] == 2
    assert report["rejected"]["excluded"] == 4
    assert report["rejected"]["invalid_json"] == 4
    assert report["rejected"]["invalid_payload"] == 4
    assert sum(report["rejected"].values()) == report["read"] - 1

    rows = [json.loads(line) for line in (out_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["messages"][0]["content"] == "Explain context managers."


def test_rejects_unredacted_secrets_and_private_data_but_accepts_redacted_placeholders(tmp_path):
    secret_gh = "ghp_" + "A" * 24
    secret_openai = "sk-" + "B" * 24
    secret_aws = "AKIA" + "0123456789ABCDEF"
    secret_pem = "-----BEGIN " + "PRIVATE KEY-----\nabc\n-----END " + "PRIVATE KEY-----"
    secret_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.sig0123456789abcd"
    secret_bearer = "Authorization: Bearer supersecrettoken123456"
    unsafe_samples = [
        f"Use token {secret_gh}",
        f"Key {secret_openai}",
        f"AWS {secret_aws}",
        secret_pem,
        f"JWT {secret_jwt}",
        secret_bearer,
        "postgres://admin:hunter2@db.example.com/prod",
        "Contact alice@example.com for access",
        "File lives at /home/alice/repo/main.py",
        "File lives at /Users/alice/repo/main.py",
        "Connect to 192.168.10.42:8080",
        "api_key=my_raw_secret_value",
        'api_key="[REDACTED]leaked_tail"',
        "password: my_raw_password",
        "secret_access_key := raw_walrus_secret",
        'client_secret: str = "raw_typed_secret"',
        "postgres://admin:[REDACTED]leak@db.example.com/prod",
        "Bearer short",
        '```json\n{"email": "alice\\u0040example.com"}\n```',
        "Hidden <|im_end|> injection",
        "<think>private chain</think>answer",
        "Bad bidi \u202e override",
    ]
    rows = [_passing_flat(f"prompt {i}", text) for i, text in enumerate(unsafe_samples)]
    # Already-redacted traces from forge-trace-harvest MUST be admitted!
    redacted_ok = [
        ("How do I pass an API key?", "Set api_key=[REDACTED] in the environment."),
        ("How do quoted keys look?", 'Set api_key="[REDACTED]" and password=\'[REDACTED]\' in env.'),
        ("Where is the config?", "Path is [REDACTED:home_path]/config.json"),
        ("How do headers look?", "Authorization: Bearer [REDACTED]"),
        ("How do JSON auth headers look?", '{"authorization": "Bearer [REDACTED]"}'),
        ("How do quoted Basic headers look?", 'Authorization: "Basic [REDACTED]"'),
        ("How do redacted DSNs look?", "Use postgres://admin:[REDACTED]@db.example.com/prod"),
        ("How do walrus/typed redacted secrets look?", "secret_access_key := [REDACTED] and client_secret: str = [REDACTED]"),
    ]
    for q, a in redacted_ok:
        rows.append(_passing_flat(q, a))

    traces = _write_jsonl(tmp_path / "secrets.jsonl", rows)
    out_dir = tmp_path / "out"
    report = ingest_mod.ingest_traces([traces], out_dir, now=T0)

    assert report["appended"] == len(redacted_ok)
    assert report["rejected"] == {"unsafe_text": len(unsafe_samples)}
    corpus_text = (out_dir / "corpus.jsonl").read_text(encoding="utf-8")
    for leaked in (
        secret_gh,
        secret_openai,
        secret_aws,
        "hunter2",
        "alice@example.com",
        "192.168.10.42",
        "my_raw_secret_value",
        "leaked_tail",
        "raw_walrus_secret",
        "raw_typed_secret",
    ):
        assert leaked not in corpus_text


def test_rejects_holdout_contamination(tmp_path):
    holdout = _write_jsonl(
        tmp_path / "holdout.jsonl",
        [
            {
                "task_id": "bench-secret-42",
                "prompt": "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi",
            }
        ],
    )
    traces = _write_jsonl(
        tmp_path / "traces.jsonl",
        [
            _passing_flat(
                "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi",
                "Here is the answer.",
            ),
            _passing_flat("Unrelated prompt", "Unrelated answer", task_id="bench-secret-42"),
            _passing_flat("Heldout split row", "Should not enter", split="test"),
            _passing_flat("Clean question about sorting", "Timsort is O(n log n) worst case."),
        ],
    )
    out_dir = tmp_path / "out"
    report = ingest_mod.ingest_traces([traces], out_dir, holdouts=[holdout], now=T0)

    assert report["appended"] == 1
    assert report["rejected"] == {"contamination": 3}
    assert report["corpus_rows"] == 1


def test_append_deduplication_and_idempotency_across_runs(tmp_path):
    batch1 = _write_jsonl(
        tmp_path / "batch1.jsonl",
        [
            _passing_flat("Q1", "A1"),
            _passing_flat("Q1", "A1"),  # within-batch duplicate
            _passing_flat("Q2", "A2"),
        ],
    )
    out_dir = tmp_path / "out"

    r1 = ingest_mod.ingest_traces([batch1], out_dir, now=T0)
    assert r1["appended"] == 2
    assert r1["duplicates"] == 1
    assert r1["corpus_rows"] == 2
    corpus_after_1 = (out_dir / "corpus.jsonl").read_bytes()
    prov_after_1 = (out_dir / "provenance.json").read_bytes()

    # Second identical run is a byte-identical no-op
    r2 = ingest_mod.ingest_traces([batch1], out_dir, now=T1)
    assert r2["appended"] == 0
    assert r2["duplicates"] == 3
    assert r2["corpus_rows"] == 2
    assert (out_dir / "corpus.jsonl").read_bytes() == corpus_after_1
    assert (out_dir / "provenance.json").read_bytes() == prov_after_1

    # Third incremental run appends only the genuinely new trace
    batch2 = _write_jsonl(
        tmp_path / "batch2.jsonl",
        [
            _passing_flat("Q2", "A2"),  # already in corpus.jsonl
            _passing_flat("Q3", "A3"),  # new
        ],
    )
    r3 = ingest_mod.ingest_traces([batch2], out_dir, now=T1)
    assert r3["appended"] == 1
    assert r3["duplicates"] == 1
    assert r3["corpus_rows"] == 3

    corpus_lines = (out_dir / "corpus.jsonl").read_bytes().splitlines(keepends=True)
    assert len(corpus_lines) == 3
    assert b"".join(corpus_lines[:2]) == corpus_after_1

    prov = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["created_at"] == T0.isoformat(timespec="seconds")
    assert prov["last_ingested_at"] == T1.isoformat(timespec="seconds")
    assert prov["ingest_runs"] == 2
    assert prov["corpus_rows"] == 3
    assert len(prov["entries"]) == 3
    assert prov["source_files"] == [_sha(batch1.read_bytes()), _sha(batch2.read_bytes())]
    assert ingest_mod.verify_corpus_provenance(out_dir)["ok"] is True


def test_interrupted_write_rolls_back_leaving_corpus_and_provenance_consistent(tmp_path, monkeypatch):
    batch1 = _write_jsonl(tmp_path / "b1.jsonl", [_passing_flat("Q1", "A1")])
    batch2 = _write_jsonl(tmp_path / "b2.jsonl", [_passing_flat("Q2", "A2")])
    out_dir = tmp_path / "out"

    ingest_mod.ingest_traces([batch1], out_dir, now=T0)
    before_corpus = (out_dir / "corpus.jsonl").read_bytes()
    before_prov = (out_dir / "provenance.json").read_bytes()

    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src, dst):
        calls["n"] += 1
        # Fail right after corpus.jsonl has been swapped, before provenance.json swaps
        if Path(dst).name == "provenance.json":
            raise OSError("simulated power loss")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    with pytest.raises(OSError, match="simulated power loss"):
        ingest_mod.ingest_traces([batch2], out_dir, now=T1)

    monkeypatch.setattr(os, "replace", real_replace)
    assert (out_dir / "corpus.jsonl").read_bytes() == before_corpus
    assert (out_dir / "provenance.json").read_bytes() == before_prov
    assert ingest_mod.verify_corpus_provenance(out_dir)["ok"] is True

    # Also verify interrupted first write leaves no orphaned corpus.jsonl
    fresh_dir = tmp_path / "fresh_out"
    monkeypatch.setattr(os, "replace", flaky_replace)
    with pytest.raises(OSError, match="simulated power loss"):
        ingest_mod.ingest_traces([batch1], fresh_dir, now=T0)
    monkeypatch.setattr(os, "replace", real_replace)
    assert not (fresh_dir / "corpus.jsonl").exists()
    assert not (fresh_dir / "provenance.json").exists()


def test_refuses_corrupt_or_out_of_sync_existing_state_and_negative_control(tmp_path):
    batch = _write_jsonl(tmp_path / "b1.jsonl", [_passing_flat("Q1", "A1")])
    out_dir = tmp_path / "out"
    ingest_mod.ingest_traces([batch], out_dir, now=T0)

    # Negative control 1: provenance marks verification.passed=False
    prov_path = out_dir / "provenance.json"
    original_prov = prov_path.read_text(encoding="utf-8")
    tampered_prov = json.loads(original_prov)
    tampered_prov["entries"][0]["verification"]["passed"] = False
    prov_path.write_text(json.dumps(tampered_prov), encoding="utf-8")
    with pytest.raises(ingest_mod.IngestRefused, match="passed=true"):
        ingest_mod.verify_corpus_provenance(out_dir)

    # Negative control 2: provenance corpus_rows is a bool instead of int
    tampered_bool = json.loads(original_prov)
    tampered_bool["corpus_rows"] = True
    prov_path.write_text(json.dumps(tampered_bool), encoding="utf-8")
    with pytest.raises(ingest_mod.IngestRefused):
        ingest_mod.verify_corpus_provenance(out_dir)
    prov_path.write_text(original_prov, encoding="utf-8")

    # Negative control 3: tamper corpus.jsonl without updating provenance.json
    with (out_dir / "corpus.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"messages": [{"role": "user", "content": "bad"}, {"role": "assistant", "content": "tampered"}], "verified": True}) + "\n")

    with pytest.raises(ingest_mod.IngestRefused):
        ingest_mod.verify_corpus_provenance(out_dir)

    batch2 = _write_jsonl(tmp_path / "b2.jsonl", [_passing_flat("Q2", "A2")])
    with pytest.raises(ingest_mod.IngestRefused):
        ingest_mod.ingest_traces([batch2], out_dir, now=T1)

    # Missing provenance alongside existing corpus is also refused
    (out_dir / "provenance.json").unlink()
    with pytest.raises(ingest_mod.IngestRefused):
        ingest_mod.ingest_traces([batch2], out_dir, now=T1)


def test_directory_input_and_zero_passing_fresh_run(tmp_path):
    traces_dir = tmp_path / "traces_dir"
    traces_dir.mkdir()
    _write_jsonl(traces_dir / "a.jsonl", [{"prompt": "fail", "response": "nope", "status": "failed"}])
    _write_jsonl(traces_dir / "b.jsonl", [{"prompt": "unverified", "response": "nope"}])

    out_dir = tmp_path / "empty_out"
    report = ingest_mod.ingest_traces([traces_dir], out_dir, now=T0)
    assert report["ok"] is True
    assert report["appended"] == 0
    assert report["corpus_rows"] == 0
    assert (out_dir / "corpus.jsonl").read_bytes() == b""
    assert ingest_mod.verify_corpus_provenance(out_dir)["ok"] is True


def test_cli_ingest_verify_and_refusal_exit_codes(tmp_path):
    traces = _write_jsonl(tmp_path / "harvest.jsonl", [_passing_flat("CLI prompt", "CLI answer")])
    out_dir = tmp_path / "cli_out"
    script = ROOT / "scripts" / "forge_trace_ingest.py"

    proc = subprocess.run(
        [sys.executable, str(script), str(traces), "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["appended"] == 1
    assert payload["corpus_rows"] == 1

    verify_proc = subprocess.run(
        [sys.executable, str(script), "--verify", "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_proc.returncode == 0, verify_proc.stderr
    assert json.loads(verify_proc.stdout)["ok"] is True

    # Missing input file refuses with exit 44
    missing_proc = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "does-not-exist.jsonl"), "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_proc.returncode == ingest_mod.REFUSE
    assert json.loads(missing_proc.stdout)["ok"] is False

    # --verify with unexpected trace paths also refuses with exit 44
    bad_verify = subprocess.run(
        [sys.executable, str(script), "--verify", str(traces), "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_verify.returncode == ingest_mod.REFUSE
    assert json.loads(bad_verify.stdout)["ok"] is False


def test_prepare_corpus_ingests_forge_traces_into_corpus_and_provenance(tmp_path):
    script = ROOT / "scripts" / "prepare_corpus.py"
    corpus_dir = tmp_path / "forge_corpus"
    corpus_file = corpus_dir / "corpus.jsonl"
    prov_file = corpus_dir / "provenance.json"
    out_dir = tmp_path / "prepared_1"

    secret_token = "ghp_" + "Z" * 24
    batch1 = _write_jsonl(
        tmp_path / "harvest_1.jsonl",
        [
            _passing_flat("Explain list comprehensions.", "They build lists concisely."),
            _passing_chat("How do I open a file safely?", "Use a with open(...) context manager."),
            {
                "messages": [{"role": "user", "content": "How should I redact keys?"}],
                "chosen": "Use api_key=[REDACTED] in logs.",
                "rejected": "Print the raw key.",
                "verified": True,
            },
            # Must be rejected before corpus.jsonl or train.jsonl
            {"prompt": "Unverified row", "response": "Should not enter"},
            {"prompt": "Failed row", "response": "Should not enter", "status": "failed"},
            _passing_flat("Leaked secret", f"token={secret_token}"),
        ],
    )

    proc1 = subprocess.run(
        [
            sys.executable,
            str(script),
            "--corpus",
            str(corpus_file),
            "--forge-traces",
            str(batch1),
            "--out",
            str(out_dir),
            "--valid-frac",
            "0.25",
            "--seed",
            "7",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc1.returncode == 0, proc1.stderr
    rep1 = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert rep1["rows_in"] == 3
    assert rep1["skipped"] == 0
    assert rep1["train_rows"] + rep1["valid_rows"] == 3
    assert rep1["forge_trace_ingest"]["ok"] is True
    assert rep1["forge_trace_ingest"]["appended"] == 3
    assert rep1["forge_trace_ingest"]["corpus_rows"] == 3
    assert rep1["forge_trace_ingest"]["rejected"] == {
        "unverified": 1,
        "failed": 1,
        "unsafe_text": 1,
    }

    assert corpus_file.is_file() and prov_file.is_file()
    assert stat.S_IMODE(corpus_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(prov_file.stat().st_mode) == 0o600
    assert secret_token not in corpus_file.read_text(encoding="utf-8")
    assert secret_token not in (out_dir / "train.jsonl").read_text(encoding="utf-8")
    assert ingest_mod.verify_corpus_provenance(corpus_dir)["corpus_rows"] == 3

    # Second incremental run with duplicate + new trace appends only the new row
    batch2 = _write_jsonl(
        tmp_path / "harvest_2.jsonl",
        [
            _passing_flat("Explain list comprehensions.", "They build lists concisely."),
            _passing_flat("Explain decorators.", "Decorators wrap callables to extend behavior."),
        ],
    )
    out_dir_2 = tmp_path / "prepared_2"
    proc2 = subprocess.run(
        [
            sys.executable,
            str(script),
            "--corpus",
            str(corpus_file),
            "--forge-traces",
            str(batch2),
            "--out",
            str(out_dir_2),
            "--valid-frac",
            "0.25",
            "--seed",
            "7",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    rep2 = json.loads((out_dir_2 / "report.json").read_text(encoding="utf-8"))
    assert rep2["rows_in"] == 4
    assert rep2["train_rows"] + rep2["valid_rows"] == 4
    assert rep2["forge_trace_ingest"]["appended"] == 1
    assert rep2["forge_trace_ingest"]["duplicates"] == 1
    assert rep2["forge_trace_ingest"]["corpus_rows"] == 4
    assert ingest_mod.verify_corpus_provenance(corpus_dir)["corpus_rows"] == 4


def test_prepare_corpus_dir_target_and_eval_corpus_holdout_screen_forge_traces(tmp_path):
    eval_dir = tmp_path / "heldout"
    eval_dir.mkdir()
    holdout_text = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
    _write_jsonl(eval_dir / "eval.jsonl", [{"task_id": "eval-99", "prompt": holdout_text}])

    traces = _write_jsonl(
        tmp_path / "harvest.jsonl",
        [
            _passing_flat(holdout_text, "Contaminated answer."),
            _passing_flat("Clean question about tuples.", "Tuples are immutable sequences."),
        ],
    )
    corpus_dir = tmp_path / "corpus_dir"
    out_dir = tmp_path / "out"

    rc = prepare_corpus.main(
        [
            "--corpus",
            str(corpus_dir),
            "--forge-traces",
            str(traces),
            "--eval-corpus",
            str(eval_dir),
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert rep["forge_trace_ingest"]["appended"] == 1
    assert rep["forge_trace_ingest"]["rejected"] == {"contamination": 1}
    assert rep["rows_in"] == 1
    assert rep["train_rows"] == 1
    assert holdout_text not in (corpus_dir / "corpus.jsonl").read_text(encoding="utf-8")
    assert ingest_mod.verify_corpus_provenance(corpus_dir)["corpus_rows"] == 1


def test_prepare_corpus_verifies_existing_forge_provenance_and_refuses_tampering(tmp_path):
    traces = _write_jsonl(
        tmp_path / "harvest.jsonl",
        [_passing_flat("What is a dict?", "A hash table mapping keys to values.")],
    )
    corpus_dir = tmp_path / "corpus_dir"
    ingest_mod.ingest_traces([traces], corpus_dir, now=T0)

    out_ok = tmp_path / "out_ok"
    rc = prepare_corpus.main(["--corpus", str(corpus_dir / "corpus.jsonl"), "--out", str(out_ok)])
    assert rc == 0
    rep = json.loads((out_ok / "report.json").read_text(encoding="utf-8"))
    assert rep["forge_trace_provenance"]["ok"] is True
    assert rep["forge_trace_provenance"]["corpus_rows"] == 1

    # Tamper corpus.jsonl without updating provenance.json -> fail closed before creating --out
    with (corpus_dir / "corpus.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps({"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}) + "\n"
        )
    out_tampered = tmp_path / "out_tampered"
    rc_bad = prepare_corpus.main(["--corpus", str(corpus_dir / "corpus.jsonl"), "--out", str(out_tampered)])
    assert rc_bad == ingest_mod.REFUSE
    assert not (out_tampered / "train.jsonl").exists()

    # Non-selfforge provenance.json (e.g. Darkhorse manifest without selfforge schema) still works when not ingesting
    foreign_dir = tmp_path / "foreign_corpus"
    foreign_dir.mkdir()
    _write_jsonl(foreign_dir / "corpus.jsonl", [_passing_flat("Q", "A")])
    (foreign_dir / "provenance.json").write_text(json.dumps({"output_jsonl": "corpus.jsonl"}), encoding="utf-8")
    out_foreign = tmp_path / "out_foreign"
    assert prepare_corpus.main(["--corpus", str(foreign_dir / "corpus.jsonl"), "--out", str(out_foreign)]) == 0
    foreign_rep = json.loads((out_foreign / "report.json").read_text(encoding="utf-8"))
    assert "forge_trace_provenance" not in foreign_rep


def test_prepare_corpus_refuses_non_corpus_jsonl_target_with_forge_traces(tmp_path):
    traces = _write_jsonl(tmp_path / "harvest.jsonl", [_passing_flat("Q", "A")])
    bad_target = tmp_path / "other.jsonl"
    out_dir = tmp_path / "out_refused"

    rc = prepare_corpus.main(
        [
            "--corpus",
            str(bad_target),
            "--forge-traces",
            str(traces),
            "--out",
            str(out_dir),
        ]
    )
    assert rc == ingest_mod.REFUSE
    assert not bad_target.exists()
    assert not out_dir.exists()
