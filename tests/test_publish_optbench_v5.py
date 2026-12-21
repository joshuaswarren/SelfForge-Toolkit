"""Tests for scripts/publish_optbench_v5.py — the OptBench-v5 HF publish gate (#15616).

Run: python3 -m pytest tests/test_publish_optbench_v5.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import publish_optbench_v5 as pub  # noqa: E402


def test_dry_run_validates_and_writes_nothing(tmp_path):
    out = tmp_path / "stage"
    rec = pub.run_publish(out, dry_run=True)
    assert rec["ok"] and rec["staging"] == "ephemeral"
    assert not out.exists()                       # dry-run never lands at --out
    assert rec["upload"] == {"status": "skipped", "reason": "dry-run"}
    assert rec["export"]["tasks"] == 180
    assert rec["validation"]["ok"]


def test_dry_run_never_uploads(tmp_path):
    calls = []
    rec = pub.run_publish(
        tmp_path / "s", dry_run=True, upload=True,
        uploader=lambda f, r: calls.append((f, r)) or "https://hf/x",
    )
    assert rec["upload"]["status"] == "skipped" and rec["ok"]
    assert calls == []                            # no network in dry-run, ever


def test_stage_and_upload(tmp_path):
    calls = []
    rec = pub.run_publish(
        tmp_path / "s", upload=True,
        uploader=lambda f, r: calls.append((f, r)) or "https://hf/x/commit/1",
    )
    assert rec["ok"] and rec["upload"]["status"] == "uploaded"
    assert rec["upload"]["commit_url"] == "https://hf/x/commit/1"
    assert calls == [(tmp_path / "s", pub.DEFAULT_REPO)]
    assert (tmp_path / "s" / "MANIFEST.json").exists()
    assert (tmp_path / "s" / "data" / "public_benchmark.jsonl").exists()


def test_stage_without_upload_just_reports_skip(tmp_path):
    rec = pub.run_publish(tmp_path / "s")
    assert rec["ok"] and rec["upload"]["status"] == "skipped"
    assert rec["upload"]["reason"] == "not requested"


def test_failed_validation_blocks_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pub.hf_export, "validate_public_jsonl",
        lambda p: {"schema": "x", "ok": False, "rows": 1,
                   "issues": ["tampered row"]})
    calls = []
    rec = pub.run_publish(
        tmp_path / "s", upload=True,
        uploader=lambda f, r: calls.append(1) or "u",
    )
    assert not rec["ok"]
    assert rec["upload"] == {"status": "skipped", "reason": "validation failed"}
    assert calls == []                            # a bad artifact cannot publish


def test_upload_error_is_a_failed_receipt_not_a_traceback(tmp_path):
    def boom(_folder, _repo):
        raise RuntimeError("401 unauthorized")

    rec = pub.run_publish(tmp_path / "s", upload=True, uploader=boom)
    assert not rec["ok"] and rec["upload"]["status"] == "error"
    assert "401" in rec["upload"]["error"]


def test_main_dry_run_exit_zero(tmp_path, capsys):
    assert pub.main(["--out", str(tmp_path / "s"), "--dry-run"]) == 0
    assert not (tmp_path / "s").exists()
    rec = json.loads(capsys.readouterr().out)
    assert rec["schema"] == "optbench-v5-publish/1" and rec["dry_run"]
