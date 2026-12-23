"""Tests for Gen-7 Apple Silicon specialist eval harness (#14189)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import applesilicon_gen7_eval as g7
import applesilicon_specialist_corpus as asc

ROOT = Path(__file__).parent.parent
PAIRS = ROOT / "data" / "applesilicon_m5m6_specialist_pairs.jsonl"


def test_pairs_pass_quality_gate():
    report = asc.validate_pairs_quality(asc.load_pairs(PAIRS))
    assert report["pair_count"] >= 20
    assert report["pairs_with_recall_keywords"] >= 6


def test_fixture_covers_new_moe_and_coreglass_topics():
    fix = g7.build_fixture(PAIRS)
    ids = {p["pair_id"] for p in fix["probes"]}
    assert "m5-g17c-qmm-geom-moe" in ids
    assert "coreglass-spill-bounce-shaderdb" in ids
    assert "h18-dual-kern-slot" in ids


def test_perfect_gold_scores_full_pass():
    fix = g7.build_fixture(PAIRS)
    answers = {p["pair_id"]: p["gold_response"] for p in fix["probes"]}
    score = g7.score_answers(fix, answers)
    assert score["probe_pass"] == score["probe_count"]
    assert score["keyword_hit_rate"] >= 0.95


def test_regression_gate_rejects_regressed_candidate():
    baseline = {"probe_pass": 10, "keyword_hit_rate": 0.8}
    candidate = {"probe_pass": 8, "keyword_hit_rate": 0.6}
    receipt = g7.regression_gate(baseline, candidate)
    assert receipt["ok"] is False


def test_cli_validate_smoke():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "applesilicon_gen7_eval.py"),
         "validate", "--pairs", str(PAIRS)],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_duplicate_content_rejected(tmp_path):
    p = tmp_path / "pairs.jsonl"
    row = {
        "id": "a", "topic": "m5-g17c-agx", "tags": [], "sources": [],
        "prompt": "x" * 30, "response": "y" * 50,
    }
    row2 = {**row, "id": "b"}
    p.write_text("\n".join(json.dumps(r) for r in (row, row2)) + "\n")
    with pytest.raises(ValueError, match="duplicate content"):
        asc.load_pairs(p)
