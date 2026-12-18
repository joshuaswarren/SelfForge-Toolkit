"""Tests for scripts/loopres_recall_gate.py (Multi-Needle NTK-4k gate)."""
import json
import random
import subprocess
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import loopres_recall_gate as lrg

ROOT = Path(__file__).parent.parent


def test_fixture_four_keys_ntk4k():
    fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(1))
    assert fix.ctx_len == lrg.NTK_4K_CTX
    assert len(fix.needles) == 4
    assert len(set(n.position for n in fix.needles)) == 4


def test_perfect_lookup_scores_four_of_four():
    fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(2))
    scores = lrg.eval_fixture_with_lookup(fix, lrg.perfect_table_from_fixture(fix))
    assert scores["hits"] == 4
    assert scores["hit_rate"] == 1.0


def test_regression_gate_passes_when_equal():
    base = {"hit_rate": 1.0, "hits": 4, "per_key": {f"k{i}": True for i in range(4)}}
    rec = lrg.recall_regression_gate(base, dict(base))
    assert rec["ok"] is True


def test_regression_gate_fails_on_key_regression():
    base = {"hit_rate": 1.0, "hits": 4, "per_key": {f"k{i}": True for i in range(4)}}
    cand = {"hit_rate": 0.75, "hits": 3, "per_key": {**{f"k{i}": True for i in range(3)}, "k3": False}}
    rec = lrg.recall_regression_gate(base, cand)
    assert rec["ok"] is False
    assert rec["regressions"]


def test_cli_demo_json():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "loopres_recall_gate.py"), "demo"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["perfect"]["hits"] == 4
