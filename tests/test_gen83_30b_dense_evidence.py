"""Verify the staged Gen-8.3 30B-Dense promotion-gate evidence and receipts (G54).

The files under ``data/receipts/gen83-30b-dense-evidence/`` sit outside the
publishing surface so CI stays green while 30B-Dense is on HOLD. These checks
keep the staged evidence honest: both eval bundles load through the gate's own
strict parser, the committed release-gate and CI-gate receipts match fresh
recomputation, the Forge corpus audit reproduces its 18-duplicate holdout
refusal with zero contamination hits, and no private paths or hostnames appear.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gen83_ci_gate as ci_gate  # noqa: E402
import gen83_compare_and_promote as promote  # noqa: E402

EVIDENCE = ROOT / "data" / "receipts" / "gen83-30b-dense-evidence"
BASE_RECEIPT = EVIDENCE / "gen82-30b-dense" / "receipt.json"
CAND_RECEIPT = EVIDENCE / "gen83-30b-dense-c95ec56b" / "receipt.json"
FORGE_AUDIT = EVIDENCE / "holdout-audit" / "b54b32c1-first-build.json"
GATE_RECEIPT = EVIDENCE / "gate-run" / "receipt.json"
CI_ROW = EVIDENCE / "gate-run" / "ci_gate_30b.json"

PRIVATE_RE = re.compile(r"/home/|/Users/|offload-build|worker-j\d|192\.168\.|xamir\.ai")


def test_gen82_baseline_bundle_validates_with_expected_scores():
    run = promote.load_eval_run(BASE_RECEIPT, release=("30B-Dense", "8.2"))
    assert run.evidence["artifact_sha256"] == "3cb5b42e9280c21b5078b28ec5550cb8803c7a2ec68f9c0a90cbc59a087eea34"
    assert sum(run.outcomes(promote.V4).values()) == 51
    assert sum(run.outcomes(promote.V5H).values()) == 41


def test_gen83_candidate_bundle_validates_with_zero_prefix_leaks():
    run = promote.load_eval_run(CAND_RECEIPT, release=("30B-Dense", "8.3"))
    assert run.evidence["artifact_sha256"] == "c95ec56befa379d9dfb063d67dc1cc384ec5354d2208ca46420b47e1cd7b7ed0"
    assert sum(run.outcomes(promote.GENERAL).values()) == 5
    assert sum(run.outcomes(promote.CANARY).values()) == 47
    assert sum(run.outcomes(promote.V4).values()) == 51
    assert sum(run.outcomes(promote.V5H).values()) == 42
    audit = promote._audit(run)
    assert audit["contaminated"] == 0
    assert audit["rows_scanned"] == 87


def test_committed_gate_receipts_match_fresh_recomputation():
    fresh = promote.build_gate({"30B-Dense": CAND_RECEIPT}, {"30B-Dense": BASE_RECEIPT})
    committed = json.loads(GATE_RECEIPT.read_text(encoding="utf-8"))
    assert committed == fresh
    model = fresh["models"]["30B-Dense"]
    assert model["decision"] == "hold"
    assert model["contamination_audit"]["contaminated"] == 0
    assert model["comparisons"]["optbench_v4"]["delta_passes"] == 0
    assert model["comparisons"]["optbench_v5h"]["delta_passes"] == 1
    assert model["reasons"] == ["coding_canary_50: 47/50 below 48/50"]

    cfg = ci_gate.load_config(
        (ROOT / "configs" / "gen83-promotion-ci.json").read_text(encoding="utf-8"),
        "configs/gen83-promotion-ci.json",
    )
    fresh_ci = ci_gate.evaluate_family("30B-Dense", CAND_RECEIPT, BASE_RECEIPT, cfg["policy"])
    committed_ci = json.loads(CI_ROW.read_text(encoding="utf-8"))
    assert committed_ci == fresh_ci
    assert fresh_ci["decision"] == "hold"
    assert fresh_ci["prefix_leaks"] == 0
    assert fresh_ci["optbench"]["optbench_v5h"]["strict_win"] is True
    assert fresh_ci["optbench"]["optbench_v4"]["strict_win"] is False


def test_forge_corpus_audit_matches_committed_corpus_and_holds_on_duplicates(tmp_path):
    audit = json.loads(FORGE_AUDIT.read_text(encoding="utf-8"))
    corpus_sha = hashlib.sha256((ROOT / "data" / "gen83_30b_dense_corpus.jsonl").read_bytes()).hexdigest()
    assert audit["sha256"] == corpus_sha
    assert audit["counts"]["input"] == 769
    assert audit["counts"]["clean"] == 751
    assert audit["counts"]["contaminated"] == 0
    assert audit["counts"]["exact_duplicates"] == 18
    assert len(audit["rejections"]) == 18
    assert all(bench["hits"] == 0 for bench in audit["benches"].values())

    # Feed the audit through the real gate._audit check: it must hold on rejections.
    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    (stub_dir / "holdout.json").write_text(FORGE_AUDIT.read_text(encoding="utf-8"), encoding="utf-8")
    stub = promote.EvalRun(
        path=stub_dir / "receipt.json",
        receipt={"corpus_sha256": corpus_sha, "holdout": "holdout.json"},
        summary={},
        rows={},
        evidence={},
    )
    with pytest.raises(ValueError, match="no rejections"):
        promote._audit(stub)


def test_staged_evidence_contains_no_private_paths_or_hostnames():
    for path in sorted(EVIDENCE.rglob("*")):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert not PRIVATE_RE.search(text), f"private path/host leaked in {path}"
