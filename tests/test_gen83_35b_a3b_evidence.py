"""Verify the staged Gen-8.3 35B-A3B promotion-gate evidence and receipts (G54).

The files under ``data/receipts/gen83-35b-a3b-evidence/`` sit outside the
publishing surface so CI stays green while 35B-A3B is on HOLD. These checks
keep the staged evidence honest: both eval bundles load through the gate's own
strict parser, the committed release-gate and CI-gate receipts match fresh
recomputation, the shared Forge corpus audit reproduces its 19-duplicate
holdout refusal with zero contamination hits, and no private paths or hostnames
appear.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gen83_ci_gate as ci_gate  # noqa: E402
import gen83_compare_and_promote as promote  # noqa: E402

EVIDENCE = ROOT / "data" / "receipts" / "gen83-35b-a3b-evidence"
BASE_RECEIPT = EVIDENCE / "gen82-35b-a3b" / "receipt.json"
CAND_RECEIPT = EVIDENCE / "gen83-35b-a3b-8b05dcf9" / "receipt.json"
FORGE_RECEIPT = ROOT / "data" / "receipts" / "gen83_35b_a3b_forge_receipt.json"
SHARED_FORGE_AUDIT = (
    ROOT / "data" / "receipts" / "gen83-12b-dense-evidence" / "holdout-audit" / "c60cd5fe-first-build.json"
)
GATE_RECEIPT = EVIDENCE / "gate-run" / "receipt.json"
CI_ROW = EVIDENCE / "gate-run" / "ci_gate_35b.json"

PRIVATE_RE = re.compile(r"/home/|/Users/|offload-build|worker-j\d|omp-studio-local|192\.168\.|xamir\.ai")


def test_gen82_baseline_bundle_validates_with_expected_scores():
    run = promote.load_eval_run(BASE_RECEIPT, release=("35B-A3B", "8.2"))
    assert run.evidence["artifact_sha256"] == "66988b61393bedce077d7ab8e21dadd51f09f1d30c7e1026bc65d9cc32de2617"
    assert sum(run.outcomes(promote.V4).values()) == 50
    assert sum(run.outcomes(promote.V5H).values()) == 38
    summary = run.summary
    assert summary["general_5"]["passed"] == 4
    assert summary["coding_canary_50"]["passed"] == 50


def test_gen83_candidate_bundle_validates_with_zero_prefix_leaks():
    run = promote.load_eval_run(CAND_RECEIPT, release=("35B-A3B", "8.3"))
    assert run.evidence["artifact_sha256"] == "8b05dcf93bc5e0a9431369bb424c8a163827158f535929df9095817b00769ffb"
    assert sum(run.outcomes(promote.GENERAL).values()) == 5
    canary = run.outcomes(promote.CANARY)
    assert len(canary) == 50
    assert sum(canary.values()) == 48
    assert {task for task, ok in canary.items() if not ok} == {"canary-12", "canary-41"}
    assert sum(run.outcomes(promote.V4).values()) == 54
    assert sum(run.outcomes(promote.V5H).values()) == 37
    audit = promote._audit(run)
    assert audit["contaminated"] == 0
    assert audit["rows_scanned"] == 87


def test_committed_gate_receipts_match_fresh_recomputation():
    fresh = promote.build_gate({"35B-A3B": CAND_RECEIPT}, {"35B-A3B": BASE_RECEIPT})
    committed = json.loads(GATE_RECEIPT.read_text(encoding="utf-8"))
    assert committed == fresh
    model = fresh["models"]["35B-A3B"]
    assert model["decision"] == "hold"
    assert model["contamination_audit"]["contaminated"] == 0
    assert model["floors"]["general_5"]["ok"] is True
    assert model["floors"]["coding_canary_50"]["passed"] == 48
    assert model["floors"]["coding_canary_50"]["ok"] is True
    assert model["comparisons"]["optbench_v4"]["delta_passes"] == 4
    assert model["comparisons"]["optbench_v5h"]["delta_passes"] == -1
    assert model["reasons"] == ["optbench_v5h: solve-count regression vs Gen-8.2 (-1)"]

    cfg = ci_gate.load_config(
        (ROOT / "configs" / "gen83-promotion-ci.json").read_text(encoding="utf-8"),
        "configs/gen83-promotion-ci.json",
    )
    fresh_ci = ci_gate.evaluate_family("35B-A3B", CAND_RECEIPT, BASE_RECEIPT, cfg["policy"])
    committed_ci = json.loads(CI_ROW.read_text(encoding="utf-8"))
    assert committed_ci == fresh_ci
    assert fresh_ci["decision"] == "hold"
    assert fresh_ci["prefix_leaks"] == 0
    assert fresh_ci["floors"]["coding_canary_50"]["ok"] is True
    assert fresh_ci["optbench"]["optbench_v4"]["strict_win"] is True
    assert fresh_ci["optbench"]["optbench_v5h"]["strict_win"] is False


def test_forge_checkpoint_and_shared_corpus_audit_hold_on_duplicates(tmp_path):
    forge_receipt = json.loads(FORGE_RECEIPT.read_text(encoding="utf-8"))
    assert (
        forge_receipt["checkpoint"]["adapter_model_safetensors_sha256"]
        == "ac7eedc81d350155cc7ce0148cfa599de9446f25075d10a1216b81eb11770bf9"
    )
    corpus_sha = forge_receipt["dataset"]["sha256"]
    audit = json.loads(SHARED_FORGE_AUDIT.read_text(encoding="utf-8"))
    assert audit["sha256"] == corpus_sha
    assert audit["counts"]["input"] == 729
    assert audit["counts"]["clean"] == 710
    assert audit["counts"]["contaminated"] == 0
    assert audit["counts"]["exact_duplicates"] == 19
    assert len(audit["rejections"]) == 19
    assert all(bench["hits"] == 0 for bench in audit["benches"].values())

    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    (stub_dir / "holdout.json").write_text(SHARED_FORGE_AUDIT.read_text(encoding="utf-8"), encoding="utf-8")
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
