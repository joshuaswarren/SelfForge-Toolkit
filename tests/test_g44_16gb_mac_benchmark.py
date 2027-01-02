"""Tests for Goal G44: real 12B bilateral ULP + 16 GB Mac zero-regression benchmark reducer & blocker receipt."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import g27_12b_quant_profile_16gb as g27
import g44_16gb_mac_benchmark as bench_mod
import g44_bilateral_gguf_gate as bilateral_gate
import gen83_compare_and_promote as promote

SCRIPT = ROOT / "scripts" / "g44_16gb_mac_benchmark.py"
RECEIPT_PATH = ROOT / "data" / "receipts" / "g44_16gb_mac_bake_benchmark.json"


def _make_real12b_bilateral_report(
    *,
    base_sha: str = bench_mod.PINNED_BASE_Q4_K_M_SHA256,
    baked_sha: str = "a" * 64,
    adapter_sha: str = "b" * 64,
    csum_sha: str = "c" * 64,
    seed: int = 42,
) -> dict:
    tensors = {}
    for idx, (name, (qtype, dims)) in enumerate(sorted(bench_mod.EXPECTED_12B_TARGETS.items())):
        n_total = dims[0] * dims[1]
        n_pos1 = 1000 + idx
        n_neg1 = 900 + idx
        tensors[name] = {
            "name": name,
            "qtype": qtype,
            "shape": dims,
            "base_sha256": f"{idx + 1:064x}",
            "baked_sha256": f"{idx + 101:064x}",
            "headers_sha256": f"{idx + 201:064x}",
            "headers_exact": True,
            "max_abs_ulp": 1,
            "n_codes_total": n_total,
            "n_codes_moved": n_pos1 + n_neg1,
            "n_codes_pos1": n_pos1,
            "n_codes_neg1": n_neg1,
            "directional_sign_exact": True,
            "deterministic_rebuild_exact": True,
            "bilateral": {
                "input": {"max_ulp": 0.94, "rms_ulp": 0.18, "cosine": 0.9998, "l2_ratio": 1.001},
                "output": {"max_ulp": 0.96, "rms_ulp": 0.19, "cosine": 0.9997, "l2_ratio": 1.002},
                "joint": {"cosine": 0.9996, "l2_ratio": 1.003},
            },
        }
    return {
        "schema": bilateral_gate.RECEIPT_SCHEMA,
        "verdict": "PASS",
        "failures": [],
        "checksum": {
            "schema": bilateral_gate.CHECKSUM_SCHEMA,
            "verdict": "PASS",
            "failures": [],
            "seed": seed,
            "base_gguf_sha256": base_sha,
            "baked_gguf_sha256": baked_sha,
            "adapter_gguf_sha256": adapter_sha,
            "bilateral_checksum_sha256": csum_sha,
            "byte_size": bench_mod.PINNED_BASE_Q4_K_M_BYTES,
            "decode_overhead_pct": 0,
            "k_proj_excluded": True,
            "n_tensors_total": 667,
            "n_tensors_baked": 16,
            "max_abs_ulp": 1,
            "frozen_headers_exact": True,
            "non_target_bytes_exact": True,
            "directional_sign_exact": True,
            "deterministic_rebuild_exact": True,
            "tensors": tensors,
        },
    }


def _make_telemetry(artifact_sha256: str) -> dict:
    return {
        "artifact_sha256": artifact_sha256,
        "platform": "Darwin",
        "arch": "arm64",
        "hw_model": "Mac15,12",
        "total_ram_bytes": 16 * g27.GIB,
        "context_tokens": 16384,
        "peak_rss_bytes": 8 * g27.GIB + 512 * g27.MIB,
        "swap_growth_bytes": 0,
        "oom_events": 0,
        "crashes": 0,
        "decode_tok_s": 18.5,
    }


def _make_matched_eval_pair(
    *,
    base_sha: str = bench_mod.PINNED_BASE_Q4_K_M_SHA256,
    baked_sha: str = "a" * 64,
    v4_base_fail: set[str] | None = None,
    v4_baked_fail: set[str] | None = None,
    v5h_base_fail: set[str] | None = None,
    v5h_baked_fail: set[str] | None = None,
    canary_baked_fail: set[str] | None = None,
    general_baked_fail: set[str] | None = None,
) -> tuple[dict, dict]:
    v4_base_fail = v4_base_fail if v4_base_fail is not None else {"opt-001", "opt-002"}
    v4_baked_fail = v4_baked_fail if v4_baked_fail is not None else {"opt-002"}
    v5h_base_fail = v5h_base_fail if v5h_base_fail is not None else {"v5-hld-001"}
    v5h_baked_fail = v5h_baked_fail if v5h_baked_fail is not None else set()
    canary_baked_fail = canary_baked_fail or set()
    general_baked_fail = general_baked_fail or set()

    shared = {
        "base_model": bench_mod.PINNED_BASE_REPO,
        "revision": bench_mod.PINNED_BASE_REVISION,
        "harness_bundle_sha256": "d" * 64,
        "tokenizer_sha256": "e" * 64,
        "settings_sha256": "f" * 64,
    }

    def build_suites(gen_f: set[str], can_f: set[str], v4_f: set[str], v5h_f: set[str]) -> dict:
        return {
            promote.GENERAL: [
                {"id": tid, "passed": tid not in gen_f}
                for tid in sorted(promote.EXPECTED[promote.GENERAL])
            ],
            promote.CANARY: [
                {"id": tid, "passed": tid not in can_f}
                for tid in sorted(promote.EXPECTED[promote.CANARY])
            ],
            promote.V4: [
                {
                    "task_id": tid,
                    "passed": tid not in v4_f,
                    "verdict": "fail" if tid in v4_f else "pass",
                }
                for tid in sorted(promote.EXPECTED[promote.V4])
            ],
            promote.V5H: [
                {
                    "task_id": tid,
                    "passed": tid not in v5h_f,
                    "verdict": "fail" if tid in v5h_f else "pass",
                }
                for tid in sorted(promote.EXPECTED[promote.V5H])
            ],
        }

    baseline = {
        "artifact_sha256": base_sha,
        **shared,
        "suites": build_suites(set(), set(), v4_base_fail, v5h_base_fail),
    }
    baked = {
        "artifact_sha256": baked_sha,
        **shared,
        "suites": build_suites(general_baked_fail, canary_baked_fail, v4_baked_fail, v5h_baked_fail),
    }
    return baseline, baked


def test_committed_blocker_receipt_reproduces_and_has_no_leaks(tmp_path):
    assert RECEIPT_PATH.is_file(), f"missing committed receipt {RECEIPT_PATH}"
    committed_text = RECEIPT_PATH.read_text(encoding="utf-8")
    committed = json.loads(committed_text)
    expected = bench_mod.build_blocker_receipt()

    assert committed == expected
    assert committed_text == json.dumps(expected, indent=2) + "\n"
    assert committed["status"] == "blocked"
    assert committed["verdict"] == "BLOCKED"
    assert committed["bilateral_ulp"] is None
    assert committed["benchmark_16gb_mac"] is None
    assert len(committed["blockers"]) == 3
    assert bench_mod.verify_committed_receipt(RECEIPT_PATH) == []

    tampered = copy.deepcopy(committed)
    tampered["verdict"] = "PASS"
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")
    assert bench_mod.verify_committed_receipt(tampered_path)


def test_build_benchmark_receipt_passes_for_valid_real12b_evidence():
    bilateral = _make_real12b_bilateral_report()
    tel = _make_telemetry("a" * 64)
    baseline, baked = _make_matched_eval_pair()

    receipt = bench_mod.build_benchmark_receipt(
        bilateral_report=bilateral,
        mac_telemetry=tel,
        baseline_eval=baseline,
        baked_eval=baked,
    )
    assert receipt["status"] == "measured"
    assert receipt["verdict"] == "PASS"
    assert receipt["failures"] == []
    assert receipt["bilateral_ulp"]["max_abs_ulp"] == 1
    assert receipt["bilateral_ulp"]["max_ulp_input"] <= 1.0
    assert receipt["bilateral_ulp"]["max_ulp_output"] <= 1.0
    assert receipt["benchmark_16gb_mac"]["verdict"] == "PASS"
    assert receipt["benchmark_16gb_mac"]["matched_eval"][promote.GENERAL]["passed"] == 5
    assert receipt["benchmark_16gb_mac"]["matched_eval"][promote.CANARY]["passed"] == 50
    assert receipt["benchmark_16gb_mac"]["matched_eval"][promote.V4]["passed"] == 59
    assert receipt["benchmark_16gb_mac"]["matched_eval"][promote.V5H]["passed"] == 42


def test_rejects_fixture_shapes_and_non_pinned_base_gguf():
    # Synthetic PR #696 fixture shape ([256, 16]) must be refused.
    fixture_checksum = json.loads(bilateral_gate.DEFAULT_RECEIPT_PATH.read_text(encoding="utf-8"))["checksum"]
    tel = _make_telemetry(fixture_checksum["baked_gguf_sha256"])
    baseline, baked = _make_matched_eval_pair(
        base_sha=fixture_checksum["base_gguf_sha256"],
        baked_sha=fixture_checksum["baked_gguf_sha256"],
    )
    receipt = bench_mod.build_benchmark_receipt(
        bilateral_report=fixture_checksum,
        mac_telemetry=tel,
        baseline_eval=baseline,
        baked_eval=baked,
    )
    assert receipt["verdict"] == "FAIL"
    assert any("does not match pinned 12B Q4_K_M base" in f for f in receipt["failures"])
    assert any("expected real 12B shape" in f for f in receipt["failures"])
    assert any("missing bilateral ULP metrics" in f for f in receipt["failures"])


@pytest.mark.parametrize(
    ("mutator", "expected_err"),
    [
        (
            lambda rep: rep["checksum"]["tensors"]["blk.5.attn_q.weight"]["bilateral"]["input"].__setitem__("max_ulp", 1.25),
            "bilateral.input.max_ulp",
        ),
        (
            lambda rep: rep["checksum"]["tensors"]["blk.11.attn_output.weight"]["bilateral"]["output"].__setitem__("max_ulp", 1.01),
            "bilateral.output.max_ulp",
        ),
        (
            lambda rep: rep["checksum"].__setitem__("max_abs_ulp", 2),
            "checksum.max_abs_ulp",
        ),
        (
            lambda rep: rep["checksum"]["tensors"]["blk.17.attn_q.weight"].__setitem__("n_codes_neg1", 0),
            "non-1-ULP code moves",
        ),
        (
            lambda rep: rep["checksum"].__setitem__("k_proj_excluded", False),
            "k_proj_excluded",
        ),
        (
            lambda rep: rep["checksum"].__setitem__("n_tensors_total", 32),
            "real 12B GGUF tensor count",
        ),
        (
            lambda rep: rep["checksum"]["tensors"]["blk.23.attn_q.weight"].__setitem__("shape", [256, 16]),
            "expected real 12B shape",
        ),
        (
            lambda rep: rep["checksum"]["tensors"]["blk.29.attn_output.weight"].__setitem__("headers_exact", False),
            "headers_exact must be true",
        ),
        (
            lambda rep: rep["checksum"]["tensors"]["blk.35.attn_q.weight"].__setitem__("directional_sign_exact", False),
            "directional_sign_exact must be true",
        ),
        (
            lambda rep: rep["checksum"]["tensors"]["blk.41.attn_output.weight"].__setitem__("deterministic_rebuild_exact", False),
            "deterministic_rebuild_exact must be true",
        ),
    ],
)
def test_rejects_bilateral_ulp_and_scope_violations(mutator, expected_err):
    bilateral = _make_real12b_bilateral_report()
    mutator(bilateral)
    tel = _make_telemetry("a" * 64)
    baseline, baked = _make_matched_eval_pair()

    receipt = bench_mod.build_benchmark_receipt(
        bilateral_report=bilateral,
        mac_telemetry=tel,
        baseline_eval=baseline,
        baked_eval=baked,
    )
    assert receipt["verdict"] == "FAIL"
    assert any(expected_err in f for f in receipt["failures"]), receipt["failures"]


def test_rejects_strict_optbench_single_task_regression():
    bilateral = _make_real12b_bilateral_report()
    tel = _make_telemetry("a" * 64)
    # Net score is higher (59 vs 58), but opt-002 regressed vs baseline -> must FAIL zero-regression gate.
    baseline, baked = _make_matched_eval_pair(
        v4_base_fail={"opt-001", "opt-002"},
        v4_baked_fail={"opt-003"},
    )
    receipt = bench_mod.build_benchmark_receipt(
        bilateral_report=bilateral,
        mac_telemetry=tel,
        baseline_eval=baseline,
        baked_eval=baked,
    )
    assert receipt["verdict"] == "FAIL"
    assert any("strict task regressions" in f for f in receipt["failures"]), receipt["failures"]


def test_rejects_unmatched_eval_settings_and_128gb_mac_tier():
    bilateral = _make_real12b_bilateral_report()
    tel_128gb = _make_telemetry("a" * 64)
    tel_128gb["total_ram_bytes"] = 128 * g27.GIB
    tel_128gb["hw_model"] = "Mac13,2"
    baseline, baked = _make_matched_eval_pair()
    baked["settings_sha256"] = "9" * 64

    receipt = bench_mod.build_benchmark_receipt(
        bilateral_report=bilateral,
        mac_telemetry=tel_128gb,
        baseline_eval=baseline,
        baked_eval=baked,
    )
    assert receipt["verdict"] == "FAIL"
    assert any("do not share matched" in f for f in receipt["failures"])
    assert any("not a 16 GB Mac tier host" in f for f in receipt["failures"])


def test_rejects_canary_and_swap_regressions():
    bilateral = _make_real12b_bilateral_report()
    tel_swap = _make_telemetry("a" * 64)
    tel_swap["swap_growth_bytes"] = 1024
    baseline, baked = _make_matched_eval_pair(canary_baked_fail={"canary-50"})

    receipt = bench_mod.build_benchmark_receipt(
        bilateral_report=bilateral,
        mac_telemetry=tel_swap,
        baseline_eval=baseline,
        baked_eval=baked,
    )
    assert receipt["verdict"] == "FAIL"
    assert any("swap_growth_bytes" in f for f in receipt["failures"])
    assert any("coding_canary_50" in f for f in receipt["failures"])


def test_cli_measured_pass_and_fail_roundtrip(tmp_path):
    bilateral = _make_real12b_bilateral_report()
    tel = _make_telemetry("a" * 64)
    baseline, baked = _make_matched_eval_pair()

    p_bi = tmp_path / "bilateral.json"
    p_tel = tmp_path / "telemetry.json"
    p_base = tmp_path / "baseline.json"
    p_baked = tmp_path / "baked.json"
    p_out = tmp_path / "receipt.json"

    p_bi.write_text(json.dumps(bilateral), encoding="utf-8")
    p_tel.write_text(json.dumps(tel), encoding="utf-8")
    p_base.write_text(json.dumps(baseline), encoding="utf-8")
    p_baked.write_text(json.dumps(baked), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--bilateral-json",
            str(p_bi),
            "--mac-telemetry",
            str(p_tel),
            "--baseline-eval",
            str(p_base),
            "--baked-eval",
            str(p_baked),
            "--out",
            str(p_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    rec = json.loads(p_out.read_text(encoding="utf-8"))
    assert rec["verdict"] == "PASS"

    # Independent tamper checks on measured receipt must fail verification.
    for field_mut in (
        lambda r: r["bilateral_ulp"]["tensors"]["blk.5.attn_q.weight"].__setitem__("max_ulp_input", 1.5),
        lambda r: r["benchmark_16gb_mac"]["mac_telemetry"].__setitem__("total_ram_bytes", 128 * g27.GIB),
        lambda r: r["benchmark_16gb_mac"]["matched_eval"][promote.V4].__setitem__("delta", -1),
    ):
        bad = copy.deepcopy(rec)
        field_mut(bad)
        bad_path = tmp_path / "bad_measured.json"
        bad_path.write_text(json.dumps(bad, indent=2) + "\n", encoding="utf-8")
        assert bench_mod.verify_committed_receipt(bad_path)
