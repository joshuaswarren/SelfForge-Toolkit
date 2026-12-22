"""Tests for scripts/apple_rsi3_bundle.py (Apple RSI-3 win-to-PR bundler)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import apple_rsi3_bundle as b  # noqa: E402

BASE_SRC = "#version 460\nlayout(local_size_x = 64) in;\n// baseline\n"
CAND_SRC = "#version 460\nlayout(local_size_x = 128) in;\n// vec4 path\n"


def _win(**kw):
    row = {
        "schema": "selfforge-apple-rsi3-trace/1",
        "trace_id": "apple-vk-dequant-q4-f32-4096x2048-c1-t1-abc123",
        "ts": "2026-12-22T01:00:00+00:00",
        "cycle": 1, "turn": 1,
        "task_id": "apple-vk-dequant-q4-f32-4096x2048",
        "op": "dequant_q4_f32",
        "kernel_family": "dequantize_g64",
        "target_repo": "joshuaswarren/omarchy-mlx",
        "target_shader": "overlay/mlx/backend/omarchy/shaders/dequant.comp",
        "target_arch": "apple-m1-max-vulkan",
        "device": "Apple M1 Max (G13C C0)",
        "driver": "Borealis (Mesa 26.3.0-devel)",
        "proposer_model": "SelfForge-30B-Dense-gen7",
        "shapes": {"N": 4096, "K": 2048},
        "baseline_source": BASE_SRC,
        "candidate_source": CAND_SRC,
        "parity_pass": True,
        "speedup_vs_prod": 1.2889,
        "baseline_median_ms": 0.1406,
        "cand_median_ms": 0.1091,
        "max_abs_err": 1.49e-08,
        "max_rel_err": 1.49e-08,
        "abba_rounds": 4,
        "verdict": "pass",
        "reason": None,
        "finite_ok": True,
        "gpu_timestamps": True,
    }
    row.update(kw)
    return row




def _gate(row, **kw):
    args = dict(min_speedup=1.05, min_rounds=4, ulp_abs=b.F32_ULP,
                ulp_rel=b.F32_ULP, exact=False)
    args.update(kw)
    return b.gate_win(row, **args)


def test_clean_win_passes_all_gates():
    assert _gate(_win()) == []


def test_sub_ulp_parity_passes_but_literal_zero_fails():
    # max_abs_err 1.49e-8 < one fp32 ULP (1.19e-7): 0-ULP at output precision,
    # but --exact demands literal 0.0 and must fail.
    row = _win()
    assert _gate(row) == []
    assert any("0-ULP" in f for f in _gate(row, exact=True))


def test_parity_fail_gated():
    assert _gate(_win(parity_pass=False, verdict="fail"))


def test_nonfinite_gated():
    assert _gate(_win(finite_ok=False))


def test_missing_err_evidence_gated():
    assert any("parity evidence" in f for f in _gate(_win(max_abs_err=None)))


def test_over_ulp_error_gated():
    assert any("ULP" in f for f in _gate(_win(max_abs_err=1e-4)))


def test_slow_win_gated():
    assert _gate(_win(speedup_vs_prod=1.04))
    assert _gate(_win(speedup_vs_prod=None))


def test_few_abba_rounds_gated():
    assert any("abba" in f for f in _gate(_win(abba_rounds=2)))


def test_inconsistent_medians_gated():
    assert _gate(_win(baseline_median_ms=0.05, cand_median_ms=0.10))


def test_schema_mismatch_fails_closed():
    assert _gate(_win(schema="other/1"))


def test_contamination_checks():
    # wrong repo, traversal target, host IO in the shader, identical source
    assert _gate(_win(target_repo="other/repo"))
    assert _gate(_win(target_shader="overlay/../../etc/passwd.comp"))
    assert _gate(_win(target_shader="not-overlay/x.comp"))
    assert _gate(_win(target_shader="overlay/x.txt"))
    assert any("contamination" in f for f in _gate(_win(candidate_source="#version 460\n#include <x>\n")))
    assert _gate(_win(candidate_source=BASE_SRC))
    assert _gate(_win(trace_id="other-task-c1-t1-x"))


def test_dedupe_keeps_best_per_task():
    rows = [_win(speedup_vs_prod=1.10, ts="t1", trace_id="apple-vk-dequant-q4-f32-4096x2048-a"),
            _win(speedup_vs_prod=1.30, ts="t2", trace_id="apple-vk-dequant-q4-f32-4096x2048-b")]
    best = b.dedupe_best(rows)
    assert len(best) == 1 and best[0]["speedup_vs_prod"] == 1.30


def test_patch_is_applyable_unified_diff():
    patch = b.unified_patch(_win())
    assert patch.startswith("--- a/overlay/mlx/backend/omarchy/shaders/dequant.comp")
    assert "+++ b/overlay/mlx/backend/omarchy/shaders/dequant.comp" in patch
    assert "-// baseline" in patch and "+// vec4 path" in patch


def test_receipt_schema_and_tco():
    r = b.coreglass_receipt(_win())
    assert r["schema"] == "coreglass/apple-rsi3-promotion/v1"
    assert r["measured"]["prov"] == "measured"
    assert r["tco"]["prov"] == "modeled"
    # (0.1406 - 0.1091) ms * 1e6 dispatches
    assert r["tco"]["gpu_ms_saved_per_1e6_dispatches"] == pytest.approx(31500.0, abs=1.0)
    # 4096*2048 elems / 0.1091 ms -> ~7.7e10 elems/s
    assert r["throughput"]["elems_per_s_candidate"] == pytest.approx(7.70e10, rel=1e-2)


def test_end_to_end_bundle(tmp_path: Path):
    wins = tmp_path / "wins"
    wins.mkdir()
    (wins / "w1.json").write_text(json.dumps(_win()))
    (wins / "w2.json").write_text(json.dumps(_win(
        task_id="apple-vk-gemv-f32-4096x4096",
        trace_id="apple-vk-gemv-f32-4096x4096-c1-t1-def456",
        target_shader="overlay/mlx/backend/omarchy/shaders/gemv.comp",
        speedup_vs_prod=1.0325)))  # below 1.05
    (wins / "bad.json").write_text("{not json")
    out = tmp_path / "bundle"
    assert b.main(["--wins", str(wins), "--out", str(out)]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["schema"] == "selfforge/apple-rsi3-bundle/v1"
    assert manifest["count"] == 1
    tid = manifest["winners"][0]["trace_id"]
    assert (out / "patches" / f"{tid}.patch").exists()
    assert (out / "receipts" / f"{tid}.json").exists()
    assert (out / "winners" / f"{tid}.json").exists()


def test_live_shape_row_parses():
    # the real recorded row shape from spool/wins/done (2026-12-21)
    row = _win(**{"cand_grid": [8192, 1, 1], "subgroup_size": 32,
                  "cand_spv_bytes": 2724, "base_spv_bytes": 1884,
                  "elapsed_s": 289.7, "meta": {"usage": {}}})
    assert _gate(row) == []
