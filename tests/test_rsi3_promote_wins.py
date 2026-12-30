"""Tests for RSI-3 Verified-Win Production Benchmark & PR Promotion Pipeline."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import rsi3_promote_wins as promo  # noqa: E402

ROOT = Path(__file__).parent.parent

SAMPLE_GLSL_BASE = """#version 460
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly buffer XBuf { float x[]; };
void main() { uint i = gl_GlobalInvocationID.x; }
"""

SAMPLE_GLSL_CAND = """#version 460
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly buffer XBuf { vec4 x[]; };
void main() { uint i = gl_GlobalInvocationID.x; float s = subgroupAdd(x[i].x); }
"""

SAMPLE_TRITON = """@triton.jit
def _flash_attn_softcap_kernel(Q, K, V, Out):
    pass
"""

SAMPLE_SYNTHETIC_TORCH = """def forward(x, w, b):
    return torch.layer_norm(x, (x.shape[-1],), w, b)
"""

SAMPLE_MSL = """#include <metal_stdlib>
kernel void gemv_metal(device const float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {}
"""

SAMPLE_GLSL_CAND_V2 = SAMPLE_GLSL_CAND + "// subgroup-wide vec4 loads\n"


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _gemv_row(trace_id: str, speedup: float, **overrides) -> dict:
    row = {
        "trace_id": trace_id,
        "op": "gemv_f32",
        "kernel_family": "gemv",
        "target_arch": "apple-m1-max-vulkan",
        "parity_pass": True,
        "max_abs_err": 2.4e-7,
        "speedup_vs_prod": speedup,
        "abba_rounds": 4,
        "baseline_source": SAMPLE_GLSL_BASE,
        "candidate_source": SAMPLE_GLSL_CAND,
    }
    row.update(overrides)
    return row


def test_synthetic_optbench_pytorch_wrapper_is_never_promoted(tmp_path):
    trace_file = _write_jsonl(tmp_path / "verified.jsonl", [
        {
            "trace_id": "rsi3-train-013-synth",
            "family": "layernorm",
            "device": "NVIDIA GeForce RTX 5060 Ti",
            "speedup": 12.52,
            "speedup_vs_ref_impl": 3.327,
            "verdict": "pass",
            "source": SAMPLE_SYNTHETIC_TORCH,
        }
    ])
    audit = promo.audit_traces([trace_file])
    assert audit["by_kernel_kind"]["synthetic_eager_pytorch"] == 1
    assert audit["synthetic_eager_ge_threshold_not_promotable"] == 1
    assert audit["promotable_unique_targets"] == 0

    queue = tmp_path / "queue.jsonl"
    res = promo.promote_wins([trace_file], queue)
    assert res["emitted_count"] == 0
    assert res["skipped_synthetic_optbench"] == 1
    assert not queue.exists()


def test_real_apple_vulkan_and_triton_cuda_wins_promote_and_dedup(tmp_path):
    apple_file = _write_jsonl(tmp_path / "apple.jsonl", [
        {
            "trace_id": "apple-gemv-win-1",
            "op": "gemv_f32",
            "kernel_family": "gemv",
            "target_arch": "apple-m1-max-vulkan",
            "proposer_model": "SelfForge-30B-Dense-gen7",
            "parity_pass": True,
            "max_abs_err": 2.4e-7,
            "baseline_median_ms": 0.28,
            "cand_median_ms": 0.16,
            "speedup_vs_prod": 1.75,
            "abba_rounds": 4,
            "shapes": {"N": 4096, "K": 4096, "M": 1, "eps": 0.0},
            "baseline_source": SAMPLE_GLSL_BASE,
            "candidate_source": SAMPLE_GLSL_CAND,
        }
    ])
    triton_file = _write_jsonl(tmp_path / "triton.jsonl", [
        {
            "trace_id": "triton-flash-1",
            "op": "flash_attention_softcap",
            "target_arch": "sm_89",
            "gpu": "NVIDIA L4",
            "parity": {"ok": True, "finite": True, "max_abs_err": 0.015},
            "timing": {
                "abba_ref_impl_ms": 0.209,
                "abba_opt_ms": 0.076,
                "abba_speedup_vs_ref_impl": 2.75,
            },
            "baseline_code": "def ref_fn(): pass",
            "optimized_code": SAMPLE_TRITON,
        }
    ])

    def fake_abba(_row, _base, _cand):
        return {
            "ok": True,
            "parity_pass": True,
            "speedup_vs_prod": 1.68,
            "baseline_median_ms": 0.28,
            "cand_median_ms": 0.1667,
            "max_abs_err": 2.1e-7,
            "abba_rounds": 4,
        }

    queue = tmp_path / "rsi3-pr-candidates.jsonl"
    res1 = promo.promote_wins([apple_file, triton_file], queue, min_speedup=1.02, abba_verifier=fake_abba)
    assert res1["emitted_count"] == 2
    lines = [json.loads(line) for line in queue.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    repos = {c["target_repo"] for c in lines}
    assert repos == {"joshuaswarren/omarchy-mlx", "ashhart/TensorFold"}
    assert all(c["parity_pass"] is True and c["head_to_head_speedup"] >= 1.02 for c in lines)

    # Re-running with the same traces must deduplicate
    res2 = promo.promote_wins([apple_file, triton_file], queue, min_speedup=1.02, abba_verifier=fake_abba)
    assert res2["emitted_count"] == 0
    assert res2["skipped_duplicate"] == 2


def test_abba_gate_rejects_regression_and_parity_failure(tmp_path):
    apple_file = _write_jsonl(tmp_path / "apple.jsonl", [
        {
            "trace_id": "apple-rmsnorm-1",
            "op": "rmsnorm_f32",
            "kernel_family": "rmsnorm",
            "target_arch": "apple-m1-max-vulkan",
            "parity_pass": True,
            "speedup_vs_prod": 1.30,
            "abba_rounds": 4,
            "baseline_source": SAMPLE_GLSL_BASE,
            "candidate_source": SAMPLE_GLSL_CAND,
        }
    ])
    queue = tmp_path / "queue.jsonl"

    # Case 1: Live head-to-head ABBA shows <2% speedup (1.01x) -> rejected
    res_slow = promo.promote_wins(
        [apple_file], queue, min_speedup=1.02,
        abba_verifier=lambda r, b, c: {"ok": True, "parity_pass": True, "speedup_vs_prod": 1.01, "abba_rounds": 4},
    )
    assert res_slow["emitted_count"] == 0
    assert res_slow["rejected_count"] == 1

    # Case 2: Live head-to-head ABBA fails parity -> rejected
    res_bad = promo.promote_wins(
        [apple_file], queue, min_speedup=1.02,
        abba_verifier=lambda r, b, c: {"ok": False, "parity_pass": False, "reason": "max_abs_err=0.5"},
    )
    assert res_bad["emitted_count"] == 0
    assert res_bad["rejected_count"] == 1


def test_cli_audit_and_promote_smoke(tmp_path):
    tr = _write_jsonl(tmp_path / "t.jsonl", [
        {
            "trace_id": "apple-softmax-1",
            "op": "softmax_f32",
            "kernel_family": "softmax",
            "target_arch": "apple-m1-max-vulkan",
            "parity_pass": True,
            "speedup_vs_prod": 1.42,
            "abba_rounds": 4,
            "baseline_median_ms": 0.145,
            "cand_median_ms": 0.102,
            "baseline_source": SAMPLE_GLSL_BASE,
            "candidate_source": SAMPLE_GLSL_CAND,
        }
    ])
    p1 = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "rsi3_promote_wins.py"), "audit", "--traces", str(tr)],
        capture_output=True, text=True, check=False,
    )
    assert p1.returncode == 0, p1.stderr
    aud = json.loads(p1.stdout)
    assert aud["promotable_unique_targets"] == 1

    q = tmp_path / "q.jsonl"
    p2 = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "rsi3_promote_wins.py"), "promote", "--traces", str(tr), "--queue", str(q)],
        capture_output=True, text=True, check=False,
    )
    assert p2.returncode == 0, p2.stderr
    pro = json.loads(p2.stdout)
    assert pro["emitted_count"] == 1
    assert q.is_file()


def test_repo_r6_triton_receipt_maps_all_rows_and_promotes(tmp_path):
    receipt = ROOT / "data" / "receipts" / "gen7_r6_triton_verified_traces_all.jsonl"
    assert receipt.is_file()
    aud = promo.audit_traces([receipt], min_speedup=1.02)
    assert aud["total_rows"] == 56
    assert aud["by_kernel_kind"]["real_triton_cuda"] == 56
    fstat = aud["files"][receipt.name]
    assert fstat["mapped_to_prod_repo"] == 56
    assert aud["promotable_unique_targets"] >= 4

    queue = tmp_path / "r6_queue.jsonl"
    res = promo.promote_wins([receipt], queue, min_speedup=1.02)
    assert res["skipped_unmapped"] == 0
    assert res["emitted_count"] >= 4
    emitted_shaders = {c["target_shader"] for c in res["emitted"]}
    assert "tools/clef2_cuda/delta_fused.cuh" in emitted_shaders
    assert "tools/clef2_cuda/experts.cuh" in emitted_shaders
    assert "tools/clef2_cuda/attention.cuh" in emitted_shaders


def test_production_target_paths_valid_and_no_stale_files():
    forbidden = {
        "overlay/mlx/backend/omarchy/shaders/unary.comp",
        "omarchy_cluster/kv_cache.py",
    }
    for key, spec in promo.PRODUCTION_TARGETS.items():
        assert spec["target_repo"].count("/") == 1, f"invalid repo for {key}"
        assert spec["target_shader"] not in forbidden, f"stale path {spec['target_shader']} for {key}"
        assert not spec["target_shader"].startswith("/"), f"absolute path for {key}"
    assert promo.PRODUCTION_TARGETS[("gelu_tanh", "vulkan")]["target_shader"] == (
        "overlay/mlx/backend/omarchy/shaders/elementwise.comp"
    )
    assert promo.PRODUCTION_TARGETS[("kv_append", "vulkan")]["target_shader"] == (
        "omarchy_cluster/kv_window.py"
    )


def test_require_live_abba_rejects_unverifiable_and_uses_baseline_code(tmp_path):
    vk_no_base = _write_jsonl(tmp_path / "vk_no_base.jsonl", [
        {
            "trace_id": "vk-nobase-1",
            "op": "gemv_f32",
            "kernel_family": "gemv",
            "target_arch": "apple-m1-max-vulkan",
            "parity_pass": True,
            "speedup_vs_prod": 1.50,
            "abba_rounds": 4,
            "candidate_source": SAMPLE_GLSL_CAND,
        }
    ])
    triton_no_verifier = _write_jsonl(tmp_path / "triton.jsonl", [
        {
            "trace_id": "triton-live-req-1",
            "op": "flash_attention_softcap",
            "target_arch": "sm_89",
            "parity": {"ok": True, "finite": True, "max_abs_err": 0.01},
            "timing": {"abba_speedup_vs_ref_impl": 2.5},
            "baseline_code": "def ref_fn(): pass",
            "optimized_code": SAMPLE_TRITON,
        }
    ])
    queue = tmp_path / "strict_queue.jsonl"
    res = promo.promote_wins(
        [vk_no_base, triton_no_verifier], queue, min_speedup=1.02, require_live_abba=True
    )
    assert res["emitted_count"] == 0
    assert res["rejected_count"] == 2
    reasons = {r["trace_id"]: r["reason"] for r in res["rejected"]}
    assert reasons["vk-nobase-1"] == "missing_baseline_for_live_abba"
    assert reasons["triton-live-req-1"] == "live_abba_required_but_no_verifier_for_real_triton_cuda"

    # Vulkan trace using baseline_code (not baseline_source) must invoke live verifier
    vk_base_code = _write_jsonl(tmp_path / "vk_base_code.jsonl", [
        {
            "trace_id": "vk-basecode-1",
            "op": "gemv_f32",
            "kernel_family": "gemv",
            "target_arch": "apple-m1-max-vulkan",
            "parity_pass": True,
            "speedup_vs_prod": 1.40,
            "abba_rounds": 4,
            "baseline_code": SAMPLE_GLSL_BASE,
            "candidate_source": SAMPLE_GLSL_CAND,
        }
    ])
    seen = []

    def verifier(row, base_src, cand_src):
        seen.append((row["trace_id"], base_src, cand_src))
        return {"ok": True, "parity_pass": True, "speedup_vs_prod": 1.35, "abba_rounds": 4}

    res2 = promo.promote_wins(
        [vk_base_code], queue, min_speedup=1.02, require_live_abba=True, abba_verifier=verifier
    )
    assert res2["emitted_count"] == 1
    assert len(seen) == 1 and seen[0][1] == SAMPLE_GLSL_BASE
    assert res2["emitted"][0]["verification_mode"] == "live_head_to_head_abba"



# ---------------------------------------------------------------------------
# First-pass gate counters: parity / speedup floor / unmapped targets

def test_first_pass_gate_counts_threshold_and_unmapped(tmp_path):
    rows = [
        _gemv_row("parity-fail", 2.0, parity_pass=False),          # parity fails
        _gemv_row("below-floor", 1.01),                            # under 1.02 floor
        {                                                          # maps to no target
            "trace_id": "unmapped-1",
            "kernel_family": "totally_custom_op",
            "target_arch": "sm_89",
            "parity_pass": True,
            "speedup_vs_prod": 2.0,
            "abba_rounds": 4,
            "optimized_code": SAMPLE_TRITON,
        },
    ]
    trace_file = _write_jsonl(tmp_path / "t.jsonl", rows)
    res = promo.promote_wins([trace_file], tmp_path / "q.jsonl")
    assert res["emitted_count"] == 0
    assert res["skipped_below_threshold"] == 2
    assert res["skipped_unmapped"] == 1


def test_min_speedup_boundary_is_inclusive(tmp_path):
    trace_file = _write_jsonl(tmp_path / "t.jsonl", [_gemv_row("edge", 1.02)])
    res = promo.promote_wins([trace_file], tmp_path / "q.jsonl", min_speedup=1.02)
    assert res["emitted_count"] == 1
    assert res["skipped_below_threshold"] == 0


# ---------------------------------------------------------------------------
# Best-per-target selection + dedup semantics

def test_best_trace_per_production_target_wins(tmp_path):
    worse = _gemv_row("gemv-worse", 1.30)
    better = _gemv_row("gemv-better", 1.70)
    trace_file = _write_jsonl(tmp_path / "t.jsonl", [worse, better])
    res = promo.promote_wins([trace_file], tmp_path / "q.jsonl")
    assert res["emitted_count"] == 1
    c = res["emitted"][0]
    assert c["source_trace_id"] == "gemv-better"
    assert c["head_to_head_speedup"] == 1.7

    audit = promo.audit_traces([trace_file])
    best = audit["promotable_best"]
    assert len(best) == 1 and best[0]["trace_id"] == "gemv-better"
    assert best[0]["speedup_vs_prod"] == 1.7


def test_new_candidate_source_republishes_same_target(tmp_path):
    # Dedup keys on candidate sha, not the target: an improved kernel for an
    # already-promoted shader must emit a fresh candidate, not dedup away.
    v1 = _write_jsonl(tmp_path / "v1.jsonl",
                      [_gemv_row("gemv-v1", 1.30, candidate_source=SAMPLE_GLSL_CAND)])
    v2 = _write_jsonl(tmp_path / "v2.jsonl",
                      [_gemv_row("gemv-v2", 1.60, candidate_source=SAMPLE_GLSL_CAND_V2)])
    queue = tmp_path / "q.jsonl"

    res1 = promo.promote_wins([v1], queue)
    assert res1["emitted_count"] == 1

    res2 = promo.promote_wins([v2], queue)
    assert res2["emitted_count"] == 1 and res2["skipped_duplicate"] == 0

    # The byte-identical source is what dedups, not the target.
    res3 = promo.promote_wins([v1, v2], queue)
    assert res3["emitted_count"] == 0 and res3["skipped_duplicate"] == 1
    lines = [json.loads(ln) for ln in queue.read_text().splitlines() if ln.strip()]
    assert len(lines) == 2


def test_zero_abba_rounds_rejects_despite_speedup_and_parity(tmp_path):
    # A trace carrying only a bare speedup claim — no matched-ABBA receipt —
    # fails the rounds floor even when parity and speedup pass.
    row = _gemv_row("no-abba", 1.50, abba_rounds=0)
    trace_file = _write_jsonl(tmp_path / "t.jsonl", [row])
    res = promo.promote_wins([trace_file], tmp_path / "q.jsonl")
    assert res["emitted_count"] == 0 and res["rejected_count"] == 1
    assert res["rejected"][0]["reason"] == (
        "gate_failed(parity=True, speedup=1.5000x, abba_rounds=0)"
    )


# ---------------------------------------------------------------------------
# Backend coverage: Apple Metal + the 5060 Ti CUDA leg

def test_metal_trace_promotes_to_tensorfold_metal_target(tmp_path):
    row = {
        "trace_id": "metal-gemv-1",
        "kernel_family": "gemv",
        "target_arch": "apple-m4-max-metal",
        "parity_pass": True,
        "speedup_vs_prod": 1.44,
        "abba_rounds": 4,
        "candidate_source": SAMPLE_MSL,
        "baseline_source": SAMPLE_MSL,
    }
    trace_file = _write_jsonl(tmp_path / "metal.jsonl", [row])
    res = promo.promote_wins([trace_file], tmp_path / "q.jsonl")
    assert res["emitted_count"] == 1
    c = res["emitted"][0]
    assert c["target_repo"] == "ashhart/TensorFold"
    assert c["target_shader"] == "engines/mlx_tf/kernels/turbo_gemv.metal"
    assert c["kernel_kind"] == "real_metal_msl"


def test_5060ti_cuda_trace_promotes_to_tensorfold_clef(tmp_path):
    row = {
        "trace_id": "5060ti-gdn-1",
        "kernel_family": "gdn_decode_step_fused",
        "target_arch": "sm_120",
        "device": "NVIDIA GeForce RTX 5060 Ti",
        "gpu": "NVIDIA GeForce RTX 5060 Ti",
        "parity": {"ok": True, "finite": True, "max_abs_err": 0.008},
        "timing": {
            "abba_ref_impl_ms": 0.31,
            "abba_opt_ms": 0.16,
            "abba_speedup_vs_ref_impl": 1.94,
        },
        "baseline_code": "def ref_fn(): pass",
        "optimized_code": SAMPLE_TRITON,
    }
    trace_file = _write_jsonl(tmp_path / "5060ti.jsonl", [row])
    res = promo.promote_wins([trace_file], tmp_path / "q.jsonl")
    assert res["emitted_count"] == 1
    c = res["emitted"][0]
    assert c["target_repo"] == "ashhart/TensorFold"
    assert c["target_shader"] == "tools/clef2_cuda/delta_fused.cuh"
    assert c["target_arch"] == "sm_120"
    assert c["head_to_head_speedup"] == 1.94
    assert c["baseline_median_ms"] == 0.31 and c["cand_median_ms"] == 0.16


# ---------------------------------------------------------------------------
# Emitted candidate contract + mapping overrides

def test_emitted_candidate_carries_the_dispatch_contract(tmp_path):
    import hashlib
    trace_file = _write_jsonl(tmp_path / "t.jsonl", [
        _gemv_row("gemv-contract", 1.50, proposer_model="SelfForge-Gen8",
                  shapes={"N": 4096, "K": 4096})
    ])
    queue = tmp_path / "q.jsonl"
    res = promo.promote_wins([trace_file], queue)
    assert res["emitted_count"] == 1
    c = res["emitted"][0]
    sha = hashlib.sha256(SAMPLE_GLSL_CAND.encode()).hexdigest()[:16]
    assert c["schema"] == promo.SCHEMA_CANDIDATE
    assert c["status"] == "ready_for_pr"
    assert c["candidate_id"] == f"rsi3-gemv-apple-m1-max-vulkan-{sha[:8]}"
    assert c["candidate_sha256"] == sha
    assert c["suggested_branch"] == f"rsi3/gemv-apple-m1-max-vulkan-{sha[:6]}"
    assert c["verification_mode"] == "trace_abba_verified"
    assert c["parity_pass"] is True and c["abba_rounds"] == 4
    assert c["proposer_model"] == "SelfForge-Gen8"
    assert c["source_trace_id"] == "gemv-contract"
    assert c["shapes"] == {"N": 4096, "K": 4096}
    assert "candidate_source" not in c                      # stripped from the return
    stored = json.loads(queue.read_text().splitlines()[0])
    assert stored["candidate_source"] == SAMPLE_GLSL_CAND   # kept in the queue file


def test_row_level_target_override_wins_over_registry(tmp_path):
    row = _gemv_row(
        "override-1", 1.50,
        target_repo="joshuaswarren/omarchy-mlx",
        target_shader="overlay/custom/experimental.comp",
        op="custom_op",
    )
    trace_file = _write_jsonl(tmp_path / "t.jsonl", [row])
    res = promo.promote_wins([trace_file], tmp_path / "q.jsonl")
    assert res["emitted_count"] == 1
    c = res["emitted"][0]
    assert c["target_shader"] == "overlay/custom/experimental.comp"


def test_normalize_family_prefers_a_production_mapped_alias():
    row = {"op": "sdpa", "family": "exotic_family"}
    assert promo.normalize_family(row) == "causal_attn"
    row2 = {"op": "gemv_f32", "kernel_family": "weird", "family": "weirder"}
    assert promo.normalize_family(row2) == "gemv"
