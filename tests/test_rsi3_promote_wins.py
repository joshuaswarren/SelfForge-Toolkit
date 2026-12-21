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


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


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
