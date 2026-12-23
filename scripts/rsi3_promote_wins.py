#!/usr/bin/env python3
"""RSI-3 Verified-Win Production Benchmark & PR Promotion Pipeline.

Maps verified RSI-3 trace wins (CUDA/Triton and Apple Silicon Vulkan/Metal) to real
production kernel targets (omarchy-mlx, TensorFold, mlx-serve), separates genuine
low-level GPU kernels from standalone OptBench eager-PyTorch wrappers, runs a strict
head-to-head numerical parity + matched ABBA check against current `main` of the target
repo, and emits ready-to-dispatch PR candidates to `rsi3-pr-candidates.jsonl` whenever
a kernel beats production `main` by >= 2% with verified parity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SCHEMA_CANDIDATE = "selfforge-rsi3-pr-candidate/1"
SCHEMA_AUDIT = "selfforge-rsi3-audit/1"

# Production target registry mapping (kernel_family, backend) -> real engine kernel target.
# Backends: "vulkan", "metal", "cuda"
PRODUCTION_TARGETS: dict[tuple[str, str], dict[str, str]] = {
    # omarchy-mlx (Apple Silicon Vulkan / Honeykrisp-Borealis GLSL compute shaders)
    ("gemv", "vulkan"): {
        "target_repo": "joshuaswarren/omarchy-mlx",
        "target_shader": "overlay/benchmarks/omarchy/glsl/gemv_f32.comp",
        "bench_op": "gemv_f32",
    },
    ("rmsnorm", "vulkan"): {
        "target_repo": "joshuaswarren/omarchy-mlx",
        "target_shader": "overlay/mlx/backend/omarchy/shaders/fast_rms_norm_f32_sg.comp",
        "bench_op": "rmsnorm_f32",
    },
    ("layernorm", "vulkan"): {
        "target_repo": "joshuaswarren/omarchy-mlx",
        "target_shader": "overlay/mlx/backend/omarchy/shaders/fast_layer_norm_sg.comp",
        "bench_op": "layernorm_f32",
    },
    ("softmax", "vulkan"): {
        "target_repo": "joshuaswarren/omarchy-mlx",
        "target_shader": "overlay/mlx/backend/omarchy/shaders/fast_softmax_sg.comp",
        "bench_op": "softmax_f32",
    },
    ("rope", "vulkan"): {
        "target_repo": "joshuaswarren/omarchy-mlx",
        "target_shader": "overlay/mlx/backend/omarchy/shaders/fast_rope.comp",
        "bench_op": "rope_f32",
    },
    ("silu_mul", "vulkan"): {
        "target_repo": "joshuaswarren/omarchy-mlx",
        "target_shader": "overlay/mlx/backend/omarchy/shaders/inkling_swiglu_interleaved.comp",
        "bench_op": "silu_mul_f32",
    },
    ("dequantize_g64", "vulkan"): {
        "target_repo": "joshuaswarren/omarchy-mlx",
        "target_shader": "overlay/mlx/backend/omarchy/shaders/dequant.comp",
        "bench_op": "dequant_q4_f32",
    },
    ("gelu_tanh", "vulkan"): {
        "target_repo": "joshuaswarren/omarchy-mlx",
        "target_shader": "overlay/mlx/backend/omarchy/shaders/elementwise.comp",
        "bench_op": "gelu_tanh_f32",
    },
    ("causal_attn", "vulkan"): {
        "target_repo": "joshuaswarren/omarchy-mlx",
        "target_shader": "overlay/benchmarks/omarchy/glsl/sdpa_prefill.comp",
        "bench_op": "sdpa_prefill",
    },
    # TensorFold (Apple Silicon Metal + CUDA production inference engine)
    ("rmsnorm", "metal"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "engines/mlx_tf/kernels/norm_ops.metal",
        "bench_op": "rmsnorm_metal",
    },
    ("layernorm", "metal"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "engines/mlx_tf/kernels/norm_ops.metal",
        "bench_op": "layernorm_metal",
    },
    ("silu_mul", "metal"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "engines/mlx_tf/kernels/mlp_ops.metal",
        "bench_op": "silu_mul_metal",
    },
    ("gemv", "metal"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "engines/mlx_tf/kernels/turbo_gemv.metal",
        "bench_op": "gemv_metal",
    },
    ("dequantize_g64", "metal"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "engines/mlx_tf/kernels/affine_fast.metal",
        "bench_op": "dequant_metal",
    },
    ("causal_attn", "metal"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "engines/mlx_tf/kernels/attention.metal",
        "bench_op": "attention_metal",
    },
    ("flash_attention_softcap", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/attention.cuh",
        "bench_op": "flash_attention_softcap",
    },
    ("sliding_window_attention", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/attention.cuh",
        "bench_op": "sliding_window_attention",
    },
    ("causal_attn", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/attention.cuh",
        "bench_op": "causal_attn",
    },
    ("rmsnorm", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/clef_cuda.cu",
        "bench_op": "rmsnorm_cuda",
    },
    ("silu_mul", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/clef_cuda.cu",
        "bench_op": "silu_mul_cuda",
    },
    ("rope", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/clef_cuda.cu",
        "bench_op": "rope_cuda",
    },
    ("fused_rmsnorm_linear", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/clef_cuda.cu",
        "bench_op": "fused_rmsnorm_linear",
    },
    ("fused_swiglu", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/clef_cuda.cu",
        "bench_op": "fused_swiglu",
    },
    ("fused_cross_entropy", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/clef_cuda.cu",
        "bench_op": "fused_cross_entropy",
    },
    ("moe_topk_softmax_router", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/experts.cuh",
        "bench_op": "moe_topk_softmax_router",
    },
    ("moe_topk_sigmoid_bias_router", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/experts.cuh",
        "bench_op": "moe_topk_sigmoid_bias_router",
    },
    ("moe_topk_temp_zloss_router", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/experts.cuh",
        "bench_op": "moe_topk_temp_zloss_router",
    },
    ("moe_topk_group_limited_router", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/experts.cuh",
        "bench_op": "moe_topk_group_limited_router",
    },
    ("moe_shared_gate_combine_res", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/experts.cuh",
        "bench_op": "moe_shared_gate_combine_res",
    },
    ("gdn_gated_delta_recurrence", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/delta_fused.cuh",
        "bench_op": "gdn_gated_delta_recurrence",
    },
    ("gdn_decode_step_fused", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/delta_fused.cuh",
        "bench_op": "gdn_decode_step_fused",
    },
    ("gdn_causal_conv1d_silu", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/delta_fused.cuh",
        "bench_op": "gdn_causal_conv1d_silu",
    },
    ("flash_swa_gqa_attention", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/attention.cuh",
        "bench_op": "flash_swa_gqa_attention",
    },
    ("flash_swa_gqa_softcap", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/attention.cuh",
        "bench_op": "flash_swa_gqa_softcap",
    },
    ("flash_swa_gqa_softcap_d128", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/attention.cuh",
        "bench_op": "flash_swa_gqa_softcap_d128",
    },
    ("flash_decode_gqa_fp8_kv", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/attention.cuh",
        "bench_op": "flash_decode_gqa_fp8_kv",
    },
    ("flash_gqa_nope_softcap", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/attention.cuh",
        "bench_op": "flash_gqa_nope_softcap",
    },
    ("flash_gqa_alibi_attention", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/attention.cuh",
        "bench_op": "flash_gqa_alibi_attention",
    },
    ("fused_add_rmsnorm_fp8_quant", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/clef_cuda.cu",
        "bench_op": "fused_add_rmsnorm_fp8_quant",
    },
    ("fused_gated_rmsnorm", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/clef_cuda.cu",
        "bench_op": "fused_gated_rmsnorm",
    },
    ("fused_qk_rmsnorm_partial_rope", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/clef_cuda.cu",
        "bench_op": "fused_qk_rmsnorm_partial_rope",
    },
    ("fused_qk_rmsnorm_rope_interleaved", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/clef_cuda.cu",
        "bench_op": "fused_qk_rmsnorm_rope_interleaved",
    },
    ("fused_qk_rmsnorm_rope_mt", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/clef_cuda.cu",
        "bench_op": "fused_qk_rmsnorm_rope_mt",
    },
    ("fused_rmsnorm_rope_kv_fp8_quant", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/clef_cuda.cu",
        "bench_op": "fused_rmsnorm_rope_kv_fp8_quant",
    },
    ("int4_g128_dequant_gemv", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/mix_fast.cuh",
        "bench_op": "int4_g128_dequant_gemv",
    },
    ("int4_g128_dequant_gemv_asym", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/mix_fast.cuh",
        "bench_op": "int4_g128_dequant_gemv_asym",
    },
    ("fp8_block128_dequant_gemv", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/mix_fast.cuh",
        "bench_op": "fp8_block128_dequant_gemv",
    },
    ("fp8_e4m3_block128_dequant_gemv", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/mix_fast.cuh",
        "bench_op": "fp8_e4m3_block128_dequant_gemv",
    },
    ("fused_swiglu_fp8_block_quant", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/clef_cuda.cu",
        "bench_op": "fused_swiglu_fp8_block_quant",
    },
    ("fused_swiglu_int8_block_quant", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/clef_cuda.cu",
        "bench_op": "fused_swiglu_int8_block_quant",
    },
    ("online_cross_entropy_nll", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/clef_cuda.cu",
        "bench_op": "online_cross_entropy_nll",
    },
    ("dflash2_rmsnorm_dynconv2", "cuda"): {
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/clef_cuda.cu",
        "bench_op": "dflash2_rmsnorm_dynconv2",
    },
    # mlx-serve / omarchy-cluster serving hot paths
    ("kv_append", "vulkan"): {
        "target_repo": "joshuaswarren/omarchy-cluster",
        "target_shader": "omarchy_cluster/kv_window.py",
        "bench_op": "kv_append",
    },
    ("kv_append", "metal"): {
        "target_repo": "joshuaswarren/omarchy-cluster",
        "target_shader": "omarchy_cluster/kv_window.py",
        "bench_op": "kv_append",
    },
}

FAMILY_ALIASES: dict[str, str] = {
    "rms_norm": "rmsnorm",
    "layer_norm": "layernorm",
    "swiglu": "silu_mul",
    "fused_swiglu": "silu_mul",
    "flash_attn_softcap": "flash_attention_softcap",
    "sdpa": "causal_attn",
    "attention": "causal_attn",
    "dequant": "dequantize_g64",
    "dequant_q4": "dequantize_g64",
    "quant": "quantize_g64",
    "rotary": "rope",
    "gemv_f32": "gemv",
    "rmsnorm_f32": "rmsnorm",
    "layernorm_f32": "layernorm",
    "softmax_f32": "softmax",
    "rope_f32": "rope",
    "silu_mul_f32": "silu_mul",
    "gelu_tanh_f32": "gelu_tanh",
    "dequant_q4_f32": "dequantize_g64",
}


def _candidate_families(row: dict[str, Any]) -> list[str]:
    """Return normalized op/family keys in specificity order (op first, then kernel_family, then family)."""
    out: list[str] = []
    for key in ("op", "kernel_family", "family"):
        val = str(row.get(key) or "").strip().lower()
        if not val:
            continue
        norm = FAMILY_ALIASES.get(val, val)
        if norm not in out:
            out.append(norm)
        if val not in out:
            out.append(val)
    return out or ["unknown"]


def normalize_family(row: dict[str, Any]) -> str:
    cands = _candidate_families(row)
    for c in cands:
        if any(fam == c for fam, _ in PRODUCTION_TARGETS):
            return c
    return cands[0]


# The header above the code that torch.compile generates. The name "torch._inductor" is no sign of that:
# kernels written by a model import helpers from there too.
_COMPILER_OUTPUT = re.compile(r"^# AOT ID: \[", re.MULTILINE)


def extract_candidate_source(row: dict[str, Any]) -> str:
    """The kernel that the proposer wrote.

    The CUDA loops put the output of ``torch.compile`` in ``candidate_source`` when the proposer wrote plain
    PyTorch. Nobody proposed that code, so it is skipped and the proposer's own ``source`` is judged.
    """
    for key in ("candidate_source", "optimized_code", "source", "code"):
        val = row.get(key)
        if isinstance(val, str) and val.strip() and not _COMPILER_OUTPUT.search(val):
            return val
    return ""


def detect_backend(row: dict[str, Any], src: str) -> str:
    arch = str(row.get("target_arch") or row.get("backend") or "").lower()
    dev = str(row.get("device") or row.get("gpu") or "").lower()
    if "vulkan" in arch or "#version" in src and "gl_GlobalInvocationID" in src or "#version" in src and "gl_WorkGroupID" in src:
        return "vulkan"
    if "metal" in arch or "kernel void" in src and "metal::" in src or "[[buffer(" in src:
        return "metal"
    if "sm_" in arch or "cuda" in arch or "nvidia" in dev or "rtx" in dev or "l4" in dev or "gb10" in dev:
        return "cuda"
    if "apple" in arch or "apple" in dev:
        return "vulkan"
    return "cuda"


def classify_kernel_kind(row: dict[str, Any], src: str) -> str:
    """Distinguish genuine GPU kernels from synthetic OptBench eager-PyTorch wrappers."""
    low = src.lower()
    if "#version" in low and ("void main" in low or "local_size_x" in low):
        return "real_vulkan_glsl"
    if "kernel void" in low and ("[[buffer(" in low or "thread_position_in_grid" in low or "metal_stdlib" in low):
        return "real_metal_msl"
    if "@triton.jit" in low or "triton.language" in low:
        return "real_triton_cuda"
    if "__global__" in low or "load_inline" in low or "extern \"c\"" in low:
        return "real_cuda_c"
    return "synthetic_eager_pytorch"


def extract_parity(row: dict[str, Any]) -> tuple[bool, float | None]:
    if "parity_pass" in row:
        return bool(row["parity_pass"]), row.get("max_abs_err")
    parity_obj = row.get("parity")
    if isinstance(parity_obj, dict):
        ok = bool(parity_obj.get("ok")) and bool(parity_obj.get("finite", True))
        return ok, parity_obj.get("max_abs_err")
    if row.get("verdict") == "pass" and row.get("verified", True):
        return True, row.get("max_abs_err")
    return False, row.get("max_abs_err")


def extract_prod_speedup(row: dict[str, Any]) -> float:
    """Return speedup vs real production/reference baseline (NEVER vs naive Python loop)."""
    # Interleaved ABBA speedup vs prod/ref takes highest precedence when present.
    timing = row.get("timing")
    if isinstance(timing, dict) and timing.get("abba_speedup_vs_ref_impl") is not None:
        return float(timing["abba_speedup_vs_ref_impl"])
    for key in ("speedup_vs_prod", "speedup_vs_ref_impl"):
        if row.get(key) is not None:
            return float(row[key])
    return 0.0


def map_production_target(row: dict[str, Any], src: str) -> dict[str, str] | None:
    backend = detect_backend(row, src)
    if row.get("target_repo") and row.get("target_shader"):
        return {
            "target_repo": str(row["target_repo"]),
            "target_shader": str(row["target_shader"]),
            "bench_op": str(row.get("op") or normalize_family(row)),
            "backend": backend,
        }
    for fam in _candidate_families(row):
        hit = PRODUCTION_TARGETS.get((fam, backend))
        if hit:
            return {**hit, "backend": backend}
    return None


def load_jsonl(paths: list[Path]) -> list[tuple[str, dict[str, Any]]]:
    rows: list[tuple[str, dict[str, Any]]] = []
    for p in paths:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    rows.append((str(p), obj))
    return rows


def audit_traces(paths: list[Path], min_speedup: float = 1.02) -> dict[str, Any]:
    """Audit verified traces separating real production GPU kernels from OptBench synthetic tasks."""
    entries = load_jsonl(paths)
    by_kind: Counter[str] = Counter()
    by_file: dict[str, dict[str, Any]] = {}
    promotable_best: dict[tuple[str, str, str], dict[str, Any]] = {}
    synthetic_vs_ref_ge2 = 0

    for fpath, row in entries:
        fname = Path(fpath).name
        fstat = by_file.setdefault(fname, {
            "total_rows": 0,
            "real_gpu_kernels": 0,
            "synthetic_eager_pytorch": 0,
            "parity_and_ge_threshold": 0,
            "mapped_to_prod_repo": 0,
            "families": Counter(),
        })
        fstat["total_rows"] += 1
        src = extract_candidate_source(row)
        kind = classify_kernel_kind(row, src)
        fam = normalize_family(row)
        parity_ok, max_abs_err = extract_parity(row)
        prod_sp = extract_prod_speedup(row)
        target = map_production_target(row, src)

        by_kind[kind] += 1
        fstat["families"][fam] += 1
        if kind == "synthetic_eager_pytorch":
            fstat["synthetic_eager_pytorch"] += 1
            if parity_ok and prod_sp >= min_speedup:
                synthetic_vs_ref_ge2 += 1
            continue

        fstat["real_gpu_kernels"] += 1
        if target:
            fstat["mapped_to_prod_repo"] += 1
        if parity_ok and prod_sp >= min_speedup and target:
            fstat["parity_and_ge_threshold"] += 1
            arch = str(row.get("target_arch") or detect_backend(row, src))
            key = (target["target_repo"], target["target_shader"], arch)
            prev = promotable_best.get(key)
            if prev is None or prod_sp > prev["speedup_vs_prod"]:
                promotable_best[key] = {
                    "source_file": fname,
                    "trace_id": row.get("trace_id"),
                    "kernel_family": fam,
                    "kernel_kind": kind,
                    "target_repo": target["target_repo"],
                    "target_shader": target["target_shader"],
                    "target_arch": arch,
                    "proposer_model": row.get("proposer_model") or row.get("gpu") or "unknown",
                    "speedup_vs_prod": round(prod_sp, 4),
                    "parity_pass": parity_ok,
                    "max_abs_err": max_abs_err,
                }

    # Convert Counters to plain dicts for JSON serialization
    for fstat in by_file.values():
        fstat["families"] = dict(fstat["families"].most_common())

    return {
        "schema": SCHEMA_AUDIT,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "min_speedup": min_speedup,
        "total_rows": len(entries),
        "by_kernel_kind": dict(by_kind),
        "synthetic_eager_ge_threshold_not_promotable": synthetic_vs_ref_ge2,
        "promotable_unique_targets": len(promotable_best),
        "promotable_best": sorted(promotable_best.values(), key=lambda x: -x["speedup_vs_prod"]),
        "files": by_file,
    }


def _git_head_sha(repo_dir: Path | None) -> str:
    if not repo_dir or not repo_dir.is_dir():
        return "origin/main"
    try:
        p = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        if p.returncode == 0 and p.stdout.strip():
            return p.stdout.strip()[:12]
    except Exception:
        pass
    return "origin/main"


def _parse_dispatch_grid(op: str, shapes: dict[str, Any], glsl: str) -> tuple[int, int, int]:
    m_ls = re.search(r"local_size_x\s*=\s*(\d+)", glsl)
    lsx = max(1, min(1024, int(m_ls.group(1)))) if m_ls else 64
    m_rows = re.search(r"//\s*ROWS_PER_WG\s*:\s*(\d+)", glsl, re.IGNORECASE)
    rows_per_wg = max(1, int(m_rows.group(1))) if m_rows else 1
    m_ept = re.search(r"//\s*ELEMS_PER_THREAD\s*:\s*(\d+)", glsl, re.IGNORECASE)
    ept = max(1, int(m_ept.group(1))) if m_ept else 1
    N = int(shapes.get("N", 1))
    K = int(shapes.get("K", 1))
    if op in ("gemv_f32", "rmsnorm_f32", "layernorm_f32", "softmax_f32"):
        gx = math.ceil(N / rows_per_wg)
    elif op == "rope_f32":
        gx = math.ceil((N * (K // 2)) / (lsx * ept))
    elif op == "dequant_q4_f32":
        gx = math.ceil((N * K) / (lsx * ept))
    else:
        gx = math.ceil(N / (lsx * ept))
    return max(1, gx), 1, 1


def default_vulkan_abba_verifier(
    row: dict[str, Any],
    baseline_glsl: str,
    candidate_glsl: str,
    vk_bench_host: str | None = None,
    vk_bench_bin: str = "~/scratch/apple-rsi3/vk_shader_bench",
) -> dict[str, Any]:
    """Run live head-to-head parity + matched ABBA check via vk_shader_bench (local or SSH)."""
    op = str(row.get("op") or "")
    shapes = row.get("shapes") or {}
    if not op or not shapes:
        return {"ok": False, "reason": "missing op or shapes for Vulkan ABBA re-verification"}
    base_grid = _parse_dispatch_grid(op, shapes, baseline_glsl)
    cand_grid = _parse_dispatch_grid(op, shapes, candidate_glsl)

    if vk_bench_host:
        py_script = f"""
import json, pathlib, subprocess, tempfile
with tempfile.TemporaryDirectory(prefix="rsi3_promote_") as td:
    d = pathlib.Path(td)
    (d / "base.comp").write_text({json.dumps(baseline_glsl)})
    (d / "cand.comp").write_text({json.dumps(candidate_glsl)})
    for name in ("base", "cand"):
        p = subprocess.run(["glslc", "--target-env=vulkan1.3", "-O", str(d / f"{{name}}.comp"), "-o", str(d / f"{{name}}.spv")], capture_output=True, text=True)
        if p.returncode != 0:
            print(json.dumps({{"ok": False, "reason": f"{{name}} glslc failed: {{p.stderr[:300]}}"}}))
            raise SystemExit(0)
    bench = str(pathlib.Path({json.dumps(vk_bench_bin)}).expanduser())
    cmd = [
        bench, "--op", {json.dumps(op)},
        "--base-spv", str(d / "base.spv"), "--cand-spv", str(d / "cand.spv"),
        "--device-filter", "Apple",
        "--N", {json.dumps(str(shapes.get("N", 1)))},
        "--K", {json.dumps(str(shapes.get("K", 1)))},
        "--M", {json.dumps(str(shapes.get("M", 1)))},
        "--eps", {json.dumps(str(shapes.get("eps", 0.0)))},
        "--base-grid", {json.dumps(f"{base_grid[0]},{base_grid[1]},{base_grid[2]}")},
        "--cand-grid", {json.dumps(f"{cand_grid[0]},{cand_grid[1]},{cand_grid[2]}")},
        "--warmup", "8", "--iters", "25", "--abba-rounds", "4",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if p.returncode != 0 or not p.stdout.strip():
        print(json.dumps({{"ok": False, "reason": (p.stderr or p.stdout)[:300]}}))
    else:
        res = json.loads(p.stdout.strip().splitlines()[-1])
        res["ok"] = bool(res.get("base_parity_pass")) and bool(res.get("parity_pass"))
        print(json.dumps(res))
"""
        proc = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes", vk_bench_host, "python3 -"],
            input=py_script, capture_output=True, text=True, timeout=90,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"ok": False, "reason": f"ssh verifier error: {(proc.stderr or proc.stdout)[:300]}"}
        return json.loads(proc.stdout.strip().splitlines()[-1])

    # Local execution path
    with tempfile.TemporaryDirectory(prefix="rsi3_promote_") as td:
        d = Path(td)
        (d / "base.comp").write_text(baseline_glsl, encoding="utf-8")
        (d / "cand.comp").write_text(candidate_glsl, encoding="utf-8")
        for name in ("base", "cand"):
            p = subprocess.run(
                ["glslc", "--target-env=vulkan1.3", "-O", str(d / f"{name}.comp"), "-o", str(d / f"{name}.spv")],
                capture_output=True, text=True, timeout=30,
            )
            if p.returncode != 0:
                return {"ok": False, "reason": f"{name} glslc failed: {p.stderr[:300]}"}
        bench = str(Path(vk_bench_bin).expanduser())
        cmd = [
            bench, "--op", op,
            "--base-spv", str(d / "base.spv"), "--cand-spv", str(d / "cand.spv"),
            "--device-filter", "Apple",
            "--N", str(shapes.get("N", 1)),
            "--K", str(shapes.get("K", 1)),
            "--M", str(shapes.get("M", 1)),
            "--eps", str(shapes.get("eps", 0.0)),
            "--base-grid", f"{base_grid[0]},{base_grid[1]},{base_grid[2]}",
            "--cand-grid", f"{cand_grid[0]},{cand_grid[1]},{cand_grid[2]}",
            "--warmup", "8", "--iters", "25", "--abba-rounds", "4",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if p.returncode != 0 or not p.stdout.strip():
            return {"ok": False, "reason": (p.stderr or p.stdout)[:300]}
        res = json.loads(p.stdout.strip().splitlines()[-1])
        res["ok"] = bool(res.get("base_parity_pass")) and bool(res.get("parity_pass"))
        return res


def promote_wins(
    trace_paths: list[Path],
    queue_path: Path,
    min_speedup: float = 1.02,
    vk_bench_host: str | None = None,
    vk_bench_bin: str = "~/scratch/apple-rsi3/vk_shader_bench",
    repo_dirs: dict[str, Path] | None = None,
    abba_verifier: Callable[[dict[str, Any], str, str], dict[str, Any]] | None = None,
    require_live_abba: bool = False,
) -> dict[str, Any]:
    """Filter, head-to-head verify, and emit ready-to-dispatch PR candidates to queue_path."""
    entries = load_jsonl(trace_paths)
    repo_dirs = repo_dirs or {}

    existing_keys: set[tuple[str, str, str, str]] = set()
    if queue_path.is_file():
        with queue_path.open("r", encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    c = json.loads(ln)
                    existing_keys.add((
                        str(c.get("target_repo", "")),
                        str(c.get("target_shader", "")),
                        str(c.get("target_arch", "")),
                        str(c.get("candidate_sha256", "")),
                    ))
                except json.JSONDecodeError:
                    pass

    # Group best trace per (target_repo, target_shader, target_arch)
    best_by_target: dict[tuple[str, str, str], tuple[float, dict[str, Any], dict[str, str], str, str]] = {}
    skipped_synthetic = 0
    skipped_unmapped = 0
    skipped_threshold = 0

    for _fpath, row in entries:
        src = extract_candidate_source(row)
        kind = classify_kernel_kind(row, src)
        if kind == "synthetic_eager_pytorch":
            skipped_synthetic += 1
            continue
        target = map_production_target(row, src)
        if not target:
            skipped_unmapped += 1
            continue
        parity_ok, _ = extract_parity(row)
        prod_sp = extract_prod_speedup(row)
        if not parity_ok or prod_sp < min_speedup:
            skipped_threshold += 1
            continue
        arch = str(row.get("target_arch") or target["backend"])
        tkey = (target["target_repo"], target["target_shader"], arch)
        prev = best_by_target.get(tkey)
        if prev is None or prod_sp > prev[0]:
            best_by_target[tkey] = (prod_sp, row, target, kind, src)

    emitted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    skipped_duplicate = 0

    for (target_repo, target_shader, arch), (trace_sp, row, target, kind, src) in sorted(
        best_by_target.items(), key=lambda kv: -kv[1][0]
    ):
        cand_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
        dedup_key = (target_repo, target_shader, arch, cand_sha)
        if dedup_key in existing_keys:
            skipped_duplicate += 1
            continue

        # Head-to-head ABBA verification against current `main` baseline
        h2h_speedup = trace_sp
        base_ms = float(row.get("baseline_median_ms") or (row.get("timing") or {}).get("abba_ref_impl_ms") or 0.0)
        cand_ms = float(row.get("cand_median_ms") or (row.get("timing") or {}).get("abba_opt_ms") or 0.0)
        parity_ok, max_abs_err = extract_parity(row)
        abba_rounds = int(row.get("abba_rounds") or (4 if (row.get("timing") or {}).get("abba_speedup_vs_ref_impl") else 0))
        verification_mode = "trace_abba_verified"

        baseline_src = str(row.get("baseline_source") or row.get("baseline_code") or "")
        live_requested = bool(require_live_abba or abba_verifier is not None or (kind == "real_vulkan_glsl" and vk_bench_host is not None))
        if live_requested:
            if not baseline_src.strip():
                rejected.append({
                    "trace_id": row.get("trace_id"),
                    "target_repo": target_repo,
                    "target_shader": target_shader,
                    "reason": "missing_baseline_for_live_abba",
                })
                continue
            if abba_verifier is not None:
                vres = abba_verifier(row, baseline_src, src)
            elif kind == "real_vulkan_glsl":
                vres = default_vulkan_abba_verifier(
                    row, baseline_src, src, vk_bench_host=vk_bench_host, vk_bench_bin=vk_bench_bin
                )
            else:
                rejected.append({
                    "trace_id": row.get("trace_id"),
                    "target_repo": target_repo,
                    "target_shader": target_shader,
                    "reason": f"live_abba_required_but_no_verifier_for_{kind}",
                })
                continue

            verification_mode = "live_head_to_head_abba"
            if not vres.get("ok") or not vres.get("parity_pass"):
                rejected.append({
                    "trace_id": row.get("trace_id"),
                    "target_repo": target_repo,
                    "target_shader": target_shader,
                    "reason": vres.get("reason") or "head_to_head_parity_failed",
                })
                continue
            h2h_speedup = float(vres.get("speedup_vs_prod") or vres.get("abba_speedup_vs_ref_impl") or 0.0)
            base_ms = float(vres.get("baseline_median_ms") or base_ms)
            cand_ms = float(vres.get("cand_median_ms") or cand_ms)
            max_abs_err = vres.get("max_abs_err", max_abs_err)
            abba_rounds = int(vres.get("abba_rounds") or 4)
            parity_ok = True

        if not parity_ok or h2h_speedup < min_speedup or abba_rounds < 1:
            rejected.append({
                "trace_id": row.get("trace_id"),
                "target_repo": target_repo,
                "target_shader": target_shader,
                "reason": f"gate_failed(parity={parity_ok}, speedup={h2h_speedup:.4f}x, abba_rounds={abba_rounds})",
            })
            continue

        fam = normalize_family(row)
        pct = (h2h_speedup - 1.0) * 100.0
        cid = f"rsi3-{fam}-{arch}-{cand_sha[:8]}"
        cand = {
            "schema": SCHEMA_CANDIDATE,
            "candidate_id": cid,
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "status": "ready_for_pr",
            "target_repo": target_repo,
            "target_shader": target_shader,
            "target_arch": arch,
            "kernel_family": fam,
            "kernel_kind": kind,
            "proposer_model": row.get("proposer_model") or "SelfForge-RSI3",
            "source_trace_id": row.get("trace_id"),
            "baseline_ref": _git_head_sha(repo_dirs.get(target_repo)),
            "verification_mode": verification_mode,
            "head_to_head_speedup": round(h2h_speedup, 4),
            "speedup_pct": round(pct, 2),
            "baseline_median_ms": round(base_ms, 6),
            "cand_median_ms": round(cand_ms, 6),
            "abba_rounds": abba_rounds,
            "parity_pass": True,
            "max_abs_err": max_abs_err,
            "shapes": row.get("shapes") or row.get("shape") or {},
            "candidate_sha256": cand_sha,
            "suggested_branch": f"rsi3/{fam}-{arch}-{cand_sha[:6]}",
            "suggested_pr_title": f"perf({fam}): +{pct:.1f}% ({h2h_speedup:.2f}x) on {arch} via RSI-3 verified kernel",
            "candidate_source": src,
        }
        emitted.append(cand)
        existing_keys.add(dedup_key)

    if emitted:
        queue_path.parent.mkdir(parents=True, exist_ok=True)
        with queue_path.open("a", encoding="utf-8") as fh:
            for c in emitted:
                fh.write(json.dumps(c) + "\n")

    return {
        "schema": SCHEMA_CANDIDATE,
        "emitted_count": len(emitted),
        "rejected_count": len(rejected),
        "skipped_synthetic_optbench": skipped_synthetic,
        "skipped_unmapped": skipped_unmapped,
        "skipped_below_threshold": skipped_threshold,
        "skipped_duplicate": skipped_duplicate,
        "queue_path": str(queue_path),
        "emitted": [{k: v for k, v in c.items() if k != "candidate_source"} for c in emitted],
        "rejected": rejected,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RSI-3 verified-win audit and production PR promotion pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit", help="Audit trace JSONLs: real GPU kernels vs synthetic OptBench wrappers")
    p_aud.add_argument("--traces", nargs="+", required=True, help="Verified trace JSONL paths")
    p_aud.add_argument("--min-speedup", type=float, default=1.02)
    p_aud.add_argument("--json-out", default="")

    p_pro = sub.add_parser("promote", help="Verify head-to-head ABBA against main and emit PR candidates")
    p_pro.add_argument("--traces", nargs="+", required=True, help="Verified trace JSONL paths")
    p_pro.add_argument("--queue", default=os.path.expanduser("~/scratch/main/rsi3-pr-candidates.jsonl"))
    p_pro.add_argument("--min-speedup", type=float, default=1.02)
    p_pro.add_argument("--vk-bench-host", default="", help="Optional SSH host running Apple Silicon vk_shader_bench")
    p_pro.add_argument("--vk-bench-bin", default="~/scratch/apple-rsi3/vk_shader_bench")
    p_pro.add_argument("--require-live-abba", action="store_true")

    args = ap.parse_args(argv)
    trace_paths = [Path(p).expanduser() for p in args.traces]

    if args.cmd == "audit":
        rep = audit_traces(trace_paths, min_speedup=args.min_speedup)
        out = json.dumps(rep, indent=2)
        if args.json_out:
            Path(args.json_out).write_text(out + "\n", encoding="utf-8")
        print(out)
        return 0

    if args.cmd == "promote":
        res = promote_wins(
            trace_paths=trace_paths,
            queue_path=Path(args.queue).expanduser(),
            min_speedup=args.min_speedup,
            vk_bench_host=(args.vk_bench_host or None),
            vk_bench_bin=args.vk_bench_bin,
            require_live_abba=args.require_live_abba,
        )
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
