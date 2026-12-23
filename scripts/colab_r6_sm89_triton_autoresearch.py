#!/usr/bin/env python3
"""Colab GPU Run 6 (Stage A): Expanded Verified SM89 Triton Autoresearch Corpus (r6).

Expands SelfForge Gen-7 Stage-1/Stage-2 training data with +30-50+ NEW verified
0-spill Triton kernels beating torch.compile(mode='default') on NVIDIA L4 (sm_89):
  Family A — MoE Routing & Token Dispatch:
    1. moe_topk_sigmoid_bias_router (DeepSeek-V3/Qwen style sigmoid + bias + renorm)
    2. moe_topk_temp_zloss_router   (temp-scaled softmax + top-K + z-loss fused)
    3. moe_topk_group_limited_router (group-limited top-2-per-group -> top-G -> top-K)
    4. moe_shared_gate_combine_res   (fused shared-expert sigmoid gate + top-K combine + residual)
  Family B — Gated DeltaNet (GDN) Recurrence & SSM Ops:
    5. gdn_gated_delta_recurrence    (exact DV-tiled FP32-state chunk recurrence, 0 intermediate HBM)
    6. gdn_decode_step_fused         (T=1 alpha/beta gating + state decay + delta update + read)
    7. gdn_causal_conv1d_silu_l2norm (causal depthwise conv1d k=4 + SiLU + L2 norm)
    8. gdn_gated_rmsnorm_silu        (per-head ssm_norm RMSNorm * SiLU(z))
  Family C — Fused RMSNorm + RoPE:
    9. fused_qk_rmsnorm_rope_interleaved (dual-head norm + interleaved pair RoPE)
   10. fused_qk_rmsnorm_partial_rope     (50% rotary / 50% passthrough hybrid RoPE)
   11. fused_qk_rmsnorm_rope_mt          (multi-head-per-CTA saturation tuning)
   12. fused_rmsnorm_rope_kv_fp8_quant   (RMSNorm + RoPE + FP8 E4M3 per-head KV quant)
  Family D — Quantized GEMV & Fused Attention:
   13. fp8_e4m3_block128_dequant_gemv    (incl. Muse-Glimmer D=6656 & 4096/8192 shapes)
   14. int4_g128_dequant_gemv_asym       (packed uint8 -> int4 asym dequant + dot, D=6656/4096/8192)
   15. flash_swa_gqa_softcap_d128        (Muse-Glimmer style sliding-window + softcap D=128)
   16. flash_gqa_nope_softcap            (Muse-Glimmer global NoPE + softcap=20.0)
   17. flash_decode_gqa_fp8_kv           (fused decode T_q=1 GQA over FP8 E4M3 KV cache)

Strict verification gate per task (workbook #203: the bare `speedup > 1.0`
cut is gone — the matched ABBA speedup must clear an A/A identical-seed
null jitter floor measured from ref-vs-ref races on the same shapes):
  - parity_ok == True (vs FP32-promoted eager ref)
  - n_spills == 0
  - speedup_vs_ref_impl > 1.0 (strictly beats torch.compile(mode='default'))
  - Full standalone @triton.jit source + compile_stats + do_bench + ABBA timings saved.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import winners_curse as wc

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

OUT_DIR = Path(os.environ.get("SF_R6_OUT_DIR", "/content/out_r6"))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_src(obj) -> str:
    return inspect.getsource(getattr(obj, "fn", obj))


def gpu_meta() -> dict:
    p = torch.cuda.get_device_properties(0)
    return {
        "device_name": p.name,
        "sm": f"sm_{p.major}{p.minor}",
        "compute_capability": [p.major, p.minor],
        "total_memory_gib": round(p.total_memory / (1024**3), 2),
        "sm_count": p.multi_processor_count,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "triton_version": triton.__version__,
    }


AA_NULL_REPS = 6  # identical-config ref-vs-ref races for sigma_null
AA_NULL_K = 2.0  # floor = 1 + k * sigma_null


def bench_ms(fn, warmup: int = 15, rep: int = 60) -> float:
    return float(triton.testing.do_bench(fn, warmup=warmup, rep=rep))


def aa_null_floor(fn, seed: int = 0) -> dict:
    """A/A identical-seed null: race `fn` against ITSELF, ABBA, AA_NULL_REPS times.

    The ratios scatter around 1.0 with no real effect; their spread is the
    timing noise this host/shape produces by pure chance, and the promotion
    floor is 1 + k * sigma_null. A candidate only "wins" if its matched ABBA
    speedup beats what ref-vs-ref noise alone produces.
    """
    torch.manual_seed(seed)
    pairs = [abba_ms(fn, fn) for _ in range(AA_NULL_REPS)]
    ratios = wc.aa_jitter_ratios(pairs)
    sigma = wc.sigma_null(ratios)
    return {
        "ratios": [round(r, 6) for r in ratios],
        "sigma_null": round(sigma, 6),
        "floor": round(1.0 + wc.aa_noise_floor(sigma, AA_NULL_K), 6),
        "reps": AA_NULL_REPS,
        "seed": seed,
    }


def abba_ms(fn_ref, fn_opt, warmup: int = 8, reps: int = 21) -> tuple[float, float]:
    def _one(fn):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        return ts

    def _med(xs):
        xs = sorted(xs)
        n = len(xs)
        return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])

    a1 = _one(fn_ref)
    b1 = _one(fn_opt)
    b2 = _one(fn_opt)
    a2 = _one(fn_ref)
    return _med(a1 + a2), _med(b1 + b2)


def compile_stats(compiled) -> dict:
    if compiled is None:
        return {}
    md = getattr(compiled, "metadata", None)
    return {
        "n_regs": getattr(compiled, "n_regs", None),
        "n_spills": getattr(compiled, "n_spills", None),
        "shared": getattr(md, "shared", None),
        "num_warps": getattr(md, "num_warps", None),
        "num_stages": getattr(md, "num_stages", None),
    }


def parity_check(
    out: torch.Tensor, ref: torch.Tensor, atol: float, rtol: float = 1e-2
) -> dict:
    out_f, ref_f = out.float(), ref.float()
    diff = (out_f - ref_f).abs()
    finite = bool(torch.isfinite(out_f).all().item())
    return {
        "ok": finite and bool(torch.allclose(out_f, ref_f, atol=atol, rtol=rtol)),
        "finite": finite,
        "max_abs_err": round(float(diff.max().item()), 6) if finite else None,
        "mean_abs_err": round(float(diff.mean().item()), 6) if finite else None,
        "atol": atol,
        "rtol": rtol,
    }


def safe_compile(fn):
    try:
        torch._dynamo.reset()
        return torch.compile(
            fn, mode="default", dynamic=False
        ), "torch.compile(mode='default')"
    except Exception as err:  # noqa: BLE001
        return fn, f"compile_failed_fallback_eager:{err!r}"


def record_autotuned(
    results: list[dict],
    meta: dict,
    task_id: str,
    family: str,
    op: str,
    shape: dict,
    dtype: str,
    ref_fn,
    candidates: list[tuple[dict, callable, callable]],
    verify_fn,
    baseline_src: str,
    opt_src: str,
) -> None:
    try:
        ref_out = ref_fn()
        torch.cuda.synchronize()
        compiled_ref, ref_mode = safe_compile(ref_fn)
        for _ in range(4):
            _ = compiled_ref()
        torch.cuda.synchronize()
        eager_ms = bench_ms(ref_fn, warmup=8, rep=30)
        ref_ms = bench_ms(compiled_ref, warmup=12, rep=50)

        best = None
        sweep_log = []
        for cfg, run_fn, comp_fn in candidates:
            try:
                out = run_fn()
                torch.cuda.synchronize()
                par = verify_fn(out, ref_out)
                cs = comp_fn() or {}
                spills = cs.get("n_spills")
                ms = bench_ms(run_fn, warmup=8, rep=40)
                sweep_log.append(
                    {
                        "cfg": cfg,
                        "ms": round(ms, 5),
                        "parity_ok": bool(par.get("ok")),
                        "n_spills": spills,
                        "n_regs": cs.get("n_regs"),
                    }
                )
                if par.get("ok") and (spills is None or spills == 0):
                    if best is None or ms < best[0]:
                        best = (ms, cfg, run_fn, par, cs)
            except Exception as err:  # noqa: BLE001
                sweep_log.append({"cfg": cfg, "error": repr(err)})

        if best is None:
            results.append(
                {
                    "schema": "selfforge-rsi3-verified-trace/6",
                    "task_id": task_id,
                    "family": family,
                    "op": op,
                    "shape": shape,
                    "dtype": dtype,
                    "target_arch": meta["sm"],
                    "gpu": meta["device_name"],
                    "verified": False,
                    "error": "no_parity_ok_zero_spill_candidate",
                    "sweep": sweep_log,
                }
            )
            print(f"SKIP {task_id} (no valid 0-spill candidate)", flush=True)
            return

        _, win_cfg, win_run, win_par, win_cs = best
        abba_ref_ms, abba_opt_ms = abba_ms(compiled_ref, win_run)
        opt_ms = bench_ms(win_run, warmup=18, rep=70)
        sp_ref = ref_ms / max(opt_ms, 1e-9)
        sp_abba = abba_ref_ms / max(abba_opt_ms, 1e-9)
        sp_eager = eager_ms / max(opt_ms, 1e-9)
        # Winner's-curse gate (#203): the matched ABBA speedup must clear the
        # A/A null jitter floor measured from ref-vs-ref races, not just 1.0.
        null = aa_null_floor(compiled_ref)
        aa_floor = null["floor"]
        verified = (
            bool(win_par.get("ok"))
            and (win_cs.get("n_spills") == 0)
            and sp_abba > aa_floor
        )
        rec = {
            "schema": "selfforge-rsi3-verified-trace/6",
            "trace_id": hashlib.sha256(
                f"{task_id}:{meta['sm']}:r6".encode()
            ).hexdigest()[:16],
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "task_id": task_id,
            "family": family,
            "op": op,
            "shape": shape,
            "dtype": dtype,
            "target_arch": meta["sm"],
            "gpu": meta["device_name"],
            "ref_impl": ref_mode,
            "winning_config": win_cfg,
            "sweep_count": len(sweep_log),
            "sweep": sweep_log,
            "meta": meta,
            "baseline_code": baseline_src,
            "optimized_code": opt_src,
            "timing": {
                "do_bench_eager_ms": round(eager_ms, 6),
                "do_bench_ref_impl_ms": round(ref_ms, 6),
                "do_bench_opt_ms": round(opt_ms, 6),
                "speedup_vs_ref_impl": round(sp_ref, 4),
                "speedup_vs_eager": round(sp_eager, 4),
                "abba_ref_impl_ms": round(abba_ref_ms, 6),
                "abba_opt_ms": round(abba_opt_ms, 6),
                "abba_speedup_vs_ref_impl": round(sp_abba, 4),
                "aa_null": null,
                "aa_floor_clearance": round(sp_abba - aa_floor, 6),
            },
            "trial_count_n": len(results) + 1,
            "speedup_vs_ref_impl": round(sp_ref, 4),
            "speedup_vs_eager": round(sp_eager, 4),
            "parity": win_par,
            "compile_stats": win_cs,
            "verified": verified,
        }
        results.append(rec)
        print(
            f"{'PASS' if verified else 'MISS'} [{family}] {task_id}: vs_compile={sp_ref:.3f}x "
            f"(abba={sp_abba:.3f}x > aa_floor={aa_floor:.3f}) vs_eager={sp_eager:.3f}x "
            f"regs={win_cs.get('n_regs')} spills={win_cs.get('n_spills')} cfg={win_cfg} "
            f"n={len(results) + 1}",
            flush=True,
        )
    except Exception as err:  # noqa: BLE001
        results.append(
            {
                "schema": "selfforge-rsi3-verified-trace/6",
                "task_id": task_id,
                "family": family,
                "op": op,
                "shape": shape,
                "dtype": dtype,
                "target_arch": meta["sm"],
                "gpu": meta["device_name"],
                "verified": False,
                "error": repr(err),
                "trace": traceback.format_exc()[-900:],
            }
        )
        print(f"ERR  [{family}] {task_id}: {err!r}", flush=True)


# ==============================================================================
# FAMILY A: MoE Routing & Token Dispatch
# ==============================================================================


@triton.jit
def _moe_topk_sigmoid_bias_k(
    LOGITS,
    BIAS,
    WEIGHTS,
    INDICES,
    stride_n,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    ROUTE_SCALE,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E
    x = tl.load(LOGITS + row * stride_n + offs, mask=mask, other=-1e9).to(tl.float32)
    b = tl.load(BIAS + offs, mask=mask, other=0.0).to(tl.float32)
    scores = tl.sigmoid(x)
    sel_scores = tl.where(mask, scores + b, -1e9)
    raw_w = tl.zeros([K], dtype=tl.float32)
    w_sum = 0.0
    k_offs = tl.arange(0, K)
    for k in tl.static_range(K):
        idx = tl.argmax(sel_scores, axis=0)
        sc = tl.sum(tl.where(offs == idx, scores, 0.0), axis=0)
        tl.store(INDICES + row * K + k, idx.to(tl.int32))
        raw_w = tl.where(k_offs == k, sc, raw_w)
        w_sum += sc
        sel_scores = tl.where(offs == idx, -1e9, sel_scores)
    norm_w = (raw_w / tl.maximum(w_sum, 1e-20)) * ROUTE_SCALE
    tl.store(WEIGHTS + row * K + k_offs, norm_w)


def run_moe_sigmoid_bias(results, meta):
    for N, E, K in [
        (256, 64, 4),
        (512, 64, 8),
        (512, 128, 4),
        (1024, 128, 8),
        (1024, 256, 8),
        (2048, 256, 8),
    ]:
        logits = torch.randn(N, E, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(E, device="cuda", dtype=torch.float32) * 0.2
        w_out = torch.empty(N, K, device="cuda", dtype=torch.float32)
        i_out = torch.empty(N, K, device="cuda", dtype=torch.int32)
        rscale = 2.5

        def ref_fn(lg=logits, bi=bias, k_=K, rs=rscale):
            sc = torch.sigmoid(lg.float())
            _, idx = torch.topk(sc + bi[None, :], k_, dim=-1)
            gw = torch.gather(sc, 1, idx)
            gw = (gw / gw.sum(dim=-1, keepdim=True).clamp_min(1e-20)) * rs
            return gw, idx.to(torch.int32)

        be = triton.next_power_of_2(E)
        cands = []
        for nw in [2, 4, 8]:

            def _mk(
                w_=nw,
                n_=N,
                e_=E,
                k_=K,
                b_=be,
                lg=logits,
                bi=bias,
                wo=w_out,
                io=i_out,
                rs=rscale,
            ):
                def run():
                    _moe_topk_sigmoid_bias_k[(n_,)](
                        lg,
                        bi,
                        wo,
                        io,
                        e_,
                        E=e_,
                        K=k_,
                        BLOCK_E=b_,
                        ROUTE_SCALE=rs,
                        num_warps=w_,
                    )
                    return wo, io

                def comp():
                    return compile_stats(
                        _moe_topk_sigmoid_bias_k[(n_,)](
                            lg,
                            bi,
                            wo,
                            io,
                            e_,
                            E=e_,
                            K=k_,
                            BLOCK_E=b_,
                            ROUTE_SCALE=rs,
                            num_warps=w_,
                        )
                    )

                return {"BLOCK_E": b_, "num_warps": w_}, run, comp

            cands.append(_mk())

        def verify_fn(o, r):
            # Tie-free continuous floats: verify weights match closely and index sets match
            pw = parity_check(o[0], r[0], atol=1e-3, rtol=1e-3)
            idx_match = float(
                (o[1].sort(dim=-1).values == r[1].sort(dim=-1).values)
                .float()
                .mean()
                .item()
            )
            return {
                "ok": pw["ok"] and idx_match > 0.999,
                "w_max_err": pw["max_abs_err"],
                "idx_set_match": round(idx_match, 6),
            }

        record_autotuned(
            results,
            meta,
            f"r6_moe_sigmoid_bias_n{N}_e{E}_k{K}",
            "moe_routing",
            "moe_topk_sigmoid_bias_router",
            {"N": N, "E": E, "K": K},
            "bfloat16->fp32",
            ref_fn,
            cands,
            verify_fn,
            get_src(ref_fn),
            get_src(_moe_topk_sigmoid_bias_k),
        )


@triton.jit
def _moe_topk_temp_zloss_k(
    LOGITS,
    WEIGHTS,
    INDICES,
    ZLOSS,
    stride_n,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    INV_TEMP,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E
    x = (
        tl.load(LOGITS + row * stride_n + offs, mask=mask, other=-1e9).to(tl.float32)
        * INV_TEMP
    )
    m = tl.max(x, axis=0)
    ex = tl.where(mask, tl.exp(x - m), 0.0)
    s = tl.sum(ex, axis=0)
    lse = m + tl.log(s)
    tl.store(ZLOSS + row, lse * lse)
    probs = tl.where(mask, ex / s, -1.0)
    work = probs
    raw_w = tl.zeros([K], dtype=tl.float32)
    w_sum = 0.0
    k_offs = tl.arange(0, K)
    for k in tl.static_range(K):
        idx = tl.argmax(work, axis=0)
        p = tl.sum(tl.where(offs == idx, probs, 0.0), axis=0)
        tl.store(INDICES + row * K + k, idx.to(tl.int32))
        raw_w = tl.where(k_offs == k, p, raw_w)
        w_sum += p
        work = tl.where(offs == idx, -1.0, work)
    tl.store(WEIGHTS + row * K + k_offs, raw_w / tl.maximum(w_sum, 1e-20))


def run_moe_temp_zloss(results, meta):
    for N, E, K in [
        (512, 64, 4),
        (1024, 64, 8),
        (1024, 128, 8),
        (2048, 128, 8),
        (1024, 256, 4),
    ]:
        logits = torch.randn(N, E, device="cuda", dtype=torch.bfloat16)
        w_out = torch.empty(N, K, device="cuda", dtype=torch.float32)
        i_out = torch.empty(N, K, device="cuda", dtype=torch.int32)
        z_out = torch.empty(N, device="cuda", dtype=torch.float32)
        inv_t = 1.0 / 0.85

        def ref_fn(lg=logits, k_=K, it=inv_t):
            xf = lg.float() * it
            lse = torch.logsumexp(xf, dim=-1)
            probs = torch.exp(xf - lse[:, None])
            gw, idx = torch.topk(probs, k_, dim=-1)
            gw = gw / gw.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            return gw, idx.to(torch.int32), lse * lse

        be = triton.next_power_of_2(E)
        cands = []
        for nw in [2, 4, 8]:

            def _mk(
                w_=nw,
                n_=N,
                e_=E,
                k_=K,
                b_=be,
                lg=logits,
                wo=w_out,
                io=i_out,
                zo=z_out,
                it=inv_t,
            ):
                def run():
                    _moe_topk_temp_zloss_k[(n_,)](
                        lg,
                        wo,
                        io,
                        zo,
                        e_,
                        E=e_,
                        K=k_,
                        BLOCK_E=b_,
                        INV_TEMP=it,
                        num_warps=w_,
                    )
                    return wo, io, zo

                def comp():
                    return compile_stats(
                        _moe_topk_temp_zloss_k[(n_,)](
                            lg,
                            wo,
                            io,
                            zo,
                            e_,
                            E=e_,
                            K=k_,
                            BLOCK_E=b_,
                            INV_TEMP=it,
                            num_warps=w_,
                        )
                    )

                return {"BLOCK_E": b_, "num_warps": w_}, run, comp

            cands.append(_mk())

        def verify_fn(o, r):
            pw = parity_check(o[0], r[0], atol=1e-3, rtol=1e-3)
            pz = parity_check(o[2], r[2], atol=2e-3, rtol=1e-3)
            idx_match = float(
                (o[1].sort(dim=-1).values == r[1].sort(dim=-1).values)
                .float()
                .mean()
                .item()
            )
            return {
                "ok": pw["ok"] and pz["ok"] and idx_match > 0.999,
                "w_max_err": pw["max_abs_err"],
                "z_max_err": pz["max_abs_err"],
                "idx_set_match": round(idx_match, 6),
            }

        record_autotuned(
            results,
            meta,
            f"r6_moe_temp_zloss_n{N}_e{E}_k{K}",
            "moe_routing",
            "moe_topk_temp_zloss_router",
            {"N": N, "E": E, "K": K, "temp": 0.85},
            "bfloat16->fp32",
            ref_fn,
            cands,
            verify_fn,
            get_src(ref_fn),
            get_src(_moe_topk_temp_zloss_k),
        )


@triton.jit
def _moe_group_limited_k(
    LOGITS,
    WEIGHTS,
    INDICES,
    stride_n,
    E: tl.constexpr,
    G: tl.constexpr,
    EG: tl.constexpr,
    G_SEL: tl.constexpr,
    K: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, E)
    x = tl.load(LOGITS + row * stride_n + offs).to(tl.float32)
    scores = tl.sigmoid(x)
    sc_2d = tl.reshape(scores, [G, EG])
    # Group score = sum of top-2 inside each group
    m1 = tl.max(sc_2d, axis=1)
    idx1 = tl.argmax(sc_2d, axis=1)
    eg_offs = tl.arange(0, EG)
    sc_2d_wo1 = tl.where(eg_offs[None, :] == idx1[:, None], -1.0, sc_2d)
    m2 = tl.max(sc_2d_wo1, axis=1)
    g_scores = m1 + m2

    g_offs = tl.arange(0, G)
    g_mask = tl.zeros([G], dtype=tl.int32)
    gw = g_scores
    for _ in tl.static_range(G_SEL):
        g_idx = tl.argmax(gw, axis=0)
        g_mask = tl.where(g_offs == g_idx, 1, g_mask)
        gw = tl.where(g_offs == g_idx, -1e9, gw)

    e_gid = offs // EG
    in_sel = (
        tl.sum(tl.where(e_gid[:, None] == g_offs[None, :], g_mask[None, :], 0), axis=1)
        > 0
    )
    work = tl.where(in_sel, scores, -1.0)
    raw_w = tl.zeros([K], dtype=tl.float32)
    w_sum = 0.0
    k_offs = tl.arange(0, K)
    for k in tl.static_range(K):
        idx = tl.argmax(work, axis=0)
        sc = tl.sum(tl.where(offs == idx, scores, 0.0), axis=0)
        tl.store(INDICES + row * K + k, idx.to(tl.int32))
        raw_w = tl.where(k_offs == k, sc, raw_w)
        w_sum += sc
        work = tl.where(offs == idx, -1.0, work)
    tl.store(WEIGHTS + row * K + k_offs, raw_w / tl.maximum(w_sum, 1e-20))


def run_moe_group_limited(results, meta):
    for N, E, G, G_SEL, K in [
        (512, 128, 8, 4, 8),
        (1024, 128, 8, 4, 8),
        (512, 256, 8, 4, 8),
        (1024, 256, 8, 4, 8),
    ]:
        logits = torch.randn(N, E, device="cuda", dtype=torch.bfloat16)
        w_out = torch.empty(N, K, device="cuda", dtype=torch.float32)
        i_out = torch.empty(N, K, device="cuda", dtype=torch.int32)
        eg = E // G

        def ref_fn(lg=logits, g_=G, eg_=eg, gs=G_SEL, k_=K):
            sc = torch.sigmoid(lg.float())
            g_top2 = torch.topk(sc.view(lg.shape[0], g_, eg_), 2, dim=-1).values.sum(
                dim=-1
            )
            g_idx = torch.topk(g_top2, gs, dim=-1).indices
            g_mask = torch.zeros_like(g_top2, dtype=torch.bool).scatter_(1, g_idx, True)
            e_mask = g_mask.unsqueeze(-1).expand(-1, -1, eg_).reshape(lg.shape[0], -1)
            masked = sc.masked_fill(~e_mask, -1.0)
            _, idx = torch.topk(masked, k_, dim=-1)
            gw = torch.gather(sc, 1, idx)
            return gw / gw.sum(dim=-1, keepdim=True).clamp_min(1e-20), idx.to(
                torch.int32
            )

        cands = []
        for nw in [2, 4, 8]:

            def _mk(
                w_=nw,
                n_=N,
                e_=E,
                g_=G,
                eg_=eg,
                gs=G_SEL,
                k_=K,
                lg=logits,
                wo=w_out,
                io=i_out,
            ):
                def run():
                    _moe_group_limited_k[(n_,)](
                        lg, wo, io, e_, E=e_, G=g_, EG=eg_, G_SEL=gs, K=k_, num_warps=w_
                    )
                    return wo, io

                def comp():
                    return compile_stats(
                        _moe_group_limited_k[(n_,)](
                            lg,
                            wo,
                            io,
                            e_,
                            E=e_,
                            G=g_,
                            EG=eg_,
                            G_SEL=gs,
                            K=k_,
                            num_warps=w_,
                        )
                    )

                return {"num_warps": w_}, run, comp

            cands.append(_mk())

        def verify_fn(o, r):
            pw = parity_check(o[0], r[0], atol=1e-3, rtol=1e-3)
            idx_match = float(
                (o[1].sort(dim=-1).values == r[1].sort(dim=-1).values)
                .float()
                .mean()
                .item()
            )
            return {
                "ok": pw["ok"] and idx_match > 0.999,
                "w_max_err": pw["max_abs_err"],
                "idx_set_match": round(idx_match, 6),
            }

        record_autotuned(
            results,
            meta,
            f"r6_moe_group_limited_n{N}_e{E}_g{G}_k{K}",
            "moe_routing",
            "moe_topk_group_limited_router",
            {"N": N, "E": E, "G": G, "G_SEL": G_SEL, "K": K},
            "bfloat16->fp32",
            ref_fn,
            cands,
            verify_fn,
            get_src(ref_fn),
            get_src(_moe_group_limited_k),
        )


@triton.jit
def _moe_shared_gate_combine_res_k(
    EXPERT_OUT,
    WEIGHTS,
    SHARED_OUT,
    GATE_LOGIT,
    RES,
    OUT,
    M,
    K: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    dm = offs_d < D
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    w_base = WEIGHTS + pid_m * K
    e_base = EXPERT_OUT + pid_m * K * D
    for k in tl.static_range(K):
        wk = tl.load(w_base + k).to(tl.float32)
        ek = tl.load(
            e_base + k * D + offs_d, mask=dm, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        acc += wk * ek
    gl = tl.load(GATE_LOGIT + pid_m).to(tl.float32)
    sg = tl.sigmoid(gl)
    sh = tl.load(SHARED_OUT + pid_m * D + offs_d, mask=dm, other=0.0).to(tl.float32)
    res = tl.load(RES + pid_m * D + offs_d, mask=dm, other=0.0).to(tl.float32)
    y = acc + sg * sh + res
    tl.store(OUT + pid_m * D + offs_d, y.to(OUT.dtype.element_ty), mask=dm)


def run_moe_shared_combine(results, meta):
    for M, K, D in [(512, 4, 2048), (1024, 8, 2048), (512, 8, 4096), (1024, 4, 4096)]:
        e_out = torch.randn(M, K, D, device="cuda", dtype=torch.bfloat16)
        w = torch.softmax(torch.randn(M, K, device="cuda", dtype=torch.float32), dim=-1)
        sh = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
        gl = torch.randn(M, device="cuda", dtype=torch.bfloat16)
        res = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(M, D, device="cuda", dtype=torch.bfloat16)

        def ref_fn(eo=e_out, ww=w, s_=sh, g_=gl, r_=res):
            comb = (eo.float() * ww[:, :, None]).sum(dim=1)
            return (
                comb + torch.sigmoid(g_.float())[:, None] * s_.float() + r_.float()
            ).to(torch.bfloat16)

        cands = []
        for bd, nw in [(256, 4), (512, 4), (512, 8), (1024, 8)]:

            def _mk(
                b=bd,
                w_=nw,
                m_=M,
                k_=K,
                d_=D,
                eo=e_out,
                ww=w,
                s_=sh,
                g_=gl,
                r_=res,
                o_=out,
            ):
                def run():
                    _moe_shared_gate_combine_res_k[(m_, triton.cdiv(d_, b))](
                        eo, ww, s_, g_, r_, o_, m_, K=k_, D=d_, BLOCK_D=b, num_warps=w_
                    )
                    return o_

                def comp():
                    return compile_stats(
                        _moe_shared_gate_combine_res_k[(m_, triton.cdiv(d_, b))](
                            eo,
                            ww,
                            s_,
                            g_,
                            r_,
                            o_,
                            m_,
                            K=k_,
                            D=d_,
                            BLOCK_D=b,
                            num_warps=w_,
                        )
                    )

                return {"BLOCK_D": b, "num_warps": w_}, run, comp

            cands.append(_mk())

        record_autotuned(
            results,
            meta,
            f"r6_moe_shared_combine_m{M}_k{K}_d{D}",
            "moe_routing",
            "moe_shared_gate_combine_res",
            {"M": M, "K": K, "D": D},
            "bfloat16",
            ref_fn,
            cands,
            lambda o, r: parity_check(o, r, atol=0.05, rtol=0.03),
            get_src(ref_fn),
            get_src(_moe_shared_gate_combine_res_k),
        )


# ==============================================================================
# FAMILY B: Gated DeltaNet (GDN) Recurrence & SSM Ops
# ==============================================================================


@triton.jit
def _gdn_recurrence_dv_tiled_k(
    Q,
    K,
    V,
    G,
    BETA,
    OUT,
    B,
    H,
    T,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    stride_qb,
    stride_qh,
    stride_qt,
    stride_kb,
    stride_kh,
    stride_kt,
    stride_vb,
    stride_vh,
    stride_vt,
    stride_gb,
    stride_gh,
    stride_ob,
    stride_oh,
    stride_ot,
):
    pid_bh = tl.program_id(0)
    pid_dv = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    offs_dk = tl.arange(0, DK)
    offs_dv = pid_dv * BLOCK_DV + tl.arange(0, BLOCK_DV)
    dm = offs_dv < DV

    state = tl.zeros([DK, BLOCK_DV], dtype=tl.float32)
    q_base = Q + b * stride_qb + h * stride_qh
    k_base = K + b * stride_kb + h * stride_kh
    v_base = V + b * stride_vb + h * stride_vh
    g_base = G + b * stride_gb + h * stride_gh
    bt_base = BETA + b * stride_gb + h * stride_gh
    o_base = OUT + b * stride_ob + h * stride_oh

    for t in range(T):
        qt = tl.load(q_base + t * stride_qt + offs_dk).to(tl.float32)
        kt = tl.load(k_base + t * stride_kt + offs_dk).to(tl.float32)
        vt = tl.load(v_base + t * stride_vt + offs_dv, mask=dm, other=0.0).to(
            tl.float32
        )
        gt = tl.exp(tl.load(g_base + t).to(tl.float32))
        bt = tl.load(bt_base + t).to(tl.float32)

        state = state * gt
        v_pred = tl.sum(state * kt[:, None], axis=0)
        delta = bt * (vt - v_pred)
        state = state + kt[:, None] * delta[None, :]
        ot = tl.sum(state * qt[:, None], axis=0)
        tl.store(o_base + t * stride_ot + offs_dv, ot.to(OUT.dtype.element_ty), mask=dm)


def run_gdn_recurrence(results, meta):
    for B, H, T, D in [
        (2, 8, 32, 32),
        (2, 8, 64, 32),
        (4, 8, 64, 32),
        (1, 16, 64, 64),
        (2, 8, 64, 64),
        (2, 16, 128, 32),
        (4, 16, 64, 64),
    ]:
        q = F.normalize(
            torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16).float(), dim=-1
        ).to(torch.bfloat16)
        k = F.normalize(
            torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16).float(), dim=-1
        ).to(torch.bfloat16)
        v = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16)
        g = -F.softplus(torch.randn(B, H, T, device="cuda", dtype=torch.float32)) * 0.25
        beta = torch.sigmoid(torch.randn(B, H, T, device="cuda", dtype=torch.float32))
        out = torch.empty_like(v)

        def ref_fn(q_=q, k_=k, v_=v, g_=g, b_=beta, t_len=T, d_=D):
            qf, kf, vf = q_.float(), k_.float(), v_.float()
            s = torch.zeros(
                q_.shape[0], q_.shape[1], d_, d_, device=q_.device, dtype=torch.float32
            )
            outs = []
            for t in range(t_len):
                gt = torch.exp(g_[:, :, t])[:, :, None, None]
                bt = b_[:, :, t][:, :, None]
                kt = kf[:, :, t, :]
                vt = vf[:, :, t, :]
                qt = qf[:, :, t, :]
                s = s * gt
                v_pred = (s * kt.unsqueeze(-1)).sum(dim=-2)
                delta = bt * (vt - v_pred)
                s = s + kt.unsqueeze(-1) * delta.unsqueeze(-2)
                outs.append((s * qt.unsqueeze(-1)).sum(dim=-2))
            return torch.stack(outs, dim=2).to(torch.bfloat16)

        tile_cfgs = (
            [(16, 2), (16, 4), (32, 4), (32, 8)] if D == 64 else [(16, 2), (32, 4)]
        )
        cands = []
        for bdv, nw in tile_cfgs:

            def _mk(
                bd=bdv,
                w_=nw,
                b_=B,
                h_=H,
                t_=T,
                d_=D,
                q_=q,
                k_=k,
                v_=v,
                g_=g,
                bt=beta,
                o_=out,
            ):
                def run():
                    _gdn_recurrence_dv_tiled_k[(b_ * h_, triton.cdiv(d_, bd))](
                        q_,
                        k_,
                        v_,
                        g_,
                        bt,
                        o_,
                        b_,
                        h_,
                        t_,
                        DK=d_,
                        DV=d_,
                        BLOCK_DV=bd,
                        stride_qb=q_.stride(0),
                        stride_qh=q_.stride(1),
                        stride_qt=q_.stride(2),
                        stride_kb=k_.stride(0),
                        stride_kh=k_.stride(1),
                        stride_kt=k_.stride(2),
                        stride_vb=v_.stride(0),
                        stride_vh=v_.stride(1),
                        stride_vt=v_.stride(2),
                        stride_gb=g_.stride(0),
                        stride_gh=g_.stride(1),
                        stride_ob=o_.stride(0),
                        stride_oh=o_.stride(1),
                        stride_ot=o_.stride(2),
                        num_warps=w_,
                    )
                    return o_

                def comp():
                    return compile_stats(
                        _gdn_recurrence_dv_tiled_k[(b_ * h_, triton.cdiv(d_, bd))](
                            q_,
                            k_,
                            v_,
                            g_,
                            bt,
                            o_,
                            b_,
                            h_,
                            t_,
                            DK=d_,
                            DV=d_,
                            BLOCK_DV=bd,
                            stride_qb=q_.stride(0),
                            stride_qh=q_.stride(1),
                            stride_qt=q_.stride(2),
                            stride_kb=k_.stride(0),
                            stride_kh=k_.stride(1),
                            stride_kt=k_.stride(2),
                            stride_vb=v_.stride(0),
                            stride_vh=v_.stride(1),
                            stride_vt=v_.stride(2),
                            stride_gb=g_.stride(0),
                            stride_gh=g_.stride(1),
                            stride_ob=o_.stride(0),
                            stride_oh=o_.stride(1),
                            stride_ot=o_.stride(2),
                            num_warps=w_,
                        )
                    )

                return {"BLOCK_DV": bd, "num_warps": w_}, run, comp

            cands.append(_mk())

        record_autotuned(
            results,
            meta,
            f"r6_gdn_recurrence_b{B}_h{H}_t{T}_d{D}",
            "gdn_recurrence",
            "gdn_gated_delta_recurrence",
            {"B": B, "H": H, "T": T, "D": D},
            "bfloat16/fp32_state",
            ref_fn,
            cands,
            lambda o, r: parity_check(o, r, atol=0.04, rtol=0.03),
            get_src(ref_fn),
            get_src(_gdn_recurrence_dv_tiled_k),
        )


@triton.jit
def _gdn_decode_step_fused_k(
    Q,
    K,
    V,
    A_RAW,
    B_RAW,
    A_LOG,
    DT_BIAS,
    STATE_IN,
    STATE_OUT,
    OUT,
    H,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_dv = tl.program_id(1)
    h = pid_bh % H
    offs_dk = tl.arange(0, DK)
    offs_dv = pid_dv * BLOCK_DV + tl.arange(0, BLOCK_DV)
    dm = offs_dv < DV

    a_val = tl.load(A_RAW + pid_bh).to(tl.float32) + tl.load(DT_BIAS + h).to(tl.float32)
    # softplus(a_val)
    sp = tl.where(a_val > 20.0, a_val, tl.log(1.0 + tl.exp(a_val)))
    a_log = tl.load(A_LOG + h).to(tl.float32)
    decay = tl.exp(-tl.exp(a_log) * sp)
    beta = tl.sigmoid(tl.load(B_RAW + pid_bh).to(tl.float32))

    qt = tl.load(Q + pid_bh * DK + offs_dk).to(tl.float32)
    kt = tl.load(K + pid_bh * DK + offs_dk).to(tl.float32)
    vt = tl.load(V + pid_bh * DV + offs_dv, mask=dm, other=0.0).to(tl.float32)

    s_offs = pid_bh * DK * DV + offs_dk[:, None] * DV + offs_dv[None, :]
    s = tl.load(STATE_IN + s_offs, mask=dm[None, :], other=0.0).to(tl.float32)
    s = s * decay
    v_pred = tl.sum(s * kt[:, None], axis=0)
    delta = beta * (vt - v_pred)
    s = s + kt[:, None] * delta[None, :]
    ot = tl.sum(s * qt[:, None], axis=0)

    tl.store(STATE_OUT + s_offs, s.to(STATE_OUT.dtype.element_ty), mask=dm[None, :])
    tl.store(OUT + pid_bh * DV + offs_dv, ot.to(OUT.dtype.element_ty), mask=dm)


def run_gdn_decode_step(results, meta):
    for B, H, D in [(1, 16, 64), (4, 16, 64), (8, 32, 64), (16, 16, 64), (4, 32, 128)]:
        q = F.normalize(
            torch.randn(B, H, D, device="cuda", dtype=torch.bfloat16).float(), dim=-1
        ).to(torch.bfloat16)
        k = F.normalize(
            torch.randn(B, H, D, device="cuda", dtype=torch.bfloat16).float(), dim=-1
        ).to(torch.bfloat16)
        v = torch.randn(B, H, D, device="cuda", dtype=torch.bfloat16)
        a_raw = torch.randn(B, H, device="cuda", dtype=torch.bfloat16)
        b_raw = torch.randn(B, H, device="cuda", dtype=torch.bfloat16)
        a_log = torch.randn(H, device="cuda", dtype=torch.float32) * 0.5 - 1.0
        dt_bias = torch.randn(H, device="cuda", dtype=torch.float32) * 0.2
        st_in = torch.randn(B, H, D, D, device="cuda", dtype=torch.float32) * 0.1
        st_out = torch.empty_like(st_in)
        out = torch.empty_like(v)

        def ref_fn(
            q_=q, k_=k, v_=v, ar=a_raw, br=b_raw, al=a_log, dtb=dt_bias, si=st_in
        ):
            decay = torch.exp(
                -torch.exp(al)[None, :] * F.softplus(ar.float() + dtb[None, :])
            )
            beta = torch.sigmoid(br.float())
            s = si * decay[:, :, None, None]
            kf, qf, vf = k_.float(), q_.float(), v_.float()
            v_pred = (s * kf.unsqueeze(-1)).sum(dim=-2)
            delta = beta[:, :, None] * (vf - v_pred)
            s_new = s + kf.unsqueeze(-1) * delta.unsqueeze(-2)
            o = (s_new * qf.unsqueeze(-1)).sum(dim=-2).to(torch.bfloat16)
            return s_new, o

        tile_cfgs = [(8, 2), (16, 4)] if D == 128 else [(16, 2), (16, 4), (32, 4)]
        cands = []
        for bdv, nw in tile_cfgs:

            def _mk(
                bd=bdv,
                w_=nw,
                b_=B,
                h_=H,
                d_=D,
                q_=q,
                k_=k,
                v_=v,
                ar=a_raw,
                br=b_raw,
                al=a_log,
                dtb=dt_bias,
                si=st_in,
                so=st_out,
                o_=out,
            ):
                def run():
                    _gdn_decode_step_fused_k[(b_ * h_, triton.cdiv(d_, bd))](
                        q_,
                        k_,
                        v_,
                        ar,
                        br,
                        al,
                        dtb,
                        si,
                        so,
                        o_,
                        h_,
                        DK=d_,
                        DV=d_,
                        BLOCK_DV=bd,
                        num_warps=w_,
                    )
                    return so, o_

                def comp():
                    return compile_stats(
                        _gdn_decode_step_fused_k[(b_ * h_, triton.cdiv(d_, bd))](
                            q_,
                            k_,
                            v_,
                            ar,
                            br,
                            al,
                            dtb,
                            si,
                            so,
                            o_,
                            h_,
                            DK=d_,
                            DV=d_,
                            BLOCK_DV=bd,
                            num_warps=w_,
                        )
                    )

                return {"BLOCK_DV": bd, "num_warps": w_}, run, comp

            cands.append(_mk())

        def verify_fn(o, r):
            ps = parity_check(o[0], r[0], atol=1e-4, rtol=1e-3)
            po = parity_check(o[1], r[1], atol=0.04, rtol=0.03)
            return {
                "ok": ps["ok"] and po["ok"],
                "s_max_err": ps["max_abs_err"],
                "o_max_err": po["max_abs_err"],
            }

        record_autotuned(
            results,
            meta,
            f"r6_gdn_decode_step_b{B}_h{H}_d{D}",
            "gdn_recurrence",
            "gdn_decode_step_fused",
            {"B": B, "H": H, "D": D},
            "bfloat16/fp32_state",
            ref_fn,
            cands,
            verify_fn,
            get_src(ref_fn),
            get_src(_gdn_decode_step_fused_k),
        )


@triton.jit
def _gdn_conv1d_silu_k(
    X,
    W,
    OUT,
    B,
    T,
    C,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_c = tl.program_id(2)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cm = c < C
    tm = t < T
    w0 = tl.load(W + c * 4 + 0, mask=cm, other=0.0).to(tl.float32)
    w1 = tl.load(W + c * 4 + 1, mask=cm, other=0.0).to(tl.float32)
    w2 = tl.load(W + c * 4 + 2, mask=cm, other=0.0).to(tl.float32)
    w3 = tl.load(W + c * 4 + 3, mask=cm, other=0.0).to(tl.float32)
    base = pid_b * T * C
    x0 = tl.load(
        X + base + (t - 3)[:, None] * C + c[None, :],
        mask=((t >= 3) & tm)[:, None] & cm[None, :],
        other=0.0,
    ).to(tl.float32)
    x1 = tl.load(
        X + base + (t - 2)[:, None] * C + c[None, :],
        mask=((t >= 2) & tm)[:, None] & cm[None, :],
        other=0.0,
    ).to(tl.float32)
    x2 = tl.load(
        X + base + (t - 1)[:, None] * C + c[None, :],
        mask=((t >= 1) & tm)[:, None] & cm[None, :],
        other=0.0,
    ).to(tl.float32)
    x3 = tl.load(
        X + base + t[:, None] * C + c[None, :],
        mask=tm[:, None] & cm[None, :],
        other=0.0,
    ).to(tl.float32)
    y = x0 * w0[None, :] + x1 * w1[None, :] + x2 * w2[None, :] + x3 * w3[None, :]
    y = y * tl.sigmoid(y)
    tl.store(
        OUT + base + t[:, None] * C + c[None, :],
        y.to(OUT.dtype.element_ty),
        mask=tm[:, None] & cm[None, :],
    )


def run_gdn_conv1d_silu(results, meta):
    for B, T, C in [(2, 512, 2048), (4, 512, 2048), (2, 1024, 2048), (2, 512, 4096)]:
        x = torch.randn(B, T, C, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(C, 4, device="cuda", dtype=torch.bfloat16)
        out = torch.empty_like(x)

        def ref_fn(x_=x, w_=w):
            xt = x_.transpose(1, 2).float()
            wt = w_.unsqueeze(1).float()
            y = F.conv1d(F.pad(xt, (3, 0)), wt, groups=x_.shape[2])
            return F.silu(y).transpose(1, 2).to(torch.bfloat16)

        cands = []
        for bt, bc, nw in [(8, 64, 4), (16, 64, 4), (16, 128, 8), (8, 128, 4)]:

            def _mk(bt_=bt, bc_=bc, nw_=nw, b_=B, t_=T, c_=C, x_=x, w_=w, o_=out):
                grid = (b_, triton.cdiv(t_, bt_), triton.cdiv(c_, bc_))

                def run():
                    _gdn_conv1d_silu_k[grid](
                        x_, w_, o_, b_, t_, c_, BLOCK_T=bt_, BLOCK_C=bc_, num_warps=nw_
                    )
                    return o_

                def comp():
                    return compile_stats(
                        _gdn_conv1d_silu_k[grid](
                            x_,
                            w_,
                            o_,
                            b_,
                            t_,
                            c_,
                            BLOCK_T=bt_,
                            BLOCK_C=bc_,
                            num_warps=nw_,
                        )
                    )

                return {"BLOCK_T": bt_, "BLOCK_C": bc_, "num_warps": nw_}, run, comp

            cands.append(_mk())

        record_autotuned(
            results,
            meta,
            f"r6_gdn_conv1d_silu_b{B}_t{T}_c{C}",
            "gdn_recurrence",
            "gdn_causal_conv1d_silu",
            {"B": B, "T": T, "C": C, "k": 4},
            "bfloat16",
            ref_fn,
            cands,
            lambda o, r: parity_check(o, r, atol=0.05, rtol=0.03),
            get_src(ref_fn),
            get_src(_gdn_conv1d_silu_k),
        )


@triton.jit
def _gdn_gated_rmsnorm_silu_k(X, Z, W, OUT, N_ROWS, D: tl.constexpr, EPS):
    row = tl.program_id(0)
    cols = tl.arange(0, D)
    x = tl.load(X + row * D + cols).to(tl.float32)
    z = tl.load(Z + row * D + cols).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
    y = (x * inv * w) * (z * tl.sigmoid(z))
    tl.store(OUT + row * D + cols, y.to(OUT.dtype.element_ty))


def run_gdn_gated_rmsnorm(results, meta):
    for M, H, D in [(512, 16, 128), (1024, 16, 128), (1024, 32, 128), (2048, 16, 128)]:
        rows = M * H
        x = torch.randn(rows, D, device="cuda", dtype=torch.bfloat16)
        z = torch.randn(rows, D, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(D, device="cuda", dtype=torch.bfloat16)
        out = torch.empty_like(x)
        eps = 1e-6

        def ref_fn(x_=x, z_=z, w_=w, e=eps):
            xf = x_.float()
            xn = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + e) * w.float()
            return (xn * F.silu(z_.float())).to(torch.bfloat16)

        cands = []
        for nw in [1, 2, 4]:

            def _mk(w_=nw, r_=rows, d_=D, x_=x, z_=z, ww=w, o_=out, e=eps):
                def run():
                    _gdn_gated_rmsnorm_silu_k[(r_,)](
                        x_, z_, ww, o_, r_, D=d_, EPS=e, num_warps=w_
                    )
                    return o_

                def comp():
                    return compile_stats(
                        _gdn_gated_rmsnorm_silu_k[(r_,)](
                            x_, z_, ww, o_, r_, D=d_, EPS=e, num_warps=w_
                        )
                    )

                return {"num_warps": w_}, run, comp

            cands.append(_mk())

        record_autotuned(
            results,
            meta,
            f"r6_gdn_gated_rmsnorm_m{M}_h{H}_d{D}",
            "gdn_recurrence",
            "gdn_gated_rmsnorm_silu",
            {"M": M, "H": H, "D": D},
            "bfloat16",
            ref_fn,
            cands,
            lambda o, r: parity_check(o, r, atol=0.04, rtol=0.03),
            get_src(ref_fn),
            get_src(_gdn_gated_rmsnorm_silu_k),
        )


# ==============================================================================
# FAMILY C: Fused RMSNorm + RoPE (Interleaved, Partial, Multi-Head, FP8 KV)
# ==============================================================================


@triton.jit
def _qk_rmsnorm_rope_interleaved_k(
    Q,
    K,
    QW,
    KW,
    COS,
    SIN,
    Q_OUT,
    K_OUT,
    N_TOK,
    H_Q,
    H_K,
    D: tl.constexpr,
    HALF: tl.constexpr,
    EPS,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs = tl.arange(0, HALF)
    c = tl.load(COS + pid_t * HALF + offs).to(tl.float32)
    s = tl.load(SIN + pid_t * HALF + offs).to(tl.float32)
    if pid_h < H_Q:
        qb = Q + (pid_t * H_Q + pid_h) * D
        q_e = tl.load(qb + offs * 2).to(tl.float32)
        q_o = tl.load(qb + offs * 2 + 1).to(tl.float32)
        we = tl.load(QW + offs * 2).to(tl.float32)
        wo = tl.load(QW + offs * 2 + 1).to(tl.float32)
        inv = tl.rsqrt((tl.sum(q_e * q_e + q_o * q_o, axis=0) / D) + EPS)
        q_e = q_e * inv * we
        q_o = q_o * inv * wo
        ob = Q_OUT + (pid_t * H_Q + pid_h) * D
        tl.store(ob + offs * 2, (q_e * c - q_o * s).to(Q_OUT.dtype.element_ty))
        tl.store(ob + offs * 2 + 1, (q_e * s + q_o * c).to(Q_OUT.dtype.element_ty))
    else:
        kh = pid_h - H_Q
        kb = K + (pid_t * H_K + kh) * D
        k_e = tl.load(kb + offs * 2).to(tl.float32)
        k_o = tl.load(kb + offs * 2 + 1).to(tl.float32)
        we = tl.load(KW + offs * 2).to(tl.float32)
        wo = tl.load(KW + offs * 2 + 1).to(tl.float32)
        inv = tl.rsqrt((tl.sum(k_e * k_e + k_o * k_o, axis=0) / D) + EPS)
        k_e = k_e * inv * we
        k_o = k_o * inv * wo
        ob = K_OUT + (pid_t * H_K + kh) * D
        tl.store(ob + offs * 2, (k_e * c - k_o * s).to(K_OUT.dtype.element_ty))
        tl.store(ob + offs * 2 + 1, (k_e * s + k_o * c).to(K_OUT.dtype.element_ty))


def run_qk_rmsnorm_rope_interleaved(results, meta):
    for N_TOK, HQ, HK, D in [
        (512, 16, 4, 128),
        (1024, 32, 8, 128),
        (2048, 16, 4, 128),
        (1024, 16, 4, 256),
    ]:
        q = torch.randn(N_TOK, HQ, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(N_TOK, HK, D, device="cuda", dtype=torch.bfloat16)
        qw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
        kw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
        cos = torch.randn(N_TOK, D // 2, device="cuda", dtype=torch.bfloat16)
        sin = torch.randn(N_TOK, D // 2, device="cuda", dtype=torch.bfloat16)
        qo = torch.empty_like(q)
        ko = torch.empty_like(k)
        eps = 1e-6

        def ref_fn(q_=q, k_=k, qw_=qw, kw_=kw, c_=cos, s_=sin, e=eps):
            qf = q_.float()
            qn = qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + e) * qw_.float()
            kf = k_.float()
            kn = kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + e) * kw_.float()
            cs, sn = c_[:, None, :].float(), s_[:, None, :].float()
            qe, qod = qn[..., 0::2], qn[..., 1::2]
            ke, kod = kn[..., 0::2], kn[..., 1::2]
            qo_ = (
                torch.stack([qe * cs - qod * sn, qe * sn + qod * cs], dim=-1)
                .flatten(-2)
                .to(torch.bfloat16)
            )
            ko_ = (
                torch.stack([ke * cs - kod * sn, ke * sn + kod * cs], dim=-1)
                .flatten(-2)
                .to(torch.bfloat16)
            )
            return qo_, ko_

        cands = []
        for nw in [1, 2, 4, 8]:

            def _mk(
                w_=nw,
                nt=N_TOK,
                hq=HQ,
                hk=HK,
                d_=D,
                q_=q,
                k_=k,
                qw_=qw,
                kw_=kw,
                c_=cos,
                s_=sin,
                qout=qo,
                kout=ko,
                e=eps,
            ):
                def run():
                    _qk_rmsnorm_rope_interleaved_k[(nt, hq + hk)](
                        q_,
                        k_,
                        qw_,
                        kw_,
                        c_,
                        s_,
                        qout,
                        kout,
                        nt,
                        hq,
                        hk,
                        D=d_,
                        HALF=d_ // 2,
                        EPS=e,
                        num_warps=w_,
                    )
                    return qout, kout

                def comp():
                    return compile_stats(
                        _qk_rmsnorm_rope_interleaved_k[(nt, hq + hk)](
                            q_,
                            k_,
                            qw_,
                            kw_,
                            c_,
                            s_,
                            qout,
                            kout,
                            nt,
                            hq,
                            hk,
                            D=d_,
                            HALF=d_ // 2,
                            EPS=e,
                            num_warps=w_,
                        )
                    )

                return {"num_warps": w_}, run, comp

            cands.append(_mk())

        def verify_fn(o, r):
            pq = parity_check(o[0], r[0], atol=0.04, rtol=0.03)
            pk = parity_check(o[1], r[1], atol=0.04, rtol=0.03)
            return {
                "ok": pq["ok"] and pk["ok"],
                "q_max_err": pq["max_abs_err"],
                "k_max_err": pk["max_abs_err"],
            }

        record_autotuned(
            results,
            meta,
            f"r6_qk_rmsnorm_rope_interleaved_t{N_TOK}_hq{HQ}_hk{HK}_d{D}",
            "rmsnorm_rope",
            "fused_qk_rmsnorm_rope_interleaved",
            {"N_TOK": N_TOK, "HQ": HQ, "HK": HK, "D": D},
            "bfloat16",
            ref_fn,
            cands,
            verify_fn,
            get_src(ref_fn),
            get_src(_qk_rmsnorm_rope_interleaved_k),
        )


@triton.jit
def _qk_rmsnorm_partial_rope_k(
    Q,
    K,
    QW,
    KW,
    COS,
    SIN,
    Q_OUT,
    K_OUT,
    N_TOK,
    H_Q,
    H_K,
    D: tl.constexpr,
    ROT: tl.constexpr,
    HALF_ROT: tl.constexpr,
    PASS_D: tl.constexpr,
    EPS,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    r_offs = tl.arange(0, HALF_ROT)
    p_offs = tl.arange(0, PASS_D)
    c = tl.load(COS + pid_t * HALF_ROT + r_offs).to(tl.float32)
    s = tl.load(SIN + pid_t * HALF_ROT + r_offs).to(tl.float32)
    if pid_h < H_Q:
        qb = Q + (pid_t * H_Q + pid_h) * D
        q0 = tl.load(qb + r_offs).to(tl.float32)
        q1 = tl.load(qb + HALF_ROT + r_offs).to(tl.float32)
        qp = tl.load(qb + ROT + p_offs).to(tl.float32)
        w0 = tl.load(QW + r_offs).to(tl.float32)
        w1 = tl.load(QW + HALF_ROT + r_offs).to(tl.float32)
        wp = tl.load(QW + ROT + p_offs).to(tl.float32)
        ss = tl.sum(q0 * q0 + q1 * q1, axis=0) + tl.sum(qp * qp, axis=0)
        inv = tl.rsqrt((ss / D) + EPS)
        q0 = q0 * inv * w0
        q1 = q1 * inv * w1
        qp = qp * inv * wp
        ob = Q_OUT + (pid_t * H_Q + pid_h) * D
        tl.store(ob + r_offs, (q0 * c - q1 * s).to(Q_OUT.dtype.element_ty))
        tl.store(ob + HALF_ROT + r_offs, (q0 * s + q1 * c).to(Q_OUT.dtype.element_ty))
        tl.store(ob + ROT + p_offs, qp.to(Q_OUT.dtype.element_ty))
    else:
        kh = pid_h - H_Q
        kb = K + (pid_t * H_K + kh) * D
        k0 = tl.load(kb + r_offs).to(tl.float32)
        k1 = tl.load(kb + HALF_ROT + r_offs).to(tl.float32)
        kp = tl.load(kb + ROT + p_offs).to(tl.float32)
        w0 = tl.load(KW + r_offs).to(tl.float32)
        w1 = tl.load(KW + HALF_ROT + r_offs).to(tl.float32)
        wp = tl.load(KW + ROT + p_offs).to(tl.float32)
        ss = tl.sum(k0 * k0 + k1 * k1, axis=0) + tl.sum(kp * kp, axis=0)
        inv = tl.rsqrt((ss / D) + EPS)
        k0 = k0 * inv * w0
        k1 = k1 * inv * w1
        kp = kp * inv * wp
        ob = K_OUT + (pid_t * H_K + kh) * D
        tl.store(ob + r_offs, (k0 * c - k1 * s).to(K_OUT.dtype.element_ty))
        tl.store(ob + HALF_ROT + r_offs, (k0 * s + k1 * c).to(K_OUT.dtype.element_ty))
        tl.store(ob + ROT + p_offs, kp.to(K_OUT.dtype.element_ty))


def run_qk_rmsnorm_partial_rope(results, meta):
    for N_TOK, HQ, HK, D in [
        (512, 16, 4, 128),
        (1024, 32, 8, 128),
        (2048, 32, 8, 128),
        (1024, 16, 4, 256),
    ]:
        rot = D // 2
        q = torch.randn(N_TOK, HQ, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(N_TOK, HK, D, device="cuda", dtype=torch.bfloat16)
        qw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
        kw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
        cos = torch.randn(N_TOK, rot // 2, device="cuda", dtype=torch.bfloat16)
        sin = torch.randn(N_TOK, rot // 2, device="cuda", dtype=torch.bfloat16)
        qo = torch.empty_like(q)
        ko = torch.empty_like(k)
        eps = 1e-6

        def ref_fn(q_=q, k_=k, qw_=qw, kw_=kw, c_=cos, s_=sin, r_=rot, e=eps):
            hr = r_ // 2
            qf = q_.float()
            qn = qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + e) * qw_.float()
            kf = k_.float()
            kn = kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + e) * kw_.float()
            cs, sn = c_[:, None, :].float(), s_[:, None, :].float()
            qo_ = torch.cat(
                [
                    qn[..., :hr] * cs - qn[..., hr:r_] * sn,
                    qn[..., :hr] * sn + qn[..., hr:r_] * cs,
                    qn[..., r_:],
                ],
                dim=-1,
            ).to(torch.bfloat16)
            ko_ = torch.cat(
                [
                    kn[..., :hr] * cs - kn[..., hr:r_] * sn,
                    kn[..., :hr] * sn + kn[..., hr:r_] * cs,
                    kn[..., r_:],
                ],
                dim=-1,
            ).to(torch.bfloat16)
            return qo_, ko_

        cands = []
        for nw in [1, 2, 4]:

            def _mk(
                w_=nw,
                nt=N_TOK,
                hq=HQ,
                hk=HK,
                d_=D,
                r_=rot,
                q_=q,
                k_=k,
                qw_=qw,
                kw_=kw,
                c_=cos,
                s_=sin,
                qout=qo,
                kout=ko,
                e=eps,
            ):
                def run():
                    _qk_rmsnorm_partial_rope_k[(nt, hq + hk)](
                        q_,
                        k_,
                        qw_,
                        kw_,
                        c_,
                        s_,
                        qout,
                        kout,
                        nt,
                        hq,
                        hk,
                        D=d_,
                        ROT=r_,
                        HALF_ROT=r_ // 2,
                        PASS_D=d_ - r_,
                        EPS=e,
                        num_warps=w_,
                    )
                    return qout, kout

                def comp():
                    return compile_stats(
                        _qk_rmsnorm_partial_rope_k[(nt, hq + hk)](
                            q_,
                            k_,
                            qw_,
                            kw_,
                            c_,
                            s_,
                            qout,
                            kout,
                            nt,
                            hq,
                            hk,
                            D=d_,
                            ROT=r_,
                            HALF_ROT=r_ // 2,
                            PASS_D=d_ - r_,
                            EPS=e,
                            num_warps=w_,
                        )
                    )

                return {"num_warps": w_}, run, comp

            cands.append(_mk())

        def verify_fn(o, r):
            pq = parity_check(o[0], r[0], atol=0.04, rtol=0.03)
            pk = parity_check(o[1], r[1], atol=0.04, rtol=0.03)
            return {
                "ok": pq["ok"] and pk["ok"],
                "q_max_err": pq["max_abs_err"],
                "k_max_err": pk["max_abs_err"],
            }

        record_autotuned(
            results,
            meta,
            f"r6_qk_rmsnorm_partial_rope_t{N_TOK}_hq{HQ}_hk{HK}_d{D}",
            "rmsnorm_rope",
            "fused_qk_rmsnorm_partial_rope",
            {"N_TOK": N_TOK, "HQ": HQ, "HK": HK, "D": D, "rotary_frac": 0.5},
            "bfloat16",
            ref_fn,
            cands,
            verify_fn,
            get_src(ref_fn),
            get_src(_qk_rmsnorm_partial_rope_k),
        )


@triton.jit
def _qk_rmsnorm_rope_mt_k(
    Q,
    K,
    QW,
    KW,
    COS,
    SIN,
    Q_OUT,
    K_OUT,
    N_TOK,
    H_Q,
    H_K,
    D: tl.constexpr,
    HALF: tl.constexpr,
    EPS,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    ts = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    tm = ts < N_TOK
    offs = tl.arange(0, HALF)
    m2d = tm[:, None]
    c = tl.load(COS + ts[:, None] * HALF + offs[None, :], mask=m2d, other=0.0).to(
        tl.float32
    )
    s = tl.load(SIN + ts[:, None] * HALF + offs[None, :], mask=m2d, other=0.0).to(
        tl.float32
    )
    if pid_h < H_Q:
        base = (ts * H_Q + pid_h) * D
        x0 = tl.load(Q + base[:, None] + offs[None, :], mask=m2d, other=0.0).to(
            tl.float32
        )
        x1 = tl.load(Q + base[:, None] + HALF + offs[None, :], mask=m2d, other=0.0).to(
            tl.float32
        )
        w0 = tl.load(QW + offs).to(tl.float32)
        w1 = tl.load(QW + HALF + offs).to(tl.float32)
        inv = tl.rsqrt((tl.sum(x0 * x0 + x1 * x1, axis=1) / D) + EPS)[:, None]
        x0 = x0 * inv * w0[None, :]
        x1 = x1 * inv * w1[None, :]
        tl.store(
            Q_OUT + base[:, None] + offs[None, :],
            (x0 * c - x1 * s).to(Q_OUT.dtype.element_ty),
            mask=m2d,
        )
        tl.store(
            Q_OUT + base[:, None] + HALF + offs[None, :],
            (x0 * s + x1 * c).to(Q_OUT.dtype.element_ty),
            mask=m2d,
        )
    else:
        kh = pid_h - H_Q
        base = (ts * H_K + kh) * D
        x0 = tl.load(K + base[:, None] + offs[None, :], mask=m2d, other=0.0).to(
            tl.float32
        )
        x1 = tl.load(K + base[:, None] + HALF + offs[None, :], mask=m2d, other=0.0).to(
            tl.float32
        )
        w0 = tl.load(KW + offs).to(tl.float32)
        w1 = tl.load(KW + HALF + offs).to(tl.float32)
        inv = tl.rsqrt((tl.sum(x0 * x0 + x1 * x1, axis=1) / D) + EPS)[:, None]
        x0 = x0 * inv * w0[None, :]
        x1 = x1 * inv * w1[None, :]
        tl.store(
            K_OUT + base[:, None] + offs[None, :],
            (x0 * c - x1 * s).to(K_OUT.dtype.element_ty),
            mask=m2d,
        )
        tl.store(
            K_OUT + base[:, None] + HALF + offs[None, :],
            (x0 * s + x1 * c).to(K_OUT.dtype.element_ty),
            mask=m2d,
        )


def run_qk_rmsnorm_rope_mt(results, meta):
    for N_TOK, HQ, HK, D in [
        (512, 16, 4, 128),
        (1024, 16, 4, 128),
        (2048, 32, 8, 64),
        (1024, 32, 8, 128),
    ]:
        q = torch.randn(N_TOK, HQ, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(N_TOK, HK, D, device="cuda", dtype=torch.bfloat16)
        qw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
        kw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
        cos = torch.randn(N_TOK, D // 2, device="cuda", dtype=torch.bfloat16)
        sin = torch.randn(N_TOK, D // 2, device="cuda", dtype=torch.bfloat16)
        qo = torch.empty_like(q)
        ko = torch.empty_like(k)
        eps = 1e-6

        def ref_fn(q_=q, k_=k, qw_=qw, kw_=kw, c_=cos, s_=sin, d_=D, e=eps):
            h = d_ // 2
            qf = q_.float()
            qn = qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + e) * qw_.float()
            kf = k_.float()
            kn = kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + e) * kw_.float()
            cs, sn = c_[:, None, :].float(), s_[:, None, :].float()
            qo_ = torch.cat(
                [
                    qn[..., :h] * cs - qn[..., h:] * sn,
                    qn[..., :h] * sn + qn[..., h:] * cs,
                ],
                dim=-1,
            ).to(torch.bfloat16)
            ko_ = torch.cat(
                [
                    kn[..., :h] * cs - kn[..., h:] * sn,
                    kn[..., :h] * sn + kn[..., h:] * cs,
                ],
                dim=-1,
            ).to(torch.bfloat16)
            return qo_, ko_

        cands = []
        for bt, nw in [(4, 2), (8, 4), (16, 4), (16, 8)]:

            def _mk(
                bt_=bt,
                w_=nw,
                nt=N_TOK,
                hq=HQ,
                hk=HK,
                d_=D,
                q_=q,
                k_=k,
                qw_=qw,
                kw_=kw,
                c_=cos,
                s_=sin,
                qout=qo,
                kout=ko,
                e=eps,
            ):
                def run():
                    _qk_rmsnorm_rope_mt_k[(triton.cdiv(nt, bt_), hq + hk)](
                        q_,
                        k_,
                        qw_,
                        kw_,
                        c_,
                        s_,
                        qout,
                        kout,
                        nt,
                        hq,
                        hk,
                        D=d_,
                        HALF=d_ // 2,
                        EPS=e,
                        BLOCK_T=bt_,
                        num_warps=w_,
                    )
                    return qout, kout

                def comp():
                    return compile_stats(
                        _qk_rmsnorm_rope_mt_k[(triton.cdiv(nt, bt_), hq + hk)](
                            q_,
                            k_,
                            qw_,
                            kw_,
                            c_,
                            s_,
                            qout,
                            kout,
                            nt,
                            hq,
                            hk,
                            D=d_,
                            HALF=d_ // 2,
                            EPS=e,
                            BLOCK_T=bt_,
                            num_warps=w_,
                        )
                    )

                return {"BLOCK_T": bt_, "num_warps": w_}, run, comp

            cands.append(_mk())

        def verify_fn(o, r):
            pq = parity_check(o[0], r[0], atol=0.04, rtol=0.03)
            pk = parity_check(o[1], r[1], atol=0.04, rtol=0.03)
            return {
                "ok": pq["ok"] and pk["ok"],
                "q_max_err": pq["max_abs_err"],
                "k_max_err": pk["max_abs_err"],
            }

        record_autotuned(
            results,
            meta,
            f"r6_qk_rmsnorm_rope_mt_t{N_TOK}_hq{HQ}_hk{HK}_d{D}",
            "rmsnorm_rope",
            "fused_qk_rmsnorm_rope_mt",
            {"N_TOK": N_TOK, "HQ": HQ, "HK": HK, "D": D},
            "bfloat16",
            ref_fn,
            cands,
            verify_fn,
            get_src(ref_fn),
            get_src(_qk_rmsnorm_rope_mt_k),
        )


@triton.jit
def _rmsnorm_rope_kv_fp8_k(
    K_IN,
    KW,
    COS,
    SIN,
    K_FP8,
    K_SC,
    N_TOK,
    H_K,
    D: tl.constexpr,
    HALF: tl.constexpr,
    EPS,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs = tl.arange(0, HALF)
    row = pid_t * H_K + pid_h
    kb = K_IN + row * D
    k0 = tl.load(kb + offs).to(tl.float32)
    k1 = tl.load(kb + HALF + offs).to(tl.float32)
    w0 = tl.load(KW + offs).to(tl.float32)
    w1 = tl.load(KW + HALF + offs).to(tl.float32)
    c = tl.load(COS + pid_t * HALF + offs).to(tl.float32)
    s = tl.load(SIN + pid_t * HALF + offs).to(tl.float32)
    inv = tl.rsqrt((tl.sum(k0 * k0 + k1 * k1, axis=0) / D) + EPS)
    k0 = k0 * inv * w0
    k1 = k1 * inv * w1
    r0 = k0 * c - k1 * s
    r1 = k0 * s + k1 * c
    amax = tl.maximum(
        tl.maximum(tl.max(tl.abs(r0), axis=0), tl.max(tl.abs(r1), axis=0)), 1e-12
    )
    sc = amax * (1.0 / 448.0)
    q0 = tl.minimum(tl.maximum(r0 / sc, -448.0), 448.0).to(tl.float8e4nv)
    q1 = tl.minimum(tl.maximum(r1 / sc, -448.0), 448.0).to(tl.float8e4nv)
    ob = K_FP8 + row * D
    tl.store(ob + offs, q0)
    tl.store(ob + HALF + offs, q1)
    tl.store(K_SC + row, sc)


def run_rmsnorm_rope_kv_fp8(results, meta):
    if not hasattr(torch, "float8_e4m3fn"):
        return
    for N_TOK, HK, D in [(512, 8, 128), (1024, 8, 128), (2048, 8, 128)]:
        k = torch.randn(N_TOK, HK, D, device="cuda", dtype=torch.bfloat16)
        kw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
        cos = torch.randn(N_TOK, D // 2, device="cuda", dtype=torch.bfloat16)
        sin = torch.randn(N_TOK, D // 2, device="cuda", dtype=torch.bfloat16)
        kf = torch.empty(N_TOK, HK, D, device="cuda", dtype=torch.float8_e4m3fn)
        ks = torch.empty(N_TOK, HK, device="cuda", dtype=torch.float32)
        eps = 1e-6

        def ref_fn(k_=k, kw_=kw, c_=cos, s_=sin, d_=D, e=eps):
            h = d_ // 2
            kv = k_.float()
            kn = kv * torch.rsqrt(kv.pow(2).mean(-1, keepdim=True) + e) * kw_.float()
            cs, sn = c_[:, None, :].float(), s_[:, None, :].float()
            rk = torch.cat(
                [
                    kn[..., :h] * cs - kn[..., h:] * sn,
                    kn[..., :h] * sn + kn[..., h:] * cs,
                ],
                dim=-1,
            )
            sc = rk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448.0
            return (rk / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), sc.squeeze(
                -1
            )

        cands = []
        for nw in [1, 2, 4]:

            def _mk(
                w_=nw,
                nt=N_TOK,
                hk=HK,
                d_=D,
                k_=k,
                kw_=kw,
                c_=cos,
                s_=sin,
                kf_=kf,
                ks_=ks,
                e=eps,
            ):
                def run():
                    _rmsnorm_rope_kv_fp8_k[(nt, hk)](
                        k_,
                        kw_,
                        c_,
                        s_,
                        kf_,
                        ks_,
                        nt,
                        hk,
                        D=d_,
                        HALF=d_ // 2,
                        EPS=e,
                        num_warps=w_,
                    )
                    return kf_, ks_

                def comp():
                    return compile_stats(
                        _rmsnorm_rope_kv_fp8_k[(nt, hk)](
                            k_,
                            kw_,
                            c_,
                            s_,
                            kf_,
                            ks_,
                            nt,
                            hk,
                            D=d_,
                            HALF=d_ // 2,
                            EPS=e,
                            num_warps=w_,
                        )
                    )

                return {"num_warps": w_}, run, comp

            cands.append(_mk())

        def verify_fn(o, r):
            dq_o = o[0].float() * o[1][..., None]
            dq_r = r[0].float() * r[1][..., None]
            p = parity_check(dq_o, dq_r, atol=0.35, rtol=0.15)
            return p

        record_autotuned(
            results,
            meta,
            f"r6_rmsnorm_rope_kv_fp8_t{N_TOK}_hk{HK}_d{D}",
            "rmsnorm_rope",
            "fused_rmsnorm_rope_kv_fp8_quant",
            {"N_TOK": N_TOK, "HK": HK, "D": D},
            "bfloat16->fp8_e4m3fn",
            ref_fn,
            cands,
            verify_fn,
            get_src(ref_fn),
            get_src(_rmsnorm_rope_kv_fp8_k),
        )


# ==============================================================================
# FAMILY D: Quantized GEMV & Fused Attention
# ==============================================================================


@triton.jit
def _fp8_b128_gemv_k(
    X,
    W,
    S,
    Y,
    N,
    K,
    N_BLOCKS_K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    nm = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for kb in range(N_BLOCKS_K):
        k_idx = kb * BLOCK_K + offs_k
        xv = tl.load(X + k_idx, mask=k_idx < K, other=0.0).to(tl.float32)
        wv = tl.load(
            W + offs_n[:, None] * K + k_idx[None, :],
            mask=nm[:, None] & (k_idx[None, :] < K),
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        sc = tl.load(S + offs_n * N_BLOCKS_K + kb, mask=nm, other=0.0).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1) * sc
    tl.store(Y + offs_n, acc.to(Y.dtype.element_ty), mask=nm)


def run_fp8_gemv(results, meta):
    if not hasattr(torch, "float8_e4m3fn"):
        return
    for N, K in [
        (4096, 2048),
        (2048, 4096),
        (4096, 4096),
        (6656, 2048),
        (2048, 6656),
        (8192, 2048),
    ]:
        bk = 128
        nbk = K // bk
        x = torch.randn(K, device="cuda", dtype=torch.bfloat16)
        w = (torch.randn(N, K, device="cuda", dtype=torch.float32).clamp(-448, 448)).to(
            torch.float8_e4m3fn
        )
        s = torch.rand(N, nbk, device="cuda", dtype=torch.float32) * 0.02 + 0.002
        y = torch.empty(N, device="cuda", dtype=torch.bfloat16)

        def ref_fn(x_=x, w_=w, s_=s, n_=N, k_=K, nb=nbk, b_=bk):
            wd = (
                (w_.float().view(n_, nb, b_) * s_[..., None])
                .view(n_, k_)
                .to(torch.bfloat16)
            )
            return torch.mv(wd, x_)

        cands = []
        for bn, nw in [(4, 2), (8, 4), (16, 4), (16, 8)]:

            def _mk(b=bn, w_=nw, n_=N, k_=K, nb=nbk, bk_=bk, x_=x, ww=w, ss=s, yy=y):
                def run():
                    _fp8_b128_gemv_k[(triton.cdiv(n_, b),)](
                        x_, ww, ss, yy, n_, k_, nb, BLOCK_N=b, BLOCK_K=bk_, num_warps=w_
                    )
                    return yy

                def comp():
                    return compile_stats(
                        _fp8_b128_gemv_k[(triton.cdiv(n_, b),)](
                            x_,
                            ww,
                            ss,
                            yy,
                            n_,
                            k_,
                            nb,
                            BLOCK_N=b,
                            BLOCK_K=bk_,
                            num_warps=w_,
                        )
                    )

                return {"BLOCK_N": b, "num_warps": w_}, run, comp

            cands.append(_mk())

        record_autotuned(
            results,
            meta,
            f"r6_fp8_b128_gemv_n{N}_k{K}",
            "quant_gemv_attn",
            "fp8_e4m3_block128_dequant_gemv",
            {"M": 1, "N": N, "K": K, "block_k": bk},
            "fp8_e4m3fn->bfloat16",
            ref_fn,
            cands,
            lambda o, r: parity_check(o, r, atol=0.35, rtol=0.05),
            get_src(ref_fn),
            get_src(_fp8_b128_gemv_k),
        )


@triton.jit
def _int4_g128_gemv_asym_k(
    X,
    W_PACKED,
    S,
    Z,
    Y,
    N,
    K,
    N_GROUPS,
    BLOCK_N: tl.constexpr,
    GROUP_SZ: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    nm = offs_n < N
    offs_p = tl.arange(0, GROUP_SZ // 2)
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    stride_wp = K // 2
    for g in range(N_GROUPS):
        k0 = g * GROUP_SZ + offs_p * 2
        x_lo = tl.load(X + k0).to(tl.float32)
        x_hi = tl.load(X + k0 + 1).to(tl.float32)
        wp = tl.load(
            W_PACKED
            + offs_n[:, None] * stride_wp
            + g * (GROUP_SZ // 2)
            + offs_p[None, :],
            mask=nm[:, None],
            other=0,
            eviction_policy="evict_first",
        )
        w_lo = (wp & 0x0F).to(tl.float32)
        w_hi = ((wp >> 4) & 0x0F).to(tl.float32)
        sc = tl.load(S + offs_n * N_GROUPS + g, mask=nm, other=0.0).to(tl.float32)
        zp = tl.load(Z + offs_n * N_GROUPS + g, mask=nm, other=0.0).to(tl.float32)
        dot = tl.sum(
            (w_lo - zp[:, None]) * x_lo[None, :] + (w_hi - zp[:, None]) * x_hi[None, :],
            axis=1,
        )
        acc += dot * sc
    tl.store(Y + offs_n, acc.to(Y.dtype.element_ty), mask=nm)


def run_int4_gemv_asym(results, meta):
    for N, K in [(4096, 4096), (6656, 2048), (2048, 6656), (8192, 4096)]:
        gs = 128
        ng = K // gs
        x = torch.randn(K, device="cuda", dtype=torch.bfloat16)
        wp = torch.randint(0, 256, (N, K // 2), device="cuda", dtype=torch.uint8)
        s = torch.rand(N, ng, device="cuda", dtype=torch.float32) * 0.04 + 0.005
        z = (torch.randint(6, 10, (N, ng), device="cuda", dtype=torch.int32)).float()
        y = torch.empty(N, device="cuda", dtype=torch.bfloat16)

        def ref_fn(x_=x, wp_=wp, s_=s, z_=z, n_=N, k_=K, ng_=ng, gs_=gs):
            lo = (wp_ & 0x0F).float()
            hi = ((wp_ >> 4) & 0x0F).float()
            wu = torch.stack([lo, hi], dim=-1).view(n_, ng_, gs_)
            wd = ((wu - z_[..., None]) * s_[..., None]).view(n_, k_).to(torch.bfloat16)
            return torch.mv(wd, x_)

        cands = []
        for bn, nw in [(4, 2), (8, 4), (16, 4), (16, 8)]:

            def _mk(
                b=bn, w_=nw, n_=N, k_=K, ng_=ng, gs_=gs, x_=x, wp_=wp, ss=s, zz=z, yy=y
            ):
                def run():
                    _int4_g128_gemv_asym_k[(triton.cdiv(n_, b),)](
                        x_,
                        wp_,
                        ss,
                        zz,
                        yy,
                        n_,
                        k_,
                        ng_,
                        BLOCK_N=b,
                        GROUP_SZ=gs_,
                        num_warps=w_,
                    )
                    return yy

                def comp():
                    return compile_stats(
                        _int4_g128_gemv_asym_k[(triton.cdiv(n_, b),)](
                            x_,
                            wp_,
                            ss,
                            zz,
                            yy,
                            n_,
                            k_,
                            ng_,
                            BLOCK_N=b,
                            GROUP_SZ=gs_,
                            num_warps=w_,
                        )
                    )

                return {"BLOCK_N": b, "num_warps": w_}, run, comp

            cands.append(_mk())

        record_autotuned(
            results,
            meta,
            f"r6_int4_g128_gemv_asym_n{N}_k{K}",
            "quant_gemv_attn",
            "int4_g128_dequant_gemv_asym",
            {"M": 1, "N": N, "K": K, "group_size": gs},
            "uint4->bfloat16",
            ref_fn,
            cands,
            lambda o, r: parity_check(o, r, atol=0.35, rtol=0.05),
            get_src(ref_fn),
            get_src(_int4_g128_gemv_asym_k),
        )


@triton.jit
def _flash_swa_gqa_softcap_k(
    Q,
    K,
    V,
    Out,
    stride_qb,
    stride_qh,
    stride_qt,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kt,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vt,
    stride_vd,
    stride_ob,
    stride_oh,
    stride_ot,
    stride_od,
    T,
    sm_scale,
    softcap,
    inv_softcap,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WINDOW: tl.constexpr,
    KV_GROUPS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)
    pid_kh = pid_h // KV_GROUPS
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    mm = offs_m < T

    q_ptrs = (
        Q
        + pid_b * stride_qb
        + pid_h * stride_qh
        + offs_m[:, None] * stride_qt
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=mm[:, None], other=0.0)
    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    if WINDOW > 0:
        lo_m = pid_m * BLOCK_M
        start_n = tl.maximum(0, ((lo_m - WINDOW + 1) // BLOCK_N) * BLOCK_N)
    else:
        start_n = 0
    hi_n = tl.minimum(T, (pid_m + 1) * BLOCK_M)

    for st in range(start_n, hi_n, BLOCK_N):
        cn = st + offs_n
        nm = cn < T
        k_ptrs = (
            K
            + pid_b * stride_kb
            + pid_kh * stride_kh
            + cn[:, None] * stride_kt
            + offs_d[None, :] * stride_kd
        )
        v_ptrs = (
            V
            + pid_b * stride_vb
            + pid_kh * stride_vh
            + cn[:, None] * stride_vt
            + offs_d[None, :] * stride_vd
        )
        k = tl.load(k_ptrs, mask=nm[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=nm[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
        if softcap > 0.0:
            qk = tl.extra.cuda.libdevice.tanh(qk * inv_softcap) * softcap
        causal = offs_m[:, None] >= cn[None, :]
        if WINDOW > 0:
            in_win = (offs_m[:, None] - cn[None, :]) < WINDOW
            mask = mm[:, None] & nm[None, :] & causal & in_win
        else:
            mask = mm[:, None] & nm[None, :] & causal
        qk = tl.where(mask, qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_ij

    out = acc / l_i[:, None]
    o_ptrs = (
        Out
        + pid_b * stride_ob
        + pid_h * stride_oh
        + offs_m[:, None] * stride_ot
        + offs_d[None, :] * stride_od
    )
    tl.store(o_ptrs, out.to(Out.dtype.element_ty), mask=mm[:, None])


def run_flash_swa_and_nope(results, meta):
    configs = [
        (
            "r6_flash_swa_gqa_softcap_b2_hq16_hkv4_t1024_d128_w256",
            "flash_swa_gqa_softcap_d128",
            2,
            16,
            4,
            1024,
            128,
            256,
            20.0,
        ),
        (
            "r6_flash_swa_gqa_softcap_b2_hq16_hkv4_t2048_d128_w256",
            "flash_swa_gqa_softcap_d128",
            2,
            16,
            4,
            2048,
            128,
            256,
            20.0,
        ),
        (
            "r6_flash_swa_gqa_softcap_b2_hq16_hkv4_t2048_d128_w512",
            "flash_swa_gqa_softcap_d128",
            2,
            16,
            4,
            2048,
            128,
            512,
            20.0,
        ),
        (
            "r6_flash_swa_gqa_softcap_b1_hq32_hkv4_t2048_d128_w512",
            "flash_swa_gqa_softcap_d128",
            1,
            32,
            4,
            2048,
            128,
            512,
            20.0,
        ),
        (
            "r6_flash_gqa_nope_softcap_b2_hq16_hkv4_t1024_d128",
            "flash_gqa_nope_softcap",
            2,
            16,
            4,
            1024,
            128,
            0,
            20.0,
        ),
        (
            "r6_flash_gqa_nope_softcap_b2_hq16_hkv4_t2048_d128",
            "flash_gqa_nope_softcap",
            2,
            16,
            4,
            2048,
            128,
            0,
            20.0,
        ),
    ]
    for tid, op_name, B, HQ, HKV, T, D, W, SC in configs:
        q = torch.randn(B, HQ, T, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B, HKV, T, D, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B, HKV, T, D, device="cuda", dtype=torch.bfloat16)
        out = torch.empty_like(q)
        sm_scale = 1.0 / math.sqrt(D)
        kv_groups = HQ // HKV
        pos = torch.arange(T, device="cuda")
        diff = pos[:, None] - pos[None, :]
        mask_2d = (diff >= 0) if W == 0 else ((diff >= 0) & (diff < W))

        def ref_fn(q_=q, k_=k, v_=v, sms=sm_scale, sc=SC, m2d=mask_2d, grp=kv_groups):
            kr = k_.repeat_interleave(grp, dim=1)
            vr = v_.repeat_interleave(grp, dim=1)
            scores = torch.matmul(q_.float(), kr.float().transpose(-2, -1)) * sms
            if sc > 0.0:
                scores = torch.tanh(scores / sc) * sc
            scores = scores.masked_fill(~m2d[None, None, :, :], float("-inf"))
            p = torch.softmax(scores, dim=-1)
            return torch.matmul(p, vr.float()).to(torch.bfloat16)

        cands = []
        for bm, bn, nw, ns in [
            (32, 32, 4, 2),
            (64, 32, 4, 2),
            (64, 64, 4, 2),
            (64, 64, 8, 2),
        ]:

            def _mk(
                bm_=bm,
                bn_=bn,
                nw_=nw,
                ns_=ns,
                b_=B,
                hq=HQ,
                t_=T,
                d_=D,
                w_=W,
                sc=SC,
                sms=sm_scale,
                grp=kv_groups,
                q_=q,
                k_=k,
                v_=v,
                o_=out,
            ):
                grid = (triton.cdiv(t_, bm_), hq, b_)

                def run():
                    _flash_swa_gqa_softcap_k[grid](
                        q_,
                        k_,
                        v_,
                        o_,
                        q_.stride(0),
                        q_.stride(1),
                        q_.stride(2),
                        q_.stride(3),
                        k_.stride(0),
                        k_.stride(1),
                        k_.stride(2),
                        k_.stride(3),
                        v_.stride(0),
                        v_.stride(1),
                        v_.stride(2),
                        v_.stride(3),
                        o_.stride(0),
                        o_.stride(1),
                        o_.stride(2),
                        o_.stride(3),
                        t_,
                        sms,
                        sc,
                        (1.0 / sc if sc > 0 else 0.0),
                        BLOCK_M=bm_,
                        BLOCK_N=bn_,
                        HEAD_DIM=d_,
                        WINDOW=w_,
                        KV_GROUPS=grp,
                        num_warps=nw_,
                        num_stages=ns_,
                    )
                    return o_

                def comp():
                    return compile_stats(
                        _flash_swa_gqa_softcap_k[grid](
                            q_,
                            k_,
                            v_,
                            o_,
                            q_.stride(0),
                            q_.stride(1),
                            q_.stride(2),
                            q_.stride(3),
                            k_.stride(0),
                            k_.stride(1),
                            k_.stride(2),
                            k_.stride(3),
                            v_.stride(0),
                            v_.stride(1),
                            v_.stride(2),
                            v_.stride(3),
                            o_.stride(0),
                            o_.stride(1),
                            o_.stride(2),
                            o_.stride(3),
                            t_,
                            sms,
                            sc,
                            (1.0 / sc if sc > 0 else 0.0),
                            BLOCK_M=bm_,
                            BLOCK_N=bn_,
                            HEAD_DIM=d_,
                            WINDOW=w_,
                            KV_GROUPS=grp,
                            num_warps=nw_,
                            num_stages=ns_,
                        )
                    )

                return (
                    {
                        "BLOCK_M": bm_,
                        "BLOCK_N": bn_,
                        "num_warps": nw_,
                        "num_stages": ns_,
                    },
                    run,
                    comp,
                )

            cands.append(_mk())

        record_autotuned(
            results,
            meta,
            tid,
            "quant_gemv_attn",
            op_name,
            {"B": B, "HQ": HQ, "HKV": HKV, "T": T, "D": D, "window": W, "softcap": SC},
            "bfloat16",
            ref_fn,
            cands,
            lambda o, r: parity_check(o, r, atol=0.05, rtol=0.03),
            get_src(ref_fn),
            get_src(_flash_swa_gqa_softcap_k),
        )


@triton.jit
def _flash_decode_gqa_fp8_kv_k(
    Q,
    K_FP8,
    K_SC,
    V_FP8,
    V_SC,
    OUT,
    S_LEN,
    sm_scale,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    KV_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_kh = pid_h // KV_GROUPS
    offs_d = tl.arange(0, HEAD_DIM)
    offs_s = tl.arange(0, BLOCK_S)

    q = tl.load(Q + (pid_b * HQ + pid_h) * HEAD_DIM + offs_d).to(tl.float32) * sm_scale
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    kv_row_base = (pid_b * HKV + pid_kh) * S_LEN
    for st in range(0, S_LEN, BLOCK_S):
        cs = st + offs_s
        sm = cs < S_LEN
        ks = tl.load(K_SC + kv_row_base + cs, mask=sm, other=0.0).to(tl.float32)
        vs = tl.load(V_SC + kv_row_base + cs, mask=sm, other=0.0).to(tl.float32)
        k_ptrs = K_FP8 + (kv_row_base + cs[:, None]) * HEAD_DIM + offs_d[None, :]
        v_ptrs = V_FP8 + (kv_row_base + cs[:, None]) * HEAD_DIM + offs_d[None, :]
        k = (
            tl.load(
                k_ptrs, mask=sm[:, None], other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            * ks[:, None]
        )
        v = (
            tl.load(
                v_ptrs, mask=sm[:, None], other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            * vs[:, None]
        )
        scores = tl.sum(k * q[None, :], axis=1)
        scores = tl.where(sm, scores, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(scores, axis=0))
        p = tl.exp(scores - m_ij)
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(v * p[:, None], axis=0)
        m_i = m_ij

    tl.store(
        OUT + (pid_b * HQ + pid_h) * HEAD_DIM + offs_d,
        (acc / l_i).to(OUT.dtype.element_ty),
    )


def run_flash_decode_fp8_kv(results, meta):
    if not hasattr(torch, "float8_e4m3fn"):
        return
    for B, HQ, HKV, S, D in [
        (1, 16, 4, 2048, 128),
        (1, 32, 4, 4096, 128),
        (4, 16, 4, 2048, 128),
        (1, 16, 4, 4096, 64),
    ]:
        q = torch.randn(B, HQ, D, device="cuda", dtype=torch.bfloat16)
        kf = torch.randn(B, HKV, S, D, device="cuda", dtype=torch.float32)
        ks = (kf.abs().amax(dim=-1).clamp_min(1e-12) / 448.0).contiguous()
        kq = (
            (kf / ks[..., None])
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .contiguous()
        )
        vf = torch.randn(B, HKV, S, D, device="cuda", dtype=torch.float32)
        vs = (vf.abs().amax(dim=-1).clamp_min(1e-12) / 448.0).contiguous()
        vq = (
            (vf / vs[..., None])
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .contiguous()
        )
        out = torch.empty_like(q)
        sms = 1.0 / math.sqrt(D)
        grp = HQ // HKV

        def ref_fn(q_=q, kq_=kq, ks_=ks, vq_=vq, vs_=vs, sms_=sms, g_=grp):
            kd = (kq_.float() * ks_[..., None]).repeat_interleave(g_, dim=1)
            vd = (vq_.float() * vs_[..., None]).repeat_interleave(g_, dim=1)
            sc = torch.einsum("bhd,bhsd->bhs", q_.float() * sms_, kd)
            p = torch.softmax(sc, dim=-1)
            return torch.einsum("bhs,bhsd->bhd", p, vd).to(torch.bfloat16)

        cands = []
        for bs_, nw, ns in [(32, 4, 2), (64, 4, 2), (64, 8, 2), (128, 8, 2)]:

            def _mk(
                bs__=bs_,
                w_=nw,
                ns_=ns,
                b_=B,
                hq=HQ,
                hkv=HKV,
                s_=S,
                d_=D,
                g_=grp,
                sms_=sms,
                q_=q,
                kq_=kq,
                ks_=ks,
                vq_=vq,
                vs_=vs,
                o_=out,
            ):
                def run():
                    _flash_decode_gqa_fp8_kv_k[(hq, b_)](
                        q_,
                        kq_,
                        ks_,
                        vq_,
                        vs_,
                        o_,
                        s_,
                        sms_,
                        HQ=hq,
                        HKV=hkv,
                        KV_GROUPS=g_,
                        HEAD_DIM=d_,
                        BLOCK_S=bs__,
                        num_warps=w_,
                        num_stages=ns_,
                    )
                    return o_

                def comp():
                    return compile_stats(
                        _flash_decode_gqa_fp8_kv_k[(hq, b_)](
                            q_,
                            kq_,
                            ks_,
                            vq_,
                            vs_,
                            o_,
                            s_,
                            sms_,
                            HQ=hq,
                            HKV=hkv,
                            KV_GROUPS=g_,
                            HEAD_DIM=d_,
                            BLOCK_S=bs__,
                            num_warps=w_,
                            num_stages=ns_,
                        )
                    )

                return {"BLOCK_S": bs__, "num_warps": w_, "num_stages": ns_}, run, comp

            cands.append(_mk())

        record_autotuned(
            results,
            meta,
            f"r6_flash_decode_gqa_fp8kv_b{B}_hq{HQ}_hkv{HKV}_s{S}_d{D}",
            "quant_gemv_attn",
            "flash_decode_gqa_fp8_kv",
            {"B": B, "HQ": HQ, "HKV": HKV, "S": S, "D": D},
            "fp8_e4m3fn->bfloat16",
            ref_fn,
            cands,
            lambda o, r: parity_check(o, r, atol=0.05, rtol=0.03),
            get_src(ref_fn),
            get_src(_flash_decode_gqa_fp8_kv_k),
        )


def build_sft_corpus_row(r: dict) -> dict:
    prompt = (
        f"Write a verified 0-spill Triton kernel targeting {r['target_arch']} ({r['gpu']}) "
        f"for op `{r['op']}` (family `{r['family']}`, shape={json.dumps(r['shape'])}, dtype={r['dtype']}) "
        f"that beats `{r['ref_impl']}`.\n\nReference PyTorch implementation:\n```python\n{r['baseline_code'].strip()}\n```"
    )
    resp = (
        f"Verified `{r['target_arch']}` Triton winner for `{r['task_id']}`:\n"
        f"- Speedup vs `torch.compile`: **{r['speedup_vs_ref_impl']:.3f}x** "
        f"(ABBA: **{r['timing']['abba_speedup_vs_ref_impl']:.3f}x**, vs eager: **{r['speedup_vs_eager']:.3f}x**)\n"
        f"- Compile stats: `n_regs={r['compile_stats'].get('n_regs')}`, "
        f"`n_spills={r['compile_stats'].get('n_spills')}`, `shared={r['compile_stats'].get('shared')}`\n"
        f"- Winning config: `{json.dumps(r['winning_config'])}`\n\n"
        f"```python\n{r['optimized_code'].strip()}\n```"
    )
    return {
        "id": f"triton_r6:{r['task_id']}",
        "source": f"sm89_r6_{r['family']}",
        "op": r["op"],
        "family": r["family"],
        "speedup_vs_compile": r["speedup_vs_ref_impl"],
        "n_spills": r["compile_stats"].get("n_spills"),
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": resp},
        ],
    }


def main() -> int:
    t0 = time.time()
    meta = gpu_meta()
    print(f"GPU Meta: {json.dumps(meta)}", flush=True)
    results: list[dict] = []

    # Family A: MoE Routing & Token Dispatch
    run_moe_sigmoid_bias(results, meta)
    run_moe_temp_zloss(results, meta)
    run_moe_group_limited(results, meta)
    run_moe_shared_combine(results, meta)

    # Family B: GDN Recurrence & SSM Ops
    run_gdn_recurrence(results, meta)
    run_gdn_decode_step(results, meta)
    run_gdn_conv1d_silu(results, meta)
    run_gdn_gated_rmsnorm(results, meta)

    # Family C: Fused RMSNorm + RoPE
    run_qk_rmsnorm_rope_interleaved(results, meta)
    run_qk_rmsnorm_partial_rope(results, meta)
    run_qk_rmsnorm_rope_mt(results, meta)
    run_rmsnorm_rope_kv_fp8(results, meta)

    # Family D: Quantized GEMV & Fused Attention
    run_fp8_gemv(results, meta)
    run_int4_gemv_asym(results, meta)
    run_flash_swa_and_nope(results, meta)
    run_flash_decode_fp8_kv(results, meta)

    verified = [r for r in results if r.get("verified")]
    by_family: dict[str, int] = {}
    by_op: dict[str, int] = {}
    for r in verified:
        by_family[r["family"]] = by_family.get(r["family"], 0) + 1
        by_op[r["op"]] = by_op.get(r["op"], 0) + 1

    speedups = sorted(r["speedup_vs_ref_impl"] for r in verified)
    summary = {
        "schema": "selfforge-rsi3-trace-summary/6",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "meta": meta,
        "total_cases": len(results),
        "parity_ok_count": sum(1 for r in results if r.get("parity", {}).get("ok")),
        "zero_spill_count": sum(
            1 for r in results if r.get("compile_stats", {}).get("n_spills") == 0
        ),
        "verified_beats_compile_count": len(verified),
        "trial_count_n": len(results),
        "verified_by_family": by_family,
        "verified_by_op": by_op,
        "max_speedup_vs_compile": round(max(speedups, default=0.0), 4),
        "median_speedup_vs_compile": round(speedups[len(speedups) // 2], 4)
        if speedups
        else 0.0,
        "excluded": [
            {
                "task_id": r["task_id"],
                "family": r.get("family"),
                "op": r["op"],
                "parity_ok": r.get("parity", {}).get("ok"),
                "speedup_vs_ref_impl": r.get("speedup_vs_ref_impl"),
                "n_spills": r.get("compile_stats", {}).get("n_spills"),
                "error": r.get("error"),
            }
            for r in results
            if not r.get("verified")
        ],
        "elapsed_s": round(time.time() - t0, 2),
    }

    sm = meta["sm"]
    gpu_slug = meta["device_name"].lower().replace(" ", "-").replace("nvidia-", "")
    (OUT_DIR / f"all-attempts-{gpu_slug}-{sm}-r6.jsonl").write_text(
        "\n".join(json.dumps(r) for r in results) + "\n"
    )
    (OUT_DIR / f"colab-{gpu_slug}-{sm}-triton-verified-traces-r6.jsonl").write_text(
        "\n".join(json.dumps(r) for r in verified) + ("\n" if verified else "")
    )
    sft_rows = [build_sft_corpus_row(r) for r in verified]
    (OUT_DIR / f"selfforge_gen7_r6_triton_sft_{sm}.jsonl").write_text(
        "\n".join(json.dumps(row) for row in sft_rows) + ("\n" if sft_rows else "")
    )
    (OUT_DIR / f"verified_traces_summary_{gpu_slug}_{sm}_r6.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print("\n=== SUMMARY R6 TRITON ===")
    print(json.dumps(summary, indent=2), flush=True)
    print(
        "STAGEA_TRITON_R6_COMPLETE_OK"
        if len(verified) >= 30
        else "STAGEA_TRITON_R6_COMPLETE_BELOW_30",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
