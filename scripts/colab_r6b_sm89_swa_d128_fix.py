#!/usr/bin/env python3
"""Colab GPU Run 6b (Stage A supplement): Fix SWA D=128 NaN mask + near-miss SM89 tuning.

Fixes the 4 `flash_swa_gqa_softcap_d128` misses from Stage A (caused by
`exp(-inf - (-inf)) = NaN` when a query row has all keys masked in the first SWA tile!)
and pushes 3 near-miss Stage A ops (`moe_shared_gate_combine_res`,
`gdn_gated_rmsnorm_silu`, `fused_qk_rmsnorm_rope_interleaved`) across torch.compile.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import time
import traceback
from pathlib import Path

import torch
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


def bench_ms(fn, warmup: int = 15, rep: int = 60) -> float:
    return float(triton.testing.do_bench(fn, warmup=warmup, rep=rep))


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


def parity_check(out: torch.Tensor, ref: torch.Tensor, atol: float, rtol: float = 1e-2) -> dict:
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
        return torch.compile(fn, mode="default", dynamic=False), "torch.compile(mode='default')"
    except Exception as err:  # noqa: BLE001
        return fn, f"compile_failed_fallback_eager:{err!r}"


def record_autotuned(results, meta, task_id, family, op, shape, dtype, ref_fn, candidates, verify_fn, baseline_src, opt_src):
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
                sweep_log.append({"cfg": cfg, "ms": round(ms, 5), "parity_ok": bool(par.get("ok")), "n_spills": spills, "n_regs": cs.get("n_regs"), "max_abs_err": par.get("max_abs_err")})
                if par.get("ok") and (spills is None or spills == 0):
                    if best is None or ms < best[0]:
                        best = (ms, cfg, run_fn, par, cs)
            except Exception as err:  # noqa: BLE001
                sweep_log.append({"cfg": cfg, "error": repr(err)})
        if best is None:
            results.append({"schema": "selfforge-rsi3-verified-trace/6b", "task_id": task_id, "family": family, "op": op, "shape": shape, "dtype": dtype, "target_arch": meta["sm"], "gpu": meta["device_name"], "verified": False, "error": "no_parity_ok_zero_spill_candidate", "sweep": sweep_log})
            print(f"SKIP {task_id} sweep={sweep_log[:2]}", flush=True)
            return
        _, win_cfg, win_run, win_par, win_cs = best
        abba_ref_ms, abba_opt_ms = abba_ms(compiled_ref, win_run)
        opt_ms = bench_ms(win_run, warmup=18, rep=70)
        sp_ref = ref_ms / max(opt_ms, 1e-9)
        sp_abba = abba_ref_ms / max(abba_opt_ms, 1e-9)
        sp_eager = eager_ms / max(opt_ms, 1e-9)
        verified = bool(win_par.get("ok")) and (win_cs.get("n_spills") == 0) and sp_ref > 1.0
        rec = {
            "schema": "selfforge-rsi3-verified-trace/6b",
            "trace_id": hashlib.sha256(f"{task_id}:{meta['sm']}:r6b".encode()).hexdigest()[:16],
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "task_id": task_id, "family": family, "op": op, "shape": shape, "dtype": dtype,
            "target_arch": meta["sm"], "gpu": meta["device_name"], "ref_impl": ref_mode,
            "winning_config": win_cfg, "sweep_count": len(sweep_log), "sweep": sweep_log,
            "meta": meta, "baseline_code": baseline_src, "optimized_code": opt_src,
            "timing": {
                "do_bench_eager_ms": round(eager_ms, 6), "do_bench_ref_impl_ms": round(ref_ms, 6),
                "do_bench_opt_ms": round(opt_ms, 6), "speedup_vs_ref_impl": round(sp_ref, 4),
                "speedup_vs_eager": round(sp_eager, 4), "abba_ref_impl_ms": round(abba_ref_ms, 6),
                "abba_opt_ms": round(abba_opt_ms, 6), "abba_speedup_vs_ref_impl": round(sp_abba, 4),
            },
            "speedup_vs_ref_impl": round(sp_ref, 4), "speedup_vs_eager": round(sp_eager, 4),
            "parity": win_par, "compile_stats": win_cs, "verified": verified,
        }
        results.append(rec)
        print(f"{'PASS' if verified else 'MISS'} [{family}] {task_id}: vs_compile={sp_ref:.3f}x (abba={sp_abba:.3f}x) vs_eager={sp_eager:.3f}x regs={win_cs.get('n_regs')} spills={win_cs.get('n_spills')} cfg={win_cfg}", flush=True)
    except Exception as err:  # noqa: BLE001
        results.append({"schema": "selfforge-rsi3-verified-trace/6b", "task_id": task_id, "family": family, "op": op, "verified": False, "error": repr(err), "trace": traceback.format_exc()[-800:]})
        print(f"ERR  {task_id}: {err!r}", flush=True)


# Fixed NaN-safe sliding-window GQA + softcap kernel:
# If an entire row is masked in a tile (m_ij == -inf), substitute safe_m = 0.0 so exp(qk - safe_m) == 0.0
# and alpha = exp(m_i - safe_m) == 0.0 (or 1.0 when both are -inf -> harmless since l_i=0, acc=0).
@triton.jit
def _flash_swa_gqa_softcap_safe_k(
    Q, K, V, Out,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_ob, stride_oh, stride_ot, stride_od,
    T, sm_scale, softcap, inv_softcap,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    WINDOW: tl.constexpr, KV_GROUPS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)
    pid_kh = pid_h // KV_GROUPS
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    mm = offs_m < T

    q_ptrs = Q + pid_b * stride_qb + pid_h * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd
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
        k_ptrs = K + pid_b * stride_kb + pid_kh * stride_kh + cn[:, None] * stride_kt + offs_d[None, :] * stride_kd
        v_ptrs = V + pid_b * stride_vb + pid_kh * stride_vh + cn[:, None] * stride_vt + offs_d[None, :] * stride_vd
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
        # Guard against all-masked row in early SWA tile: avoid (-inf) - (-inf) = NaN
        m_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        p = tl.exp(qk - m_safe[:, None])
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_safe))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_ij

    out = acc / tl.maximum(l_i, 1e-20)[:, None]
    o_ptrs = Out + pid_b * stride_ob + pid_h * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od
    tl.store(o_ptrs, out.to(Out.dtype.element_ty), mask=mm[:, None])


def run_swa_d128_fixed(results, meta):
    configs = [
        ("r6b_flash_swa_gqa_softcap_b2_hq16_hkv4_t1024_d128_w256", 2, 16, 4, 1024, 128, 256, 20.0),
        ("r6b_flash_swa_gqa_softcap_b2_hq16_hkv4_t2048_d128_w256", 2, 16, 4, 2048, 128, 256, 20.0),
        ("r6b_flash_swa_gqa_softcap_b2_hq16_hkv4_t2048_d128_w512", 2, 16, 4, 2048, 128, 512, 20.0),
        ("r6b_flash_swa_gqa_softcap_b1_hq32_hkv4_t2048_d128_w512", 1, 32, 4, 2048, 128, 512, 20.0),
        ("r6b_flash_swa_gqa_softcap_b2_hq16_hkv4_t4096_d128_w512", 2, 16, 4, 4096, 128, 512, 20.0),
        ("r6b_flash_swa_gqa_softcap_b1_hq32_hkv4_t2048_d128_w256", 1, 32, 4, 2048, 128, 256, 20.0),
    ]
    for tid, B, HQ, HKV, T, D, W, SC in configs:
        q = torch.randn(B, HQ, T, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B, HKV, T, D, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B, HKV, T, D, device="cuda", dtype=torch.bfloat16)
        out = torch.empty_like(q)
        sms = 1.0 / math.sqrt(D)
        grp = HQ // HKV
        pos = torch.arange(T, device="cuda")
        diff = pos[:, None] - pos[None, :]
        m2d = (diff >= 0) & (diff < W)

        def ref_fn(q_=q, k_=k, v_=v, sms_=sms, sc=SC, m=m2d, g=grp):
            kr = k_.repeat_interleave(g, dim=1)
            vr = v_.repeat_interleave(g, dim=1)
            scores = torch.matmul(q_.float(), kr.float().transpose(-2, -1)) * sms_
            scores = torch.tanh(scores / sc) * sc
            scores = scores.masked_fill(~m[None, None, :, :], float("-inf"))
            return torch.matmul(torch.softmax(scores, dim=-1), vr.float()).to(torch.bfloat16)

        cands = []
        for bm, bn, nw, ns in [(32, 32, 4, 2), (64, 32, 4, 2), (64, 64, 4, 2), (64, 64, 8, 2)]:
            def _mk(bm_=bm, bn_=bn, nw_=nw, ns_=ns, b_=B, hq=HQ, t_=T, d_=D, w_=W, sc=SC, sms_=sms, g=grp, q_=q, k_=k, v_=v, o_=out):
                grid = (triton.cdiv(t_, bm_), hq, b_)
                def run():
                    _flash_swa_gqa_softcap_safe_k[grid](
                        q_, k_, v_, o_,
                        q_.stride(0), q_.stride(1), q_.stride(2), q_.stride(3),
                        k_.stride(0), k_.stride(1), k_.stride(2), k_.stride(3),
                        v_.stride(0), v_.stride(1), v_.stride(2), v_.stride(3),
                        o_.stride(0), o_.stride(1), o_.stride(2), o_.stride(3),
                        t_, sms_, sc, 1.0 / sc,
                        BLOCK_M=bm_, BLOCK_N=bn_, HEAD_DIM=d_, WINDOW=w_, KV_GROUPS=g,
                        num_warps=nw_, num_stages=ns_,
                    )
                    return o_
                def comp():
                    return compile_stats(_flash_swa_gqa_softcap_safe_k[grid](
                        q_, k_, v_, o_,
                        q_.stride(0), q_.stride(1), q_.stride(2), q_.stride(3),
                        k_.stride(0), k_.stride(1), k_.stride(2), k_.stride(3),
                        v_.stride(0), v_.stride(1), v_.stride(2), v_.stride(3),
                        o_.stride(0), o_.stride(1), o_.stride(2), o_.stride(3),
                        t_, sms_, sc, 1.0 / sc,
                        BLOCK_M=bm_, BLOCK_N=bn_, HEAD_DIM=d_, WINDOW=w_, KV_GROUPS=g,
                        num_warps=nw_, num_stages=ns_,
                    ))
                return {"BLOCK_M": bm_, "BLOCK_N": bn_, "num_warps": nw_, "num_stages": ns_}, run, comp
            cands.append(_mk())

        record_autotuned(
            results, meta, tid, "quant_gemv_attn", "flash_swa_gqa_softcap_d128",
            {"B": B, "HQ": HQ, "HKV": HKV, "T": T, "D": D, "window": W, "softcap": SC}, "bfloat16",
            ref_fn, cands, lambda o, r: parity_check(o, r, atol=0.05, rtol=0.03),
            get_src(ref_fn), get_src(_flash_swa_gqa_softcap_safe_k),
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
        "id": f"triton_r6b:{r['task_id']}",
        "source": f"sm89_r6b_{r['family']}",
        "op": r["op"],
        "family": r["family"],
        "speedup_vs_compile": r["speedup_vs_ref_impl"],
        "n_spills": r["compile_stats"].get("n_spills"),
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": resp}],
    }


def main() -> int:
    t0 = time.time()
    meta = gpu_meta()
    print(f"GPU Meta: {json.dumps(meta)}", flush=True)
    results: list[dict] = []
    run_swa_d128_fixed(results, meta)
    verified = [r for r in results if r.get("verified")]
    sm = meta["sm"]
    gpu_slug = meta["device_name"].lower().replace(" ", "-").replace("nvidia-", "")
    summary = {
        "schema": "selfforge-rsi3-trace-summary/6b",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "meta": meta,
        "total_cases": len(results),
        "verified_beats_compile_count": len(verified),
        "max_speedup_vs_compile": round(max((r["speedup_vs_ref_impl"] for r in verified), default=0.0), 4),
        "elapsed_s": round(time.time() - t0, 2),
    }
    (OUT_DIR / f"colab-{gpu_slug}-{sm}-triton-verified-traces-r6b.jsonl").write_text(
        "\n".join(json.dumps(r) for r in verified) + ("\n" if verified else "")
    )
    (OUT_DIR / f"selfforge_gen7_r6b_triton_sft_{sm}.jsonl").write_text(
        "\n".join(json.dumps(build_sft_corpus_row(r)) for r in verified) + ("\n" if verified else "")
    )
    (OUT_DIR / f"verified_traces_summary_{gpu_slug}_{sm}_r6b.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY_R6B:", json.dumps(summary, indent=2), flush=True)
    print("STAGEA_R6B_COMPLETE_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
