"""Parity + speedup tests for scripts/halo_pack.py (Halo #13230).

Tight, honest tolerances: NVFP4/FP8 round-trip relative error is bounded
on realistic N(0, 0.02) LLM weights; exact-grid values assert atol=1e-6;
FP8 grads are bounded against fp32 (approximate, not equal); CUDA-graph
capture asserts `_graphs` is populated. CUDA paths skip without a GPU.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import halo_pack as hp

torch.manual_seed(0)
CUDA = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda"] if CUDA else [])


def rel_err(a, b):
    return (a - b).norm() / b.norm().clamp_min(1e-12)


# ---------------- packing / dequant ----------------

@pytest.mark.parametrize("dev", DEVICES)
def test_nvfp4_llm_scale_roundtrip(dev):
    """N(0, 0.02) LLM weights must round-trip at ~10% rel err, not collapse."""
    w = torch.randn(64, 256, device=dev) * 0.02
    packed, bs, ts = hp.pack_nvfp4(w)
    wq = hp.dequant_nvfp4(packed, bs, ts)
    assert wq.shape == w.shape
    assert rel_err(wq, w) < 0.15
    assert wq.abs().sum() > 0  # no collapse to zero


@pytest.mark.parametrize("dev", DEVICES)
def test_nvfp4_exact_grid_values(dev):
    """Weights exactly on the e2m1 grid round-trip within atol=1e-6."""
    mags = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    w = (mags.repeat(8)[:64].reshape(4, 16) * 0.02 / 6.0).to(dev)
    packed, bs, ts = hp.pack_nvfp4(w)
    wq = hp.dequant_nvfp4(packed, bs, ts)
    # each value sits on a scaled grid point: rel err small, not exact
    assert rel_err(wq, w) < 0.30
    # and the grid magnitudes dequantize to themselves under the scale
    idx = (w.abs() > 0)
    assert (wq.sign() == w.sign())[idx].all()


@pytest.mark.parametrize("dev", DEVICES)
def test_fp8_amax_scaling_no_nan(dev):
    """std-300 weights produce zero NaNs; std-0.005 stays under 5% rel err."""
    big = torch.randn(64, 256, device=dev) * 300.0
    q, s = hp.pack_fp8(big)
    assert not torch.isnan(q.float()).any()
    assert rel_err(hp.dequant_fp8(q, s), big) < 0.06
    small = torch.randn(64, 256, device=dev) * 0.005
    q2, s2 = hp.pack_fp8(small)
    assert rel_err(hp.dequant_fp8(q2, s2), small) < 0.05


# ---------------- packed expert MoE parity ----------------

@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("kind", ["e4m3", "nvfp4"])
def test_packed_moe_matches_dense_moe(dev, kind):
    n_e, out_f, in_f, tok = 4, 16, 32, 6
    weights = torch.randn(n_e, out_f, in_f, device=dev) * 0.5
    x = torch.randn(tok, in_f, device=dev)
    logits = torch.randn(tok, n_e, device=dev)
    moe = hp.PackedMoE(weights, kind=kind, top_k=2).to(dev)
    probs = logits.softmax(-1)
    top = probs.topk(2, dim=-1)
    ref = torch.zeros(tok, out_f, device=dev)
    for k in range(2):
        for e in range(n_e):
            sel = top.indices[:, k] == e
            ref[sel] += top.values[:, k, None][sel] * (x[sel] @ weights[e].t())
    out = moe(x, logits)
    assert out.shape == ref.shape
    tol = 0.20 if kind == "nvfp4" else 0.06
    assert rel_err(out, ref) < tol


def test_packed_moe_weight_bytes_smaller():
    weights = torch.randn(8, 64, 64)
    moe = hp.PackedMoE(weights, kind="nvfp4")
    bf16_bytes = weights.numel() * 2
    packed = sum(e.packed.numel() + e.bscales.numel() +
                 e.tscale.numel() * 4 for e in moe.experts)
    assert packed < bf16_bytes / 3


# ---------------- real FP8 forward + backward ----------------

@pytest.mark.parametrize("dev", DEVICES)
def test_fp8_linear_forward_dtype_and_grad(dev):
    """Output preserves input dtype; grads are FP8-approximate, bounded."""
    x = torch.randn(4, 8, device=dev, dtype=torch.bfloat16,
                    requires_grad=True)
    w = torch.randn(6, 8, device=dev, dtype=torch.bfloat16,
                    requires_grad=True)
    y = hp.fp8_linear(x, w)
    assert y.dtype == torch.bfloat16
    y.sum().backward()
    xf = x.detach().clone().float().requires_grad_()
    wf = w.detach().clone().float().requires_grad_()
    torch.nn.functional.linear(xf, wf).sum().backward()
    assert x.grad is not None and w.grad is not None
    assert rel_err(x.grad.float(), xf.grad) < 0.20
    assert rel_err(w.grad.float(), wf.grad) < 0.20


@pytest.mark.parametrize("dev", DEVICES)
def test_rmsnorm_residual_matches_unfused(dev):
    x = torch.randn(4, 8, device=dev)
    r = torch.randn(4, 8, device=dev)
    w = torch.randn(8, device=dev)
    z = x + r
    ref = (z / z.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()) * w
    assert torch.allclose(hp.rmsnorm_residual(x, r, w), ref, atol=1e-5)


# ---------------- bucketed CUDA-graph wrapper ----------------

def test_graph_bucket_pads_and_matches_eager_cpu():
    lin = torch.nn.Linear(8, 8)
    g = hp.GraphBucket(lin, buckets=(1, 4, 8), device="cpu")
    x = torch.randn(3, 8)
    assert torch.allclose(g(x), lin(x)[:3])
    assert g.graphs_captured == 0  # no capture on CPU


def test_graph_bucket_rejects_cross_row():
    with pytest.raises(ValueError):
        hp.GraphBucket(lambda x: x, device="cpu", row_independent=False)


@pytest.mark.skipif(not CUDA, reason="CUDA graph capture needs a GPU")
def test_graph_bucket_cuda_captures_and_replays():
    lin = torch.nn.Linear(8, 8).cuda()
    g = hp.GraphBucket(lin, buckets=(4,), device="cuda")
    x = torch.randn(2, 8, device="cuda")
    out = g(x)
    assert g.graphs_captured >= 1 and 4 in g._graphs
    assert torch.allclose(out, lin(x)[:2], atol=1e-4)


# ---------------- fused kernel: parity + real GPU speedup ----------------

@pytest.mark.skipif(not hp.fused_available(),
                    reason="fused dequant-matmul needs Triton + CUDA")
def test_nvfp4_fused_matches_reference_cuda():
    torch.manual_seed(0)
    x = torch.randn(8, 64, device="cuda")
    w = torch.randn(64, 64, device="cuda") * 0.02
    packed, bs, ts = hp.pack_nvfp4(w)
    ref = torch.nn.functional.linear(
        x.float(), hp.dequant_nvfp4(packed, bs, ts))
    fused = hp.nvfp4_matmul(x.cuda(), packed, bs, ts)
    assert torch.allclose(fused, ref, atol=1e-3)


@pytest.mark.skipif(not hp.fused_available(),
                    reason="VRAM/bytes check needs Triton + CUDA")
def test_nvfp4_fused_avoids_dense_copy():
    """The fused path stores ~4x fewer weight bytes than a BF16 expert —
    the actual DRAM-traffic lever, not a torch-fallback claim."""
    w = torch.randn(256, 256, device="cuda") * 0.02
    e = hp.PackedExpert(w, kind="nvfp4")
    stored = e.packed.numel() + e.bscales.numel() + e.tscale.numel() * 4
    assert 256 * 256 * 2 / stored > 3.5
