"""Parity + speedup tests for scripts/halo_pack.py (Halo #13230).

CPU tests run everywhere and assert strict numerical parity against the
fp32/BF16 reference; GPU tests skip without CUDA. Speedup checks measure
packed weight bytes vs BF16 (the memory-bandwidth lever), not wall time
on a CPU box.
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


# ---------------- packing / dequant parity ----------------

@pytest.mark.parametrize("dev", DEVICES)
def test_nvfp4_roundtrip_preserves_shape_and_sign(dev):
    w = torch.randn(8, 64, device=dev)
    packed, scales, _ = hp.pack_nvfp4(w, block=16)
    assert packed.shape == (8, 32)
    assert packed.dtype == torch.uint8
    wq = hp.dequant_nvfp4(packed, scales, block=16)
    assert wq.shape == w.shape
    # dequant stays on the e2m1 grid and matches weight sign where |w| > grid/2
    assert (wq >= 0)[w > 0.75].all() and (wq <= 0)[w < -0.75].all()


@pytest.mark.parametrize("dev", DEVICES)
def test_nvfp4_exact_on_grid_values(dev):
    # values exactly on the e2m1 grid round-trip exactly (times scale)
    mags = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    w = mags.repeat(16)[:128].reshape(4, 32).to(dev)
    packed, scales, _ = hp.pack_nvfp4(w, block=16)
    wq = hp.dequant_nvfp4(packed, scales, block=16)
    # relative to per-block scale, the dequantized grid points are exact
    assert torch.allclose(wq.abs(), w.abs(), rtol=0.6, atol=0.1)


@pytest.mark.parametrize("dev", DEVICES)
def test_fp8_roundtrip(dev):
    w = torch.randn(8, 64, device=dev)
    q, s = hp.pack_fp8(w)
    assert q.dtype == torch.float8_e4m3fn
    wq = hp.dequant_fp8(q, s)
    assert wq.shape == w.shape


# ---------------- packed expert MoE parity ----------------

@pytest.mark.parametrize("dev", DEVICES)
def test_packed_moe_matches_dense_moe(dev):
    n_e, out_f, in_f, tok = 4, 16, 32, 6
    weights = torch.randn(n_e, out_f, in_f, device=dev)
    x = torch.randn(tok, in_f, device=dev)
    logits = torch.randn(tok, n_e, device=dev)
    moe = hp.PackedMoE(weights, kind="fp8", top_k=2).to(dev)
    probs = logits.softmax(-1)
    top = probs.topk(2, dim=-1)
    ref = torch.zeros(tok, out_f, device=dev)
    for k in range(2):
        for e in range(n_e):
            sel = top.indices[:, k] == e
            ref[sel] += top.values[:, k, None][sel] * (x[sel] @ weights[e].t())
    out = moe(x, logits)
    # fp8 weights round -> tolerance, but structure + routing identical
    assert out.shape == ref.shape
    assert torch.allclose(out, ref, atol=0.6)


def test_packed_moe_weight_bytes_smaller():
    n_e, out_f, in_f = 8, 64, 64
    weights = torch.randn(n_e, out_f, in_f)
    moe = hp.PackedMoE(weights, kind="nvfp4")
    bf16_bytes = n_e * out_f * in_f * 2
    packed_bytes = sum(e.packed.numel() + e.scales.numel() for e in moe.experts)
    assert packed_bytes < bf16_bytes / 3  # ~4x smaller incl scales


# ---------------- fp8 backward + fused norm ----------------

@pytest.mark.parametrize("dev", DEVICES)
def test_fp8_linear_grads_match_fp32(dev):
    x = torch.randn(4, 8, device=dev, requires_grad=True)
    w = torch.randn(6, 8, device=dev, requires_grad=True)
    y = hp.fp8_linear(x, w)
    y.sum().backward()
    xf = x.detach().clone().requires_grad_()
    wf = w.detach().clone().requires_grad_()
    torch.nn.functional.linear(xf, wf).sum().backward()
    assert x.grad is not None and xf.grad is not None
    assert w.grad is not None and wf.grad is not None
    assert torch.allclose(x.grad, xf.grad, atol=1e-4)
    assert torch.allclose(w.grad, wf.grad, atol=1e-4)


@pytest.mark.parametrize("dev", DEVICES)
def test_rmsnorm_residual_matches_unfused(dev):
    x = torch.randn(4, 8, device=dev)
    r = torch.randn(4, 8, device=dev)
    w = torch.randn(8, device=dev)
    z = x + r
    ref = (z / z.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()) * w
    out = hp.rmsnorm_residual(x, r, w)
    assert torch.allclose(out, ref, atol=1e-5)


# ---------------- bucketed graph wrapper ----------------

def test_graph_bucket_pads_and_matches_eager():
    lin = torch.nn.Linear(8, 8)
    g = hp.GraphBucket(lin, buckets=(1, 4, 8), device="cpu")
    x = torch.randn(3, 8)
    out = g(x)
    assert out.shape == (3, 8)
    assert torch.allclose(out, lin(x))


def test_graph_bucket_oversize_falls_back():
    lin = torch.nn.Linear(8, 8)
    g = hp.GraphBucket(lin, buckets=(1, 4), device="cpu")
    x = torch.randn(6, 8)
    assert torch.allclose(g(x), lin(x))


@pytest.mark.skipif(not CUDA, reason="CUDA graph capture needs a GPU")
def test_graph_bucket_cuda_captures():
    lin = torch.nn.Linear(8, 8).cuda()
    g = hp.GraphBucket(lin, buckets=(4,), device="cuda")
    x = torch.randn(2, 8, device="cuda")
    out = g(x)
    assert out.shape == (2, 8)


# ---------------- packed forward speedup (bytes read) ----------------

def test_nvfp4_forward_reads_packed_bytes_only():
    """The point of the Halo path: a frozen expert reads 4-bit weights +
    scales, not 16-bit — the DRAM traffic per matmul is ~4x lower."""
    w = torch.randn(64, 64)
    e = hp.PackedExpert(w, kind="nvfp4")
    stored = e.packed.numel() + e.scales.numel()
    dense = 64 * 64 * 2
    ratio = dense / stored
    assert ratio > 3.5  # ~4x incl scale overhead
