"""CPU algebra + Triton interpreter CI; real CUDA parity runs on the GPU workflow."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import fused_lora_backward as fl
import gen81_train as gt


def _pair(i, o, r, device="cpu"):
    return tuple(torch.nn.Parameter(torch.randn(*shape, device=device) * 0.15)
                 for shape in ((r, i), (o, r)))


def _ordinary(x, base, a, b, scale):
    z = F.linear(x, a.bfloat16())
    output = torch.addmm(base.reshape(-1, b.shape[0]), z.reshape(-1, a.shape[0]), b.bfloat16().T, alpha=scale)
    return output.reshape_as(base)


@pytest.mark.parametrize("recompute", [False, True])
def test_bf16_autograd_noncontiguous_input_and_base_chain(recompute):
    torch.manual_seed(15)
    a, b = _pair(31, 29, 7)
    a0, b0 = [p.detach().clone().requires_grad_() for p in (a, b)]
    x0 = torch.randn(5, 2, 31, dtype=torch.bfloat16).transpose(0, 1).detach().requires_grad_()
    x = x0.detach().clone().requires_grad_()
    base = torch.randn(29, 31, dtype=torch.bfloat16) * 0.2
    g = torch.randn(2, 5, 29, dtype=torch.bfloat16)
    expect = _ordinary(x0, F.linear(x0, base), a0, b0, 0.5)
    actual = fl.fused_lora_add(x, F.linear(x, base), a, b, 0.5, recompute_rank=recompute)
    torch.testing.assert_close(actual, expect, atol=0, rtol=0)
    expect.backward(g)
    actual.backward(g)
    torch.testing.assert_close(x.grad, x0.grad, atol=0.016, rtol=0.02)
    for p, ref in zip((a, b), (a0, b0), strict=True):
        assert p.grad.dtype == torch.float32
        torch.testing.assert_close(p.grad, ref.grad, atol=0.016, rtol=0.02)


def _window_micro(xs, pair, window, *, mode):
    a, b = pair

    def block(x):
        return fl.fused_lora_add(x, torch.zeros((*x.shape[:-1], b.shape[0]), dtype=x.dtype, device=x.device),
                                 a, b, 1.0, recompute_rank=True)

    saved_tensors = (torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t)
                     if mode == "hooks" else nullcontext())
    with window, saved_tensors:
        for x, coeff in xs:
            y = fl.checkpoint_block(block, x, enabled=mode == "checkpoint")
            y.float().sum().mul(coeff).backward()
            assert a.grad is None and b.grad is None
    return a.grad.clone(), b.grad.clone()


@pytest.mark.parametrize("mode", ["eager", "checkpoint", "hooks"])
def test_window_matches_autograd_and_does_not_double_count_checkpoint_replay(mode):
    torch.manual_seed(21)
    a, b = _pair(21, 14, 5)
    ar, br = [p.detach().clone().requires_grad_() for p in (a, b)]
    xs = [(torch.randn(n, 21, dtype=torch.bfloat16), c) for n, c in ((13, 1.0), (3, -0.5), (23, 2.0))]
    for x, coeff in xs:
        fl.fused_lora_add(x, x.new_zeros((x.shape[0], 14)), ar, br, 1.0, recompute_rank=True).float().sum().mul(
            coeff).backward()
    window = fl.GradientWindow([(a, b)])
    result = _window_micro(xs, (a, b), window, mode=mode)
    for got, expected in zip(result, (ar.grad, br.grad), strict=True):
        torch.testing.assert_close(got, expected, atol=3e-5, rtol=3e-5)
    for p in (a, b):
        p.grad = None
    second = _window_micro(xs, (a, b), window, mode=mode)
    for got, expected in zip(second, result, strict=True):
        torch.testing.assert_close(got, expected, atol=0, rtol=0)


def test_partial_window_is_discarded_and_unused_pairs_stay_unset():
    a, b = _pair(9, 11, 4)
    c, d = _pair(9, 11, 4)
    x = torch.ones(6, 9, dtype=torch.bfloat16)
    base = x.new_zeros((6, 11))
    with pytest.raises(RuntimeError, match="discard step"):
        with fl.GradientWindow([(a, b), (c, d)]):
            fl.fused_lora_add(x, base, a, b, 1).sum().backward()
            raise RuntimeError("discard step")
    assert all(p.grad is None for p in (a, b, c, d))
    with fl.GradientWindow([(a, b), (c, d)]):
        fl.fused_lora_add(x, base, a, b, 1).sum().backward()
        fl.fused_lora_add(x, base, a, b, 1).sum().backward()
    assert a.grad is not None and b.grad is not None and c.grad is None and d.grad is None


def test_rank_replay_drops_one_saved_activation_without_changing_gradients():
    torch.manual_seed(9)
    x = torch.randn(17, 13, dtype=torch.bfloat16, requires_grad=True)
    a, b = _pair(13, 11, 5)
    base = x.new_zeros((17, 11))
    output = {}
    for replay in (False, True):
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved.append(t.shape), t)[1], lambda t: t):
            value = fl.fused_lora_add(x, base, a, b, 1, recompute_rank=replay)
        output[replay] = (saved, torch.autograd.grad(value.float().sum(), (x, a, b)))
    assert torch.Size([17, 5]) in output[False][0] and torch.Size([17, 5]) not in output[True][0]
    for got, expected in zip(output[True][1], output[False][1], strict=True):
        torch.testing.assert_close(got, expected, atol=0, rtol=0)


def test_checkpoint_rng_and_frozen_inputs():
    layer = torch.nn.Linear(7, 7)
    x = torch.randn(3, 7)  # no input grad (as with frozen embeddings)

    def block(t):
        return F.dropout(layer(t), p=0.4, training=True).square()

    torch.manual_seed(5)
    eager = torch.autograd.grad(block(x).sum(), layer.weight)[0]
    torch.manual_seed(5)
    replay = torch.autograd.grad(fl.checkpoint_block(block, x).sum(), layer.weight)[0]
    torch.testing.assert_close(eager, replay, atol=0, rtol=0)


@pytest.mark.parametrize("scalar", [False, True])
def test_fp8_frozen_cpu_forward_and_transposed_input_derivative(scalar):
    torch.manual_seed(19)
    codes = torch.randn(147, 131).to(torch.float8_e4m3fn)
    scales = torch.tensor(0.25) if scalar else torch.tensor([[0.25, 0.125], [0.0625, 0.5]])
    x = torch.randn(2, 3, 131, dtype=torch.bfloat16, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    weight = fl.dequantize_e4m3(codes, scales)
    y = fl.frozen_fp8_linear(x, codes, scales)
    reference = F.linear(ref_x, weight)
    torch.testing.assert_close(y, reference, rtol=0, atol=0)
    g = torch.randn_like(y)
    y.backward(g)
    reference.backward(g)
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=0, atol=0)


def test_real_gen81_optimizer_loop_uses_fused_gradient_window():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(17, 12, dtype=torch.bfloat16)
            self.proj = torch.nn.Linear(12, 17, dtype=torch.bfloat16)

        def forward(self, input_ids, **_):
            return SimpleNamespace(logits=self.proj(self.emb(input_ids)))

    model = Model()
    adapter = gt.attach_lora(model, rank=4, alpha=4, target_modules="^proj$", seed=1,
                             fused=True, recompute_rank=True)
    tensor = adapter.wraps["proj"].b
    samples = [{"group": None, "prompt_ids": [1], "completion_ids": [2, 3]},
               {"group": None, "prompt_ids": [2], "completion_ids": [3]}]

    def loss(model, row):
        batch = row["tensors"]
        pred = model(batch["ids"]).logits
        return pred.float().square().sum(), float(batch["count"])

    history = gt.fit(model, adapter.parameters(), [samples], gt.Credit(), loss, None, lr=0.01, warmup=0,
                     schedule="constant", weight_decay=0.0, clip=1, seed=5, gen8=False,
                     fused_factors=adapter.fused_factors())
    assert len(history) == 1 and tensor.detach().abs().sum() > 0


_INTERPRETER = r'''
import sys
sys.path.insert(0, sys.argv[1])
import torch
import fused_lora_backward as fl
# FP16 interpreter operand types avoid NumPy's raw uint16 BF16 dot semantics.
# The CUDA suite separately exercises the actual BF16 operand type.
torch.manual_seed(9)
for m in (41, 1041):
    i, o, r = 33, 29, 19
    x, dy, z, dz = [torch.randn(*s, dtype=torch.float16) for s in ((m,i),(m,o),(m,r),(m,r))]
    a, b = torch.empty(r,i), torch.empty(o,r)
    for add in (False, True):
        fl.factor_gradients(x, dy, z, dz, a, b, 0.25, add=add, backend="triton")
        scale = 0.5 if add else 0.25
        torch.testing.assert_close(a, (dz.T.float() @ x.float()) * scale, atol=0.0002, rtol=0.00005)
        torch.testing.assert_close(b, (dy.T.float() @ z.float()) * scale, atol=0.0002, rtol=0.00005)
'''


@pytest.mark.skipif(importlib.util.find_spec("triton") is None, reason="Triton unavailable")
def test_fused_kernel_tiles_and_split_m_in_cpu_interpreter():
    result = subprocess.run([sys.executable, "-c", _INTERPRETER, str(SCRIPTS)],
                            env=dict(os.environ, TRITON_INTERPRET="1"), capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires physical SM80+ GPU")
@pytest.mark.parametrize("storage", ["bf16", "fp8"])
def test_cuda_tail_tiles_and_split_m_with_frozen_base(storage):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires native BF16")
    pytest.importorskip("triton")
    torch.manual_seed(13)
    code = torch.randn(145, 131, device="cuda").to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.25, 0.5], [0.125, 0.0625]], device="cuda")
    weight = fl.dequantize_e4m3(code, scale)
    a, b = _pair(131, 145, 19, "cuda")
    a0, b0 = [p.detach().clone().requires_grad_() for p in (a, b)]
    for m in (49, 1057):
        x = torch.randn(m, 131, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        x0 = x.detach().clone().requires_grad_()
        for p in (a, b, a0, b0):
            p.grad = None
        with fl.GradientWindow([(a, b)]):
            base = fl.frozen_fp8_linear(x, code, scale) if storage == "fp8" else F.linear(x, weight)
            got = fl.fused_lora_add(x, base, a, b, 0.5, recompute_rank=True)
            ref = _ordinary(x0, F.linear(x0, weight), a0, b0, 0.5)
            torch.testing.assert_close(got, ref, atol=0.07, rtol=0.025)
            g = torch.randn_like(got)
            got.backward(g)
        ref.backward(g)
        torch.testing.assert_close(x.grad, x0.grad, atol=0.12, rtol=0.03)
        for p, ref_p in zip((a, b), (a0, b0), strict=True):
            torch.testing.assert_close(p.grad, ref_p.grad, atol=0.35, rtol=0.035)
