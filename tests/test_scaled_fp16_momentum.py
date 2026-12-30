"""1,024x-scaled FP16 momentum optimizer state (WB #15724 recipe 341)."""
import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
from scaled_fp16_momentum import DEFAULT_SCALE, ScaledFP16AdamW, ScaledSGDMomentum


def _linear(seed=0):
    torch.manual_seed(seed)
    return torch.nn.Linear(8, 4)


def _step(model, opt, iters, scale=1.0):
    for _ in range(iters):
        x = torch.randn(2, 8) * scale
        loss = model(x).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return loss


def _drive(opt, param, grad, steps):
    """Step on a fixed gradient, so the expected update is known exactly."""
    for _ in range(steps):
        param.grad = grad.clone()
        opt.step()


def test_exp_avg_stored_fp16_at_scale():
    model = _linear()
    opt = ScaledFP16AdamW(model.parameters(), lr=1e-3)
    _step(model, opt, 2)
    for p in model.parameters():
        buf = opt.state[p]["exp_avg"]
        assert buf.dtype == torch.float16
        assert torch.isfinite(buf).all()


def test_scaled_buffer_matches_true_first_moment():
    torch.manual_seed(0)
    model = _linear()
    opt = ScaledFP16AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(2, 8)
    loss = model(x).pow(2).mean()
    loss.backward()
    opt.step()
    p = next(model.parameters())
    buf = opt.state[p]["exp_avg"]
    # beta1=0.9: exp_avg = 0.1 * grad, stored * 1024.
    expected = 0.1 * p.grad * DEFAULT_SCALE
    assert torch.allclose(buf.float(), expected, rtol=1e-3, atol=1e-6)


def test_parity_with_plain_adamw():
    torch.manual_seed(1)
    ref, wrapped = _linear(1), _linear(1)
    o_ref = torch.optim.AdamW(ref.parameters(), lr=1e-2, weight_decay=0.01)
    o_new = ScaledFP16AdamW(wrapped.parameters(), lr=1e-2, weight_decay=0.01)
    for _ in range(25):
        x = torch.randn(4, 8)
        for model, opt in ((ref, o_ref), (wrapped, o_new)):
            loss = model(x).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    for p_ref, p_new in zip(ref.parameters(), wrapped.parameters()):
        assert torch.allclose(p_ref, p_new, rtol=2e-2, atol=1e-4)


def test_small_gradients_match_plain_adamw():
    """Small gradients must not inflate the step.

    With exp_avg_sq in scaled FP16, (1 - beta2) * grad**2 rounded to zero on
    every step for |grad| < ~1.7e-4, so the last four entries moved 5-9x as
    far as plain AdamW over these 200 steps.
    """
    grad = torch.tensor([1e-2, -1e-3, 1e-4, -1e-5, 1e-6, -1e-7])
    ref, new = (torch.nn.Parameter(torch.zeros(6)) for _ in range(2))
    _drive(torch.optim.AdamW([ref], lr=1e-3, weight_decay=0.0), ref, grad, 200)
    _drive(ScaledFP16AdamW([new], lr=1e-3, weight_decay=0.0), new, grad, 200)
    assert torch.allclose(new, ref, rtol=1e-2, atol=0.0)


def test_subnormal_first_moment_rescued_by_scale():
    # Single step: exp_avg = 0.1 * grad reaches 1e-8, which unscaled FP16
    # rounds to zero and the 1024x scale keeps.
    grad = torch.tensor([3e-4, 1e-5, 1e-7])
    ref, new = (torch.nn.Parameter(torch.zeros(3)) for _ in range(2))
    o_ref = torch.optim.AdamW([ref], lr=1e-3)
    o_new = ScaledFP16AdamW([new], lr=1e-3)
    _drive(o_ref, ref, grad, 1)
    _drive(o_new, new, grad, 1)
    true = o_ref.state[ref]["exp_avg"]
    assert true.half()[-1] == 0  # really lost without the scale
    buf = o_new.state[new]["exp_avg"]
    assert torch.allclose(buf.float() / DEFAULT_SCALE, true, rtol=1e-2, atol=0.0)


def test_tiny_gradients_stay_finite():
    model = _linear()
    opt = ScaledFP16AdamW(model.parameters(), lr=1e-3)
    _step(model, opt, 30, scale=3e-3)
    for p in model.parameters():
        assert torch.isfinite(p).all()
        buf = opt.state[p]["exp_avg"]
        assert torch.isfinite(buf).all()
        assert buf.float().abs().max() > 0


def test_huge_gradient_saturates_instead_of_overflowing():
    # exp_avg = 0.1 * 1000 = 100, past FP16's 65504 / 1024 = 64 limit.
    p = torch.nn.Parameter(torch.zeros(2))
    opt = ScaledFP16AdamW([p], lr=1e-3)
    _drive(opt, p, torch.tensor([1e3, -1e3]), 3)
    assert torch.isfinite(opt.state[p]["exp_avg"]).all()
    assert torch.isfinite(p).all()


def test_only_the_first_moment_is_compressed():
    model = _linear()
    opt = ScaledFP16AdamW(model.parameters(), lr=1e-3)
    _step(model, opt, 3)
    for p in model.parameters():
        assert opt.state[p]["exp_avg"].dtype == torch.float16
        assert opt.state[p]["exp_avg_sq"].dtype == torch.float32


@pytest.mark.parametrize("amsgrad", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_params_step(dtype, amsgrad):
    # AdamW refuses an exp_avg whose dtype differs from the grad's.
    p = torch.nn.Parameter(torch.zeros(3, dtype=dtype))
    grad = torch.tensor([1.0, -0.5, 0.25], dtype=dtype)
    opt = ScaledFP16AdamW([p], lr=1e-3, weight_decay=0.0, amsgrad=amsgrad)
    _drive(opt, p, grad, 5)
    st = opt.state[p]
    assert p.dtype == dtype
    assert torch.allclose(p.float(), -5e-3 * grad.sign().float(), rtol=5e-2)
    assert st["exp_avg"].dtype == torch.float16
    scale = 1.0 if dtype == torch.float16 else DEFAULT_SCALE
    assert torch.allclose(st["exp_avg"].float() / scale,
                          (1 - 0.9 ** 5) * grad.float(), rtol=3e-2)
    # amsgrad divides by the running max, so it must not round in FP16 either.
    for key in ("exp_avg_sq", "max_exp_avg_sq") if amsgrad else ("exp_avg_sq",):
        assert st[key].dtype == torch.float32
        assert torch.allclose(st[key], (1 - 0.999 ** 5) * grad.float().square(), rtol=1e-2)


def test_sgd_momentum_buffer_scaled_fp16():
    model = _linear()
    opt = ScaledSGDMomentum(model.parameters(), lr=1e-2, momentum=0.9)
    _step(model, opt, 3)
    for p in model.parameters():
        buf = opt.state[p]["momentum_buffer"]
        assert buf.dtype == torch.float16
        assert torch.isfinite(buf).all()


def test_sgd_parity_with_plain_sgd():
    torch.manual_seed(2)
    ref, wrapped = _linear(2), _linear(2)
    o_ref = torch.optim.SGD(ref.parameters(), lr=1e-2, momentum=0.9)
    o_new = ScaledSGDMomentum(wrapped.parameters(), lr=1e-2, momentum=0.9)
    for _ in range(20):
        x = torch.randn(4, 8)
        for model, opt in ((ref, o_ref), (wrapped, o_new)):
            loss = model(x).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    for p_ref, p_new in zip(ref.parameters(), wrapped.parameters()):
        assert torch.allclose(p_ref, p_new, rtol=3e-2, atol=1e-4)


def test_state_dict_roundtrip_keeps_fp16():
    model = _linear()
    opt = ScaledFP16AdamW(model.parameters(), lr=1e-3)
    _step(model, opt, 2)
    sd = opt.state_dict()
    model2 = _linear(1)
    opt2 = ScaledFP16AdamW(model2.parameters(), lr=1e-3)
    opt2.load_state_dict(sd)
    for p in model2.parameters():
        assert opt2.state[p]["exp_avg"].dtype == torch.float16
        assert opt2.state[p]["exp_avg_sq"].dtype == torch.float32


def test_resumes_checkpoint_with_scaled_fp16_second_moment():
    """Older checkpoints hold exp_avg_sq as FP16 * 1024 and exp_avg as FP32."""
    grad = torch.tensor([0.5, -0.25, 0.1])
    ref, new = (torch.nn.Parameter(torch.zeros(3)) for _ in range(2))
    o_ref = torch.optim.AdamW([ref], lr=1e-3)
    _drive(o_ref, ref, grad, 5)

    old = copy.deepcopy(o_ref.state_dict())
    old["state"][0]["exp_avg_sq"] = (old["state"][0]["exp_avg_sq"] * DEFAULT_SCALE).half()
    with torch.no_grad():
        new.copy_(ref)
    o_new = ScaledFP16AdamW([new], lr=1e-3)
    o_new.load_state_dict(old)

    _drive(o_ref, ref, grad, 5)
    _drive(o_new, new, grad, 5)
    assert torch.allclose(new, ref, rtol=5e-3, atol=0.0)
    assert o_new.state[new]["exp_avg"].dtype == torch.float16
    assert o_new.state[new]["exp_avg_sq"].dtype == torch.float32
    assert torch.allclose(o_new.state[new]["exp_avg_sq"],
                          o_ref.state[ref]["exp_avg_sq"], rtol=2e-3, atol=0.0)


def test_sgd_state_dict_reload_keeps_fp16_buffer():
    model = _linear()
    opt = ScaledSGDMomentum(model.parameters(), lr=1e-2, momentum=0.9)
    _step(model, opt, 2, scale=4.0)
    model2 = _linear(1)
    opt2 = ScaledSGDMomentum(model2.parameters(), lr=1e-2, momentum=0.9)
    opt2.load_state_dict(opt.state_dict())
    for p in model2.parameters():
        buf = opt2.state[p]["momentum_buffer"]
        assert buf.dtype == torch.float16
        assert torch.isfinite(buf).all()


def test_sgd_reload_then_step_matches_uninterrupted_run():
    """A reloaded scaled-FP16 SGD must step like the uninterrupted run.

    If load_state_dict upcasts the 1024x-scaled fp16 buffer to fp32, step()
    reads it unscaled (1024x step) and rescales it into fp16 overflow.
    """
    torch.manual_seed(4)
    model = _linear(4)
    opt = ScaledSGDMomentum(model.parameters(), lr=1e-2, momentum=0.9)
    _step(model, opt, 3, scale=4.0)

    model2 = _linear(4)
    model2.load_state_dict(model.state_dict())
    opt2 = ScaledSGDMomentum(model2.parameters(), lr=1e-2, momentum=0.9)
    opt2.load_state_dict(opt.state_dict())

    for _ in range(3):
        x = torch.randn(2, 8) * 4.0
        for m, o in ((model, opt), (model2, opt2)):
            loss = m(x).pow(2).mean()
            o.zero_grad(set_to_none=True)
            loss.backward()
            o.step()
    for p_ref, p_new in zip(model.parameters(), model2.parameters()):
        assert torch.isfinite(p_new).all()
        assert torch.allclose(p_ref, p_new, rtol=1e-5, atol=1e-6)
    for p in model2.parameters():
        assert opt2.state[p]["momentum_buffer"].dtype == torch.float16


def test_zero_scale_rejected():
    try:
        ScaledFP16AdamW(_linear().parameters(), momentum_scale=0.0)
    except ValueError:
        return
    raise AssertionError("momentum_scale=0 accepted")
