"""1,024x-scaled FP16 momentum optimizer state (WB #15724 recipe 341)."""
import sys
from pathlib import Path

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


def test_exp_avg_sq_stored_fp16_at_scale():
    model = _linear()
    opt = ScaledFP16AdamW(model.parameters(), lr=1e-3)
    _step(model, opt, 2)
    for p in model.parameters():
        buf = opt.state[p]["exp_avg_sq"]
        assert buf.dtype == torch.float16
        assert torch.isfinite(buf).all()


def test_scaled_buffer_matches_true_second_moment():
    torch.manual_seed(0)
    model = _linear()
    opt = ScaledFP16AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(2, 8)
    loss = model(x).pow(2).mean()
    loss.backward()
    opt.step()
    p = next(model.parameters())
    buf = opt.state[p]["exp_avg_sq"]
    # beta2=0.999: exp_avg_sq = 0.001 * grad^2, stored * 1024.
    expected = 0.001 * p.grad.pow(2) * DEFAULT_SCALE
    assert torch.allclose(buf.float(), expected, rtol=2e-2, atol=1e-3)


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


def test_subnormal_second_moment_rescued_by_scale():
    # Single step: exp_avg_sq = (1-beta2)*grad^2 lands ~1e-9, below FP16's
    # normal range (6e-5) — underflowed unscaled, exact at 1024x.
    torch.manual_seed(3)
    ref, wrapped = _linear(3), _linear(3)
    o_ref = torch.optim.AdamW(ref.parameters(), lr=1e-3)
    o_new = ScaledFP16AdamW(wrapped.parameters(), lr=1e-3)
    x = torch.randn(2, 8) * 3e-3
    for model, opt in ((ref, o_ref), (wrapped, o_new)):
        loss = model(x).pow(2).mean()
        loss.backward()
        opt.step()
    for p_ref, p_new in zip(ref.parameters(), wrapped.parameters()):
        true_sq = o_ref.state[p_ref]["exp_avg_sq"]
        buf = o_new.state[p_new]["exp_avg_sq"]
        assert torch.isfinite(buf).all()
        assert true_sq.abs().max() < 6e-5  # really in the fp16-fragile band
        assert torch.allclose(buf.float() / DEFAULT_SCALE, true_sq, rtol=2e-2)
        assert buf.float().abs().max() > 0


def test_tiny_gradients_stay_finite():
    model = _linear()
    opt = ScaledFP16AdamW(model.parameters(), lr=1e-3)
    _step(model, opt, 30, scale=3e-3)
    for p in model.parameters():
        assert torch.isfinite(p).all()
        buf = opt.state[p]["exp_avg_sq"]
        assert torch.isfinite(buf).all()
        assert buf.float().abs().max() > 0


def test_no_persistent_fp32_second_moment():
    model = _linear()
    opt = ScaledFP16AdamW(model.parameters(), lr=1e-3)
    _step(model, opt, 3)
    for p in model.parameters():
        assert opt.state[p]["exp_avg_sq"].dtype == torch.float16
        assert opt.state[p]["exp_avg"].dtype == torch.float32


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
        assert opt2.state[p]["exp_avg_sq"].dtype == torch.float16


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
