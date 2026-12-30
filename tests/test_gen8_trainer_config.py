"""Gen-8 trainer config: scaled-FP16 momentum default-ON wiring (#15801).

scripts/scaled_fp16_momentum.py (#116) is wired into the default Gen-8
training path via gated_erl.build_optimizer + Gen8TrainerConfig. The
scaled first-moment buffer is the default; ``scaled_fp16_momentum=False``
is the only opt-out and returns the stock torch optimizer.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gated_erl as erl  # noqa: E402  # pyright: ignore[reportMissingImports]
import scaled_fp16_momentum as sfm  # noqa: E402  # pyright: ignore[reportMissingImports]


def _params():
    p = torch.nn.Parameter(torch.randn(4, 4))
    return p


def test_default_config_enables_scaled_fp16_adamw():
    cfg = erl.Gen8TrainerConfig()
    assert cfg.scaled_fp16_momentum is True  # default-ON per standing rule
    opt = erl.build_optimizer([_params()], cfg)
    assert isinstance(opt, sfm.ScaledFP16AdamW)


def test_sgd_variant_uses_scaled_sgd_momentum():
    cfg = erl.Gen8TrainerConfig(optimizer="sgd")
    opt = erl.build_optimizer([_params()], cfg)
    assert isinstance(opt, sfm.ScaledSGDMomentum)


def test_opt_out_returns_stock_optimizer():
    cfg = erl.Gen8TrainerConfig(scaled_fp16_momentum=False)
    opt = erl.build_optimizer([_params()], cfg)
    assert isinstance(opt, torch.optim.AdamW)
    assert not isinstance(opt, sfm.ScaledFP16AdamW)


def test_opt_out_sgd_returns_stock_sgd():
    cfg = erl.Gen8TrainerConfig(optimizer="sgd", scaled_fp16_momentum=False)
    opt = erl.build_optimizer([_params()], cfg)
    assert type(opt) is torch.optim.SGD


def test_hyperparameters_flow_through():
    cfg = erl.Gen8TrainerConfig(
        optimizer="sgd", learning_rate=0.05, weight_decay=0.01,
        momentum=0.8, momentum_scale=512.0)
    opt = erl.build_optimizer([_params()], cfg)
    g = opt.param_groups[0]
    assert g["lr"] == pytest.approx(0.05)
    assert g["weight_decay"] == pytest.approx(0.01)
    assert g["momentum"] == pytest.approx(0.8)
    assert opt.momentum_scale == pytest.approx(512.0)


def test_unknown_optimizer_rejected():
    with pytest.raises(erl.GatedErlError):
        erl.build_optimizer([_params()], erl.Gen8TrainerConfig(optimizer="lamb"))


def test_config_schema_roundtrip():
    d = erl.Gen8TrainerConfig().to_dict()
    assert d["schema"] == erl.GEN8_TRAINER_SCHEMA
    assert d["scaled_fp16_momentum"] is True


def test_default_optimizer_steps_and_keeps_fp16_buffer():
    cfg = erl.Gen8TrainerConfig()
    p = _params()
    opt = erl.build_optimizer([p], cfg)
    p.grad = torch.randn(4, 4)
    opt.step()
    buf = opt.state[p]["exp_avg"]
    assert buf.dtype == torch.float16  # scaled buffer, not FP32


def test_default_optimizer_trains_like_the_opt_out():
    """The default must save memory, not change training: at |grad| = 1e-5
    (typical once the global norm is clipped) it used to move 6.6x as far."""
    default, plain = (torch.nn.Parameter(torch.zeros(4)) for _ in range(2))
    grad = torch.tensor([1e-5, -1e-5, 1e-4, 1e-6])
    for p, cfg in ((default, erl.Gen8TrainerConfig()),
                   (plain, erl.Gen8TrainerConfig(scaled_fp16_momentum=False))):
        opt = erl.build_optimizer([p], cfg)
        for _ in range(100):
            p.grad = grad.clone()
            opt.step()
    assert torch.allclose(default, plain, rtol=1e-2, atol=0.0)


def test_sgd_default_steps_and_keeps_fp16_momentum_buffer():
    cfg = erl.Gen8TrainerConfig(optimizer="sgd")
    p = _params()
    opt = erl.build_optimizer([p], cfg)
    p.grad = torch.randn(4, 4)
    opt.step()
    assert opt.state[p]["momentum_buffer"].dtype == torch.float16
