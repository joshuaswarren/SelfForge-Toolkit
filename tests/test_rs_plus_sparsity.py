"""Tests for scripts/rs_plus_sparsity.py: R-S+ casting + adaptive L1 schedule.

The dispatch's gates: the schedule stays inside its bounds (lambda clamped,
target in (0,1), tolerance inside the band), the controller pushes lambda
the right direction on both sides of the band, and the closed-loop sim
converges to the 75% target.
"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import rs_plus_sparsity as rs


# ---------------------------------------------------------------------------
# R-S+ activation
# ---------------------------------------------------------------------------


def test_rs_plus_coincides_with_silu_on_positives():
    x = torch.linspace(0, 8, 64)
    assert torch.equal(rs.rs_plus(x), torch.nn.functional.silu(x))


def test_rs_plus_emits_exact_zeros_on_negatives():
    x = torch.linspace(-8, -1e-6, 64)
    out = rs.rs_plus(x)
    assert torch.equal(out, torch.zeros_like(out))


def test_rs_plus_keeps_small_positive_silu():
    # Near-zero positives: SiLU is positive but tiny; relu must NOT clip it.
    x = torch.tensor([1e-4])
    assert rs.rs_plus(x).item() > 0


def test_activation_sparsity_counts_exact_zeros():
    assert rs.activation_sparsity(torch.zeros(10)) == 1.0
    assert rs.activation_sparsity(torch.ones(10)) == 0.0
    x = torch.randn(1024)  # randn gives ~half-negative → ~50% post-R-S+ zeros
    assert rs.activation_sparsity(rs.rs_plus(x)) == pytest.approx(0.5, abs=0.05)


def test_activation_sparsity_rejects_empty():
    with pytest.raises(ValueError):
        rs.activation_sparsity(torch.empty(0))


def test_mean_activation_sparsity_is_element_weighted():
    a = torch.zeros(8)   # 100% sparse, 8 elems
    b = torch.ones(2)    # 0% sparse, 2 elems
    assert rs.mean_activation_sparsity([a, b]) == pytest.approx(0.8)


def test_l1_penalty_scales_with_lambda_and_inverse_hidden():
    acts = [torch.ones(4, 8), torch.ones(4, 8) * 0.5]
    p1 = rs.l1_activation_penalty(acts, 0.01).item()
    p2 = rs.l1_activation_penalty(acts, 0.02).item()
    assert p2 == pytest.approx(2 * p1)
    # manual: lam/H * (32*1 + 32*0.5) = 0.01/8 * 48 = 0.06
    assert p1 == pytest.approx(0.06)


def test_l1_penalty_rejects_bad_args():
    with pytest.raises(ValueError):
        rs.l1_activation_penalty([torch.ones(2, 2)], -1e-3)
    with pytest.raises(ValueError):
        rs.l1_activation_penalty([], 1e-3)


# ---------------------------------------------------------------------------
# Schedule validation (bounds)
# ---------------------------------------------------------------------------


def test_default_schedule_validates():
    rs.AdaptiveL1Schedule().validate()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target": 0.0},
        {"target": 1.0},
        {"target": -0.5},
        {"lam_min": 0.0},                       # zero floor disables the penalty
        {"lam_min": 0.5, "lam_max": 0.1},       # inverted bounds
        {"lam_init": 1.0},                      # init above max
        {"grow": 1.0},
        {"grow": 0.9},
        {"shrink": 1.0},
        {"shrink": 0.0},
        {"tolerance": 0.30},                    # wider than the band allows
        {"tolerance": 0.0},
        {"update_every": 0},
        {"warmup_steps": -1},
    ],
)
def test_schedule_rejects_out_of_bounds(kwargs):
    with pytest.raises(ValueError):
        rs.AdaptiveL1Schedule(**kwargs).validate()


# ---------------------------------------------------------------------------
# Controller: warm-up ramp, direction, update cadence, clamps
# ---------------------------------------------------------------------------


def test_warmup_ramps_lambda_monotonically():
    s = rs.AdaptiveL1Schedule(warmup_steps=100)
    ctl = rs.AdaptiveL1Controller(s)
    lams = [ctl.lambda_at(t) for t in range(100)]
    assert all(a <= b for a, b in zip(lams, lams[1:]))
    assert lams[0] >= s.lam_min
    assert lams[-1] == pytest.approx(s.lam_init)


def test_update_grows_lambda_when_undersparse():
    ctl = rs.AdaptiveL1Controller(rs.AdaptiveL1Schedule(warmup_steps=0, update_every=10))
    before = ctl.lam
    ctl.update(10, measured_sparsity=0.10)  # far under 0.75 target
    assert ctl.lam == pytest.approx(before * 1.5)


def test_update_shrinks_lambda_when_oversparse():
    ctl = rs.AdaptiveL1Controller(rs.AdaptiveL1Schedule(warmup_steps=0, update_every=10))
    before = ctl.lam
    ctl.update(10, measured_sparsity=0.95)
    assert ctl.lam == pytest.approx(before * 0.7)


def test_update_holds_inside_tolerance_band():
    ctl = rs.AdaptiveL1Controller(rs.AdaptiveL1Schedule(warmup_steps=0, update_every=10))
    before = ctl.lam
    ctl.update(10, measured_sparsity=0.76)  # inside 0.75 ± 0.02
    assert ctl.lam == before


def test_update_only_fires_on_update_every_steps():
    ctl = rs.AdaptiveL1Controller(rs.AdaptiveL1Schedule(warmup_steps=0, update_every=10))
    before = ctl.lam
    ctl.update(5, measured_sparsity=0.0)  # off-cadence: no growth
    assert ctl.lam == before


def test_update_does_not_fire_during_warmup():
    ctl = rs.AdaptiveL1Controller(rs.AdaptiveL1Schedule(warmup_steps=100, update_every=10))
    before = ctl.lam
    ctl.update(50, measured_sparsity=0.0)  # multiple of 10 but still warming
    assert ctl.lam == before


def test_lambda_never_leaves_bounds():
    s = rs.AdaptiveL1Schedule(warmup_steps=0, update_every=1, lam_max=1e-3, lam_min=1e-5)
    ctl = rs.AdaptiveL1Controller(s)
    for step in range(20):
        ctl.update(step, 0.0)
    assert ctl.lam == s.lam_max
    for step in range(20, 60):
        ctl.update(step, 1.0)
    assert ctl.lam == s.lam_min


def test_update_rejects_out_of_range_measurement():
    ctl = rs.AdaptiveL1Controller(rs.AdaptiveL1Schedule())
    with pytest.raises(ValueError):
        ctl.update(1000, 1.5)


# ---------------------------------------------------------------------------
# Closed-loop convergence to the 75% target
# ---------------------------------------------------------------------------


def test_simulation_converges_into_target_band():
    s = rs.AdaptiveL1Schedule(warmup_steps=100, update_every=10)
    out = rs.simulate_controller(s, steps=3000)
    tail = out["sparsity"][-200:]
    mean_tail = sum(tail) / len(tail)
    assert abs(mean_tail - s.target) <= s.tolerance
    assert all(s.lam_min <= lam <= s.lam_max for lam in out["lambda"])


def test_simulation_respects_nondefault_target():
    s = rs.AdaptiveL1Schedule(target=0.5, tolerance=0.05, warmup_steps=50, update_every=5)
    out = rs.simulate_controller(s, steps=2000)
    tail = out["sparsity"][-100:]
    assert abs(sum(tail) / len(tail) - 0.5) <= 0.05
