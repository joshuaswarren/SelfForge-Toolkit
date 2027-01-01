from __future__ import annotations

import numpy as np
import pytest

from selfforge.science import ladder as ld
from selfforge.science import souping as sp


# ------------------------------------------------------------------ ladder
def test_rejection_yield_and_price_of_a_verified_trajectory():
    assert ld.rejection_yield(0.25, 4) == pytest.approx(1 - 0.75 ** 4)
    rng = np.random.default_rng(0)
    p, k, trials = 0.2, 5, 200_000
    draws = rng.random((trials, k)) < p
    first = np.where(draws.any(1), draws.argmax(1) + 1, k)  # attempts used with stop-at-first-success
    assert first.sum() / draws.any(1).sum() == pytest.approx(float(ld.attempts_per_verified(p, k)), rel=0.02)


def test_selection_bias_favours_easy_tasks_and_weights_undo_it():
    p = np.array([0.9, 0.5, 0.05, 0.01])
    bias = ld.selection_bias(p, k=4)
    assert bias["mean_pass_accepted"] > bias["mean_pass_all"]
    assert bias["effective_tasks"] < 4 and 0 < bias["coverage"] < 1
    w = ld.importance_weights_for_uniform_tasks(p, 4, clip=1e9)
    corrected = ld.accepted_task_weights(p, 4) * w
    assert corrected / corrected.sum() == pytest.approx(np.full(4, 0.25))
    assert ld.selection_bias(p, k=10_000)["effective_tasks"] == pytest.approx(4.0, rel=1e-6)


def test_rl_signal_gate():
    assert ld.rl_signal_probability(0.5, 2) == pytest.approx(0.5)
    p_min = ld.rl_min_pass_rate(16, 0.95)
    assert ld.rl_signal_probability(p_min, 16) == pytest.approx(0.95, abs=1e-6)
    assert p_min == pytest.approx(1 - 0.05 ** (1 / 16), rel=0.01)
    assert np.isnan(ld.rl_min_pass_rate(2, 0.95))


def test_choose_rung_progression():
    def est(s: int, n: int, c: float) -> ld.RungEstimate:
        return ld.RungEstimate(s, n, c)

    # student hopeless: the expensive teacher is still the cheapest per verified trajectory
    early = {"teacher": est(80, 100, 20.0), "hint": est(1, 100, 2.0), "self": est(0, 100, 1.0), "rl": est(0, 0, 1.0)}
    assert ld.choose_rung(early) == "teacher"
    mid = {"teacher": est(80, 100, 20.0), "hint": est(30, 100, 2.0), "self": est(2, 100, 1.0), "rl": est(0, 0, 1.0)}
    assert ld.choose_rung(mid) == "hint"
    late = {"teacher": est(80, 100, 20.0), "hint": est(60, 100, 2.0), "self": est(12, 100, 1.0), "rl": est(0, 0, 1.0)}
    assert ld.choose_rung(late, rl_batch=4) == "hint"    # 12% < gate for batch 4
    assert ld.choose_rung(late, rl_batch=64) == "rl"     # large batches see signal at 12%
    # Saturated student (400/400) has zero RL batch variance and must not pick "rl".
    saturated = {"teacher": est(80, 100, 20.0), "hint": est(95, 100, 2.0), "self": est(400, 400, 1.0), "rl": est(0, 0, 1.0)}
    assert ld.choose_rung(saturated, rl_batch=16) == "self"
    assert ld.choose_rung(saturated, rl_batch=64) == "self"
    under_probed = {"teacher": est(80, 100, 20.0), "self": est(5, 5, 1.0)}
    assert ld.choose_rung(under_probed) == "teacher"


def test_hint_roundtrip_and_clean_example_passes():
    prompt = "make the radix sort kernel faster on the 4090"
    hinted, canary = ld.inject_hint(prompt, "use shared memory tiles of 16 by 16 and avoid warp divergence")
    assert canary in hinted and ld.strip_hint(hinted) == prompt
    response = "Tiling the pass with shared memory removes the divergence. Also pass the hint flag to madvise."
    assert not ld.detect_hint_leak(ld.strip_hint(hinted), response, "use shared memory tiles", canary).leaks


@pytest.mark.parametrize("response", [
    "As the hint suggests, I will tile the kernel.",
    "Following the provided hint, use 16 by 16 tiles.",
    "The hint says to avoid warp divergence.",
    "Based on the hint above I switched to tiles.",
    "Matching the reference solution, we tile.",
])
def test_hint_reference_phrases_are_flagged(response):
    assert ld.detect_hint_leak("clean prompt", response, "hint text", "0123456789abcdef").hint_reference


@pytest.mark.parametrize("response", [
    "Pass the hint MADV_SEQUENTIAL to madvise so readahead kicks in.",
    "A prefetch hint two cache lines ahead removes the misses.",
    "The branch hint is wrong here; drop __builtin_expect.",
    "From the hint flag in the ioctl we can tell the driver to coalesce.",
])
def test_systems_uses_of_the_word_hint_are_not_flagged(response):
    assert not ld.detect_hint_leak("clean prompt", response, "hint text", "0123456789abcdef").leaks


def test_residual_marker_canary_echo_and_copy_detection():
    hinted, canary = ld.inject_hint("fix the spinlock", "take the lock before the read of the tail pointer in the consumer")
    broken = hinted.replace("</aux>", "")  # stripping bug: unterminated block
    assert ld.detect_hint_leak(ld.strip_hint(broken), "ok", "h", canary).residual_marker
    assert ld.detect_hint_leak("fix the spinlock", f"done [{canary}]", "h", canary).canary_echo
    hint = "take the lock before the read of the tail pointer in the consumer"
    rep = ld.detect_hint_leak("fix the spinlock", "I will " + hint + " path.", hint, canary, copy_threshold=0.5)
    assert rep.copy_fraction == 1.0 and rep.copy_flag
    assert not ld.detect_hint_leak("fix the spinlock", "I will " + hint, hint, canary).copy_flag  # off by default
    assert ld.hint_information_bits(np.array([3.0, 2.0]), np.array([1.0, 0.5])) == 3.5


# ------------------------------------------------------------------ souping
def _low_rank(rng: np.random.Generator, d_out: int, d_in: int, r: int) -> np.ndarray:
    return rng.normal(size=(d_out, r)) @ rng.normal(size=(r, d_in)) / np.sqrt(r)


def test_dare_is_unbiased_with_exact_rms_error():
    rng = np.random.default_rng(0)
    delta = _low_rank(rng, 60, 80, 4)
    p = 0.7
    draws = np.stack([sp.dare(delta, p, rng) for _ in range(400)])
    assert np.abs(draws.mean(0) - delta).max() < 0.5 * np.abs(delta).max()
    rel = np.sqrt(np.mean([np.sum((d - delta) ** 2) for d in draws])) / np.linalg.norm(delta)
    assert rel == pytest.approx(sp.dare_relative_error(p), rel=0.02)
    with pytest.raises(ValueError):
        sp.dare(delta, 1.0, rng)


def test_dare_spectral_noise_and_max_drop_rate():
    rng = np.random.default_rng(1)
    d_out, d_in, r, p = 300, 400, 8, 0.8
    delta = _low_rank(rng, d_out, d_in, r)
    measured = np.mean([np.linalg.norm(sp.dare(delta, p, rng) - delta, 2) for _ in range(5)])
    uniform = sp.dare_spectral_noise_uniform(np.linalg.norm(delta), d_out, d_in, p)
    bound = sp.dare_spectral_noise_bound(delta, p)
    assert uniform < measured < bound  # even-spread value is a lower estimate
    assert sp.row_col_coherence(delta) == pytest.approx(bound / uniform)
    assert sp.row_col_coherence(np.ones((5, 7))) == pytest.approx(1.0)
    p_max = sp.dare_max_drop_rate(r, d_out, d_in, tolerance=0.25)
    at_max = sp.dare_spectral_noise_uniform(np.linalg.norm(delta), d_out, d_in, p_max)
    assert at_max == pytest.approx(0.25 * np.linalg.norm(delta) / np.sqrt(r), rel=1e-9)
    assert sp.dare_max_drop_rate(8, 4096, 4096) > sp.dare_max_drop_rate(64, 4096, 4096)
    assert sp.dare_max_drop_rate(8, 4096, 4096, coherence=1.8) < sp.dare_max_drop_rate(8, 4096, 4096)
    p_safe = sp.dare_max_drop_rate_for(delta, tolerance=0.25)
    top = np.linalg.norm(delta, 2)
    assert sp.dare_spectral_noise_bound(delta, p_safe) == pytest.approx(0.25 * top, rel=1e-9)
    assert np.linalg.norm(sp.dare(delta, p_safe, rng) - delta, 2) < 0.25 * top
    assert sp.dare_max_drop_rate_for(delta, 0.25, signal_rank=r) < p_safe


def test_trim_and_ties_merge():
    d = np.array([5.0, -0.1, 0.2, -4.0, 0.05])
    assert np.count_nonzero(sp.trim(d, 0.4)) == 2
    a = np.array([1.0, 1.0, -2.0, 0.0])
    b = np.array([1.0, -3.0, 2.5, 0.0])
    c = np.array([3.0, -1.0, 2.5, 0.0])
    merged = sp.ties_merge([a, b, c], density=1.0)
    assert merged == pytest.approx([5 / 3, -2.0, 2.5, 0.0])  # sign elected by summed mass, mean of agreeing entries
    assert sp.sign_conflict_rate([a, b, c]) == pytest.approx(2 / 3)
    assert sp.ties_merge([a, a, a], density=1.0) == pytest.approx(a)


def test_sign_agreement_formula_matches_gaussian_simulation():
    rng = np.random.default_rng(2)
    for rho in (0.0, 0.5, 0.9):
        x = rng.normal(size=400_000)
        y = rho * x + np.sqrt(1 - rho ** 2) * rng.normal(size=400_000)
        assert np.mean(np.sign(x) == np.sign(y)) == pytest.approx(sp.sign_agreement_probability(rho), abs=0.005)


def test_slerp_properties():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=200), rng.normal(size=200)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    mid = sp.slerp(a, b, 0.5)
    assert np.linalg.norm(mid) == pytest.approx(1.0)
    assert sp.slerp(a, b, 0.0) == pytest.approx(a) and sp.slerp(a, b, 1.0) == pytest.approx(b)
    cos = sp.cosine(a, b)
    assert np.linalg.norm(0.5 * (a + b)) == pytest.approx(sp.lerp_norm_factor(cos), rel=1e-9)
    assert sp.lerp_norm_factor(cos) == pytest.approx(np.cos(np.arccos(cos) / 2))
    assert sp.slerp(a, a * (1 + 1e-12), 0.3) == pytest.approx(a)          # tiny angle falls back to lerp
    assert np.linalg.norm(sp.slerp(a, 3 * b, 0.5)) == pytest.approx(2.0)   # norms interpolate linearly
    with pytest.raises(ValueError):
        sp.slerp(a, -a, 0.5)
    assert sp.mean_norm_factor(4, 0.0) == pytest.approx(0.5)


def test_spherical_mean_is_order_independent_and_sequential_slerp_is_not():
    rng = np.random.default_rng(4)
    base = rng.normal(size=50)
    vs = [base + 0.8 * rng.normal(size=50) for _ in range(4)]
    m1, m2 = sp.spherical_mean(vs), sp.spherical_mean(vs[::-1])
    assert m1 == pytest.approx(m2, abs=1e-9)
    s1, s2 = sp.sequential_slerp(vs), sp.sequential_slerp(vs[::-1])
    assert np.linalg.norm(s1 - s2) > 1e-4
    assert sp.spherical_mean([vs[0], vs[1]]) == pytest.approx(sp.slerp(vs[0], vs[1], 0.5), abs=1e-8)
    # Zero vectors are excluded from the direction mean (matching slerp); all-zero returns zero.
    zero = np.zeros_like(vs[0])
    assert sp.spherical_mean([zero, zero]) == pytest.approx(zero)
    assert sp.spherical_mean([zero, vs[0]]) == pytest.approx(0.5 * vs[0])
    # Antipodal / cancelling vectors raise ValueError instead of returning NaN.
    with pytest.raises(ValueError, match="antipodal|cancelling"):
        sp.spherical_mean([vs[0], -vs[0]])
    with pytest.raises(ValueError, match="antipodal|cancelling"):
        sp.spherical_mean([vs[0], -vs[0]], weights=[0.7, 0.3])


def test_soup_gain_identity_and_effective_checkpoints():
    rng = np.random.default_rng(5)
    d, k = 12, 5
    root = rng.normal(size=(d, d))
    hess = root @ root.T
    star = rng.normal(size=d)
    thetas = [star + rng.normal(size=d) for _ in range(k)]

    def loss(t: np.ndarray) -> float:
        return float(0.5 * (t - star) @ hess @ (t - star))

    lhs = np.mean([loss(t) for t in thetas]) - loss(np.mean(thetas, 0))
    assert sp.soup_gain_quadratic(thetas, hess) == pytest.approx(lhs)
    assert sp.effective_checkpoints(8, 0.0) == 8 and sp.effective_checkpoints(8, 1.0) == 1
    assert sp.expected_soup_gain(4, 0.0, 2.0) == pytest.approx(1.5)
    assert sp.loss_barrier([1.0, 2.0], 1.2) == pytest.approx(-0.3)
    assert sp.cubic_safe_radius(1.0, 3.0) == pytest.approx(1.0)
    # Counterexample L(x) = x^2/2 - 4 x^3/6 with members (2, -1, -1): soup mean is 0,
    # quadratic gain is 1.0, true gain is -1/3 < 0, and max member radius 2.0 > safe radius.
    m3 = 4.0
    xs = np.array([2.0, -1.0, -1.0])
    quad_gain = sp.soup_gain_quadratic([np.array([x]) for x in xs], np.array([[1.0]]))
    r_safe = sp.cubic_safe_radius(quad_gain, m3)
    assert float(np.max(np.abs(xs))) > r_safe
    # Scaling the members inside r_safe guarantees non-negative cubic-perturbed gain.
    scaled = xs * (r_safe / float(np.max(np.abs(xs))))

    def cubic_loss(x):
        return 0.5 * x ** 2 - m3 * (x ** 3) / 6.0

    assert np.mean(cubic_loss(scaled)) - cubic_loss(float(np.mean(scaled))) >= -1e-12


def test_factor_average_bias_identity():
    rng = np.random.default_rng(6)
    bs = [rng.normal(size=(10, 3)) for _ in range(4)]
    as_ = [rng.normal(size=(3, 12)) for _ in range(4)]
    lhs = np.mean([b @ a for b, a in zip(bs, as_)], 0) - np.mean(bs, 0) @ np.mean(as_, 0)
    assert sp.factor_average_bias(bs, as_) == pytest.approx(lhs)
