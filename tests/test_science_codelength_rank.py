from __future__ import annotations

import numpy as np
import pytest

from selfforge.science import codelength as cl
from selfforge.science import rank_sizing as rs
from selfforge.science import stats


# ------------------------------------------------------------ code length
def test_uniform_model_costs_log2_vocab_bits():
    logits = np.zeros((10, 64))
    targets = np.arange(10)
    assert cl.token_bits(logits, targets) == pytest.approx(np.full(10, 6.0))


def test_token_bits_matches_direct_softmax_and_is_shift_invariant():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(50, 30)) * 5
    targets = rng.integers(0, 30, size=50)
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    direct = -np.log2(p[np.arange(50), targets])
    assert cl.token_bits(logits, targets) == pytest.approx(direct)
    assert cl.token_bits(logits + 1e4, targets) == pytest.approx(direct)


def test_mask_and_dataset_aggregation():
    bits = [np.array([1.0, 2.0, 3.0]), np.array([4.0])]
    masks = [np.array([False, True, True]), np.array([True])]
    rep = cl.dataset_code_length(bits, masks)
    assert rep.total_bits == 9.0 and rep.n_tokens == 3 and rep.bits_per_token == 3.0
    with pytest.raises(ValueError, match=r"2.*1"):
        cl.dataset_code_length(bits, [masks[0]])
    with pytest.raises(ValueError, match="shape"):
        cl.dataset_code_length([np.array([1.0, 2.0])], [np.array([True])])


def test_rejects_out_of_vocab_targets():
    with pytest.raises(ValueError):
        cl.token_bits(np.zeros((2, 4)), np.array([0, 4]))


def test_arithmetic_coder_roundtrip_and_length_bound():
    rng = np.random.default_rng(1)
    v, t = 50, 400
    probs = rng.dirichlet(np.full(v, 0.3), size=t)
    symbols = [int(rng.choice(v, p=p)) for p in probs]
    freqs = [cl.quantize_probs(p) for p in probs]
    bits = cl.arithmetic_encode(symbols, freqs)
    assert cl.arithmetic_decode(bits, freqs) == symbols
    ideal = -sum(np.log2(f[s] / f.sum()) for s, f in zip(symbols, freqs))
    assert ideal - 1e-3 * t <= len(bits) <= ideal + 2 + 1e-3 * t
    with pytest.raises(ValueError, match=r"2.*1"):
        cl.arithmetic_encode([0, 1], [freqs[0]])


def test_design_effect_is_one_for_independent_tokens_and_large_for_clustered():
    rng = np.random.default_rng(2)
    iid = [rng.normal(size=200) for _ in range(87)]
    assert cl.design_effect(iid).deff == pytest.approx(1.0, abs=0.35)
    clustered = [rng.normal() + 0.5 * rng.normal(size=200) for _ in range(87)]
    de = cl.design_effect(clustered)
    assert de.deff > 50 and de.n_eff < 87 * 200 / 50
    # Identical cluster means (var_cluster == 0, var_iid > 0) must not raise ZeroDivisionError.
    zero_between = cl.design_effect([np.array([1.0, 2.0]), np.array([1.0, 2.0])])
    assert zero_between.deff == 0.0 and zero_between.se_mean == 0.0 and zero_between.n_eff == 4.0
    constant = cl.design_effect([np.array([1.0, 1.0]), np.array([1.0, 1.0])])
    assert constant.deff == 1.0 and constant.n_eff == 4.0


# ------------------------------------------------------------ rank sizing
def test_lora_counts():
    assert rs.lora_param_count(100, 60, 8) == 8 * 160
    assert rs.lora_degrees_of_freedom(100, 60, 8) == 8 * (160 - 8)
    assert rs.lora_degrees_of_freedom(10, 10, 10) == 100  # full rank = every entry


def test_capacity_min_rank_is_minimal():
    shapes = [(64, 64), (64, 64)]
    r = rs.capacity_min_rank(20_000, shapes, n_layers=2, bits_per_param=3.6)

    def dof(k: int) -> int:
        return 2 * sum(rs.lora_degrees_of_freedom(a, b, k) for a, b in shapes)

    assert dof(r) * 3.6 >= 20_000 > dof(r - 1) * 3.6
    # Mixed shapes where a small module saturates before the large module must not cap r_max at 8.
    mixed = [(4096, 4096), (8, 8)]
    r_mixed = rs.capacity_min_rank(1_000_000, mixed, n_layers=1, bits_per_param=3.6)
    assert r_mixed > 8
    assert sum(rs.lora_degrees_of_freedom(a, b, r_mixed) for a, b in mixed) * 3.6 >= 1_000_000
    assert sum(rs.lora_degrees_of_freedom(a, b, r_mixed - 1) for a, b in mixed) * 3.6 < 1_000_000


def test_thresholds():
    assert rs.detectability_threshold_bits(4096, 4096) == pytest.approx(4096 / (2 * np.log(2)))
    assert rs.hard_threshold_break_even_bits(4096, 4096) == pytest.approx(3 * 4096 / (2 * np.log(2)))
    assert rs.rank_budget(10 * rs.detectability_threshold_bits(512, 2048) + 1, 512, 2048) == 10


def test_spike_forward_inverse_and_gavish_donoho_point():
    for beta in (0.25, 1.0):
        x = np.array([0.5 * beta ** 0.25, 1.2, 2.0, 5.0])
        y, a = rs.spike_forward(x, beta)
        assert y[0] == pytest.approx(rs.bulk_edge(beta)) and a[0] == 0.0
        assert rs.spike_inverse(y[1:], beta) == pytest.approx(x[1:])
    y, a = rs.spike_forward(np.sqrt(3.0), 1.0)
    assert float(y) == pytest.approx(4 / np.sqrt(3))
    assert float(a - 0.5 * y ** 2) == pytest.approx(0.0, abs=1e-12)  # break-even without shrinkage


def test_mp_quantiles_match_simulation():
    rng = np.random.default_rng(3)
    m, q = 120, 240
    sv = np.mean([np.linalg.svd(rng.normal(size=(m, q)) / np.sqrt(q), compute_uv=False)[:5] for _ in range(40)], 0)
    assert rs.mp_top_singular_values(m / q, m, 5) == pytest.approx(sv, rel=0.02)
    assert float(rs.mp_quantile_sv(1.0, 0.5)) == pytest.approx(rs.bulk_edge(0.5), rel=1e-6)


def _layer(name: str, strength: float, d: int = 64, k: int = 2) -> rs.LayerSpectrum:
    return rs.LayerSpectrum(name, d, d, tuple([strength] * k))


def test_selection_is_a_threshold_rule_and_beats_all_subsets():
    n_eff = 2000.0
    strengths = [0.9, 0.7, 0.5, 0.35, 0.2, 0.05]
    layers = [_layer(f"L{i}", s) for i, s in enumerate(strengths)]
    sel = rs.select_layers(layers, r=8, n_eff=n_eff)
    terms = {t.name: t for t in sel.terms}
    for name, t in terms.items():
        assert (t.rho > sel.shrinkage / 2) == (name in sel.selected)
    best = 0.0
    for mask in range(1, 2 ** len(layers)):
        subset = [terms[f"L{i}"] for i in range(len(layers)) if mask >> i & 1]
        best = max(best, rs.subset_gain_bits(subset))
    assert sel.gain_bits == pytest.approx(best)
    assert 0 < len(sel.selected) < len(layers)  # interior optimum


def test_more_data_selects_more_layers_and_expert_share_reduces_detectability():
    layers = [_layer(f"L{i}", s) for i, s in enumerate([0.6, 0.4, 0.25, 0.15, 0.1, 0.06])]
    sizes = [len(rs.select_layers(layers, 8, n).selected) for n in (300, 3000, 30000)]
    assert sizes == sorted(sizes) and sizes[-1] > sizes[0]
    dense = rs.LayerSpectrum("ffn", 64, 64, (0.3,))
    expert = rs.LayerSpectrum("expert", 64, 64, (0.3,), token_share=1 / 16)
    assert rs.detectable_rank(dense, 2000) == 1 and rs.detectable_rank(expert, 2000) == 0


def test_optimal_rank_counts_directions_above_half_shrinkage():
    layer = rs.LayerSpectrum("L", 64, 64, (1.0, 0.6, 0.3, 0.1))
    n_eff = 1500.0
    assert rs.optimal_rank(layer, n_eff, 0.0) == rs.detectable_rank(layer, n_eff)
    assert rs.optimal_rank(layer, n_eff, 1.0) <= rs.optimal_rank(layer, n_eff, 0.2)


def test_estimate_layer_spectrum_recovers_planted_spikes():
    rng = np.random.default_rng(4)
    d_out, d_in, n_eff = 150, 200, 5000.0
    u = np.linalg.qr(rng.normal(size=(d_out, 2)))[0]
    v = np.linalg.qr(rng.normal(size=(d_in, 2)))[0]
    true = np.array([0.9, 0.5])
    m_hat = (u * true) @ v.T + rng.normal(size=(d_out, d_in)) / np.sqrt(n_eff)
    est = rs.estimate_layer_spectrum(m_hat, n_eff)
    assert len(est.signal_sv) == 2
    assert np.array(est.signal_sv) == pytest.approx(true, rel=0.1)


# ------------------------------------------------------------ stats
def test_stats_helpers():
    lo, hi = stats.wilson_interval(8, 10)
    assert 0.44 < lo < 0.5 and 0.94 < hi < 0.98
    assert stats.two_proportion_mde(87, 0.5) == pytest.approx(0.2124, abs=2e-3)
    assert stats.paired_sign_test_pvalue(9, 1) == pytest.approx(0.0215, abs=1e-3)
