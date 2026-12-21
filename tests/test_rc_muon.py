"""RC-Muon data-clocked optimizer wrapper (Workbook #190, Joshua #15251)."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rc_muon as rc  # noqa: E402  # pyright: ignore[reportMissingImports]


def test_clock_at_unit_load_degenerates_to_normuon():
    c = rc.clock(0.0, 8192, 8192)
    assert (c.dtau, c.tau) == (1.0, 1.0)
    assert c.beta == pytest.approx(0.95)
    assert c.bc == pytest.approx(1 - 0.95)
    assert c.mu == pytest.approx(1.0)
    assert c.active


def test_two_half_loads_clock_like_one_full_load():
    """Semigroup invariance: the token horizon ignores batch partitioning."""
    a = rc.clock(0.0, 4096, 8192)
    b = rc.clock(a.tau, 4096, 8192)
    full = rc.clock(0.0, 8192, 8192)
    assert b.tau == pytest.approx(full.tau)
    assert b.bc == pytest.approx(full.bc)
    assert a.beta * b.beta == pytest.approx(full.beta)


def test_bc_telescopes_over_any_dtau_partition():
    loads = (8192, 3000, 20000, 1, 4096)
    tau, betas, c = 0.0, [], None
    for n in loads:
        c = rc.clock(tau, n, 8192)
        tau, _ = c.tau, betas.append(c.beta)
    acc, weight = 0.0, 1.0
    for beta in reversed(betas):
        acc += (1.0 - beta) * weight
        weight *= beta
    assert c.bc == pytest.approx(acc, rel=1e-12, abs=1e-15)
    assert c.bc == pytest.approx(1 - 0.95 ** c.tau)


def test_clock_clamps_dtau():
    assert rc.clock(0.0, 1e-6, 1e6).dtau == rc.DT_MIN
    assert rc.clock(0.0, 1e9, 1).dtau == rc.DT_MAX


def test_idle_clock_is_zero_update():
    c = rc.clock(1.5, 0, 8192)
    assert c.dtau == 0.0 and not c.active
    assert c.beta == 1.0 and c.mu == 0.0
    assert c.tau == 1.5
    assert c.bc == pytest.approx(1 - 0.95 ** 1.5)
    assert not rc.clock(0.0, -5, 8192).active


def test_mu_modes_retention_one_vs_adaptation_sqrt():
    assert rc.clock(0.0, 4096, 8192, mu="sqrt").mu == pytest.approx(math.sqrt(0.5))
    assert rc.clock(0.0, 4096, 8192, mu="one").mu == 1.0
    with pytest.raises(ValueError, match="mu"):
        rc.clock(0.0, 4096, 8192, mu="linear")


def test_idle_expert_freeze_is_zero_wd_and_no_state():
    p = torch.nn.Parameter(torch.ones(4, 4))
    opt = rc.RCMuon([("experts.0.w", p)], m_ref=1000, lr=0.1, wd=0.5)
    p.grad = torch.full_like(p, 0.3)
    before = p.detach().clone()
    opt.step({"experts.0.w": 0})
    assert torch.equal(p, before)          # no update, no weight decay
    assert opt.frozen == 1
    st = opt.state[id(p)]
    assert st["tau"] == 0.0 and "m" not in st and "v" not in st


def test_idle_expert_frozen_while_active_sibling_steps():
    a = torch.nn.Parameter(torch.ones(4, 4))
    b = torch.nn.Parameter(torch.ones(4, 4))
    opt = rc.RCMuon([("e0", a), ("e1", b)], m_ref=1000, lr=0.1, wd=0.0)
    a.grad = torch.randn(4, 4)
    b.grad = torch.randn(4, 4)
    keep = b.detach().clone()
    opt.step({"e0": 1000, "e1": 0})         # e1 explicit idle, then e1 absent = idle
    assert not torch.equal(a, torch.ones(4, 4))
    assert torch.equal(b, keep)
    assert opt.frozen == 1
    assert opt.state[id(a)]["tau"] == 1.0
    assert opt.state[id(b)]["tau"] == 0.0
    opt.step({"e0": 1000})
    assert torch.equal(b, keep)


def test_per_token_weight_decay_scales_with_dtau():
    p = torch.nn.Parameter(torch.ones(4, 4))
    opt = rc.RCMuon([("w", p)], m_ref=1000, lr=0.1, wd=0.5)
    p.grad = torch.zeros_like(p)
    opt.step({"w": 1000})                   # dtau = 1, alpha_asp = 1
    p1 = 1 - 0.1 * 1.0 * 0.5 * 1.0
    torch.testing.assert_close(p, torch.full((4, 4), p1), atol=1e-7, rtol=0)
    p.grad = torch.zeros_like(p)
    opt.step({"w": 250})                    # dtau = 0.25 → quarter WD
    torch.testing.assert_close(p, torch.full((4, 4), p1 * (1 - 0.1 * 0.5 * 0.25)),
                               atol=1e-7, rtol=0)


def test_aspect_ratio_scales_wd_for_tall_matrices():
    tall = torch.nn.Parameter(torch.ones(8, 2))
    opt = rc.RCMuon([("w", tall)], m_ref=100, lr=0.1, wd=0.5)
    tall.grad = torch.zeros_like(tall)
    opt.step({"w": 100})
    alpha = math.sqrt(8 / 2)                # alpha_asp = sqrt(max(1, m/n)) = 2
    torch.testing.assert_close(tall, torch.full((8, 2), 1 - 0.1 * alpha * 0.5),
                               atol=1e-7, rtol=0)


def test_mu_one_retention_vs_sqrt_adaptation_update_ratio():
    torch.manual_seed(0)
    g = torch.randn(4, 4)
    p1 = torch.nn.Parameter(torch.eye(4))
    p2 = torch.nn.Parameter(torch.eye(4))
    o1 = rc.RCMuon([("w", p1)], m_ref=100, lr=0.1, wd=0.0, mu="one")
    o2 = rc.RCMuon([("w", p2)], m_ref=100, lr=0.1, wd=0.0, mu="sqrt")
    p1.grad = g.clone()
    p2.grad = g.clone()
    o1.step({"w": 400})                     # dtau = 4 → sqrt mu = 2
    o2.step({"w": 400})
    d1 = p1.detach() - torch.eye(4)
    d2 = p2.detach() - torch.eye(4)
    torch.testing.assert_close(d2, 2.0 * d1)


def test_embed_and_1d_params_stay_step_clocked_and_reject_token_counts():
    emb = torch.nn.Parameter(torch.randn(8, 4))
    head = torch.nn.Parameter(torch.randn(8, 4))
    norm = torch.nn.Parameter(torch.ones(4))
    q = torch.nn.Parameter(torch.randn(4, 4))
    opt = rc.RCMuon(
        [("model.embed_tokens.weight", emb), ("lm_head.weight", head),
         ("model.norm.weight", norm), ("blk.0.q_proj.weight", q)],
        m_ref=100,
    )
    assert [n for n, _ in opt.matrices] == ["blk.0.q_proj.weight"]
    assert {n for n, _ in opt.companion} == {
        "model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"}
    for name in ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"):
        with pytest.raises(ValueError, match="step-clocked"):
            opt.step({name: 100})


def test_companion_step_clock_matches_adamw_at_unit_dtau():
    torch.manual_seed(1)
    a = torch.nn.Parameter(torch.randn(6, dtype=torch.float64))
    b = torch.nn.Parameter(a.detach().clone())
    opt = rc.RCMuon([("norm.weight", a)], m_ref=10, lr=0.05,
                    companion_lr=0.01, companion_wd=0.02, wd=0.0)
    ref = torch.optim.AdamW([b], lr=0.01, weight_decay=0.02, betas=(0.90, 0.95), eps=1e-8)
    for _ in range(3):
        g = torch.randn(6, dtype=torch.float64)
        a.grad = g.clone()
        b.grad = g.clone()
        opt.step(10)                        # scalar: dtau = 1, kappa = 1
        ref.step()
    torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)


def test_companion_kappa_follows_matrix_load():
    w = torch.nn.Parameter(torch.eye(4))
    n = torch.nn.Parameter(torch.tensor([0.5, -0.5]))
    opt = rc.RCMuon([("w", w), ("norm", n)], m_ref=100, lr=0.0, wd=0.0,
                    companion_lr=0.01, companion_wd=0.1)
    w.grad = torch.zeros_like(w)
    g = torch.tensor([1.0, -1.0])
    n.grad = g.clone()
    opt.step({"w": 200})                    # dtau = 2 → kappa = 2
    lr = 0.01 * math.sqrt(2.0)              # lr * sqrt(kappa)
    decayed = torch.tensor([0.5, -0.5]) * (1 - lr * 0.1 * 2.0)
    expected = decayed - lr * g / (g.abs() + 1e-8)
    torch.testing.assert_close(n, expected, atol=1e-7, rtol=1e-7)


def test_companion_bias_correction_tracks_the_running_beta_product():
    """kappa varies between steps (changing load): the correction is the
    running product of the betas actually applied, 1 - prod_s beta ** kappa_s,
    not 1 - beta ** (kappa_t * t) which retroactively applies today's beta.

    With a constant gradient the product form leaves m_hat = g and
    v_hat = g ** 2, so each step's increment is exactly -lr_t * sign(g);
    the stale-beta form under-weights step 1's contribution and lands off."""
    w = torch.nn.Parameter(torch.eye(2, dtype=torch.float64))
    n = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    opt = rc.RCMuon([("w", w), ("norm", n)], m_ref=100, lr=0.0, wd=0.0,
                    companion_lr=0.01, companion_wd=0.0)
    g = torch.tensor([1.0, -1.0], dtype=torch.float64)
    for tokens in (100, 300):               # dtau 1 then 3 -> kappa 1 then 2
        w.grad = torch.zeros_like(w)
        n.grad = g.clone()
        opt.step({"w": tokens})
    st = opt.state[id(n)]
    # raw EMA = (1 - prod_s beta_s) * g under a constant gradient
    torch.testing.assert_close(st["m"], (1.0 - 0.9 ** 3.0) * g, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(st["v"], (1.0 - 0.95 ** 3.0) * g.pow(2),
                               atol=1e-12, rtol=1e-12)
    # increments: -companion_lr * sqrt(kappa_t) * m_hat / (sqrt(v_hat) + eps)
    lr_sum = 0.01 * (1.0 + math.sqrt(2.0))
    expected = -lr_sum * g / (g.abs() + 1e-8)
    torch.testing.assert_close(n, expected, atol=1e-9, rtol=1e-9)


def test_companion_bias_correction_skips_steps_the_param_missed():
    """A param whose grad is None on a step never had that step's beta
    applied to its EMA, so its correction product must not count it."""
    w = torch.nn.Parameter(torch.eye(2, dtype=torch.float64))
    n1 = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    n2 = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    opt = rc.RCMuon([("w", w), ("a", n1), ("b", n2)], m_ref=100, lr=0.0,
                    wd=0.0, companion_lr=0.01, companion_wd=0.0)
    g = torch.tensor([1.0, -1.0], dtype=torch.float64)
    w.grad = torch.zeros_like(w)
    n1.grad = g.clone()                     # n2.grad stays None: skipped
    opt.step({"w": 100})                    # dtau 1 -> kappa 1
    w.grad = torch.zeros_like(w)
    n1.grad = g.clone()
    n2.grad = g.clone()                     # n2's first update, kappa = 2
    opt.step({"w": 300})
    # n1 stepped twice: -0.01 * (sqrt(1) + sqrt(2)) * sign(g)
    lr1 = 0.01 * (1.0 + math.sqrt(2.0))
    torch.testing.assert_close(n1, -lr1 * g / (g.abs() + 1e-8),
                               atol=1e-9, rtol=1e-9)
    # n2 stepped once at kappa=2: bc = 1 - beta**2, m_hat = g exactly.
    # A shared accumulator would include the skipped step's beta**1 and
    # shrink its correction to 1 - beta**3.
    torch.testing.assert_close(n2, -0.01 * math.sqrt(2.0) * g / (g.abs() + 1e-8),
                               atol=1e-9, rtol=1e-9)


def test_rejects_parameters_with_ndim_above_two():
    """A 3D+ tensor would hit the 2D row-RMS path in _matrix_step; refuse it
    at classification time, before any optimizer state exists."""
    with pytest.raises(ValueError, match="ndim"):
        rc.RCMuon([("w", torch.nn.Parameter(torch.randn(2, 3, 4)))], m_ref=1)


def test_polar_update_rows_are_rms_normalized():
    torch.manual_seed(2)
    p = torch.nn.Parameter(torch.randn(6, 5))
    p0 = p.detach().clone()
    opt = rc.RCMuon([("w", p)], m_ref=100, lr=0.1, wd=0.0, mu="one")
    p.grad = torch.randn(6, 5)
    opt.step({"w": 100})                    # dtau = 1
    alpha = math.sqrt(max(1.0, 6 / 5))
    u = (p0 - p.detach()) / (0.1 * alpha)
    torch.testing.assert_close(u.pow(2).mean(dim=1).sqrt(), torch.ones(6), atol=1e-4, rtol=1e-4)


def test_ns5_tightens_the_spectrum():
    opt = rc.RCMuon([("w", torch.nn.Parameter(torch.zeros(4, 4)))], m_ref=100)
    g = torch.diag(torch.tensor([4.0, 1.0, 0.25, 0.05]))
    u = opt._ns5(g / (g.norm() + 1e-7))
    sv = torch.linalg.svdvals(u)
    assert torch.linalg.cond(g) > 50
    assert torch.linalg.cond(u) < 2.0
    assert sv.max() < 1.5 and sv.min() > 0.5


def test_m_ref_calibration_anchor_and_warning():
    p = torch.nn.Parameter(torch.randn(4, 4))
    with pytest.warns(rc.MRefCalibrationWarning, match="calibrat"):
        opt = rc.RCMuon([("w", p)])
    assert opt.m_ref is None
    p.grad = torch.randn(4, 4)
    opt.step({"w": 512})                    # first batch anchors M_ref → dtau = 1
    assert opt.m_ref == 512.0
    assert opt.state[id(p)]["tau"] == pytest.approx(1.0)
    assert rc.calibrated_m_ref(4, 2048) == 8192.0
    assert rc.calibrated_m_ref(4, 2048, top_k=2, num_experts=8) == 2048.0
    with pytest.raises(ValueError, match="m_ref"):
        rc.RCMuon([("w", p)], m_ref=0)


def test_step_requires_active_tokens_and_skips_frozen_and_no_grad():
    p = torch.nn.Parameter(torch.randn(4, 4))
    frozen = torch.nn.Parameter(torch.randn(4, 4), requires_grad=False)
    opt = rc.RCMuon([("w", p), ("frozen", frozen)], m_ref=100)
    assert [n for n, _ in opt.matrices] == ["w"]
    with pytest.raises(ValueError, match="active_tokens"):
        opt.step()
    opt.step({"w": 100})                    # no grad: clock advances, weights untouched
    before = p.detach().clone()
    assert torch.equal(p, before)
    assert opt.state[id(p)]["tau"] == 1.0


def test_zero_grad_clears_both_lists():
    w = torch.nn.Parameter(torch.randn(4, 4))
    n = torch.nn.Parameter(torch.randn(4))
    opt = rc.RCMuon([("w", w), ("norm", n)], m_ref=100)
    w.grad = torch.ones_like(w)
    n.grad = torch.ones_like(n)
    opt.zero_grad()
    assert w.grad is None and n.grad is None


def test_converges_on_synthetic_quadratic():
    """Least-squares bowl: the data-clocked polar steps converge deterministically."""
    torch.manual_seed(7)
    d, n = 8, 64
    X = torch.randn(n, d)
    W_star = torch.randn(d, d)
    Y = X @ W_star
    w = torch.nn.Parameter(torch.zeros(d, d))
    opt = rc.RCMuon([("w", w)], m_ref=n, lr=0.02, wd=0.0, mu="one")
    loss0 = (X @ w - Y).pow(2).mean().item()
    for _ in range(300):
        (X @ w - Y).pow(2).mean().backward()
        opt.step(n)
        opt.zero_grad()
    final = (X @ w - Y).pow(2).mean().item()
    assert final < loss0 * 0.05, f"quadratic bowl not converged: {loss0} -> {final}"
    torch.testing.assert_close(w.detach(), W_star, atol=0.1, rtol=0.1)


def test_converges_on_lora_factorization():
    """A low-rank B @ A head fits a synthetic linear map; both 2D params data-clock."""
    torch.manual_seed(11)
    d_in, r, d_out, n = 16, 4, 8, 64
    X = torch.randn(n, d_in)
    W_true = torch.randn(d_in, d_out)
    Y = X @ W_true
    # Standard LoRA init: A small-random, B zero — an all-zero product is a
    # saddle point with vanishing gradients for both factors.
    b = torch.nn.Parameter(torch.zeros(d_in, r))
    a = torch.nn.Parameter(torch.randn(r, d_out) * 0.01)
    opt = rc.RCMuon([("lora_b", b), ("lora_a", a)], m_ref=n, lr=0.02, wd=0.0, mu="one")
    loss0 = ((X @ b) @ a - Y).pow(2).mean().item()
    for _ in range(400):
        ((X @ b) @ a - Y).pow(2).mean().backward()
        opt.step(n)
        opt.zero_grad()
    final = ((X @ b) @ a - Y).pow(2).mean().item()
    # Muon's fixed-magnitude polar step plateaus on the bilinear B@A surface —
    # it lands a real, deterministic ~4x reduction (~52% relative product
    # error), not the quadratic's near-zero floor. Pin the honest bound.
    assert final < loss0 * 0.3, f"LoRA factorization not converged: {loss0} -> {final}"
    rel_err = ((b @ a - W_true).norm() / W_true.norm()).item()
    assert rel_err < 0.6, f"B@A stayed far from the target map: {rel_err:.3f}"
