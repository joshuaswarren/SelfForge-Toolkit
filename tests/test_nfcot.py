"""Tests for scripts/nfcot.py: NF-CoT flow math and LaDi-RL credit."""
import math
import sys
from pathlib import Path

import pytest
import torch

# No .resolve(): mutation runners symlink the tree, and resolving would
# import the unmutated original.
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import nfcot


def _stack(dim=6, cond=8, blocks=3, seed=7):
    torch.manual_seed(seed)
    return nfcot.MetaFlow(dim, cond, blocks=blocks, hidden=32)


# ---------------- MetaBlocks ----------------


def test_fresh_flow_is_the_identity():
    flow = _stack()
    e = torch.randn(3, 5, 6)
    ctx = torch.randn(3, 5, 8)
    u, logdet = flow(e, ctx)
    assert torch.allclose(u, e)
    assert torch.allclose(logdet, torch.zeros_like(logdet))


def test_flow_inverts_and_logdets_cancel():
    flow = _stack()
    with torch.no_grad():  # move off the identity init
        for blk in flow.blocks:
            blk.out.weight.normal_(0, 0.3)
            blk.out.bias.normal_(0, 0.2)
    e, ctx = torch.randn(2, 4, 6), torch.randn(2, 4, 8)
    u, ld = flow(e, ctx)
    e_back, ld_inv = flow.inverse(u, ctx)
    assert torch.allclose(e_back, e, atol=1e-4)
    assert torch.allclose(ld + ld_inv, torch.zeros_like(ld), atol=1e-5)


def test_flow_is_causal_in_the_block_dim():
    flow = _stack()
    with torch.no_grad():
        for blk in flow.blocks:
            blk.out.weight.normal_(0, 0.3)
    e, ctx = torch.randn(2, 6), torch.randn(2, 8)
    u, _ = flow.blocks[0](e, ctx)
    e_pert = e.clone()
    e_pert[:, 3] += 5.0            # perturb dim 3
    u_pert, _ = flow.blocks[0](e_pert, ctx)
    assert torch.allclose(u_pert[:, :3], u[:, :3])          # earlier dims unchanged
    assert not torch.allclose(u_pert[:, 3:], u[:, 3:])      # dim 3 and after may move


def test_dim0_is_conditioned_on_ctx():
    """(a_0, b_0) = g(ctx): dim 0 has no e inputs, so it must depend on the
    context. Regression: hidden degrees >= 0 left dim 0 constant in ctx."""
    blk = nfcot.CausalAffineBlock(4, 8, hidden=32)
    torch.manual_seed(5)
    with torch.no_grad():
        blk.ctx0.weight.normal_(0, 0.5)
        blk.ctx0.bias.normal_(0, 0.2)
    e, ctx = torch.randn(2, 4), torch.randn(2, 8)
    u, _ = blk(e, ctx)
    ctx_pert = ctx + 3.0
    u_pert, _ = blk(e, ctx_pert)
    assert not torch.allclose(u_pert[:, 0], u[:, 0])


def test_inverse_is_differentiable():
    """inverse() accumulates columns, no in-place writes into a read tensor:
    a backward through it must not raise 'modified by an inplace operation'."""
    flow = _stack()
    with torch.no_grad():
        for blk in flow.blocks:
            blk.out.weight.normal_(0, 0.3)
    e, ctx = torch.randn(1, 6), torch.randn(1, 8)
    u, _ = flow(e, ctx)
    e_back, _ = flow.inverse(u, ctx)
    e_back.sum().backward()                             # must not raise


def test_logdet_matches_the_numeric_jacobian():
    dim = 4
    blk = nfcot.CausalAffineBlock(dim, 8, hidden=32)
    torch.manual_seed(3)
    with torch.no_grad():
        blk.out.weight.normal_(0, 0.5)
    e, ctx = torch.randn(dim), torch.randn(8)
    u, ld = blk(e, ctx)
    jac = torch.autograd.functional.jacobian(lambda x: blk(x, ctx)[0], e)
    assert abs(jac.det().abs().log().item() - ld.item()) < 1e-4


def test_exact_likelihood_integrates_to_one():
    """log p(e|q) is a normalized density: numerically integrate it in 2D."""
    torch.manual_seed(0)
    flow = nfcot.MetaFlow(2, 4, blocks=2, hidden=16)
    head = nfcot.NFHead(4, 2)
    ctx, h = torch.randn(1, 1, 4).expand(-1, 1, -1), torch.randn(1, 1, 4)
    grid = torch.linspace(-6, 6, 241)
    dx = grid[1] - grid[0]
    mass = 0.0
    for x in grid:
        for y in grid:
            e = torch.tensor([[x, y]])
            u, ld = flow(e, ctx[0])
            logp = head.log_prob(u, h[0]).item() + ld.item()
            mass += math.exp(logp) * dx * dx
    assert 0.98 < mass < 1.02


# ---------------- NF head ----------------


def test_head_log_prob_is_the_standard_normal_logpdf():
    head = nfcot.NFHead(4, 3)
    with torch.no_grad():
        head.proj.weight.zero_()
        head.proj.bias.zero_()          # mu = 0, sigma = 1
    u = torch.tensor([[1.0, -0.5, 2.0]])
    lp = head.log_prob(u, torch.zeros(1, 4))
    expect = -0.5 * (u.square().sum() + 3 * nfcot.LOG2PI)
    assert torch.allclose(lp[0], expect)


def test_head_sampling_is_stochastic_and_seeded():
    head = nfcot.NFHead(4, 3)
    h = torch.randn(5, 4)
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    a, b = head.sample(h, generator=g1), head.sample(h, generator=g2)
    assert torch.allclose(a, b)
    g3 = torch.Generator().manual_seed(2)
    assert not torch.allclose(a, head.sample(h, generator=g3))
    mu, _ = head.params(h)
    assert not torch.allclose(a, mu)    # sampling, not a deterministic read-out


def test_head_reads_only_its_own_position():
    """Scoring position i reads h_i only: future h cannot change it. (The
    KV-cache causal contract itself lives in the backbone that produces h,
    outside this module; this pins the head's per-position read.)"""
    head = nfcot.NFHead(4, 3)
    h = torch.randn(1, 5, 4)
    u = torch.randn(1, 5, 3)
    lp = head.log_prob(u, h)
    h_pert = h.clone()
    h_pert[:, 3:] += 9.0
    lp_pert = head.log_prob(u, h_pert)
    assert torch.allclose(lp_pert[:, :3], lp[:, :3])


# ---------------- LaDi-RL: hierarchical uncoupled credit ----------------


def test_advantage_shapes_and_defaults_4x4():
    r = torch.rand(nfcot.LADI_N, nfcot.LADI_M)
    a_lat, a_txt, flat_l, flat_t = nfcot.ladi_advantages(r)
    assert a_lat.shape == (4,) and a_txt.shape == (4, 4)
    assert flat_l.dim() == 0                          # scalar: one standardizer per group
    assert flat_t.shape == (4,)


def test_latent_advantage_uses_the_decoder_marginalized_mean():
    """A_latent depends on R_bar_n = mean_m R only: two latents with the same
    mean but different spread tie."""
    r = torch.tensor([
        [0.0, 1.0, 0.0, 1.0],     # mean 0.5
        [0.5, 0.5, 0.5, 0.5],     # mean 0.5, zero spread
        [0.0, 0.0, 0.0, 0.0],     # mean 0
        [1.0, 1.0, 1.0, 1.0],     # mean 1
    ])
    a_lat, a_txt, _, flat_t = nfcot.ladi_advantages(r)
    assert torch.isclose(a_lat[0], a_lat[1])      # same mean -> same latent grade
    assert flat_t[1] and flat_t[2] and flat_t[3]  # zero-spread rows carry no text signal
    assert a_lat[3] > 0 > a_lat[2]


def test_text_advantage_is_within_latent_only():
    """A_{n,m} standardizes strictly inside row n: another latent's rewards
    cannot touch it, and a bad latent does not sink a good decode."""
    r = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 4)
    a_lat, a_txt, _, _ = nfcot.ladi_advantages(r)
    assert torch.isclose(a_lat, torch.zeros_like(a_lat)).all()  # all latents tied
    assert (a_txt[:, 3] > 0).all() and (a_txt[:, :3] < 0).all()
    r2 = r.clone()
    r2[1] = torch.tensor([1.0, 1.0, 1.0, 0.0])    # invert row 1's success
    _, a_txt2, _, _ = nfcot.ladi_advantages(r2)
    assert torch.allclose(a_txt2[0], a_txt[0])    # row 0 untouched
    assert (a_txt2[1, 0] > 0) and (a_txt2[1, 3] < 0)


def test_constant_group_carries_no_gradient():
    r = torch.ones(4, 4)
    a_lat, a_txt, flat_l, flat_t = nfcot.ladi_advantages(r)
    assert flat_l and flat_t.all()
    assert torch.all(a_lat == 0) and torch.all(a_txt == 0)


# ---------------- LaDi-RL: clip losses ----------------


def test_latent_loss_is_grpo_over_positions():
    N, K = 4, 10
    a_lat = torch.tensor([1.0, -1.0, 0.5, -0.5])
    logp = torch.zeros(N, K)
    new = logp.clone()
    new[0] += 0.1                          # good latent moved up
    new[1] += 0.5                          # bad latent moved up hard (clipped)
    loss = nfcot.ladi_latent_loss(new, logp, a_lat)
    # Row 0 (adv +1, ratio e^.1): contributes -e^.1.
    # Row 1 (adv -1, ratio e^.5): min(-e^.5, 0.8*-1) = -e^.5 -> contributes +e^.5.
    # Rows 2/3 (ratio 1): cancel each other. Mean over N members of K-sums:
    row = (math.exp(0.5) - math.exp(0.1)) / N
    assert torch.isclose(loss, torch.tensor(row, dtype=loss.dtype))


def test_text_loss_uses_asymmetric_clip():
    N, M, L = 2, 4, 5
    a_txt = torch.full((N, M), 1.0)
    logp = torch.zeros(N, M, L)
    new = logp.clone()
    new += 0.3                              # above the high clip (0.28)
    loss = nfcot.ladi_text_loss(new, logp, a_txt)
    assert torch.isclose(loss, torch.tensor(-(1.0 + nfcot.LADI_EPS_X_HIGH)))


def test_joint_loss_weights_alpha():
    loss = nfcot.ladi_joint_loss(torch.tensor(2.0), torch.tensor(4.0), alpha=0.75)
    assert torch.isclose(loss, torch.tensor(0.75 * 2.0 + 0.25 * 4.0))


# ---------------- LaDi-RL: repulsive-KDE diversity ----------------


def test_repulsion_is_antisymmetric_and_bounded():
    z = torch.randn(4, 8)
    f = nfcot.repulsion_force(z)
    assert f.shape == z.shape
    assert torch.allclose(f.sum(0), torch.zeros(8), atol=1e-5)  # pairwise cancel
    assert torch.isfinite(f).all()


def test_repulsion_pushes_apart_and_identicals_are_safe():
    z = torch.tensor([[0.0], [1.0], [5.0]])
    f = nfcot.repulsion_force(z)
    assert f[0, 0] < 0                    # z_0 pushed away from the close pair
    assert f[1, 0] - f[0, 0] > 0          # the close pair separates relative to itself
    same = torch.zeros(4, 3)
    assert torch.all(nfcot.repulsion_force(same) == 0)  # no NaN on sigma=0


def test_annealing_hits_early_positions_hardest():
    g0 = nfcot.anneal_gamma(0, 10, 0.1)
    g9 = nfcot.anneal_gamma(9, 10, 0.1)
    assert g0 == pytest.approx(0.1) and g9 == pytest.approx(0.01)


def test_guided_sample_spreads_the_group():
    torch.manual_seed(0)
    head = nfcot.NFHead(4, 8)
    with torch.no_grad():
        head.proj.weight.normal_(0, 0.1)
        head.proj.bias.zero_()           # sigma = 1, mu ~ 0
    h = torch.zeros(4, 4)
    plain = head.sample(h, generator=torch.Generator().manual_seed(5))
    guided = nfcot.repulsive_nf_sample(head, h, position=0, total_positions=10,
                                       gamma_max=1.0,
                                       generator=torch.Generator().manual_seed(5))
    def spread(x):
        return torch.pdist(x).mean()
    assert spread(guided) > spread(plain)


def test_full_pipeline_shapes():
    """Smoke: e -> u -> logp + LaDi-RL losses over a 4x4 rollout."""
    torch.manual_seed(1)
    B, K, D, C, H = 4, 10, 6, 8, 16
    flow = nfcot.MetaFlow(D, C, blocks=2, hidden=32)
    head = nfcot.NFHead(H, D)
    e, ctx, h = torch.randn(B, K, D), torch.randn(B, K, C), torch.randn(B, K, H)
    logp_e, u = nfcot.thought_log_likelihood(flow, head, e, ctx, h)
    assert logp_e.shape == (B, K) and torch.isfinite(logp_e).all()
    rewards = torch.rand(4, 4)
    a_lat, a_txt, _, _ = nfcot.ladi_advantages(rewards)
    lp_old = head.log_prob(u.detach(), h).detach()
    lp_new = head.log_prob(u, h)
    L_lat = nfcot.ladi_latent_loss(lp_new, lp_old, a_lat)
    L_txt = nfcot.ladi_text_loss(torch.zeros(4, 4, 7), torch.zeros(4, 4, 7), a_txt)
    L = nfcot.ladi_joint_loss(L_lat, L_txt)
    L.backward()
    assert head.proj.weight.grad is not None
