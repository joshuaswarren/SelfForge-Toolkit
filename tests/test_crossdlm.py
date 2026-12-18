"""Tests for scripts/crossdlm.py (CrossDLM suffix-gradient distillation).

Every numeric check compares the module against an independent computation:

  * finite differences of the teacher's block log-likelihood in float64 (the
    suffix gradient g_i),
  * explicit token substitution (Taylor score vs re-running the teacher),
  * brute-force enumeration of the teacher's joint over all compatible
    completions (the conditional token marginal the estimator targets),
  * the paper's analytic binary example (App. A.2 / A.5: 0.82 vs 0.5).

Run: python3 -m pytest tests/test_crossdlm.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import crossdlm as cd
from crossdlm import (
    BlockState,
    CrossDLMConfig,
    build_targets,
    collect_denoising_states,
    crossdlm_batch_loss,
    crossdlm_marginal_loss,
    make_block_state,
    reveal_step,
    sample_completions,
)


# ----------------------------------------------------------------- teachers
class AttnTeacher(nn.Module):
    """Tiny single-head causal self-attention LM (real suffix dependence)."""

    def __init__(self, vocab: int, dim: int, seed: int = 0) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(vocab, dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, vocab)
        for prm in self.parameters():
            prm.data = torch.randn(prm.shape, generator=gen) * 0.7

    def get_input_embeddings(self) -> nn.Embedding:
        return self.emb

    def forward(self, inputs_embeds: torch.Tensor, **_: object) -> torch.Tensor:
        t = inputs_embeds.shape[1]
        att = self.q(inputs_embeds) @ self.k(inputs_embeds).transpose(1, 2)
        att = att / inputs_embeds.shape[-1] ** 0.5
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool), 1)
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        return self.out(torch.tanh(att @ self.v(inputs_embeds)) + inputs_embeds)


A, B, BOS = 0, 1, 2


class BigramTeacher(nn.Module):
    """Vocab {A, B, BOS}; p(z1|BOS) = (.5,.5); p(same | prev) = .9.

    Joint over two tokens: P(AA)=P(BB)=.45, P(AB)=P(BA)=.05 (paper App. A.2).
    """

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(3, 3)
        self.emb.weight.data = torch.eye(3)
        self.emb.weight.requires_grad_(False)
        neg = -60.0  # BOS is never emitted
        rows = [[0.9, 0.1], [0.1, 0.9], [0.5, 0.5]]  # prev = A, B, BOS
        self.register_buffer("w", torch.tensor(
            [[torch.tensor(a).log().item(), torch.tensor(b).log().item(), neg]
             for a, b in rows]))

    def get_input_embeddings(self) -> nn.Embedding:
        return self.emb

    def forward(self, inputs_embeds: torch.Tensor, **_: object) -> torch.Tensor:
        return inputs_embeds @ self.w


def _state(prefix, block, visible) -> BlockState:
    return BlockState(
        torch.tensor(prefix), torch.tensor(block),
        torch.tensor(visible, dtype=torch.bool))


def _double_teacher(vocab=9, dim=6, seed=0) -> AttnTeacher:
    return AttnTeacher(vocab, dim, seed).double().eval()


# --------------------------------------------------------- config / state API
@pytest.mark.parametrize("size", [4, 5, 8, 16])
def test_config_accepts_block_sizes_4_to_16(size):
    assert CrossDLMConfig(block_size=size).block_size == size


@pytest.mark.parametrize("size", [0, 1, 3, 17, 64])
def test_config_rejects_other_block_sizes(size):
    with pytest.raises(ValueError, match="block_size"):
        CrossDLMConfig(block_size=size)


@pytest.mark.parametrize("kw", [
    {"num_completions": 0}, {"gamma": -0.1}, {"gamma": 1.1}, {"beta": 2.0},
    {"target_top_k": 0}, {"scoring": "magic"}, {"reveal_threshold": 0.0},
    {"reveal_threshold": 1.5},
])
def test_config_rejects_bad_values(kw):
    with pytest.raises(ValueError):
        CrossDLMConfig(**kw)


def test_make_block_state_enforces_block_size():
    prefix, mask = torch.tensor([1]), torch.zeros(4, dtype=torch.bool)
    ok = make_block_state(prefix, torch.zeros(4, dtype=torch.long), mask, 4)
    assert ok.block_len == 4 and ok.masked_idx.tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="expected 8"):
        make_block_state(prefix, torch.zeros(4, dtype=torch.long), mask, 8)
    with pytest.raises(ValueError, match="block_size"):
        make_block_state(prefix, torch.zeros(2, dtype=torch.long), mask[:2], 2)


def test_block_state_validation():
    with pytest.raises(ValueError, match="prefix"):
        BlockState(torch.tensor([], dtype=torch.long), torch.tensor([1]),
                   torch.tensor([True]))
    with pytest.raises(ValueError, match="match"):
        BlockState(torch.tensor([1]), torch.tensor([1, 2]), torch.tensor([True]))
    with pytest.raises(ValueError, match="bool"):
        BlockState(torch.tensor([1]), torch.tensor([1]), torch.tensor([1]))


# ------------------------------------- suffix gradient vs finite differences
def _block_logp_from_embeds(teacher, prefix, z, emb):
    """Reference log p(block) as a function of the input embeddings."""
    p = len(prefix)
    lp = F.log_softmax(teacher(inputs_embeds=emb.unsqueeze(0)), -1)[0]
    return sum(lp[p - 1 + j, z[j]] for j in range(len(z)))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_suffix_gradient_matches_finite_differences(seed):
    torch.manual_seed(seed)
    teacher = _double_teacher(seed=seed)
    prefix = torch.tensor([1, 2, 3])
    z = torch.tensor([[4, 0, 5, 2, 7]])
    _, _, g = cd._block_logprobs(teacher, prefix, z, need_grad=True,
                                 logits_to_keep=False)
    table = teacher.emb.weight.detach()
    base = table[torch.cat([prefix, z[0]])]
    for i in range(z.shape[1]):
        direction = torch.randn(table.shape[1], dtype=torch.float64)
        eps = 1e-6
        vals = []
        for sign in (1.0, -1.0):
            emb = base.clone()
            emb[len(prefix) + i] += sign * eps * direction
            with torch.no_grad():
                vals.append(float(_block_logp_from_embeds(
                    teacher, prefix.tolist(), z[0].tolist(), emb)))
        fd = (vals[0] - vals[1]) / (2 * eps)
        assert fd == pytest.approx(float((g[0, i] * direction).sum()), rel=1e-6, abs=1e-8)


def test_gradient_at_slot_i_is_the_suffix_only_gradient():
    """Causality: terms j <= i do not depend on the embedding at slot i, so the
    block gradient equals the gradient of sum_{j>i} log p(z_j | z_<j)."""
    teacher = _double_teacher()
    prefix = torch.tensor([1, 2])
    z = torch.tensor([[3, 6, 0, 4]])
    p = prefix.numel()
    _, _, g = cd._block_logprobs(teacher, prefix, z, need_grad=True,
                                 logits_to_keep=False)
    assert g is not None
    ids = torch.cat([prefix, z[0]])
    for i in range(z.shape[1]):
        emb = teacher.emb.weight.detach()[ids].clone().requires_grad_(True)
        lp = F.log_softmax(teacher(inputs_embeds=emb.unsqueeze(0)), -1)[0]
        if i == z.shape[1] - 1:
            assert torch.allclose(g[0, i], torch.zeros_like(g[0, i]), atol=1e-12)
            continue
        suffix = sum(lp[p - 1 + j, z[0, j]] for j in range(i + 1, z.shape[1]))
        (gi,) = torch.autograd.grad(suffix, emb)
        assert torch.allclose(g[0, i], gi[p + i], atol=1e-10)


# ---------------------------------- Taylor suffix scoring vs explicit tokens
def test_taylor_score_is_exact_at_last_slot_and_zero_at_current_token():
    teacher = _double_teacher()
    prefix = torch.tensor([1, 2, 3])
    z = torch.tensor([[4, 0, 5, 2], [8, 3, 3, 1]])
    logp, block, g = cd._block_logprobs(teacher, prefix, z, need_grad=True,
                                        logits_to_keep=False)
    assert g is not None
    table = teacher.emb.weight
    delta = cd._taylor_delta(logp, g, z, table, gamma=1.0)
    positions = torch.arange(z.shape[1])
    exact = cd._exact_delta(teacher, prefix, z, block, positions, table.shape[0],
                            False)
    last = z.shape[1] - 1
    # empty suffix: the first-order term is identically zero and exact
    assert torch.allclose(delta[:, last], exact[:, last], atol=1e-10)
    # the current token scores exactly 0 for every slot (Delta(z_i) = 0)
    for k in range(z.shape[0]):
        for i in range(z.shape[1]):
            assert float(delta[k, i, z[k, i]]) == pytest.approx(0.0, abs=1e-10)
            assert float(exact[k, i, z[k, i]]) == pytest.approx(0.0, abs=1e-10)


def _teacher_with_near_copies(eps: float, base_token: int, n_copy: int = 4):
    """Table rows 6..6+n_copy-1 are base_token's embedding + eps * u_v."""
    vocab, dim = 6 + n_copy, 6
    teacher = AttnTeacher(vocab, dim, seed=3).double().eval()
    gen = torch.Generator().manual_seed(11)
    u = torch.randn(n_copy, dim, generator=gen, dtype=torch.float64)
    with torch.no_grad():
        teacher.emb.weight[6:] = teacher.emb.weight[base_token] + eps * u
    return teacher


def test_taylor_error_shrinks_quadratically_in_embedding_distance():
    """|Delta_hat - Delta| for tokens whose embedding is eps away from the
    current token is O(eps^2): halving eps quarters the error."""
    prefix = torch.tensor([1, 2])
    z = torch.tensor([[0, 3, 4, 5]])          # supervise slot 1 (suffix of 2)
    errs, signal = {}, {}
    for eps in (0.2, 0.1, 0.05):
        teacher = _teacher_with_near_copies(eps, base_token=3)
        logp, block, g = cd._block_logprobs(teacher, prefix, z, need_grad=True,
                                            logits_to_keep=False)
        taylor = cd._taylor_delta(logp, g, z, teacher.emb.weight, 1.0)[0, 1, 6:]
        exact = cd._exact_delta(teacher, prefix, z, block, torch.tensor([1]),
                                teacher.emb.weight.shape[0], False)[0, 0, 6:]
        errs[eps] = float((taylor - exact).abs().max())
        # size of the suffix effect the Taylor term has to capture
        signal[eps] = float(
            (exact - (logp[0, 1, 6:] - logp[0, 1, 3])).abs().max())
    assert 0.15 < errs[0.1] / errs[0.2] < 0.40
    assert 0.15 < errs[0.05] / errs[0.1] < 0.40
    # not vacuous: the suffix effect dominates the error, increasingly so
    assert signal[0.05] > 10 * errs[0.05]
    assert signal[0.05] / errs[0.05] > signal[0.1] / errs[0.1] > signal[0.2] / errs[0.2]


def test_gamma_zero_is_the_causal_prefix_target():
    """gamma = 0 and K = 1 gives p(v | z_<i) of the sampled completion."""
    teacher = _double_teacher()
    state = _state([1, 2, 3], [0, 0, 0, 0], [False] * 4)
    logits = torch.randn(4, 9, dtype=torch.float64)
    gen = torch.Generator().manual_seed(0)
    tg = build_targets(logits, state, teacher, num_completions=1, gamma=0.0,
                       generator=gen)
    z = tg.completions
    prefix = state.prefix_ids
    ids = torch.cat([prefix, z[0]]).unsqueeze(0)
    with torch.no_grad():
        lp = F.log_softmax(teacher(inputs_embeds=teacher.emb(ids)), -1)[0]
    for mi, i in enumerate(tg.masked_idx.tolist()):
        want = lp[prefix.numel() - 1 + i].exp()
        assert torch.allclose(tg.target[mi], want, atol=1e-10)


# --------------------------------- estimator vs brute-force enumeration
def _exact_marginals(teacher, prefix, block, visible, vocab):
    """Brute-force pi_i(v) = P(X_i=v | visible) over all V^|M| completions."""
    midx = [i for i, vis in enumerate(visible) if not vis]
    joint = {}
    combos = list(itertools.product(range(vocab), repeat=len(midx)))
    zs = []
    for combo in combos:
        z = list(block)
        for i, v in zip(midx, combo):
            z[i] = v
        zs.append(z)
    zt = torch.tensor(zs)
    with torch.no_grad():
        logp, blk, _ = cd._block_logprobs(teacher, torch.tensor(prefix), zt,
                                          need_grad=False, logits_to_keep=False)
    probs = blk.exp()
    probs = probs / probs.sum()
    marg = torch.zeros(len(midx), vocab, dtype=probs.dtype)
    for row, combo in enumerate(combos):
        for mi, v in enumerate(combo):
            marg[mi, v] += probs[row]
        joint[combo] = float(probs[row])
    return marg


def _tv(a, b):
    return 0.5 * float((a - b).abs().sum(-1).max())


def test_exact_scoring_converges_to_enumerated_conditional_marginal():
    vocab = 4
    teacher = AttnTeacher(vocab, 5, seed=5).double().eval()
    prefix, block, visible = [1, 2], [0, 2, 0, 0], [False, True, False, False]
    state = _state(prefix, block, visible)
    want = _exact_marginals(teacher, prefix, block, visible, vocab)
    logits = torch.randn(4, vocab, dtype=torch.float64,
                         generator=torch.Generator().manual_seed(2))
    gen = torch.Generator().manual_seed(1)
    tg = build_targets(logits, state, teacher, num_completions=8000,
                       scoring="exact", generator=gen)
    assert tg.masked_idx.tolist() == [0, 2, 3]
    assert _tv(tg.target, want) < 0.04
    # and it is a genuinely conditional target: the visible token matters
    other = _exact_marginals(teacher, prefix, [0, 1, 0, 0], visible, vocab)
    assert _tv(want, other) > 0.05


def test_paper_binary_example_marginal_not_causal_prefix_average():
    """App. A.2/A.5: with the student proposing A w.p. .9 at both slots, the
    causal-prefix average for slot 2 is .82 but the teacher marginal is .5."""
    teacher = BigramTeacher().eval()
    state = _state([BOS], [0, 0], [False, False])
    logits = torch.tensor([[2.1972, 0.0, -60.0], [2.1972, 0.0, -60.0]])  # ln 9
    gen = torch.Generator().manual_seed(0)
    tg = build_targets(logits, state, teacher, num_completions=6000,
                       scoring="exact", generator=gen)
    assert float(tg.target[1, A]) == pytest.approx(0.5, abs=0.03)
    assert float(tg.target[0, A]) == pytest.approx(0.5, abs=0.03)
    # beta = 0 drops the importance correction: recovers the biased .82
    naive = build_targets(logits, state, teacher, num_completions=6000,
                          scoring="exact", beta=0.0,
                          generator=torch.Generator().manual_seed(0))
    assert float(naive.target[1, A]) == pytest.approx(0.82, abs=0.03)


def test_exact_target_matches_hand_computed_equations_15_16():
    """Recompute pi_hat from the returned completions with plain loops:
    log w_ik = log p(z_k) + logsumexp_v Delta_i(v) - sum_{j != i} log F_j(z_kj)."""
    vocab = 4
    teacher = AttnTeacher(vocab, 5, seed=8).double().eval()
    prefix, block, visible = [1, 2], [0, 3, 0, 0], [False, True, False, False]
    state = _state(prefix, block, visible)
    logits = torch.randn(4, vocab, dtype=torch.float64,
                         generator=torch.Generator().manual_seed(12))
    tg = build_targets(logits, state, teacher, num_completions=3,
                       scoring="exact", generator=torch.Generator().manual_seed(5))
    logq = F.log_softmax(logits, -1)

    def block_logp(tokens):
        ids = torch.tensor(prefix + list(tokens)).unsqueeze(0)
        with torch.no_grad():
            lp = F.log_softmax(teacher(inputs_embeds=teacher.emb(ids)), -1)[0]
        return sum(float(lp[len(prefix) - 1 + j, t]) for j, t in enumerate(tokens))

    masked = tg.masked_idx.tolist()
    for mi, i in enumerate(masked):
        log_ws, locals_ = [], []
        for z in tg.completions.tolist():
            base = block_logp(z)
            scores = []
            for v in range(vocab):
                zz = list(z)
                zz[i] = v
                scores.append(block_logp(zz) - base)
            scores = torch.tensor(scores, dtype=torch.float64)
            others = sum(float(logq[j, z[j]]) for j in masked if j != i)
            log_ws.append(base + float(torch.logsumexp(scores, 0)) - others)
            locals_.append(torch.softmax(scores, 0))
        alpha = torch.softmax(torch.tensor(log_ws, dtype=torch.float64), 0)
        want = sum(a * g for a, g in zip(alpha, locals_))
        assert torch.allclose(tg.target[mi], want, atol=1e-10)


def test_k1_target_is_a_single_local_conditional():
    teacher = _double_teacher()
    state = _state([1, 2, 3], [0, 5, 0, 0], [False, True, False, False])
    logits = torch.randn(4, 9, dtype=torch.float64)
    tg = build_targets(logits, state, teacher, num_completions=1,
                       generator=torch.Generator().manual_seed(4))
    assert torch.allclose(tg.ess, torch.ones(3, dtype=tg.ess.dtype))
    assert torch.allclose(tg.target.sum(-1), torch.ones(3, dtype=tg.target.dtype))


def test_targets_are_distributions_and_only_masked_slots():
    teacher = _double_teacher()
    state = _state([1, 2, 3], [4, 0, 7, 0], [True, False, True, False])
    logits = torch.randn(4, 9, dtype=torch.float64)
    tg = build_targets(logits, state, teacher, num_completions=4,
                       generator=torch.Generator().manual_seed(1))
    assert tg.masked_idx.tolist() == [1, 3]
    assert tg.target.shape == (2, 9)
    assert (tg.target >= 0).all()
    assert torch.allclose(tg.target.sum(-1), torch.ones(2, dtype=tg.target.dtype))
    assert (tg.ess >= 1 - 1e-9).all() and (tg.ess <= 4 + 1e-9).all()
    # visible tokens stay fixed in every completion
    assert (tg.completions[:, 0] == 4).all() and (tg.completions[:, 2] == 7).all()


def test_taylor_target_is_close_to_exact_target_on_same_samples():
    """Same completions, two scorers: the Taylor marginal tracks the exact one
    (the approximation is not arbitrary), and is not bit-identical to it."""
    vocab = 5
    teacher = AttnTeacher(vocab, 6, seed=9).double().eval()
    teacher.emb.weight.data *= 0.2       # small embedding gaps: Taylor regime
    state = _state([1, 2], [0, 3, 0, 0], [False, True, False, False])
    logits = torch.randn(4, vocab, dtype=torch.float64,
                         generator=torch.Generator().manual_seed(6))
    kw = {"num_completions": 8}
    t = build_targets(logits, state, teacher, scoring="taylor",
                      generator=torch.Generator().manual_seed(3), **kw)
    e = build_targets(logits, state, teacher, scoring="exact",
                      generator=torch.Generator().manual_seed(3), **kw)
    assert torch.equal(t.completions, e.completions)
    assert _tv(t.target, e.target) < 0.08
    assert _tv(t.target, e.target) > 0.0


# ------------------------------------------------------------------- the loss
def test_loss_matches_manual_cross_entropy_to_targets():
    teacher = _double_teacher()
    state = _state([1, 2, 3], [0, 6, 0, 0], [False, True, False, False])
    cfg = CrossDLMConfig(block_size=4, target_top_k=None)
    logits = torch.randn(4, 9, dtype=torch.float64, requires_grad=True)
    loss, stats = crossdlm_marginal_loss(
        logits, state, teacher, cfg, torch.Generator().manual_seed(7))
    tg = build_targets(logits.detach(), state, teacher,
                       num_completions=cfg.num_completions,
                       generator=torch.Generator().manual_seed(7))
    logq = F.log_softmax(logits.detach(), -1)[tg.masked_idx]
    want = -(tg.target * logq).sum(-1).mean()
    assert float(loss.detach()) == pytest.approx(float(want), rel=1e-10)
    assert stats["n_masked"] == 3.0 and 1.0 <= stats["mean_ess"] <= 4.0


def test_gradient_reaches_only_masked_student_rows_and_not_the_teacher():
    teacher = AttnTeacher(9, 6).eval()        # parameters require grad
    state = _state([1, 2, 3], [0, 6, 0, 0], [False, True, False, False])
    logits = torch.randn(4, 9, requires_grad=True)
    loss, _ = crossdlm_marginal_loss(
        logits, state, teacher, CrossDLMConfig(),
        torch.Generator().manual_seed(0))
    loss.backward()
    assert logits.grad is not None
    assert float(logits.grad[1].abs().sum()) == 0.0         # visible row
    assert all(float(logits.grad[i].abs().sum()) > 0 for i in (0, 2, 3))
    assert all(prm.grad is None for prm in teacher.parameters())


def test_gradient_equals_softmax_minus_target():
    """d loss / d logits_i = (sum(target_i) * softmax_i - target_i) / |M|."""
    teacher = _double_teacher()
    state = _state([1, 2], [0, 0, 0, 0], [False] * 4)
    cfg = CrossDLMConfig(target_top_k=None)
    logits = torch.randn(4, 9, dtype=torch.float64, requires_grad=True)
    loss, _ = crossdlm_marginal_loss(
        logits, state, teacher, cfg, torch.Generator().manual_seed(2))
    loss.backward()
    tg = build_targets(logits.detach(), state, teacher,
                       generator=torch.Generator().manual_seed(2))
    want = (F.softmax(logits.detach(), -1) - tg.target) / 4
    assert torch.allclose(logits.grad, want, atol=1e-10)


def test_top_k_keeps_largest_target_entries_unrenormalised():
    t = torch.tensor([[0.5, 0.3, 0.15, 0.05], [0.1, 0.2, 0.3, 0.4]])
    out = cd._sparsify(t, 2)
    assert torch.allclose(out, torch.tensor([[0.5, 0.3, 0, 0], [0, 0, 0.3, 0.4]]))
    assert torch.equal(cd._sparsify(t, None), t)
    assert torch.equal(cd._sparsify(t, 4), t)


def test_top_k_reports_retained_mass():
    teacher = _double_teacher()
    state = _state([1, 2, 3], [0] * 4, [False] * 4)
    logits = torch.randn(4, 9, dtype=torch.float64)
    _, stats = crossdlm_marginal_loss(
        logits, state, teacher, CrossDLMConfig(target_top_k=2),
        torch.Generator().manual_seed(0))
    assert 0.0 < stats["retained_mass"] < 1.0


def test_fully_visible_state_gives_zero_loss_with_a_graph():
    teacher = _double_teacher()
    state = _state([1, 2], [3, 4, 5, 6], [True] * 4)
    logits = torch.randn(4, 9, dtype=torch.float64, requires_grad=True)
    loss, stats = crossdlm_marginal_loss(logits, state, teacher)
    assert float(loss.detach()) == 0.0 and stats == {"n_masked": 0.0}
    loss.backward()
    assert float(logits.grad.abs().sum()) == 0.0


def test_loss_validates_inputs():
    teacher = _double_teacher()
    state = _state([1, 2], [0] * 4, [False] * 4)
    logits = torch.randn(4, 9, dtype=torch.float64)
    with pytest.raises(ValueError, match="block length"):
        crossdlm_marginal_loss(torch.randn(8, 9), _state([1], [0] * 8, [False] * 8),
                               teacher)
    with pytest.raises(ValueError, match="vocab"):
        crossdlm_marginal_loss(torch.randn(4, 5, dtype=torch.float64), state,
                               teacher)
    teacher.train()
    with pytest.raises(ValueError, match="eval"):
        crossdlm_marginal_loss(logits, state, teacher)


def test_student_distils_the_marginal_not_the_causal_prefix_average():
    """Fit logits on a 4-slot version of the paper's binary chain. Every slot's
    teacher marginal is .5 (the chain is symmetric); the causal-prefix average
    under the student's initial .9 proposal would give .82 for slots 1..3."""
    torch.manual_seed(0)
    teacher = BigramTeacher().eval()
    cfg = CrossDLMConfig(block_size=4, num_completions=32, scoring="exact",
                         target_top_k=None)
    state4 = _state([BOS], [0, 0, 0, 0], [False] * 4)
    init = torch.tensor([2.1972, 0.0, -60.0]).repeat(4, 1)
    logits = nn.Parameter(init.clone())
    opt = torch.optim.Adam([logits], lr=0.1)
    gen = torch.Generator().manual_seed(0)
    for _ in range(60):
        opt.zero_grad()
        loss, _ = crossdlm_marginal_loss(logits, state4, teacher, cfg, gen)
        loss.backward()
        opt.step()
    probs = F.softmax(logits.detach(), -1)
    # per-slot values are noisy at K=32; the mean over slots is not
    mean_a = float(probs[:, A].mean())
    assert mean_a == pytest.approx(0.5, abs=0.1)
    assert mean_a < 0.62                      # clearly away from the .82 bias


def test_batch_loss_is_mean_of_state_losses():
    teacher = _double_teacher()
    cfg = CrossDLMConfig(target_top_k=None)
    states = [_state([1, 2], [0] * 4, [False] * 4),
              _state([3, 4, 5], [0, 7, 0, 0], [False, True, False, False])]
    lg = [torch.randn(4, 9, dtype=torch.float64) for _ in states]
    got, _ = crossdlm_batch_loss(lg, states, teacher, cfg,
                                 torch.Generator().manual_seed(3))
    gen = torch.Generator().manual_seed(3)
    parts = [crossdlm_marginal_loss(a, s, teacher, cfg, gen)[0]
             for a, s in zip(lg, states)]
    assert float(got) == pytest.approx(float(torch.stack(parts).mean()), rel=1e-12)
    with pytest.raises(ValueError):
        crossdlm_batch_loss(lg[:1], states, teacher, cfg)
    with pytest.raises(ValueError):
        crossdlm_batch_loss([], [], teacher, cfg)


@pytest.mark.parametrize("size", [4, 8, 16])
def test_end_to_end_at_each_block_size(size):
    teacher = AttnTeacher(11, 8).eval()
    cfg = CrossDLMConfig(block_size=size)
    mask = torch.zeros(size, dtype=torch.bool)
    mask[0] = True
    state = make_block_state(torch.tensor([1, 2, 3]),
                             torch.arange(size) % 11, mask, size)
    logits = torch.randn(size, 11, requires_grad=True)
    loss, stats = crossdlm_marginal_loss(
        logits, state, teacher, cfg, torch.Generator().manual_seed(0))
    loss.backward()
    assert torch.isfinite(loss) and stats["n_masked"] == size - 1
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


# ------------------------------------------------------------ proposal sampler
def test_sample_completions_distribution_and_log_probs():
    logits = torch.tensor([[1.0, 0.0, -1.0], [0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    state = _state([1], [9, 0, 2], [True, False, True])  # token 9 is arbitrary
    z, log_q = sample_completions(
        logits, state, 20000, torch.Generator().manual_seed(0))
    assert (z[:, 0] == 9).all() and (z[:, 2] == 2).all()
    assert (log_q[:, 0] == 0).all() and (log_q[:, 2] == 0).all()
    freq = torch.bincount(z[:, 1], minlength=3).float() / 20000
    assert torch.allclose(freq, torch.full((3,), 1 / 3), atol=0.02)
    assert torch.allclose(log_q[:, 1], torch.full((20000,), -1.0986123), atol=1e-5)


def test_sample_completions_checks_shape():
    with pytest.raises(ValueError, match="L, V"):
        sample_completions(torch.randn(3, 4), _state([1], [0] * 4, [False] * 4), 2)


# ------------------------------------------------------ on-policy state source
def test_reveal_step_threshold_and_fallback():
    state = _state([1], [0, 0, 0, 0], [False] * 4)
    logits = torch.tensor([[9.0, 0, 0], [0.0, 0.0, 9.0], [1.0, 0.9, 0.8],
                           [0.5, 0.4, 0.3]])
    out = reveal_step(logits, state, 0.9)
    assert out.visible_mask.tolist() == [True, True, False, False]
    assert out.visible_tokens[:2].tolist() == [0, 2]
    # nothing above threshold: only the single most confident slot reveals
    flat = torch.tensor([[1.0, 0.9, 0.8], [1.0, 0.0, 0.0], [0.3, 0.2, 0.1],
                         [0.0, 0.0, 0.0]])
    out = reveal_step(flat, state, 0.95)
    assert out.visible_mask.tolist() == [False, True, False, False]
    assert out.visible_tokens[1] == 0
    # already complete: unchanged
    done = _state([1], [1, 2, 3, 4], [True] * 4)
    assert reveal_step(logits, done, 0.9) is done


def test_collect_denoising_states_terminates_with_nonterminal_states():
    calls = []

    def student(st: BlockState) -> torch.Tensor:
        calls.append(int(st.visible_mask.sum()))
        gen = torch.Generator().manual_seed(len(calls))
        return torch.randn(st.block_len, 6, generator=gen) * 2

    states = collect_denoising_states(student, torch.tensor([1, 2]), 8, 0.9)
    assert 1 <= len(states) <= 8
    revealed = [int(s.visible_mask.sum()) for s in states]
    assert revealed[0] == 0
    assert revealed == sorted(set(revealed))          # strictly grows
    assert all(s.masked_idx.numel() > 0 for s in states)
    with pytest.raises(ValueError):
        collect_denoising_states(student, torch.tensor([1]), 3)


# ------------------------------------------------------------- HuggingFace
def test_hf_llama_teacher_and_logits_to_keep_agree():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(
        vocab_size=19, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
    torch.manual_seed(0)
    try:
        teacher = transformers.LlamaForCausalLM(cfg).eval()
    except ImportError as e:  # transformers 5.x needs torch>=2.6
        pytest.skip(f"transformers cannot build torch models here: {e!s:.60}")
    state = _state([1, 2, 3, 4, 5], [0, 7, 0, 0], [False, True, False, False])
    logits = torch.randn(4, 19)
    out = {}
    for keep in (False, True):
        tg = build_targets(logits, state, teacher, num_completions=3,
                           logits_to_keep=keep,
                           generator=torch.Generator().manual_seed(0))
        out[keep] = tg.target
    assert torch.allclose(out[False], out[True], atol=1e-5)
    loss, _ = crossdlm_marginal_loss(
        logits.clone().requires_grad_(True), state, teacher, CrossDLMConfig(),
        torch.Generator().manual_seed(0))
    assert torch.isfinite(loss)


def test_hf_gradient_matches_finite_differences_in_float64():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(
        vocab_size=13, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
    torch.manual_seed(1)
    try:
        teacher = transformers.LlamaForCausalLM(cfg).double().eval()
    except ImportError as e:
        pytest.skip(f"transformers cannot build torch models here: {e!s:.60}")
    prefix = torch.tensor([1, 2, 3])
    z = torch.tensor([[4, 0, 5, 2]])
    _, _, g = cd._block_logprobs(teacher, prefix, z, need_grad=True,
                                 logits_to_keep=False)
    table = teacher.get_input_embeddings().weight.detach()
    base = table[torch.cat([prefix, z[0]])]
    p = len(prefix)
    for i in range(z.shape[1]):
        direction = torch.randn(16, dtype=torch.float64)
        vals = []
        eps = 1e-4   # HF RMSNorm upcasts to float32: keep the step above its noise
        for sign in (1.0, -1.0):
            emb = base.clone()
            emb[p + i] += sign * eps * direction
            with torch.no_grad():
                lp = F.log_softmax(teacher(inputs_embeds=emb.unsqueeze(0)).logits, -1)[0]
            vals.append(float(sum(lp[p - 1 + j, z[0, j]] for j in range(4))))
        fd = (vals[0] - vals[1]) / (2 * eps)
        assert fd == pytest.approx(float((g[0, i] * direction).sum()), rel=2e-3, abs=1e-4)


# ---------------------------------------------------------------------- CLI
def test_selfcheck_cli_reports_parity(capsys):
    assert cd.main(["selfcheck"]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["schema"] == "crossdlm-selfcheck/1" and rec["ok"] is True
    assert rec["max_rel_err"] < 1e-6


def test_demo_cli_runs_a_backward_pass(capsys):
    assert cd.main(["demo", "--crossdlm-block-size", "4", "--vocab", "16"]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["states"] >= 1 and rec["grad_norm"] > 0
    assert rec["config"]["block_size"] == 4


def test_args_round_trip_into_config():
    ap = argparse.ArgumentParser()
    cd.add_crossdlm_args(ap)
    args = ap.parse_args([
        "--crossdlm", "--crossdlm-block-size", "16",
        "--crossdlm-num-completions", "2", "--crossdlm-gamma", "0.5",
        "--crossdlm-beta", "0.25", "--crossdlm-top-k", "0",
        "--crossdlm-scoring", "exact", "--crossdlm-reveal-threshold", "0.8",
        "--crossdlm-logits-to-keep"])
    cfg = cd.config_from_args(args)
    assert (cfg.block_size, cfg.num_completions, cfg.gamma, cfg.beta,
            cfg.target_top_k, cfg.scoring, cfg.reveal_threshold,
            cfg.logits_to_keep) == (16, 2, 0.5, 0.25, None, "exact", 0.8, True)
    assert args.crossdlm is True
    defaults = cd.config_from_args(ap.parse_args([]))
    assert defaults == CrossDLMConfig() and ap.parse_args([]).crossdlm is False


def test_args_reject_out_of_range_block_size():
    ap = argparse.ArgumentParser()
    cd.add_crossdlm_args(ap)
    with pytest.raises(ValueError, match="block_size"):
        cd.config_from_args(ap.parse_args(["--crossdlm-block-size", "32"]))
