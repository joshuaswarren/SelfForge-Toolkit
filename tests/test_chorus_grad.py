"""Tests for scripts/chorus_grad.py (Generalized Sigsoftmax, Joshua #13449)."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import chorus_grad as cg


def _logits(seed=0, shape=(3, 5, 17)):
    torch.manual_seed(seed)
    return torch.randn(*shape) * 3


def test_default_head_is_exactly_softmax():
    z = _logits()
    head = cg.GeneralizedSigsoftmax()
    assert torch.allclose(head.log_probs(z), torch.log_softmax(z, -1),
                          atol=1e-6)


def test_matches_the_published_formula():
    # p_v = exp(z_v) * sigmoid(alpha * z_v + gamma) / Z
    z = _logits(1)
    alpha, gamma = 1.3, -0.4
    unnorm = torch.exp(z) * torch.sigmoid(alpha * z + gamma)
    want = unnorm / unnorm.sum(-1, keepdim=True)
    got = cg.GeneralizedSigsoftmax(alpha, gamma).log_probs(z).exp()
    assert torch.allclose(got, want, atol=1e-5)
    assert torch.allclose(got.sum(-1), torch.ones(3, 5), atol=1e-5)


def test_two_scalars_and_both_get_gradient_from_identity_init():
    z = _logits(2)
    head = cg.GeneralizedSigsoftmax()
    assert sum(p.numel() for p in head.parameters()) == 2
    target = torch.randint(0, 17, (3, 5))
    F.cross_entropy(head(z).reshape(-1, 17), target.reshape(-1)).backward()
    assert head.alpha.grad.abs() > 0
    # gamma is a constant shift at alpha == 0, so its gradient is exactly 0
    # there; it must become live as soon as alpha moves.
    head2 = cg.GeneralizedSigsoftmax(alpha=0.5)
    F.cross_entropy(head2(z).reshape(-1, 17), target.reshape(-1)).backward()
    assert head2.gamma.grad.abs() > 0


@pytest.mark.parametrize("alpha", [cg.ALPHA_MIN, -0.5, 0.5, cg.ALPHA_MAX])
def test_token_ranking_is_unchanged(alpha):
    # The map is increasing in z for every allowed alpha, so greedy decoding
    # and top-k membership match plain softmax.
    z = _logits(3)
    out = cg.GeneralizedSigsoftmax(alpha, 0.7)(z)
    assert torch.equal(out.argsort(-1), z.argsort(-1))


def test_alpha_is_clamped_to_the_monotone_range():
    z = _logits(4)
    low = cg.GeneralizedSigsoftmax(alpha=-50.0)(z)
    assert torch.allclose(low, cg.sigsoftmax_logits(z, cg.ALPHA_MIN, 0.0))
    high = cg.GeneralizedSigsoftmax(alpha=50.0)(z)
    assert torch.allclose(high, cg.sigsoftmax_logits(z, cg.ALPHA_MAX, 0.0))
    assert torch.equal(low.argsort(-1), z.argsort(-1))


def test_lifts_the_softmax_rank_bottleneck():
    # Softmax log-probs from a d-dim hidden state have rank <= d + 1 over
    # contexts; the sigmoid term is not linear in h, so the rank goes up.
    torch.manual_seed(5)
    d, vocab, contexts = 4, 40, 40
    logits = torch.randn(contexts, d) @ torch.randn(vocab, d).T
    soft = torch.log_softmax(logits, -1)
    sig = cg.GeneralizedSigsoftmax(alpha=1.0).log_probs(logits)
    tol = 1e-3
    assert torch.linalg.matrix_rank(soft, atol=tol) <= d + 1
    assert torch.linalg.matrix_rank(sig, atol=tol) > d + 1


def test_half_precision_logits_are_computed_in_float32():
    z = _logits(6).to(torch.bfloat16)
    out = cg.GeneralizedSigsoftmax(alpha=1.0)(z)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_state_dict_round_trip_keeps_the_two_scalars():
    head = cg.GeneralizedSigsoftmax(alpha=0.8, gamma=-0.2)
    fresh = cg.GeneralizedSigsoftmax()
    fresh.load_state_dict(head.state_dict())
    z = _logits(7)
    assert torch.equal(fresh(z), head(z))
