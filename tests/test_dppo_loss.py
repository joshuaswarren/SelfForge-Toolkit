"""DPPO binary TV mask + unclipped surrogate loss (ArtRL Gen-8 port)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
from dppo_loss import (
    DIVERGENCE_THRESHOLD,
    binary_divergence,
    compute_logprobs,
    dppo_loss,
    dppo_mask,
)


def _logp(probs):
    return torch.log(torch.tensor(probs, dtype=torch.float32))


def test_binary_divergence_is_tv_of_sampled_token():
    gen = _logp([[0.8]])
    trn = _logp([[0.3]])
    div = binary_divergence(gen, trn)
    assert torch.allclose(div, torch.tensor([[0.5]]), atol=1e-6)


def test_kl_divergence_variant_matches_bernoulli_formula():
    gen = _logp([[0.9]])
    trn = _logp([[0.4]])
    mu, pi = 0.9, 0.4
    want = mu * torch.log(torch.tensor(mu / pi)) + (1 - mu) * torch.log(
        torch.tensor((1 - mu) / (1 - pi))
    )
    got = binary_divergence(gen, trn, divergence_type="kl")
    assert torch.allclose(got, want.unsqueeze(0).unsqueeze(0), atol=1e-5)


def test_mask_keeps_tokens_inside_threshold():
    # gen == trainer => divergence 0 => nothing outside the region.
    lp = _logp([[0.7, 0.7]])
    mask = dppo_mask(lp, lp, torch.ones(1, 2), torch.tensor([[1.0, -1.0]]))
    assert mask.tolist() == [[1.0, 1.0]]


def test_mask_drops_off_policy_pushes_further_out():
    # mu=0.9, pi=0.4 => TV = 0.5 > 0.1 threshold.
    gen = _logp([[0.9]])
    trn = _logp([[0.4]])
    ratio = torch.exp(trn - gen)  # < 1
    adv_pos = dppo_mask(gen, trn, ratio, torch.tensor([[1.0]]))
    # A>0 with ratio<1 moves ratio toward 1 -> never masked.
    assert adv_pos.item() == 1.0
    adv_neg = dppo_mask(gen, trn, ratio, torch.tensor([[-1.0]]))
    # A<0 with ratio<1 outside region pushes further off-policy -> masked.
    assert adv_neg.item() == 0.0
    # Mirror: ratio>1 with A>0 is the bad-high case.
    gen2 = _logp([[0.4]])
    trn2 = _logp([[0.9]])
    ratio2 = torch.exp(trn2 - gen2)  # > 1
    assert dppo_mask(gen2, trn2, ratio2, torch.tensor([[1.0]])).item() == 0.0
    assert dppo_mask(gen2, trn2, ratio2, torch.tensor([[-1.0]])).item() == 1.0


def test_mask_boundary_at_threshold_is_kept():
    # TV at/under the threshold is NOT outside (strict >): 0.5 vs 0.4 gives
    # TV == 0.0999... < 0.1 in fp32, so the token is kept.
    gen = _logp([[0.5]])
    trn = _logp([[0.5 - DIVERGENCE_THRESHOLD]])
    ratio = torch.exp(trn - gen)
    mask = dppo_mask(gen, trn, ratio, torch.tensor([[-1.0]]))
    assert mask.item() == 1.0


def _loss_inputs(adv=(-1.0,), gen_prob=0.9, trn_prob=0.4):
    # B=1, L=1, V=2: sampled token = index 0.
    logits = torch.log(torch.tensor([[[trn_prob, 1.0 - trn_prob]]]))
    labels = torch.zeros(1, 1, dtype=torch.long)
    gen_lp = _logp([[gen_prob]])
    advantages = torch.tensor([list(adv)], dtype=torch.float32)
    mask = torch.ones(1, 1, dtype=torch.bool)
    return logits, labels, gen_lp, advantages, mask


def test_dppo_loss_unclipped_form_on_kept_token():
    logits, labels, gen_lp, adv, mask = _loss_inputs(adv=(1.0,))
    loss, metrics = dppo_loss(
        logits, labels,
        generator_logprobs=gen_lp, advantages=adv, loss_mask=mask,
        global_valid_tokens=1.0,
    )
    # mu=0.9 pi=0.4, A=1, ratio<1: kept (moves toward 1).
    # loss = -A * ratio = -(0.4/0.9)
    assert torch.allclose(loss, torch.tensor(-(0.4 / 0.9)), atol=1e-5)
    assert metrics["dppo_mask_kept_frac"].item() == 1.0


def test_dppo_loss_masked_token_contributes_zero():
    logits, labels, gen_lp, adv, mask = _loss_inputs(adv=(-1.0,))
    loss, metrics = dppo_loss(
        logits, labels,
        generator_logprobs=gen_lp, advantages=adv, loss_mask=mask,
        global_valid_tokens=1.0,
    )
    assert loss.item() == 0.0
    assert metrics["dppo_mask_kept_frac"].item() == 0.0


def test_dppo_loss_ratio_cap():
    # gen_prob=0.01, trn_prob=0.09 keeps TV=0.08 < threshold (kept) with ratio 9.
    logits, labels, gen_lp, adv, mask = _loss_inputs(
        adv=(1.0,), gen_prob=0.01, trn_prob=0.09
    )
    capped, _ = dppo_loss(
        logits, labels,
        generator_logprobs=gen_lp, advantages=adv, loss_mask=mask,
        global_valid_tokens=1.0, ratio_cap=2.0,
    )
    uncapped, _ = dppo_loss(
        logits, labels,
        generator_logprobs=gen_lp, advantages=adv, loss_mask=mask,
        global_valid_tokens=1.0,
    )
    # ratio = 0.9/0.1 = 9 -> capped at 2.0 => loss = -2.0 vs -9.
    assert torch.allclose(capped, torch.tensor(-2.0), atol=1e-5)
    assert torch.allclose(uncapped, torch.tensor(-9.0), atol=1e-5)


def test_compute_logprobs_matches_cross_entropy():
    logits = torch.randn(2, 3, 5)
    labels = torch.tensor([[1, 2, 0], [3, 0, 4]])
    lp = compute_logprobs(logits, labels)
    assert lp.shape == (2, 3)
    ref = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 5).float(), labels.reshape(-1), reduction="none"
    )
    assert torch.allclose(lp, -ref.reshape(2, 3), atol=1e-6)
