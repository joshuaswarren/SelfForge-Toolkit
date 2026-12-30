"""Alternating Pion updates on the actual policy, not on rollout tensors."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gen5_recipe as g5
import gen7_recipe as g7
from pion_rlvr import PionOptimizer


def test_alternates_sides_with_both_lie_moments_and_checkpoint_resume():
    g = torch.Generator().manual_seed(17)
    w = torch.randn(3, 5, generator=g, dtype=torch.float64, requires_grad=True)
    expected = w.detach().clone()
    initial = torch.linalg.svdvals(expected)
    opt = PionOptimizer([w], lr=0.02, momentum=0.8)
    left = right = 0
    for step in range(4):
        grad = torch.randn(3, 5, generator=g, dtype=w.dtype)
        w.grad = grad
        left = 0.8 * left + 0.2 * (grad @ expected.T - expected @ grad.T)
        right = 0.8 * right + 0.2 * (expected.T @ grad - grad.T @ expected)
        side = left if step % 2 else right
        tangent = left @ expected if step % 2 else expected @ right
        a = -side * (0.02 * 0.2 * w.numel() ** 0.5 / (tangent.norm() + 1e-12))
        rotation = torch.eye(len(a), dtype=w.dtype) + a + 0.5 * (a @ a)
        expected = rotation @ expected if step % 2 else expected @ rotation
        opt.step()
        torch.testing.assert_close(w.detach(), expected, rtol=1e-10, atol=1e-12)
        if step == 0:
            checkpoint = opt.state_dict()
            opt = PionOptimizer([w])
            opt.load_state_dict(checkpoint)
    torch.testing.assert_close(torch.linalg.svdvals(w.detach()), initial, atol=1e-6, rtol=0)


def test_gen7_receipt_changes_policy_and_refuses_parity_failure():
    policy = torch.nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        policy.weight.copy_(torch.eye(4))
    x = torch.eye(4)[:2]
    cfg = g7.Gen7Config(g5=g5.RecipeConfig(opd_weight=0), erl_enabled=False)
    task = {"task_id": "a", "verifier": {"kind": "harbor", "answer": "yes"}}
    opt = PionOptimizer(policy.parameters(), lr=0.01)
    logits = policy(x)
    group = [g5.PolicyRollout(response=answer, logits=logits.detach(), train_logits=logits,
                              labels=torch.tensor([-100, token])) for token, answer in [(1, "yes"), (2, "no")]]
    rec = g7.rlvr_erl_step(task, group, cfg, reflect=None)
    opt.step_from_receipt(rec)
    assert policy(x)[0, 1] > policy(x)[0, 2]
    with pytest.raises(ValueError, match="loss"):
        opt.step_from_receipt(rec)
    torch.testing.assert_close(torch.linalg.svdvals(policy.weight), torch.ones(4))
    before = policy.weight.detach().clone()
    for ro in group:
        ro.train_logits = policy(x)
    failed = g7.rlvr_erl_step(task, group, cfg, reflect=None)
    assert not failed["ok"]
    with pytest.raises(ValueError, match="failed"):
        opt.step_from_receipt(failed)
    assert torch.equal(before, policy.weight)


def test_resume_low_precision_matrix():
    w = torch.eye(3, dtype=torch.bfloat16, requires_grad=True)
    opt = PionOptimizer([w], lr=0.01)
    opt.step_from_receipt({"ok": True, "loss": w[0, 1]})
    resumed = PionOptimizer([w])
    resumed.load_state_dict(opt.state_dict())
    resumed.step_from_receipt({"ok": True, "loss": w[1, 2]})
    assert torch.isfinite(w).all() and w[1, 2] < 0


def test_no_stale_gradient_or_disconnected_update():
    a, b = (torch.eye(3, requires_grad=True) for _ in range(2))
    opt = PionOptimizer([a, b], lr=0.01)
    opt.step_from_receipt({"ok": True, "loss": a[0, 1]})
    prev = a.detach().clone()
    opt.step_from_receipt({"ok": True, "loss": b[0, 2]})
    assert torch.equal(a, prev) and b[0, 2] < 0
    for loss in (None, 1, torch.tensor(0.1), b * 2, b.sum() * float("nan"), torch.eye(2, requires_grad=True).sum()):
        with pytest.raises(ValueError):
            opt.step_from_receipt({"ok": True, "loss": loss})
    assert torch.equal(a, prev)


def test_nonfinite_gradient_rejects_whole_step_before_updates():
    a, b = (torch.eye(3, requires_grad=True) for _ in range(2))
    opt = PionOptimizer([a, b])
    with pytest.raises(ValueError, match="gradient"):
        opt.step_from_receipt({"ok": True, "loss": a[0, 1] + b[0, 1].sqrt()})
    assert torch.equal(a, torch.eye(3)) and torch.equal(b, torch.eye(3))
    assert not opt.state


def test_rejects_vector_and_invalid_settings():
    with pytest.raises(ValueError):
        PionOptimizer([torch.ones(3, requires_grad=True)])
    for options in ({"lr": float("nan")}, {"lr": -1}, {"momentum": 1}):
        with pytest.raises(ValueError):
            PionOptimizer([torch.eye(3, requires_grad=True)], **options)
