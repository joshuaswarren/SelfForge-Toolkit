"""Local matrix updates, including sub-ulp steps on BF16 master weights."""
import copy
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from macro_fro import MacroFro, guard_muon


@pytest.mark.parametrize("transpose", [False, True])
def test_project_momentum_before_polar_sign_and_retract(transpose):
    start = torch.tensor([[1., 0., 0.], [0., 1., 0.]], dtype=torch.float64)
    grad = torch.tensor([[4., 2., 1.], [-1., 2., 0.]], dtype=start.dtype)
    if transpose:
        start, grad = start.T, grad.T
    w = start.clone().requires_grad_()
    opt = MacroFro([w], lr=0.1, momentum=0.5, radius_scale=0.5)
    w.grad = grad.clone()
    opt.step()
    u, _, vt = torch.linalg.svd(grad - 3 * start, full_matrices=False)
    expected = start - 0.1 * (0.5 * math.sqrt(len(w))) * (u @ vt) / math.sqrt(2)
    expected *= 0.5 * math.sqrt(len(w)) / expected.norm()
    torch.testing.assert_close(w, expected, atol=1e-6, rtol=1e-6)
    assert torch.equal(w.grad, grad)
    torch.testing.assert_close(opt.state[w]["momentum_buffer"], grad / 2)


def test_bf16_sub_ulp_updates_survive_rounding_and_resume():
    start = torch.tensor([[0.5, 0.5], [0.5, -0.5]], dtype=torch.bfloat16)
    grad = torch.tensor([[1., -1.], [-1., -1.]], dtype=start.dtype)
    w = start.clone().requires_grad_()
    ref = start.float().requires_grad_()
    opts = [MacroFro([p], lr=0.0002, radius_scale=1 / math.sqrt(2)) for p in (w, ref)]
    for i in range(32):
        for p, opt in zip((w, ref), opts):
            p.grad = grad.to(p.dtype)
            opt.step()
        if i == 0:
            assert torch.equal(w, start)
        if i == 3:
            saved = copy.deepcopy(opts[0].state_dict())
            opts[0] = MacroFro([w])
            opts[0].load_state_dict(saved)
    assert not torch.equal(w, start)
    assert torch.equal(w, ref.bfloat16())
    assert abs(w.float().norm() - 1) < 0.002


def test_radial_gradient_does_not_become_a_full_step():
    w = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
    start = w.detach().clone()
    opt = MacroFro([w], lr=0.3, radius_scale=math.sqrt(15))
    opt.step_from_receipt({"ok": True, "loss": w.square().sum()})
    torch.testing.assert_close(w, start)
    with pytest.raises(ValueError, match="failed"):
        opt.step_from_receipt({"ok": False, "loss": w.sum()})


def test_gen7_verified_rollout_moves_policy_once():
    import gen5_recipe as g5
    import gen7_recipe as g7

    policy = torch.nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        policy.weight.copy_(torch.eye(4))
    logits = policy(torch.eye(4)[:2])
    rolls = [g5.PolicyRollout(response=text, logits=logits.detach(), train_logits=logits,
                              labels=torch.tensor([-100, token])) for token, text in [(1, "yes"), (2, "no")]]
    task = {"task_id": "a", "verifier": {"kind": "harbor", "answer": "yes"}}
    cfg = g7.Gen7Config(g5=g5.RecipeConfig(opd_weight=0), erl_enabled=False)
    result = g7.rlvr_erl_step(task, rolls, cfg, reflect=None)
    opt = MacroFro(policy.parameters(), lr=0.01)
    opt.step_from_receipt(result)
    assert policy.weight[1, 0] > policy.weight[2, 0]
    with pytest.raises(ValueError, match="loss"):
        opt.step_from_receipt(result)


def test_reject_bad_matrices_and_settings():
    for w in (torch.ones(3), torch.empty(0, 3)):
        with pytest.raises(ValueError):
            MacroFro([w.requires_grad_()])
    for kwargs in ({"lr": -1}, {"momentum": 1}, {"radius_scale": float("nan")}, {"radius_scale": 0}):
        with pytest.raises(ValueError):
            MacroFro([torch.eye(2, requires_grad=True)], **kwargs)
    for bad in (0., float("inf")):
        w = torch.full((2, 2), bad, requires_grad=True)
        w.grad = torch.ones_like(w)
        with pytest.raises(ValueError, match="norm"):
            MacroFro([w]).step()


def test_nonfinite_gradient_leaves_momentum_and_weights_intact():
    w = torch.eye(2, requires_grad=True)
    opt = MacroFro([w])
    w.grad = torch.ones_like(w)
    opt.step()
    start = w.detach().clone()
    buf = opt.state[w]["momentum_buffer"].clone()
    w.grad[0, 0] = float("inf")
    with pytest.raises(ValueError, match="gradient"):
        opt.step()
    assert torch.equal(w, start)
    assert torch.equal(opt.state[w]["momentum_buffer"], buf)


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="torch.optim.Muon requires torch >= 2.9")
def test_guard_checks_real_muon_groups_before_mutation():
    w = torch.eye(2, dtype=torch.bfloat16, requires_grad=True)
    muon = guard_muon(torch.optim.Muon([w], lr=0.1, nesterov=True))
    w.grad = torch.full_like(w, 8)
    muon.step()
    before = w.detach().clone()
    buf = muon.state[w]["momentum_buffer"].clone()
    muon.param_groups[0]["nesterov"] = False
    with pytest.raises(ValueError, match="nesterov"):
        muon.step()
    assert torch.equal(w, before) and torch.equal(muon.state[w]["momentum_buffer"], buf)
    f = torch.eye(2, requires_grad=True)
    f.grad = torch.ones_like(f)
    guard_muon(torch.optim.Muon([f], nesterov=False, momentum=0.75)).step()
    assert not torch.equal(f, torch.eye(2))
