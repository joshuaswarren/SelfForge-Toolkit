"""Tests for scripts/nibbling.py (Base Labs Nibbling recipe, Joshua #13438)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import mopd
import nibbling as nb


def _ok(*names):
    return [mopd.TeacherAudit(nm, 0.5, 0.5, 10.0, 0.9) for nm in names]


# ---------------- cost and length penalties ----------------

def test_cost_charges_only_output_tokens_by_default():
    assert nb.rollout_cost(torch.tensor([100.0, 250.0])).tolist() == [
        100.0, 250.0]


def test_swe_cost_counts_input_tokens_and_tool_seconds():
    # report: each new input token = 0.2 output tokens, each tool second = 50
    cost = nb.rollout_cost(torch.tensor([1000.0]),
                           new_input_tokens=torch.tensor([5000.0]),
                           tool_seconds=torch.tensor([12.0]),
                           **nb.SWE_COST)
    assert cost.tolist() == [1000.0 + 0.2 * 5000.0 + 50.0 * 12.0]


def test_linear_penalty_is_affine_in_cost_with_a_per_rollout_price():
    reward = torch.tensor([1.0, 1.0, 0.0])
    cost = torch.tensor([1000.0, 4000.0, 1000.0])
    price = torch.tensor([1e-4, 5e-5, 1e-4])   # price depends on effort
    got = nb.linear_length_penalty(reward, cost, price)
    assert torch.allclose(got, torch.tensor([0.9, 0.8, -0.1]))


def test_shorter_rollout_of_equal_quality_gets_the_positive_advantage():
    reward = torch.tensor([1.0, 1.0])
    shaped = nb.linear_length_penalty(reward, torch.tensor([500.0, 3000.0]),
                                      1e-4)
    adv = shaped - shaped.mean()            # GRPO: r~_i - group mean
    assert adv[0] > 0 > adv[1]


def test_budget_penalty_only_touches_correct_answers_over_budget():
    reward = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0])
    length = torch.tensor([800.0, 1000.0, 1500.0, 2000.0, 1900.0])
    correct = torch.tensor([True, True, True, True, False])
    got = nb.budget_length_penalty(reward, length, budget=1000.0,
                                   limit=2000.0, correct=correct)
    #          under  at budget  halfway  at limit  wrong (untouched)
    assert torch.allclose(got, torch.tensor([1.0, 1.0, 0.5, 0.0, 0.0]))


def test_budget_penalty_never_goes_negative_past_the_limit():
    got = nb.budget_length_penalty(torch.tensor([1.0]), torch.tensor([9e9]),
                                   budget=10.0, limit=20.0,
                                   correct=torch.tensor([True]))
    assert got.item() == 0.0


def test_budget_penalty_refuses_a_limit_at_or_below_the_budget():
    with pytest.raises(ValueError):
        nb.budget_length_penalty(torch.tensor([1.0]), torch.tensor([5.0]),
                                 budget=10.0, limit=10.0,
                                 correct=torch.tensor([True]))


def test_length_budget_is_the_75th_percentile_of_rewarded_rollouts():
    lengths = torch.tensor([100.0, 200.0, 300.0, 400.0, 9000.0])
    rewarded = torch.tensor([True, True, True, True, False])
    # the unrewarded 9000-token rollout must not set the budget
    assert nb.length_budget(lengths, rewarded).item() == pytest.approx(325.0)


def test_length_budget_refuses_when_nothing_was_rewarded():
    with pytest.raises(ValueError):
        nb.length_budget(torch.tensor([1.0, 2.0]),
                         torch.tensor([False, False]))


# ---------------- per-domain MOPD ----------------

def _batch(seed=0, n_teachers=3, b=4, t=6):
    torch.manual_seed(seed)
    return (torch.randn(n_teachers, b, t), torch.randn(b, t),
            torch.tensor([0, 2, 1, 2]))


def test_each_episode_is_scored_only_by_its_own_domain_teacher():
    teacher, student, domain = _batch()
    adv = nb.routed_advantages(teacher, student, domain)
    for i, d in enumerate(domain.tolist()):
        assert torch.allclose(adv[i], 0.2 * (teacher[d, i] - student[i]))
    # changing a teacher the episode does not belong to changes nothing
    other = teacher.clone()
    other[1, 0] += 100.0
    assert torch.equal(nb.routed_advantages(other, student, domain)[0],
                       adv[0])


def test_advantage_is_not_clipped_and_carries_no_grad():
    teacher, student, domain = _batch(1)
    teacher[0, 0, 0] = 50.0
    student = student.requires_grad_()
    adv = nb.routed_advantages(teacher, student, domain, beta=1.0)
    assert adv[0, 0] > 40.0
    assert not adv.requires_grad


def test_loss_updates_only_the_student():
    teacher, student, domain = _batch(2)
    teacher.requires_grad_()
    student.requires_grad_()
    loss = nb.nibbling_mopd_loss(student, teacher, domain,
                                 _ok("swe", "kw", "stem"))
    loss.backward()
    assert student.grad.abs().sum() > 0
    assert teacher.grad is None


def test_loss_moves_the_student_toward_its_teacher():
    torch.manual_seed(3)
    logits = torch.zeros(2, 5, requires_grad=True)       # 2 episodes, V=5
    teacher_dist = torch.log_softmax(
        torch.tensor([[4.0, 0, 0, 0, 0], [0, 0, 0, 0, 4.0]]), -1)
    opt = torch.optim.SGD([logits], lr=0.5)

    def reverse_kl():
        s = torch.log_softmax(logits, -1)
        return (s.exp() * (s - teacher_dist)).sum(-1).mean().item()

    before = reverse_kl()
    for _ in range(200):
        s = torch.log_softmax(logits, -1)
        tok = torch.multinomial(s.exp().detach(), 64, replacement=True)
        loss = nb.nibbling_mopd_loss(
            s.gather(-1, tok), teacher_dist.gather(-1, tok).unsqueeze(0),
            torch.zeros(2, dtype=torch.long), _ok("only"), beta=1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert reverse_kl() < 0.2 * before


def test_mask_removes_padding_from_the_loss():
    teacher, student, domain = _batch(4)
    mask = torch.ones_like(student)
    mask[:, 3:] = 0
    full = nb.nibbling_mopd_loss(student[:, :3], teacher[:, :, :3], domain,
                                 _ok("a", "b", "c"))
    masked = nb.nibbling_mopd_loss(student, teacher, domain,
                                   _ok("a", "b", "c"), mask=mask)
    assert torch.allclose(full, masked, atol=1e-6)


def test_flagged_or_missing_teacher_audit_refuses():
    teacher, student, domain = _batch(5)
    bad = _ok("a", "b", "c")
    bad[2].flagged = True
    with pytest.raises(ValueError, match="reward-hacked"):
        nb.nibbling_mopd_loss(student, teacher, domain, bad)
    with pytest.raises(ValueError, match="missing"):
        nb.nibbling_mopd_loss(student, teacher, domain, _ok("a", "b"))


@pytest.mark.parametrize("domain", [
    [0, 1, 2, 3],      # no teacher 3
    [0, 1, 2, -1],     # torch would wrap -1 to the last teacher
    [0, 1, 2],         # one index short of the batch
])
def test_bad_domain_refuses(domain):
    teacher, student, _ = _batch(6)
    with pytest.raises(ValueError):
        nb.routed_advantages(teacher, student, torch.tensor(domain))


def test_all_padding_batch_gives_zero_loss_not_nan():
    teacher, student, domain = _batch(7)
    loss = nb.nibbling_mopd_loss(student, teacher, domain,
                                 _ok("a", "b", "c"),
                                 mask=torch.zeros_like(student))
    assert loss.item() == 0.0


# ---------------- async group selection ----------------

def test_takes_the_first_groups_to_finish():
    finished = [30.0, 10.0, 20.0, 40.0]
    steps = [[5, 5], [5, 5], [5, 5], [5, 5]]
    assert nb.select_groups(finished, steps, current_step=5,
                            n_groups=2) == [1, 2]


def test_one_stale_rollout_drops_its_whole_group():
    finished = [1.0, 2.0, 3.0]
    steps = [[100, 83], [100, 84], [90, 90]]     # lag 17 / 16 / 10
    assert nb.select_groups(finished, steps, current_step=100,
                            n_groups=48, max_lag=16) == [1, 2]


def test_preset_matches_the_report_table():
    p = nb.NIBBLING_MOPD
    assert (p.beta, p.learning_rate, p.attempts_per_prompt,
            p.groups_per_update, p.max_lag, p.temperature,
            p.score_centering) == (0.2, 2e-6, 8, 48, 16, 1.0, False)
    assert p.attempts_per_prompt * p.groups_per_update == 384
