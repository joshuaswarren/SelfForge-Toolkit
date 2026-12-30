"""Tests for the Merge-Guided MOPD helpers in scripts/mopd.py
(arXiv:2612.28478): 3-way prefix stop loss, selective negative-advantage
down-weighting, and the Step-0 held-out proxy-shift gate."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import mopd  # noqa: E402

THINK_ID = 3
EOS_ID = 4
VOCAB = 8


def _ok(*names: str) -> list[mopd.TeacherAudit]:
    return [mopd.TeacherAudit(nm, 0.5, 0.5, 10.0, 0.9) for nm in names]


def _logits(seed: int = 0, batch: int = 2, steps: int = 5) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, steps, VOCAB, generator=g)


# ---------------- Step-0 proxy-shift gate ----------------

def test_proxy_shift_gate_passes_at_or_above_90_percent_of_expert():
    g = mopd.gate_proxy_shift(0.90, 1.00)
    assert g.rho == 0.5 and g.passed is True
    assert g.merged == 0.90 and g.expert == 1.00 and g.ratio == 0.90
    # well above the expert's held-out score also passes
    assert mopd.gate_proxy_shift(1.05, 1.00).rho == 0.5
    # strictly below 0.90 * E_d turns the shift off
    g_off = mopd.gate_proxy_shift(0.89, 1.00)
    assert g_off.rho == 0.0 and g_off.passed is False
    # ratios are relative: 0.45 of an expert at 0.50 is exactly 90%
    assert mopd.gate_proxy_shift(0.45, 0.50).rho == 0.5
    assert mopd.gate_proxy_shift(0.44, 0.50).rho == 0.0


def test_proxy_shift_gate_is_configurable_and_fails_closed():
    g = mopd.gate_proxy_shift(0.75, 1.00, ratio=0.75, on_value=1.0, off_value=0.25)
    assert g.rho == 1.0 and g.passed is True
    # non-finite scores fail closed to off_value
    for bad in (float("nan"), float("inf"), float("-inf")):
        assert mopd.gate_proxy_shift(bad, 1.0).rho == 0.0
        assert mopd.gate_proxy_shift(0.9, bad).rho == 0.0
    # a non-positive expert score cannot gate -> off
    assert mopd.gate_proxy_shift(0.1, 0.0).rho == 0.0
    assert mopd.gate_proxy_shift(0.1, -1.0).rho == 0.0


def test_proxy_shift_logits_add_fraction_of_merged_base_difference():
    g = torch.Generator().manual_seed(1)
    expert = torch.randn(2, 3, VOCAB, generator=g)
    merged = torch.randn(2, 3, VOCAB, generator=g)
    base = torch.randn(2, 3, VOCAB, generator=g)
    shifted = mopd.proxy_shift_logits(expert, merged, base, 0.5)
    assert torch.allclose(shifted, expert + 0.5 * (merged - base))
    # rho = 0 reduces to the plain domain expert
    assert torch.allclose(mopd.proxy_shift_logits(expert, merged, base, 0.0), expert)


# ---------------- 3-way prefix stop loss ----------------

def test_three_way_stop_probs_sums_to_one_with_continue_bucket():
    logits = torch.zeros(1, 1, 4)
    p = mopd.three_way_stop_probs(logits, think_id=0, eos_id=1)
    assert p.shape[-1] == 3
    assert torch.allclose(p.sum(dim=-1), torch.ones(1, 1), atol=1e-6)
    # uniform logits over 4 tokens: think = 1/4, eos = 1/4, continue = 1/2
    assert torch.allclose(p, torch.tensor([0.25, 0.25, 0.5]).view(1, 1, 3), atol=1e-6)


def test_stop_loss_is_zero_when_student_matches_teacher_stop_distribution():
    logits = _logits(seed=2, batch=2, steps=4)
    teacher_stop = mopd.three_way_stop_probs(logits.detach(), think_id=THINK_ID, eos_id=EOS_ID)
    loss = mopd.stop_loss(logits, teacher_stop, think_id=THINK_ID, eos_id=EOS_ID)
    assert float(loss) == pytest.approx(0.0, abs=1e-6)


def test_stop_loss_reads_the_student_distribution_from_the_same_logits():
    student = _logits(seed=3, batch=2, steps=4)
    teacher = _logits(seed=4, batch=2, steps=4)
    teacher_stop = mopd.three_way_stop_probs(teacher, think_id=THINK_ID, eos_id=EOS_ID)
    loss = mopd.stop_loss(
        student, None, think_id=THINK_ID, eos_id=EOS_ID, teacher_logits=teacher)
    loss_from_probs = mopd.stop_loss(
        student, teacher_stop, think_id=THINK_ID, eos_id=EOS_ID)
    assert torch.allclose(loss, loss_from_probs)
    # matches the KL definition over the three-way stopping distribution
    s_p = mopd.three_way_stop_probs(student, think_id=THINK_ID, eos_id=EOS_ID)
    kl = (teacher_stop * (torch.log(teacher_stop.clamp(min=1e-12))
                          - torch.log(s_p.clamp(min=1e-12)))).sum(dim=-1)
    assert float(loss) == pytest.approx(float(kl.mean()), abs=1e-5)


def test_stop_loss_gradient_raises_stop_logits_when_teacher_stops_more():
    # student strongly prefers the continue bucket, teacher strongly prefers </think>
    student = torch.zeros(1, 1, VOCAB, requires_grad=True)
    teacher_probs = torch.tensor([[[0.95, 0.02, 0.03]]])
    loss = mopd.stop_loss(student, teacher_probs, think_id=THINK_ID, eos_id=EOS_ID)
    loss.backward()
    grad = student.grad[0, 0]
    # gradient descent on the loss must INCREASE the think logit and DECREASE
    # the average content-token logit
    assert grad[THINK_ID] < 0.0
    content = [i for i in range(VOCAB) if i not in (THINK_ID, EOS_ID)]
    assert grad[content].mean() > grad[THINK_ID]


def test_stop_loss_mask_weights_each_row_by_its_valid_prefix_count():
    student = _logits(seed=5, batch=3, steps=4)
    teacher_stop = torch.full((3, 4, 3), 1.0 / 3.0)
    mask = torch.tensor([
        [1, 1, 1, 1],
        [1, 1, 0, 0],   # truncated rollout with 2 valid prefixes
        [0, 0, 0, 0],   # no valid prefix -> row contributes 0
    ])
    loss = mopd.stop_loss(student, teacher_stop, think_id=THINK_ID, eos_id=EOS_ID, mask=mask)
    s_p = mopd.three_way_stop_probs(student, think_id=THINK_ID, eos_id=EOS_ID)
    kl = (teacher_stop * (torch.log(teacher_stop.clamp(min=1e-12))
                          - torch.log(s_p.clamp(min=1e-12)))).sum(dim=-1)
    expected_rows = torch.tensor([
        float(kl[0].mean()),
        float(kl[1, :2].mean()),
        0.0,
    ])
    assert float(loss) == pytest.approx(float(expected_rows.mean()), abs=1e-5)
    # a padded position never leaks into the loss
    loss_alt = mopd.stop_loss(
        student, teacher_stop, think_id=THINK_ID, eos_id=EOS_ID,
        mask=torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]]))
    assert loss_alt > loss


def test_stop_loss_finite_when_stop_probability_saturates():
    student = torch.full((1, 2, VOCAB), -1e4)
    with torch.no_grad():
        student[..., THINK_ID] = 1e4
    teacher_stop = torch.tensor([[[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]]])
    loss = mopd.stop_loss(student, teacher_stop, think_id=THINK_ID, eos_id=EOS_ID)
    assert torch.isfinite(loss).all()


def test_stop_loss_rejects_bad_shapes_and_missing_teacher():
    student = _logits(seed=6, batch=2, steps=4)
    with pytest.raises(ValueError):
        mopd.stop_loss(student, None, think_id=THINK_ID, eos_id=EOS_ID)
    with pytest.raises(ValueError):
        mopd.stop_loss(student, torch.zeros(2, 4, 2), think_id=THINK_ID, eos_id=EOS_ID)
    with pytest.raises(ValueError):
        mopd.stop_loss(student, torch.zeros(3, 4, 3), think_id=THINK_ID, eos_id=EOS_ID)


# ---------------- selective negative-advantage down-weighting ----------------

def test_selective_downweight_halves_negative_advantages_of_verified_content_tokens():
    adv = torch.tensor([[-1.0, 2.0, -3.0, 0.5]])  # [B, T]
    verified = torch.tensor([True])
    content = torch.tensor([[True, True, False, True]])  # position 2 is a stop token
    weighted, w = mopd.selective_downweight(adv, verified=verified, content_mask=content)
    # negative content token -> 0.5x; positive unchanged; stop token unchanged
    assert torch.allclose(weighted, torch.tensor([[-0.5, 2.0, -3.0, 0.5]]))
    assert torch.equal(w, torch.tensor([[0.5, 1.0, 1.0, 1.0]]))
    # signs are preserved
    assert torch.all(weighted.sign() == adv.sign())


def test_selective_downweight_leaves_failing_responses_untouched():
    adv = torch.tensor([[-1.0, -2.0, 3.0]])
    content = torch.tensor([[True, True, True]])
    weighted, w = mopd.selective_downweight(adv, verified=torch.tensor([False]), content_mask=content)
    assert torch.equal(weighted, adv)
    assert torch.equal(w, torch.ones_like(adv))
    # positive advantages on a verified response are not halved
    pos = torch.tensor([[1.0, 2.0, 3.0]])
    weighted_pos, w_pos = mopd.selective_downweight(pos, verified=torch.tensor([True]), content_mask=content)
    assert torch.equal(weighted_pos, pos)
    assert torch.equal(w_pos, torch.ones_like(pos))


def test_selective_downweight_per_row_verification_and_custom_factor():
    adv = torch.tensor([[-1.0, -2.0], [-1.0, -2.0]])
    content = torch.ones(2, 2, dtype=torch.bool)
    weighted, w = mopd.selective_downweight(
        adv, verified=torch.tensor([True, False]), content_mask=content)
    assert torch.allclose(w[0], torch.tensor([0.5, 0.5]))
    assert torch.allclose(w[1], torch.tensor([1.0, 1.0]))
    custom, _ = mopd.selective_downweight(
        adv, verified=torch.tensor([True, True]), content_mask=content, factor=0.25)
    assert torch.allclose(custom[:1], torch.tensor([[-0.25, -0.5]]))
    with pytest.raises(ValueError):
        mopd.selective_downweight(adv, verified=torch.tensor([True]), content_mask=content)
    with pytest.raises(ValueError):
        mopd.selective_downweight(adv, verified=torch.tensor([True, True]),
                                  content_mask=torch.ones(2, 3, dtype=torch.bool))


# ---------------- combined Merge-Guided objective ----------------

def _teacher_student(seed: int = 0, batch: int = 2, steps: int = 4, n_teachers: int = 2):
    g = torch.Generator().manual_seed(seed)
    student = torch.randn(batch, steps, generator=g)
    teacher = torch.randn(n_teachers, batch, steps, generator=g)
    logits = torch.randn(batch, steps, VOCAB, generator=g)
    return teacher, student, logits


def test_merge_guided_loss_equals_weighted_sampled_term_plus_stop_loss():
    teacher, student, logits = _teacher_student(0)
    student.requires_grad_(True)
    logits = logits.clone().requires_grad_(True)
    teacher_stop = mopd.three_way_stop_probs(logits.detach(), think_id=THINK_ID, eos_id=EOS_ID)
    audits = _ok("t0", "t1")
    loss = mopd.merge_guided_mopd_loss(
        student, teacher, audits,
        student_logits=logits, think_id=THINK_ID, eos_id=EOS_ID,
        teacher_stop_probs=teacher_stop,
        verified=torch.tensor([True, False]),
        content_mask=torch.ones(2, 4, dtype=torch.bool),
    )
    adv = mopd.mopd_advantages(teacher.detach(), student.detach())
    weighted, _ = mopd.selective_downweight(
        adv, verified=torch.tensor([True, False]),
        content_mask=torch.ones(2, 4, dtype=torch.bool))
    sampled = -(weighted.detach() * student).mean()
    stop_term = mopd.stop_loss(logits, teacher_stop, think_id=THINK_ID, eos_id=EOS_ID)
    assert torch.allclose(loss, sampled + stop_term, atol=1e-6)
    loss.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_merge_guided_loss_without_verified_matches_plain_advantages():
    teacher, student, logits = _teacher_student(1)
    teacher_stop = mopd.three_way_stop_probs(logits.detach(), think_id=THINK_ID, eos_id=EOS_ID)
    audits = _ok("t0", "t1")
    loss = mopd.merge_guided_mopd_loss(
        student, teacher, audits,
        student_logits=logits, think_id=THINK_ID, eos_id=EOS_ID,
        teacher_stop_probs=teacher_stop)
    adv = mopd.mopd_advantages(teacher.detach(), student.detach())
    expected = -(adv * student).mean() + mopd.stop_loss(
        logits, teacher_stop, think_id=THINK_ID, eos_id=EOS_ID)
    assert torch.allclose(loss, expected, atol=1e-6)


def test_merge_guided_loss_downweights_only_verified_negative_content_tokens():
    teacher, student, logits = _teacher_student(2)
    teacher_stop = mopd.three_way_stop_probs(logits.detach(), think_id=THINK_ID, eos_id=EOS_ID)
    audits = _ok("t0", "t1")
    adv = mopd.mopd_advantages(teacher.detach(), student.detach())
    verified = torch.ones(2, dtype=torch.bool)
    content = torch.ones(2, 4, dtype=torch.bool)
    full = mopd.merge_guided_mopd_loss(
        student, teacher, audits, student_logits=logits,
        think_id=THINK_ID, eos_id=EOS_ID, teacher_stop_probs=teacher_stop,
        verified=verified, content_mask=content, factor=1.0)
    half = mopd.merge_guided_mopd_loss(
        student, teacher, audits, student_logits=logits,
        think_id=THINK_ID, eos_id=EOS_ID, teacher_stop_probs=teacher_stop,
        verified=verified, content_mask=content)
    assert not torch.allclose(full, half)
    # the half-weight objective equals the plain sampled term with negatives halved
    w = torch.where(adv < 0, torch.full_like(adv, 0.5), torch.ones_like(adv))
    expected = -(w * adv * student).mean() + mopd.stop_loss(
        logits, teacher_stop, think_id=THINK_ID, eos_id=EOS_ID)
    assert torch.allclose(half, expected, atol=1e-6)


def test_merge_guided_loss_still_requires_clean_audits():
    teacher, student, logits = _teacher_student(3)
    teacher_stop = mopd.three_way_stop_probs(logits.detach(), think_id=THINK_ID, eos_id=EOS_ID)
    flagged = [mopd.TeacherAudit("t0", 1.0, 0.0, 10.0, 0.9, flagged=True),
               mopd.TeacherAudit("t1", 0.5, 0.5, 10.0, 0.9)]
    with pytest.raises(ValueError):
        mopd.merge_guided_mopd_loss(
            student, teacher, flagged, student_logits=logits,
            think_id=THINK_ID, eos_id=EOS_ID, teacher_stop_probs=teacher_stop)
    with pytest.raises(ValueError):
        mopd.merge_guided_mopd_loss(
            student, teacher, _ok("t0", "t1"), student_logits=logits,
            think_id=THINK_ID, eos_id=EOS_ID, teacher_stop_probs=teacher_stop,
            verified=torch.ones(2, dtype=torch.bool))


def test_merge_guided_loss_supports_masks_and_teacher_logits():
    teacher, student, logits = _teacher_student(4)
    teacher_logits = torch.randn(2, 4, VOCAB, generator=torch.Generator().manual_seed(9))
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.float32)
    loss = mopd.merge_guided_mopd_loss(
        student, teacher, _ok("t0", "t1"),
        student_logits=logits, think_id=THINK_ID, eos_id=EOS_ID,
        teacher_logits=teacher_logits, mask=mask, stop_mask=mask)
    assert torch.isfinite(loss).all() and math.isfinite(float(loss))
    ref = mopd.merge_guided_mopd_loss(
        student, teacher, _ok("t0", "t1"),
        student_logits=logits, think_id=THINK_ID, eos_id=EOS_ID,
        teacher_stop_probs=mopd.three_way_stop_probs(
            teacher_logits, think_id=THINK_ID, eos_id=EOS_ID),
        mask=mask, stop_mask=mask)
    assert torch.allclose(loss, ref)
