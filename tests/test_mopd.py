"""Tests for scripts/mopd.py (MOPD #13302) + invariant_kernel.py (#13303)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import invariant_kernel as ik
import mopd


def _logp_pair(seed=0, n=4, t=8):
    torch.manual_seed(seed)
    student = torch.randn(n, t)
    teacher = torch.randn(2, n, t)
    return teacher, student


# ---------------- MOPD advantage + loss ----------------

def test_advantage_is_teacher_minus_student_clipped():
    teacher, student = _logp_pair()
    adv = mopd.mopd_advantages(teacher, student)
    assert adv.shape == student.shape
    raw = (teacher - student.unsqueeze(0))
    expect = raw.clamp(-5.0, 5.0).mean(0)  # uniform weights
    assert torch.allclose(adv, expect, atol=1e-6)


def test_advantage_clip_bounds():
    teacher = torch.tensor([[[10.0, -10.0]]])
    student = torch.tensor([[0.0, 0.0]])
    adv = mopd.mopd_advantages(teacher, student)
    assert adv.max() <= 5.0 and adv.min() >= -5.0


def test_teacher_weights_respected():
    teacher = torch.tensor([[[1.0]], [[3.0]]])
    student = torch.zeros(1, 1)
    w = torch.tensor([0.25, 0.75])
    adv = mopd.mopd_advantages(teacher, student, weights=w)
    assert torch.allclose(adv, torch.tensor([[0.25 * 1 + 0.75 * 3]]))


def test_loss_only_flows_through_student():
    teacher, student = _logp_pair()
    student = student.clone().requires_grad_(True)
    teacher = teacher.clone().requires_grad_(True)
    loss = mopd.mopd_loss(student, teacher)
    loss.backward()
    assert student.grad is not None
    # teacher logp must be detached (advantage is a coefficient)
    assert teacher.grad is None or torch.all(teacher.grad == 0)


def test_loss_lowers_student_where_teacher_dominates():
    # teacher loves token, student hates it -> large positive A -> pushing
    # student logp up should reduce loss.
    student = torch.tensor([[-2.0]], requires_grad=True)
    teacher = torch.tensor([[[2.0]]])
    loss = mopd.mopd_loss(student, teacher)
    loss.backward()
    # d(loss)/d(student_logp) = -A_t < 0  -> gradient pushes logp up
    assert student.grad is not None and student.grad.item() < 0


def test_mask_zeroes_padding():
    teacher, student = _logp_pair()
    mask = torch.ones_like(student)
    mask[:, -2:] = 0
    l_masked = mopd.mopd_loss(student, teacher, mask=mask)
    assert torch.isfinite(l_masked)


# ---------------- reward-hack audit ----------------

def _clean():
    return {"rewards": [0.9, 0.85, 0.88],
            "ground_truth": [0.8, 0.82, 0.81],
            "completion_lens": [50.0, 60.0, 55.0],
            "unique_completions": 90, "n_completions": 100}


def test_clean_teacher_not_flagged():
    a = mopd.teacher_reward_hack_audit("t0", **_clean())
    assert not a.flagged and not a.reasons


def test_reward_gt_gap_flags_overoptimization():
    cfg = _clean()
    cfg["rewards"] = [5.0, 5.0, 5.0]  # proxy reward >> real quality
    a = mopd.teacher_reward_hack_audit("t0", **cfg)
    assert a.flagged and any("reward" in r for r in a.reasons)


def test_collapsed_completions_flagged():
    cfg = _clean()
    cfg["unique_completions"] = 5  # 5% unique -> degenerate
    a = mopd.teacher_reward_hack_audit("t0", **cfg)
    assert a.flagged and any("unique" in r for r in a.reasons)


def test_length_blowup_flagged():
    cfg = _clean()
    cfg["completion_lens"] = [900, 950, 920]
    cfg["reference_len"] = 100.0
    a = mopd.teacher_reward_hack_audit("t0", **cfg)
    assert a.flagged and any("length" in r for r in a.reasons)


def test_audit_summary_strings():
    a = mopd.teacher_reward_hack_audit("t0", **_clean())
    assert "ok" in a.summary() and "t0" in a.summary()


# ---------------- early-step transfer detector ----------------

def test_detector_flags_stagnant_teacher():
    det = mopd.EarlyTransferDetector(2, window=10, flat_eps=1e-4)
    for i in range(10):
        det.observe([0.0, float(i) * 0.1])  # t0 flat, t1 rising
    rep = det.report()
    assert rep["ready"]
    assert rep["flagged"] == [0]  # only the flat teacher
    assert rep["slopes"][1] > rep["slopes"][0]


def test_detector_not_ready_until_window():
    det = mopd.EarlyTransferDetector(1, window=5)
    det.observe([1.0])
    assert not det.report()["ready"]


def test_detector_rejects_wrong_signal_count():
    det = mopd.EarlyTransferDetector(2, window=4)
    with pytest.raises(ValueError):
        det.observe([1.0])


# ---------------- invariant kernel hook ----------------

def test_invariant_logp_gap_is_zero_for_identical_logits():
    torch.manual_seed(1)
    logits = torch.randn(2, 8, 32)
    labels = torch.randint(0, 32, (2, 8))
    gap = ik.train_inference_logp_gap(logits, logits.clone(), labels)
    assert gap == 0.0  # the Invariant guarantee: max diff == 0


def test_invariant_logp_shape_and_ignore_index():
    logits = torch.randn(2, 8, 16)
    labels = torch.randint(0, 16, (2, 8))
    labels[:, -3:] = -100
    lp = ik.invariant_logp(logits, labels)
    assert lp.shape == (2, 7)
    assert (lp[:, -2:] == 0).all()  # ignore_index positions zeroed


def test_invariant_gap_detects_order_divergence():
    torch.manual_seed(2)
    logits = torch.randn(1, 6, 16)
    labels = torch.randint(0, 16, (1, 6))
    gap = ik.train_inference_logp_gap(logits, logits + 0.001, labels)
    assert gap > 0.0


def test_audit_doc_states_fixed_order():
    assert "fixed" in ik.audit().lower() and "logp" in ik.audit()
