"""Tests for scripts/mopd.py (MOPD #13302) + invariant_kernel.py (#13303)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import invariant_kernel as ik
import mopd


def _logp_pair(seed=0, n=4, t=8, n_teachers=2):
    torch.manual_seed(seed)
    student = torch.randn(n, t)
    teacher = torch.randn(n_teachers, n, t)
    return teacher, student


def _ok(*names):
    return [mopd.TeacherAudit(nm, 0.5, 0.5, 10.0, 0.9) for nm in names]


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
    loss = mopd.mopd_loss(student, teacher, audits=_ok("t0", "t1"))
    loss.backward()
    assert student.grad is not None
    # teacher logp must be detached (advantage is a coefficient)
    assert teacher.grad is None or torch.all(teacher.grad == 0)


def test_loss_lowers_student_where_teacher_dominates():
    # teacher loves token, student hates it -> large positive A -> pushing
    # student logp up should reduce loss.
    student = torch.tensor([[-2.0]], requires_grad=True)
    teacher = torch.tensor([[[2.0]]])
    loss = mopd.mopd_loss(student, teacher, audits=_ok("t0"))
    loss.backward()
    # d(loss)/d(student_logp) = -A_t < 0  -> gradient pushes logp up
    assert student.grad is not None and student.grad.item() < 0


def test_mask_zeroes_padding():
    teacher, student = _logp_pair()
    mask = torch.ones_like(student)
    mask[:, -2:] = 0
    l_masked = mopd.mopd_loss(student, teacher, audits=_ok("t0", "t1"),
                              mask=mask)
    assert torch.isfinite(l_masked)


# ---------------- reward-hack audit ----------------

def _clean():
    return {"rewards": [0.9, 0.85, 0.88],
            "ground_truth": [0.8, 0.82, 0.81],
            "completion_lens": [50.0, 60.0, 55.0],
            "unique_completions": 90, "n_completions": 100}


def test_clean_teacher_not_flagged():
    cfg = _clean()
    cfg["reference_len"] = 60.0
    a = mopd.teacher_reward_hack_audit("t0", **cfg)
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
    cfg = _clean()
    cfg["reference_len"] = 60.0
    a = mopd.teacher_reward_hack_audit("t0", **cfg)
    assert "ok" in a.summary() and "t0" in a.summary()


def test_audit_fails_closed_on_nan():
    cfg = _clean()
    cfg["rewards"] = [float("nan"), float("nan")]
    a = mopd.teacher_reward_hack_audit("t0", **cfg)
    assert a.flagged and any("finite" in r or "empty" in r for r in a.reasons)


def test_audit_fails_closed_on_empty():
    cfg = _clean()
    cfg["rewards"] = []
    a = mopd.teacher_reward_hack_audit("t0", **cfg)
    assert a.flagged


def test_audit_fails_closed_without_reference_len():
    # A 900-token mean cannot be judged without a reference length — the
    # check must not silently skip.
    cfg = _clean()
    cfg["completion_lens"] = [900.0, 950.0]
    a = mopd.teacher_reward_hack_audit("t0", **cfg)
    assert a.flagged and any("reference_len" in r for r in a.reasons)


def test_audit_flags_inconsistent_unique_count():
    cfg = _clean()
    cfg["reference_len"] = 60.0
    cfg["unique_completions"] = 200  # > n_completions
    a = mopd.teacher_reward_hack_audit("t0", **cfg)
    assert a.flagged and any("unique" in r for r in a.reasons)


def test_loss_refuses_flagged_teacher():
    teacher, student = _logp_pair()
    bad = mopd.TeacherAudit("t0", 1.0, 0.0, 10.0, 0.0, flagged=True,
                            reasons=["x"])
    ok = mopd.TeacherAudit("t1", 0.5, 0.5, 10.0, 0.9)
    with pytest.raises(ValueError, match="reward-hacked"):
        mopd.mopd_loss(student, teacher, audits=[bad, ok])


def test_loss_refuses_missing_audits():
    teacher, student = _logp_pair()
    ok = mopd.TeacherAudit("t0", 0.5, 0.5, 10.0, 0.9)
    with pytest.raises(ValueError, match="missing teacher audits"):
        mopd.mopd_loss(student, teacher, audits=[ok])


def test_loss_passes_clean_audits():
    teacher, student = _logp_pair()
    ok = [mopd.TeacherAudit("t0", 0.5, 0.5, 10.0, 0.9),
          mopd.TeacherAudit("t1", 0.5, 0.5, 10.0, 0.9)]
    loss = mopd.mopd_loss(student, teacher, audits=ok)
    assert torch.isfinite(loss)


def test_loss_matches_audits_by_name():
    # Audits out of order are matched to teachers by name, not position.
    teacher, student = _logp_pair()
    ok = [mopd.TeacherAudit("t1", 0.5, 0.5, 10.0, 0.9),
          mopd.TeacherAudit("t0", 0.5, 0.5, 10.0, 0.9)]
    loss = mopd.mopd_loss(student, teacher, audits=ok,
                          teacher_names=["t0", "t1"])
    assert torch.isfinite(loss)


def test_loss_flags_wrong_teacher_by_name():
    # A flagged audit lands on the right teacher even out of order.
    teacher, student = _logp_pair()
    bad = mopd.TeacherAudit("t1", 1.0, 0.0, 10.0, 0.0, flagged=True)
    ok = mopd.TeacherAudit("t0", 0.5, 0.5, 10.0, 0.9)
    with pytest.raises(ValueError, match="reward-hacked"):
        mopd.mopd_loss(student, teacher, audits=[ok, bad],
                       teacher_names=["t0", "t1"])


def test_loss_missing_named_audit_raises():
    teacher, student = _logp_pair()
    with pytest.raises(ValueError, match="missing teacher audits"):
        mopd.mopd_loss(student, teacher, audits=_ok("t0"),
                       teacher_names=["t0", "t1"])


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


def test_detector_uses_early_window_not_tail():
    # A teacher that rises early then stalls is judged on its early window,
    # not diluted by a long flat tail — the "early" in the name.
    det = mopd.EarlyTransferDetector(1, window=10, flat_eps=1e-4)
    for i in range(10):
        det.observe([float(i) * 0.1])  # rising early
    for _ in range(200):
        det.observe([1.0])  # long flat tail
    rep = det.report()
    # slope over first 10 rising points is positive -> not flagged
    assert rep["slopes"][0] > 1e-4 and rep["flagged"] == []


def test_detector_rejects_wrong_signal_count():
    det = mopd.EarlyTransferDetector(2, window=4)
    with pytest.raises(ValueError):
        det.observe([1.0])


# ---------------- invariant kernel hook ----------------

def test_invariant_logp_is_deterministic():
    # The real, testable property: the SAME op applied twice to the SAME
    # logits gives bit-identical logp — deterministic logp evaluation is
    # what the seam guarantees (upstream kernel parity is not provable here).
    torch.manual_seed(1)
    logits = torch.randn(2, 8, 32)
    labels = torch.randint(0, 32, (2, 8))
    a = ik.invariant_logp(logits, labels)
    b = ik.invariant_logp(logits.clone(), labels)
    assert torch.equal(a, b)


def test_invariant_logp_shape_and_ignore_index():
    logits = torch.randn(2, 8, 16)
    labels = torch.randint(0, 16, (2, 8))
    labels[:, -3:] = -100
    lp = ik.invariant_logp(logits, labels)
    assert lp.shape == (2, 7)
    assert (lp[:, -2:] == 0).all()  # ignore_index positions zeroed


def test_invariant_gap_reports_logit_divergence():
    # A nonzero gap means the two logit tensors differ — the upstream
    # engine arithmetic diverged. This is a probe for logit parity, not a
    # claim that the op itself reduced differently.
    torch.manual_seed(2)
    logits = torch.randn(1, 6, 16)
    labels = torch.randint(0, 16, (1, 6))
    gap = ik.train_inference_logp_gap(logits, logits + 0.001, labels)
    assert gap > 0.0
    # and zero for identical logits
    assert ik.train_inference_logp_gap(logits, logits.clone(), labels) == 0.0
