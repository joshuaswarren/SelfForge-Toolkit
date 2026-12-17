"""Multi-Teacher On-Policy Distillation (MOPD) for SelfForge Gen-5.

Fuses several domain-specific GRPO/LoRA teacher experts onto ONE shared
base model. Each teacher contributes a token-level on-policy advantage

    A_t = logp_teacher(token) - logp_student(token)   clipped to [-5, 5]

that steers the student toward whichever expert assigns the token higher
probability, while the clip keeps a single confident teacher from
dominating. Pure torch, runnable on CPU; the heavy lift (loading real
teacher checkpoints and running them online) is left to the caller, which
hands in per-token logp tensors.

Three pieces:

  * ``mopd_advantages`` / ``mopd_loss`` — the fusion objective. Student
    log-probs must carry grad; teacher log-probs and advantages are
    detached coefficients, so only the student updates.
  * ``teacher_reward_hack_audit`` — a MANDATORY pre-distillation gate.
    Each teacher is scored on held-out prompts and audited for reward
    hacking: a teacher whose reward is high while a held-out ground-truth
    metric collapses, or whose rollouts are near-degenerate (length blowup,
    vocabulary collapse, near-duplicate completions), is flagged BEFORE it
    is allowed to supervise the student.
  * ``EarlyTransferDetector`` — a rolling early-step detector that watches
    the student's transfer onto each teacher's domain in the first N steps
    and flags a teacher the student is not learning from (flat or negative
    transfer slope) so a bad/mismatched teacher can be dropped early.

Reference: Multi-Teacher On-Policy Distillation (@zainhas); GRPO group
advantages reuse ``scripts/rl_fixes.py`` and ``scripts/delight.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

try:
    from rl_fixes import fixed_log_softmax
except ImportError:  # pragma: no cover - direct module import path
    fixed_log_softmax = None

ADV_CLIP = 5.0


def per_token_logp(logits: torch.Tensor, labels: torch.Tensor,
                   ignore_index: int = -100) -> torch.Tensor:
    """Per-token log-prob of ``labels`` under ``logits`` [B, T, V].

    Uses the Barron fixed log-softmax when available (matches the
    train-side numerics the rest of the toolkit uses) and falls back to
    ``F.log_softmax``. Positions with ``labels == ignore_index`` return 0.
    """
    shifted = logits[:, :-1]
    tgt = labels[:, 1:]
    logp_all = (fixed_log_softmax(shifted.float()) if fixed_log_softmax
                is not None else torch.log_softmax(shifted.float(), dim=-1))
    safe = tgt.clamp(min=0)
    tok = logp_all.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    return tok * (tgt != ignore_index)


def mopd_advantages(teacher_logp: torch.Tensor,
                    student_logp: torch.Tensor,
                    weights: torch.Tensor | None = None,
                    clip: float = ADV_CLIP) -> torch.Tensor:
    """Token-level MOPD advantage A_t = logp_teacher - logp_student.

    ``teacher_logp`` [n_teachers, B, T], ``student_logp`` [B, T]. Each
    teacher's advantage is clipped to ``[-clip, clip]`` and mixed by
    ``weights`` (uniform over teachers when None). Detached — only the
    student should take the gradient of the resulting loss.
    """
    if teacher_logp.dim() != 3:
        raise ValueError("teacher_logp must be [n_teachers, B, T]")
    n_t = teacher_logp.shape[0]
    adv = (teacher_logp.detach() - student_logp.detach().unsqueeze(0))
    adv = adv.clamp(-clip, clip)
    w = (torch.ones(n_t, 1, 1, device=adv.device) / n_t
         if weights is None else
         weights.detach().view(n_t, 1, 1).to(adv.device))
    return (w * adv).sum(0)


def require_clean_audits(audits: list[TeacherAudit], n_teachers: int,
                         teacher_names: list[str] | None = None) -> None:
    """Raise unless every teacher slot has an unflagged audit.

    ``teacher_names`` maps each teacher slot to its audit by name; when
    omitted, audits must already be in the teacher order and are matched by
    position.
    """
    if teacher_names is not None:
        if len(teacher_names) != n_teachers:
            raise ValueError(
                f"teacher_names has {len(teacher_names)} entries for "
                f"{n_teachers} teachers")
        by_name = {a.name: a for a in audits}
        missing = [nm for nm in teacher_names if nm not in by_name]
        if missing:
            raise ValueError(f"missing teacher audits for {missing}")
        ordered = [by_name[nm] for nm in teacher_names]
    else:
        if len(audits) < n_teachers:
            raise ValueError(
                f"missing teacher audits: {len(audits)} for "
                f"{n_teachers} teachers")
        ordered = audits[:n_teachers]
    flagged = [a.name for a in ordered if a.flagged]
    if flagged:
        raise ValueError(
            f"refusing to distill reward-hacked teachers: {flagged}")


def mopd_loss(student_logp: torch.Tensor,
              teacher_logp: torch.Tensor,
              audits: list[TeacherAudit],
              teacher_names: list[str] | None = None,
              weights: torch.Tensor | None = None,
              mask: torch.Tensor | None = None,
              clip: float = ADV_CLIP) -> torch.Tensor:
    """On-policy distillation loss: -mean( A_t * logp_student ).

    ``student_logp`` must carry grad; the advantage is detached. Maximizing
    A_t * logp_student raises student probability where a teacher agrees
    and lowers it where every teacher disagrees. Optional ``mask`` zeroes
    padding positions. Returns a scalar loss to descend.

    ``audits`` is REQUIRED — the pre-distillation reward-hack gate, not an
    option. One ``TeacherAudit`` per teacher. ``teacher_names`` maps each
    teacher slot (``teacher_logp[i]``) to its audit by name; when omitted,
    audits must already be in the teacher order and are matched by position.
    A flagged or missing audit raises — an unaudited or reward-hacked
    teacher may not supervise the student.
    """
    require_clean_audits(audits, teacher_logp.shape[0], teacher_names)
    adv = mopd_advantages(teacher_logp, student_logp, weights, clip)
    term = -(adv * student_logp)
    if mask is not None:
        term = term * mask
        denom = mask.sum().clamp(min=1)
        return term.sum() / denom
    return term.mean()


# --------------------------------------------------------------------------
# Pre-distillation teacher reward-hack audit (MANDATORY before a teacher
# supervises the student).
# --------------------------------------------------------------------------

@dataclass
class TeacherAudit:
    """Reward-hack verdict for one teacher on held-out prompts."""
    name: str
    reward: float               # mean proxy reward the teacher optimized for
    ground_truth: float         # mean held-out / verifier score (real quality)
    mean_len: float             # mean completion length (tokens)
    uniq_ratio: float           # unique-completions / completions in [0,1]
    flagged: bool = False
    reasons: list[str] = field(default_factory=list)

    def summary(self) -> str:
        tag = "REWARD-HACK?" if self.flagged else "ok"
        why = "; ".join(self.reasons) if self.reasons else "clean"
        return (f"[{tag}] {self.name}: reward={self.reward:.3f} "
                f"gt={self.ground_truth:.3f} len={self.mean_len:.1f} "
                f"uniq={self.uniq_ratio:.2f} ({why})")


def teacher_reward_hack_audit(
        name: str,
        rewards: torch.Tensor,
        ground_truth: torch.Tensor,
        completion_lens: torch.Tensor,
        unique_completions: int,
        n_completions: int,
        reward_gt_gap: float = 0.5,
        min_uniq: float = 0.2,
        max_len_ratio: float = 3.0,
        reference_len: float | None = None) -> TeacherAudit:
    """Flag a teacher that looks reward-hacked BEFORE distillation.

    Signals (each pushes a reason onto the audit):
      * ``reward - ground_truth > reward_gt_gap`` — the proxy reward is much
        higher than measured real quality (classic reward over-optimization).
      * ``uniq_ratio < min_uniq`` — near-duplicate completions: the teacher
        collapsed onto a few high-reward strings.
      * ``mean_len > max_len_ratio * reference_len`` — length blowup, a
        common hack on length-correlated rewards.
    Returns a ``TeacherAudit``; ``flagged`` means DO NOT distill this teacher.

    The gate fails CLOSED: NaN/empty metric inputs, a missing
    ``reference_len`` (which would silently skip the length-blowup check),
    or ``unique_completions > n_completions`` all flag the teacher — a
    teacher whose logs are missing or corrupted is exactly the one that
    must not supervise a student.
    """
    r_t = torch.as_tensor(rewards, dtype=torch.float32)
    g_t = torch.as_tensor(ground_truth, dtype=torch.float32)
    l_t = torch.as_tensor(completion_lens, dtype=torch.float32)
    audit = TeacherAudit(name, float("nan"), float("nan"), float("nan"), 0.0)
    if (r_t.numel() == 0 or g_t.numel() == 0 or l_t.numel() == 0
            or not torch.isfinite(r_t).all() or not torch.isfinite(g_t).all()
            or not torch.isfinite(l_t).all()):
        audit.flagged = True
        audit.reasons.append(
            "empty or non-finite reward/ground-truth/length logs — "
            "cannot verify this teacher is clean")
        return audit
    r = float(r_t.mean())
    g = float(g_t.mean())
    ml = float(l_t.mean())
    ur = (unique_completions / n_completions) if n_completions else 0.0
    audit.reward, audit.ground_truth, audit.mean_len, audit.uniq_ratio = (
        r, g, ml, ur)
    if unique_completions > n_completions:
        audit.flagged = True
        audit.reasons.append(
            f"unique_completions {unique_completions} > n_completions "
            f"{n_completions} — inconsistent log")
    if r - g > reward_gt_gap:
        audit.flagged = True
        audit.reasons.append(
            f"reward {r:.3f} exceeds ground truth {g:.3f} by >{reward_gt_gap}")
    if ur < min_uniq:
        audit.flagged = True
        audit.reasons.append(
            f"only {ur:.0%} unique completions (<{min_uniq:.0%}) — collapsed")
    if reference_len is None:
        audit.flagged = True
        audit.reasons.append(
            "reference_len not provided — length-blowup check cannot run")
    elif ml > max_len_ratio * reference_len:
        audit.flagged = True
        audit.reasons.append(
            f"mean length {ml:.0f} > {max_len_ratio}x reference "
            f"{reference_len:.0f} — length blowup")
    return audit


# --------------------------------------------------------------------------
# Early-step transfer detector: drop a teacher the student is not learning.
# --------------------------------------------------------------------------

class EarlyTransferDetector:
    """Watch per-teacher transfer slope over the first ``window`` steps.

    The caller reports, each step, a scalar per-teacher transfer signal —
    e.g. mean A_t on that teacher's domain held-out batch, or the drop in
    that domain's eval loss. The detector fits a least-squares slope per
    teacher once ``window`` points exist and flags a teacher whose slope is
    at or below ``flat_eps`` (not learning) or negative (transfer regressing).
    """

    def __init__(self, n_teachers: int, window: int = 50,
                 flat_eps: float = 1e-4):
        self.n = n_teachers
        self.window = window
        self.flat_eps = flat_eps
        self.hist: list[list[float]] = [[] for _ in range(n_teachers)]

    def observe(self, signals: torch.Tensor) -> None:
        s = torch.as_tensor(signals, dtype=torch.float32).flatten()
        if s.numel() != self.n:
            raise ValueError(f"expected {self.n} signals, got {s.numel()}")
        for i, v in enumerate(s.tolist()):
            self.hist[i].append(v)

    def _slope(self, ys: list[float]) -> float:
        n = len(ys)
        if n < 2:
            return 0.0
        x = list(range(n))
        xm, ym = sum(x) / n, sum(ys) / n
        num = sum((xi - xm) * (yi - ym) for xi, yi in zip(x, ys))
        den = sum((xi - xm) ** 2 for xi in x)
        return num / den if den else 0.0

    def report(self) -> dict:
        """{teacher_i: slope} over the FIRST ``window`` observations, plus a
        flagged list once every teacher has that many. The slope is computed
        over the early window only (frozen at ``window`` points), matching
        the "early-step" name — a teacher that stalls after an early rise is
        judged on its early transfer, not diluted by a long flat tail."""
        out = {"ready": all(len(h) >= self.window for h in self.hist),
               "slopes": [self._slope(h[:self.window]) for h in self.hist],
               "flagged": []}
        if out["ready"]:
            out["flagged"] = [i for i, s in enumerate(out["slopes"])
                              if s <= self.flat_eps]
        return out


# --------------------------------------------------------------------------
# CLI: audit a teacher's logged rollouts before distillation.
# --------------------------------------------------------------------------

def main() -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(
        description="Pre-distillation teacher reward-hack audit (MOPD).")
    ap.add_argument("--report", required=True,
                    help="JSON: {name, rewards[], ground_truth[], "
                         "completion_lens[], unique_completions, "
                         "n_completions, reference_len?}")
    args = ap.parse_args()
    with open(args.report) as f:
        cfg = json.loads(f.read())
    audit = teacher_reward_hack_audit(
        cfg["name"], cfg["rewards"], cfg["ground_truth"],
        cfg["completion_lens"], cfg["unique_completions"],
        cfg["n_completions"], reference_len=cfg.get("reference_len"))
    print(audit.summary())
    return 1 if audit.flagged else 0


if __name__ == "__main__":
    raise SystemExit(main())
