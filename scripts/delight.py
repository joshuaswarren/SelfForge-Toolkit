"""Delightful Policy Gradient (Osband, arXiv:2603.14608).

Gates each policy-gradient term with a sigmoid of *delight* — the
product of advantage and action surprisal:

    surprisal   l = -log pi(A | H)
    delight     X = U * l
    gate        w = sigmoid(X / eta)
    update      sum_t w_t * U_t * grad log pi(A_t | H_t)

Breakthroughs (rare actions, positive advantage) pass through at w ~ 1;
blunders (rare actions, negative advantage) are suppressed toward w ~ 0;
actions the policy already favors gate near 0.5. eta > 0 interpolates
between hard gating (eta -> 0) and standard PG (eta -> inf, w -> 1/2).
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass


@dataclass
class DelightConfig:
    eta: float = 1.0                    # gate temperature (paper: eta=1)
    logp_clip: tuple | None = None      # e.g. (-10, 10) for densities
    whiten: bool = False                # normalize chi per batch
    filter_threshold: float | None = None  # drop rollouts with chi < this


def surprisal(log_probs):
    """l = -log pi(A | H). Larger for actions the policy finds unlikely."""
    return -log_probs


def delight(advantages, log_probs, logp_clip=None, whiten=False):
    """chi = U * l, optionally with log-prob clipping / batch whitening."""
    s = surprisal(log_probs)
    if logp_clip is not None:
        s = s.clamp(*logp_clip)
    chi = advantages * s
    if whiten:
        chi = (chi - chi.mean()) / (chi.std() + 1e-8)
    return chi


def dg_gate(chi, eta: float = 1.0):
    """w = sigmoid(chi / eta). eta -> 0 hard-gates; eta -> inf -> 1/2."""
    import torch
    return torch.sigmoid(chi / eta)


def dg_weights(log_probs, advantages, config: DelightConfig = DelightConfig()):
    """Return (gate weights w, delight chi). w and chi are detached
    coefficients — gradients must flow through log_probs only."""
    chi = delight(advantages, log_probs.detach(),
                  config.logp_clip, config.whiten)
    return dg_gate(chi, config.eta), chi


def finite_loss(loss):
    """Refuse a NaN or infinite loss: one optimizer step on it destroys the weights."""
    if not loss.isfinite():
        raise ValueError("the loss is not finite: check the log-probs and advantages, also of "
                         "rollouts that keep_mask drops (0 * nan is nan)")
    return loss


def dg_pg_loss(log_probs, advantages, config: DelightConfig = DelightConfig(),
               keep_mask=None):
    """DG policy-gradient loss: -mean(w * U * log pi), the negative of the
    gated update direction (optimizers descend it). log_probs must carry
    grad; advantages and the gate are detached coefficients."""
    w, chi = dg_weights(log_probs, advantages, config)
    terms = w * advantages.detach() * log_probs
    if keep_mask is None and config.filter_threshold is not None:
        keep_mask = chi >= config.filter_threshold
    if keep_mask is not None:
        n = keep_mask.sum().clamp(min=1)
        return finite_loss(-(terms * keep_mask).sum() / n)
    return finite_loss(-terms.mean())


def pg_loss(log_probs, advantages, keep_mask=None):
    """Standard policy-gradient loss: -mean(U * log pi).

    Baseline paired with dg_pg_loss for matched A/B comparisons.
    """
    terms = advantages.detach() * log_probs
    if keep_mask is not None:
        n = keep_mask.sum().clamp(min=1)
        return finite_loss(-(terms * keep_mask).sum() / n)
    return finite_loss(-terms.mean())


def delight_diagnostics(log_probs, advantages,
                        config: DelightConfig = DelightConfig()) -> dict:
    """Detached gate telemetry for a batch of (log_probs, advantages)."""
    lp = log_probs.detach().float()
    adv = advantages.detach().float()
    w, chi = dg_weights(lp, adv, config)
    pos = adv > 0
    neg = adv < 0
    eff = (w * adv).abs()
    eff_sum = float(eff.sum().item())
    w_sum = float(w.sum().item())
    w_sq_sum = float((w * w).sum().item())
    ess = (w_sum * w_sum / w_sq_sum) if w_sq_sum > 0 else 0.0
    n = int(lp.numel())
    return {
        "n": n,
        "chi_mean": float(chi.mean().item()) if n else 0.0,
        "w_mean": float(w.mean().item()) if n else 0.0,
        "w_pos_mean": float(w[pos].mean().item()) if pos.any() else None,
        "w_neg_mean": float(w[neg].mean().item()) if neg.any() else None,
        "ess_ratio": (ess / n) if n else 0.0,
        "pos_grad_mass_share": (float(eff[pos].sum().item()) / eff_sum
                                if eff_sum > 0 else 0.0),
        "neg_grad_mass_share": (float(eff[neg].sum().item()) / eff_sum
                                if eff_sum > 0 else 0.0),
    }


def group_advantages(rewards, eps: float = 1e-6):
    """GRPO advantages U = (r - mean) / (std + eps) per row of a
    [..., rollouts] reward tensor, plus a [...] mask of zero-variance
    groups. Zero-variance groups carry U = 0 (no gradient, gate or not):
    route them to scripts/artrl_rewriter.py instead of spending a step
    on them."""
    import torch
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if not torch.isfinite(r).all():
        raise ValueError("rewards must be finite")
    # A NaN eps gives NaN advantages and a negative one flips their sign.
    if not 0 <= eps < math.inf:
        raise ValueError(f"eps must be finite and at least 0, got {eps}")
    std = r.std(dim=-1, unbiased=False, keepdim=True)
    # Equal rewards above about 10 can miss eps: their float32 mean is rounded.
    flat = (std.squeeze(-1) <= eps) | (r.amax(-1) == r.amin(-1))
    adv = (r - r.mean(dim=-1, keepdim=True)) / (std + eps)
    adv = torch.where(flat.unsqueeze(-1), torch.zeros_like(adv), adv)
    # Finite rewards near the float32 limit overflow the mean.
    if not torch.isfinite(adv).all():
        raise ValueError("rewards are too large to normalize in float32")
    return adv, flat


def rollout_keep_mask(chi, threshold: float):
    """Configurable low-delight rollout filter: keep chi >= threshold."""
    return chi >= threshold


def add_delight_args(ap: argparse.ArgumentParser) -> None:
    """CLI surface shared by every SelfForge training entry point."""
    ap.add_argument("--delight-gate", action="store_true",
                    help="enable Delightful Policy Gradient gating")
    ap.add_argument("--delight-eta", type=float, default=1.0,
                    help="gate temperature; 1.0 matches the paper")
    ap.add_argument("--delight-filter", type=float, default=None,
                    help="drop rollout terms with delight below this value")


def config_from_args(args) -> DelightConfig:
    return DelightConfig(eta=args.delight_eta,
                         filter_threshold=args.delight_filter)


def per_example_logp(logits, labels):
    """Mean per-example log-prob of the labeled (non -100) tokens.

    Returns a [B] tensor — the negative is each example's surprisal.
    Autograd flows through logits.
    """

    from rl_fixes import fixed_log_softmax
    logp = fixed_log_softmax(logits[:, :-1].float())
    tgt = labels[:, 1:]
    mask = tgt != -100
    safe = tgt.clamp(min=0)
    tok = logp.gather(-1, safe.unsqueeze(-1)).squeeze(-1) * mask
    return tok.sum(-1) / mask.sum(-1).clamp(min=1)


class PadCollator:
    """Pad input_ids/attention_mask/labels to batch max; pass `adv`
    through as a tensor. All other columns are ignored."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, feats):
        import torch
        maxlen = max(len(f["input_ids"]) for f in feats)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        adv = []
        for f in feats:
            n = maxlen - len(f["input_ids"])
            batch["input_ids"].append(f["input_ids"] + [self.pad_id] * n)
            batch["attention_mask"].append(f["attention_mask"] + [0] * n)
            batch["labels"].append(f["labels"] + [-100] * n)
            if "adv" in f:
                adv.append(f["adv"])
        out = {k: torch.tensor(v) for k, v in batch.items()}
        if adv:
            out["adv"] = torch.tensor(adv, dtype=torch.float32)
        return out


def delight_trainer_cls():
    """Build a plain-transformers Trainer gating each example by delight.

    The dataset must carry an `adv` column (+1 chosen / -1 rejected) and
    TrainingArguments needs remove_unused_columns=False so `adv` reaches
    the collator. Deferred import keeps the math stack-free for tests."""
    from transformers import Trainer

    class DelightTrainer(Trainer):
        def __init__(self, *a, delight: DelightConfig = DelightConfig(),
                     **kw):
            super().__init__(*a, **kw)
            # compute_loss returns a per-batch mean. Trainer reads this flag from the model's
            # signature, and when it is true it does not divide by gradient_accumulation_steps.
            self.model_accepts_loss_kwargs = False
            self.dg = delight

        def compute_loss(self, model, inputs, return_outputs=False,
                         num_items_in_batch=None):
            import torch
            adv = inputs.pop("adv").float()
            labels = inputs["labels"]
            model_inputs = {k: v for k, v in inputs.items()
                            if k not in ("labels", "adv")}
            model_inputs["use_cache"] = False
            outputs = model(**model_inputs)

            mean_logp = per_example_logp(outputs.logits, labels)
            chi = delight(adv, mean_logp.detach(),
                          self.dg.logp_clip, self.dg.whiten)
            w = dg_gate(chi, self.dg.eta)
            keep = (chi >= self.dg.filter_threshold
                    if self.dg.filter_threshold is not None
                    else torch.ones_like(chi, dtype=torch.bool))
            n = keep.sum().clamp(min=1)
            loss = -(w * adv * mean_logp * keep).sum() / n
            return (loss, outputs) if return_outputs else loss

    return DelightTrainer
