"""Single-loop MACRO-fro for dense policy matrices (ErstinAn/titanprecond).

Project the EMA before the polar sign. No inner multiplier solve or weight decay.
The Frobenius radius is radius_scale * sqrt(fan_out), not a per-row constraint.
"""
import math

import torch

from policy_optimizer import PolicyOptimizer

_POLAR_STEPS = ((3.4445, -4.775, 2.0315),) * 5 + ((1.875, -1.25, 0.375),) * 5


def guard_muon(optimizer):
    """Fail before affected torch.optim.Muon versions normalize their own EMA in place."""
    if not isinstance(optimizer, getattr(torch.optim, "Muon", ())):
        raise TypeError("guard_muon requires torch.optim.Muon")

    def check_groups(opt, args, kwargs):
        for group in opt.param_groups:
            if not group["nesterov"] and any(p.dtype == torch.bfloat16 for p in group["params"]):
                raise ValueError("BF16 Muon with nesterov=False can overwrite momentum; use MacroFro or nesterov=True")

    optimizer.register_step_pre_hook(check_groups)
    return optimizer


def _direction(momentum, weight, norm):
    """Linear tangent projection followed by a normalized Newton-Schulz polar factor."""
    radial = (weight * momentum).sum() / norm.square()
    x = momentum - radial * weight
    x_norm = x.norm()
    eps = torch.finfo(x.dtype).eps
    # A purely radial EMA can leave a rounding residual. Never amplify it to a full step.
    x.mul_(torch.where(x_norm > 8 * eps * momentum.norm(), x_norm.reciprocal(), 0.0))
    tall = x.size(0) > x.size(1)
    if tall:
        x = x.T
    for a, b, c in _POLAR_STEPS:
        gram = x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, poly, x, beta=a)
    x.div_(x.norm().clamp_min(eps))
    return x.T if tall else x


class MacroFro(PolicyOptimizer):
    """Train nonzero 2-D weights. Keep embeddings, vectors and zero-init LoRA factors separate."""

    def __init__(self, params, lr=0.01, momentum=0.95, radius_scale=0.5):
        if not math.isfinite(lr) or lr < 0 or not 0 <= momentum < 1:
            raise ValueError("expected finite nonnegative lr and momentum in [0, 1)")
        if not math.isfinite(radius_scale) or radius_scale <= 0:
            raise ValueError("expected a finite positive radius_scale")
        matrices = [p for p in params if p.requires_grad]
        if any(p.ndim != 2 or not p.numel() or not p.is_floating_point() for p in matrices):
            raise ValueError("MacroFro requires nonempty floating-point matrices")
        super().__init__(matrices, dict(lr=lr, momentum=momentum, radius_scale=radius_scale))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    self._update(p, group, self.state[p])
        return loss

    @staticmethod
    def _update(p, group, state):
        dtype = torch.promote_types(p.dtype, torch.float32)
        w = p.to(dtype)
        norm = w.norm()
        if not (torch.isfinite(norm) & (norm > 0)):
            raise ValueError("MACRO-fro needs a finite nonzero weight norm")
        if not torch.isfinite(p.grad).all():
            raise ValueError("nonfinite MACRO-fro gradient")
        if not state:
            state["momentum_buffer"] = torch.zeros_like(p)
            if p.dtype != dtype:
                state["residue"] = torch.zeros_like(p)
        buf = state["momentum_buffer"]
        buf.lerp_(p.grad, 1 - group["momentum"])
        if group["lr"] == 0:
            return
        radius = group["radius_scale"] * math.sqrt(p.size(0))
        delta = _direction(buf.to(dtype), w, norm).mul_(-group["lr"] * radius)
        residue = state.get("residue")
        if residue is not None:
            delta.add_(residue)
        candidate = w + delta
        scale = radius / candidate.norm()
        if not (torch.isfinite(scale) & (scale > 0)):
            raise ValueError("invalid MACRO-fro retraction norm")
        if residue is not None:
            delta.addcmul_(candidate, scale - 1)
        p.copy_(candidate.mul_(scale))
        if residue is not None:
            # Carry the intended increment (including retraction) minus the increment that landed.
            residue.copy_(delta.sub_(p - w))
