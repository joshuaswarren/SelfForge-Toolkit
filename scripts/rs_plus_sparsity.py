#!/usr/bin/env python3
"""R-S+ activation casting + adaptive L1 FFN-sparsity schedule (75% target).

Clean-room implementation of the mid-training sparsity recipe from
"Model Casting and Low-Parameter Gating" (arXiv:2609.31975): swap every FFN
SiLU for R-S+ — the ReLU-derived variant that coincides with SiLU for
``x >= 0`` and clamps the (small negative) SiLU output to an exact zero for
``x < 0`` — then drive post-activation FFN sparsity to a set target with an
adaptive L1 penalty on the hidden activations:

    L = L_CE + (lam / H) * sum_l |h^(l)|_1

The adaptivity is the schedule: a closed-loop lambda controller that raises
the penalty when measured sparsity undershoots the target and relaxes it
when the model over-sparsifies, so the target is a *control point*, not a
hand-tuned constant. ``AdaptiveL1Schedule`` is a pure configuration card;
``AdaptiveL1Controller`` carries the running lambda and emits it per step.

Defaults target 75% post-activation sparsity — the Workbook #16288 setting.

Usage:

    python3 scripts/rs_plus_sparsity.py --emit-json /tmp/rsplus.json
    python3 scripts/rs_plus_sparsity.py --simulate --steps 4000

Tests: ``pytest tests/test_rs_plus_sparsity.py``
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from typing import Iterable

import torch
import torch.nn.functional as F

SCHEMA = "rs-plus-sparsity/1"

TARGET_SPARSITY = 0.75


# ---------------------------------------------------------------------------
# R-S+ activation
# ---------------------------------------------------------------------------


def rs_plus(x: torch.Tensor) -> torch.Tensor:
    """R-S+(x) = relu(silu(x)).

    For x >= 0, silu(x) >= 0 so the relu is a no-op and R-S+ coincides with
    SiLU; for x < 0, silu(x) < 0 and the relu emits an EXACT zero — the
    property that makes post-activation sparsity measurable and trainable.
    """
    return F.relu(F.silu(x))


def activation_sparsity(activations: torch.Tensor) -> float:
    """Fraction of exact zeros in a post-activation tensor, in [0, 1]."""
    if activations.numel() == 0:
        raise ValueError("activations must be non-empty")
    return float((activations == 0).float().mean().item())


def mean_activation_sparsity(tensors: Iterable[torch.Tensor]) -> float:
    """Element-count-weighted sparsity across per-layer activation tensors."""
    total = 0
    zeros = 0
    for t in tensors:
        total += t.numel()
        zeros += int((t == 0).sum().item())
    if total == 0:
        raise ValueError("no activation elements to measure")
    return zeros / total


def l1_activation_penalty(activations: Iterable[torch.Tensor], lam: float) -> torch.Tensor:
    """(lam / H) * sum_l |h^l|_1 — the paper's L1 term over FFN activations."""
    if lam < 0:
        raise ValueError(f"lam must be non-negative, got {lam}")
    layers = list(activations)
    if not layers:
        raise ValueError("activations must be non-empty")
    h = layers[0].shape[-1]
    if h <= 0:
        raise ValueError("activation hidden size must be positive")
    l1 = torch.stack([t.float().abs().sum() for t in layers]).sum()
    return (lam / h) * l1


# ---------------------------------------------------------------------------
# Adaptive L1 schedule
# ---------------------------------------------------------------------------


@dataclass
class AdaptiveL1Schedule:
    """Closed-loop lambda schedule for the L1 activation penalty.

    Lambda ramps linearly from 0 over ``warmup_steps`` (the paper's short
    warm-up lets the model adapt to the swapped activation before pressure),
    then a proportional controller updates it every ``update_every`` steps:
    inside ``target ± tolerance`` lambda holds; below the band it grows by
    ``grow``, above it it shrinks by ``shrink``. Lambda is pinned inside
    ``[lam_min, lam_max]`` — the schedule bounds CI gates on.
    """

    target: float = TARGET_SPARSITY
    lam_init: float = 1e-4
    lam_min: float = 1e-6
    lam_max: float = 0.1
    grow: float = 1.5
    shrink: float = 0.7
    tolerance: float = 0.02
    update_every: int = 50
    warmup_steps: int = 500
    schema: str = SCHEMA

    def validate(self) -> None:
        if not (0.0 < self.target < 1.0):
            raise ValueError(f"target sparsity must lie in (0, 1), got {self.target}")
        if not (0.0 <= self.lam_min <= self.lam_init <= self.lam_max):
            raise ValueError(
                f"need lam_min <= lam_init <= lam_max, got "
                f"{self.lam_min} <= {self.lam_init} <= {self.lam_max}"
            )
        if self.lam_min <= 0.0:
            raise ValueError("lam_min must be positive (a zero floor disables the penalty)")
        if self.grow <= 1.0:
            raise ValueError(f"grow must exceed 1, got {self.grow}")
        if not (0.0 < self.shrink < 1.0):
            raise ValueError(f"shrink must lie in (0, 1), got {self.shrink}")
        if not (0.0 < self.tolerance < min(self.target, 1.0 - self.target)):
            raise ValueError(
                f"tolerance must lie in (0, min(target, 1-target)) = "
                f"(0, {min(self.target, 1.0 - self.target)}), got {self.tolerance}"
            )
        if self.update_every < 1:
            raise ValueError(f"update_every must be >= 1, got {self.update_every}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")


class AdaptiveL1Controller:
    """Running lambda for one training run; pure state machine, no I/O."""

    def __init__(self, schedule: AdaptiveL1Schedule | None = None) -> None:
        self.schedule = schedule or AdaptiveL1Schedule()
        self.schedule.validate()
        self.lam = self.schedule.lam_init

    def lambda_at(self, step: int) -> float:
        """Lambda for `step`: linear warm-up ramp, then the controlled value."""
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}")
        s = self.schedule
        if step < s.warmup_steps:
            ramp = (step + 1) / max(s.warmup_steps, 1)
            return s.lam_min + (self.lam - s.lam_min) * ramp
        return self.lam

    def update(self, step: int, measured_sparsity: float) -> float:
        """Apply the controller at `step` given the measured sparsity.

        Updates only land every ``update_every`` steps after warm-up; the
        returned value is always inside [lam_min, lam_max].
        """
        if not (0.0 <= measured_sparsity <= 1.0):
            raise ValueError(f"measured sparsity must lie in [0, 1], got {measured_sparsity}")
        s = self.schedule
        if step < s.warmup_steps or step % s.update_every != 0:
            return self.lambda_at(step)
        if measured_sparsity < s.target - s.tolerance:
            self.lam = min(self.lam * s.grow, s.lam_max)
        elif measured_sparsity > s.target + s.tolerance:
            self.lam = max(self.lam * s.shrink, s.lam_min)
        return self.lam


def simulate_controller(
    schedule: AdaptiveL1Schedule,
    steps: int,
    response_gain: float = 200.0,
) -> dict[str, list | float]:
    """Closed-loop sanity sim: sparsity(λ) = 1 - exp(-response_gain * λ).

    A monotonically-sparsifying plant standing in for a trained FFN — enough
    to prove the controller converges into the target band and stays bounded.
    """
    schedule.validate()
    ctl = AdaptiveL1Controller(schedule)
    hist_lam: list[float] = []
    hist_s: list[float] = []
    for step in range(steps):
        lam = ctl.lambda_at(step)
        s = 1.0 - math.exp(-response_gain * lam)
        lam = ctl.update(step, s)
        hist_lam.append(lam)
        hist_s.append(s)
    return {"lambda": hist_lam, "sparsity": hist_s, "final_lambda": ctl.lam}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--emit-json", type=str, default=None, help="write the schedule card as JSON")
    ap.add_argument("--simulate", action="store_true", help="run the closed-loop sim")
    ap.add_argument("--steps", type=int, default=4000)
    args = ap.parse_args()

    schedule = AdaptiveL1Schedule()
    schedule.validate()
    if args.emit_json:
        from pathlib import Path

        Path(args.emit_json).write_text(json.dumps(asdict(schedule), indent=2) + "\n")
    if args.simulate:
        out = simulate_controller(schedule, args.steps)
        tail = out["sparsity"][-200:]
        print(
            json.dumps(
                {
                    "final_lambda": out["final_lambda"],
                    "tail_sparsity_mean": sum(tail) / len(tail),
                    "target": schedule.target,
                    "tolerance": schedule.tolerance,
                },
                indent=2,
            )
        )
    if not args.emit_json and not args.simulate:
        print(json.dumps(asdict(schedule), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
