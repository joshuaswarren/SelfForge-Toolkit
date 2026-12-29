#!/usr/bin/env python3
"""Plan paired hardware FP8 training runs and guard held-out loss (stdlib only).

    python scripts/fp8_training_recipe.py plan m6
    python scripts/fp8_training_recipe.py plan blackwell
    python scripts/fp8_training_recipe.py gate m6 fp16.json fp8.json

The default schedule follows the short Stories110M experiment in
https://github.com/ml-explore/mlx/issues/5272. WholeChip's 2.06x is a
same-kernel M6 matmul2d result, not a training or Blackwell speed claim.
This is a recipe, not an MLX op or a hardware probe. Require the named native
kernel at launch; never label a software fallback as a hardware FP8 run.

Each gate input is a JSON receipt with precision (fp16 or fp8), target, seed,
checkpoint, train_data and validation_data (identifiers for the same starting
weights, ordered batches and held-out split), and a validation array of
{"step": 50, "valLoss": 5.6658} records. Use only held-out evaluations, not
training loss. Exit 0 pass, 1 drift, 2 invalid input.
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from math import ceil, frexp, ldexp
from pathlib import Path

TARGETS = ("m6", "blackwell")
E4M3_MAX = 448.0
FP32_MAX = float.fromhex("0x1.fffffep127")
LOSS_TOLERANCE = Decimal("0.03")


@dataclass(frozen=True)
class FP8TrainingConfig:
    """Shared schedule for the FP16 control and FP8 candidate."""

    target: str
    steps: int = 400
    eval_every: int = 50
    seed: int = 42
    amax_history: int = 1

    def __post_init__(self) -> None:
        if self.target not in TARGETS:
            raise ValueError(f"target must be one of {TARGETS}")
        for name in ("steps", "eval_every", "amax_history"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")

    @property
    def block_size(self) -> int:
        # K elements per scale. MXFP8 fixes this at 32; 128 is a Metal recipe choice.
        return 32 if self.target == "blackwell" else 128

    def plan(self) -> dict:
        """Only linear GEMM operands and their scaling differ between arms."""
        metal = self.target == "m6"
        return {
            "schema": "selfforge-fp8-training/1",
            "target": self.target,
            "seed": self.seed,
            "steps": self.steps,
            "eval_every": self.eval_every,
            "batch_size": 8,
            "gradient_accumulation": 4,
            "sequence_length": 256,
            "optimizer": "adamw",
            "lr": {"schedule": "cosine", "start": 3e-4, "end": 3e-5},
            "linear_gemms": ["forward", "input_gradient", "weight_gradient"],
            "fp32": ["master_weights", "optimizer_state", "accumulation", "norm", "softmax", "loss"],
            "fp16": {"linear_gemm": "fp16"},
            "fp8": {
                "requires": "Apple M6 Metal 4.1 NAX matmul2d"
                if metal
                else "NVIDIA Blackwell MXFP8 Tensor Cores",
                "linear_gemm": "e4m3fn",
                "scaling": "dynamic_per_k_block",
                "block_size": self.block_size,
                "scale_format": "fp32" if metal else "ue8m0",
                "amax_history": self.amax_history,
            },
            "max_validation_loss_increase": float(LOSS_TOLERANCE),
        }


def _finite(value: float, name: str) -> float:
    if type(value) not in (int, float) or not -FP32_MAX <= value <= FP32_MAX:
        raise ValueError(f"{name} must be a finite number in FP32 range")
    return value


class DynamicBlockScaler:
    """One scheduler per operand and orientation, with a stable block layout.

    Update before each cast. Divide by the returned scale, saturate to
    ±448 and cast to E4M3FN. On Metal, multiply each partial dot product
    by the two corresponding scales *before* summing across K blocks.
    Blackwell MXFP8 takes the scales as part of the GEMM instead.
    """

    def __init__(self, config: FP8TrainingConfig):
        self.config = config
        self._history: deque[tuple[float, ...]] = deque(maxlen=config.amax_history)

    def _scale(self, peak: float) -> float:
        if peak == 0:
            return 1.0
        # Round UP on the target scale grid so casting the scale cannot
        # push the largest operand above 448. Normal FP32 has 24 significant
        # bits; UE8M0 has just the implicit leading bit (powers of two).
        bits, minimum = (24, 2.0**-126) if self.config.target == "m6" else (1, 2.0**-127)
        scale = max(peak / E4M3_MAX, minimum)
        _, exponent = frexp(scale)
        spacing = ldexp(1.0, exponent - bits)
        return ceil(scale / spacing) * spacing

    def update(self, block_amax: Iterable[float]) -> tuple[float, ...]:
        """Consume one set of pre-reduced absolute maxima, including this step."""
        current = tuple(_finite(x, "amax") for x in block_amax)
        if not current or min(current) < 0:
            raise ValueError("expected nonempty, nonnegative block maxima")
        if self._history and len(current) != len(self._history[-1]):
            raise ValueError("block count changed; start a new scheduler")
        self._history.append(current)
        return tuple(self._scale(max(block)) for block in zip(*self._history))

    def scales_for_row(self, row: Sequence[float]) -> tuple[float, ...]:
        """CPU reference for a single K row; zero-padding the tail leaves amax unchanged."""
        size = self.config.block_size
        return self.update(
            max(abs(_finite(x, "operand")) for x in row[i : i + size]) for i in range(0, len(row), size)
        )


def _losses(config: FP8TrainingConfig, run: dict, precision: str) -> list[Decimal]:
    if not isinstance(run, dict) or run.get("precision") != precision:
        raise ValueError(f"expected a {precision} receipt")
    if run.get("target") != config.target:
        raise ValueError(f"{precision}: wrong target")
    if type(run.get("seed")) is not int or run["seed"] != config.seed:
        raise ValueError(f"{precision}: wrong seed")

    rows = run.get("validation")
    count = (config.steps + config.eval_every - 1) // config.eval_every
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError(f"{precision}: expected {count} validation records")
    losses = []
    for i, row in enumerate(rows, 1):
        expected = min(i * config.eval_every, config.steps)
        if not isinstance(row, dict) or type(row.get("step")) is not int or row["step"] != expected:
            raise ValueError(f"{precision}: expected validation at step {expected}")
        value = row.get("valLoss")
        if type(value) not in (int, float, Decimal):
            raise ValueError(f"{precision}: expected numeric valLoss at step {expected}")
        # Compare the reported decimals: e.g. 1.03 - 1.0 in binary exceeds 0.03.
        loss = Decimal(str(value))
        if not loss.is_finite() or not 0 <= loss <= FP32_MAX:
            raise ValueError(f"{precision}: invalid valLoss at step {expected}")
        losses.append(loss)
    return losses


def validation_gate(config: FP8TrainingConfig, fp16: dict, fp8: dict) -> dict:
    """Require every paired FP8 − FP16 loss delta to be at most +0.03 nats."""
    baseline = _losses(config, fp16, "fp16")
    candidate = _losses(config, fp8, "fp8")
    for key in ("checkpoint", "train_data", "validation_data"):
        value = fp16.get(key)
        if not isinstance(value, str) or not value.strip() or fp8.get(key) != value:
            raise ValueError(f"missing or mismatched {key}")

    deltas = [b - a for a, b in zip(baseline, candidate, strict=True)]
    worst = max(deltas)
    return {
        "schema": "selfforge-fp8-validation/1",
        "target": config.target,
        "seed": config.seed,
        "passed": worst <= LOSS_TOLERANCE,
        "tolerance": float(LOSS_TOLERANCE),
        "max_drift": float(worst),
        "worst_step": fp16["validation"][deltas.index(worst)]["step"],
        "pairs": [
            {"step": row["step"], "fp16": float(a), "fp8": float(b), "drift": float(d)}
            for row, a, b, d in zip(fp16["validation"], baseline, candidate, deltas, strict=True)
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="emit the paired training recipe")
    gate = commands.add_parser("gate", help="compare two JSON validation receipts")
    for command in (plan, gate):
        command.add_argument("target", choices=TARGETS)
        command.add_argument("--steps", type=int, default=FP8TrainingConfig.steps)
        command.add_argument("--eval-every", type=int, default=FP8TrainingConfig.eval_every)
        command.add_argument("--seed", type=int, default=FP8TrainingConfig.seed)
    plan.add_argument("--amax-history", type=int, default=FP8TrainingConfig.amax_history)
    gate.add_argument("fp16", type=Path)
    gate.add_argument("fp8", type=Path)
    args = vars(parser.parse_args(argv))
    action = args.pop("command")
    try:
        if action == "plan":
            result = FP8TrainingConfig(**args).plan()
        else:
            fp16 = json.loads(args.pop("fp16").read_text(encoding="utf-8"), parse_float=Decimal)
            fp8 = json.loads(args.pop("fp8").read_text(encoding="utf-8"), parse_float=Decimal)
            result = validation_gate(FP8TrainingConfig(**args), fp16, fp8)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 1 if result.get("passed") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
