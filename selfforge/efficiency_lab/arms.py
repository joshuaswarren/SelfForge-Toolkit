"""The four arms of the ablation and what - exactly - each one changes."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Arm(str, Enum):
    RAW_SFT = "raw_sft"
    COREGLASS_CREDIT = "coreglass_credit"
    FAST_WEIGHT = "fast_weight"
    LOOPED_CLUSTER = "looped_cluster"


ARMS: tuple[Arm, ...] = (Arm.RAW_SFT, Arm.COREGLASS_CREDIT, Arm.FAST_WEIGHT, Arm.LOOPED_CLUSTER)


@dataclass(frozen=True)
class ArmSpec:
    arm: Arm
    label: str
    mechanism: str
    changes: tuple[str, ...]      # the only things that differ from the baseline


def arm_specs() -> dict[Arm, ArmSpec]:
    return {
        Arm.RAW_SFT: ArmSpec(
            Arm.RAW_SFT, "Raw SFT (baseline)",
            "plain SFT over the nested plan, uniform loss weight, fixed depth",
            ("nothing - this is the control",)),
        Arm.COREGLASS_CREDIT: ArmSpec(
            Arm.COREGLASS_CREDIT, "Coreglass-diff causal credit",
            "per-trace loss weight = 1 + 2 * spill_fraction * minimality",
            ("loss weights",)),
        Arm.FAST_WEIGHT: ArmSpec(
            Arm.FAST_WEIGHT, "Surprise-gated nightly fast-weight LoRA",
            "nightly fast LoRA folded into the slow store only when surprised and the unseen "
            "holdouts (OptBench-v5h + OptBench-Apple) do not regress",
            ("optimizer trajectory",)),
        Arm.LOOPED_CLUSTER: ArmSpec(
            Arm.LOOPED_CLUSTER, "Looped depth + marginal-NLL halting + orthogonal clustering",
            "weight-tied looped block halted per sequence by marginal NLL; the budget is spread "
            "over orthogonal trace clusters instead of plan order",
            ("architecture", "sample selection", "halting")),
    }
