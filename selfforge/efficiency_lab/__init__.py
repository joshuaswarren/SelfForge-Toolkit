"""Sample-Efficiency Breakthrough Lab (Joshua #16166).

A controlled, fixed-budget ablation harness: every arm consumes exactly the
same verified traces at each budget (100 / 500 / 2,000), trains for the same
number of optimizer steps, and is scored by the same evaluator, so any
difference in the result is the arm's mechanism and nothing else.

    from selfforge.efficiency_lab import LabConfig, run_ablation
    result = run_ablation(LabConfig(), pool, student_factory, holdout_eval)

Arms (``arms.ARMS``):

  raw_sft          plain SFT, uniform loss weight - the baseline
  coreglass_credit Coreglass-diff causal credit: a fix is worth the register
                   spills it removed, discounted to the minimal diff
  fast_weight      surprise-gated nightly fast-weight LoRA consolidation,
                   guarded by the unseen OptBench-v5h + OptBench-Apple holdouts
  looped_cluster   looped-depth student with marginal-NLL halting and
                   orthogonal-cluster budget allocation
"""
from .arms import ARMS, Arm, arm_specs
from .budgets import BUDGETS, BudgetGuard, nested_plan
from .credit import assign_coreglass_credit, spill_credit
from .report import render_markdown, to_json
from .runner import ArmResult, LabConfig, LabResult, run_ablation, run_arm
from .traces import CoreglassCounters, VerifiedTrace, load_pool, synthetic_pool

__all__ = [
    "ARMS", "Arm", "arm_specs", "BUDGETS", "BudgetGuard", "nested_plan",
    "assign_coreglass_credit", "spill_credit", "ArmResult", "LabConfig",
    "LabResult", "run_ablation", "run_arm", "render_markdown", "to_json", "CoreglassCounters", "VerifiedTrace",
    "load_pool", "synthetic_pool",
]
