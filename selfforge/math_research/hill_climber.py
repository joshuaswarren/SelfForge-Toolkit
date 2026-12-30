"""Bounded proof search against the G45 Lean 4 gate."""
from collections.abc import Callable
from pathlib import Path

from scripts import lean_proof_gate


# Break zero-score ties without rewarding progress as a partial proof.
_PROGRESS = {"extract": 0, "static": 1, "statement": 1, "kernel": 2}


def hill_climb(
    problem: str,
    llm: Callable[[str], str],
    *,
    max_steps: int,
    workspace: Path,
    statement_check: Callable[[str, dict[str, str], Path], dict],
) -> tuple[str, float]:
    """Return the best model response and its binary Lean gate reward.

    Each step calls ``llm(prompt)`` once. Grade against the original Lean
    challenge in a scratch Lake workspace with the gate's statement authority.
    Stop at the first verified proof; an unavailable verifier raises LeanUnavailable.
    """
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")

    prompt = ("Prove the following Lean 4 challenge. Return the complete Submission.lean "
              "in one ```lean block. Keep all statements unchanged; no sorry.\n" + problem)
    best, best_rank = "", 0
    feedback = ""
    for step in range(1, max_steps + 1):
        candidate = llm(f"Attempt {step}: {prompt}{feedback}")
        if not isinstance(candidate, str):
            raise TypeError("llm must return a str")
        result = lean_proof_gate.grade(problem, candidate, workspace=workspace,
                                       statement_check=statement_check)
        if result["reward"] == 1.0:
            return candidate, 1.0

        # Move sideways on a plateau, but never revise a worse submission.
        rank = _PROGRESS[result["stage"]]
        if rank >= best_rank:
            best, best_rank = candidate, rank
            reasons = "\n".join(result["reasons"])
            feedback = (f"\nRevise this attempt using a different proof strategy:\n{best}"
                        f"\nLean gate feedback:\n{reasons}")
    return best, 0.0
