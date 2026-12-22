"""Fixed sample budgets and the nested sampling plan every arm draws from.

The sample budget is the variable under study: at budget N an arm may consume
exactly N verified traces - no more, and nothing else (no extra passes over
held-out data, no replay). ``nested_plan`` orders the pool once (seeded, by
hash of ``seed:id``) so the 100 traces of the small budget are among the 500,
which are among the 2,000; sample-efficiency curves are therefore comparable
budget to budget. ``BudgetGuard`` counts what an arm actually consumes and
refuses the first trace past the budget.
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field

BUDGETS: tuple[int, ...] = (100, 500, 2000)


def _rank(seed: int, trace_id: str) -> str:
    return hashlib.sha256(f"{seed}:{trace_id}".encode()).hexdigest()


def nested_plan(pool: Sequence, budgets: Sequence[int] = BUDGETS, seed: int = 0) -> dict[int, list[int]]:
    """``{budget: indices into pool}`` - nested, deterministic, exact.

    Raises when the pool cannot fill the largest budget: a short pool is a
    configuration error, never silently a smaller budget."""
    budgets = tuple(sorted(set(int(b) for b in budgets)))
    if budgets[0] <= 0:
        raise ValueError("budgets must be positive")
    if budgets[-1] > len(pool):
        raise ValueError(f"pool of {len(pool)} traces cannot fill a budget of {budgets[-1]}")
    order = sorted(range(len(pool)), key=lambda i: (_rank(seed, str(pool[i].id)), str(pool[i].id)))
    return {b: order[:b] for b in budgets}


@dataclass
class BudgetGuard:
    """Counts consumed traces against a fixed budget; the N+1'th raise."""

    budget: int
    consumed: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.budget <= 0:
            raise ValueError("budget must be positive")

    def take(self, index: int) -> None:
        if len(self.consumed) >= self.budget:
            raise RuntimeError(f"sample budget exceeded: {len(self.consumed)} >= {self.budget}")
        self.consumed.append(index)

    @property
    def used(self) -> int:
        return len(self.consumed)

    @property
    def exhausted(self) -> bool:
        return self.used >= self.budget
