"""WB #361 (@rosinality Async RL): async train/rollout balancing primitives.

Async RL pipelines interleave trainer steps with rollout-worker batches.
When the trainer is the bottleneck (more train steps than rollout batches
over a window, C/B > 1), the recommended default is sample-level GRPO:
each sample carries its own advantage instead of waiting for a full group
to finish.  This module provides the profiler that measures the balance,
the granularity selector that encodes the default, a collapse watchdog for
the early baseline window, and a replay buffer whose queue persists.

Components
----------
StepBalanceProfiler
    Counts ``train`` and ``rollout`` events and reports the C/B ratio.
select_granularity
    ``"sample-level"`` when C/B > 1 (trainer-bound), else group-level.
CollapseWatchdog
    Between global steps 11 and 30 the logprob mismatch against a
    reference baseline is the canary: three consecutive steps whose
    baseline-normalized mismatch falls under the floor mean the policy
    has stopped tracking the reference - a collapse.  Fires once.
ReplayBuffer
    Bounded FIFO of rollout entries whose queue persists to disk and
    restores in order.
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Any

SAMPLE_LEVEL = "sample-level"
GROUP_LEVEL = "group-level"

WATCHDOG_FIRST_STEP = 11
WATCHDOG_LAST_STEP = 30
DEFAULT_COLLAPSE_FLOOR = 0.05


class StepBalanceProfiler:
    """Count train vs rollout steps over a window and report C/B."""

    def __init__(self) -> None:
        self.train_steps = 0
        self.rollout_steps = 0

    def record(self, event: str) -> None:
        if event == "train":
            self.train_steps += 1
        elif event == "rollout":
            self.rollout_steps += 1
        else:
            raise ValueError(f"unknown event {event!r}: expected 'train' or 'rollout'")

    @property
    def ratio(self) -> float | None:
        """C/B as a float, or None while no rollout batch has landed."""
        if self.rollout_steps == 0:
            return None
        return self.train_steps / self.rollout_steps

    def granularity(self) -> str:
        """GRPO advantage granularity the async pipeline should use."""
        ratio = self.ratio
        if ratio is None:
            # No rollout evidence yet: stay with the synchronous default.
            return GROUP_LEVEL
        return select_granularity(ratio)


def select_granularity(ratio: float) -> str:
    """Sample-level GRPO is the default once the trainer is the bottleneck."""
    if ratio > 1:
        return SAMPLE_LEVEL
    return GROUP_LEVEL


class CollapseWatchdog:
    """Watch baseline-normalized logprob mismatch for early-window collapse.

    ``observe`` receives the global optimizer step, the raw logprob
    mismatch of the policy against the reference model, and the mismatch
    baseline measured before the window.  Only steps in
    ``[WATCHDOG_FIRST_STEP, WATCHDOG_LAST_STEP]`` count toward the
    trailing three-step streak; a collapse fires once and latches.
    """

    def __init__(self, collapse_floor: float = DEFAULT_COLLAPSE_FLOOR) -> None:
        self.collapse_floor = collapse_floor
        self.streak: list[tuple[int, float]] = []
        self.alert: dict[str, Any] | None = None

    def normalized(self, mismatch: float, baseline: float) -> float:
        if not math.isfinite(mismatch) or not math.isfinite(baseline):
            raise ValueError(f"mismatch and baseline must be finite, got {mismatch!r} / {baseline!r}")
        if baseline <= 0:
            raise ValueError(f"baseline must be positive, got {baseline!r}")
        return mismatch / baseline

    def observe(self, step: int, mismatch: float, baseline: float) -> dict[str, Any] | None:
        if self.alert is not None:
            return None
        if not (WATCHDOG_FIRST_STEP <= step <= WATCHDOG_LAST_STEP):
            # Outside the canary window the streak does not carry.
            self.streak.clear()
            return None
        if self.streak and step <= self.streak[-1][0]:
            # Async workers can re-emit a step or report out of order; only an
            # advancing step is a new observation of the "consecutive" streak.
            return None
        value = self.normalized(mismatch, baseline)
        if value < self.collapse_floor:
            self.streak.append((step, value))
        else:
            self.streak.clear()
        if len(self.streak) >= 3:
            self.alert = {
                "kind": "logprob-mismatch-collapse",
                "steps": [s for s, _ in self.streak[-3:]],
                "values": [v for _, v in self.streak[-3:]],
                "floor": self.collapse_floor,
            }
            return self.alert
        return None


class ReplayBuffer:
    """Bounded FIFO of rollout entries with disk persistence."""

    VERSION = 1

    def __init__(self, capacity: int = 1024) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity!r}")
        self.capacity = capacity
        self.entries: deque[dict[str, Any]] = deque(maxlen=capacity)

    def push(self, entry: dict[str, Any]) -> None:
        self.entries.append(entry)

    def __len__(self) -> int:
        return len(self.entries)

    def save(self, path: str | Path) -> None:
        payload = {"version": self.VERSION, "entries": list(self.entries)}
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, capacity: int | None = None) -> ReplayBuffer:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("version") != cls.VERSION:
            raise ValueError(f"unsupported replay payload version {raw.get('version')!r}")
        entries = raw["entries"]
        cap = capacity if capacity is not None else max(len(entries), 1)
        buf = cls(capacity=cap)
        for entry in entries:
            buf.push(entry)
        return buf
