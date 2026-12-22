#!/usr/bin/env python3
"""Marginal-NLL halting head + DeepSWE anti-over-looping check (WB #260).

Two small guards for long agent/decode loops:

* ``MarginalNLLHalter`` halts when the model's per-token CE stops paying
  for another step. The signal is the *NLL gain* ``prev_ce - ce`` in nats,
  averaged over the response tokens added this step — when it stays below
  ``gain_threshold`` (default 0.02 nats) for ``patience`` consecutive
  checks, the loop stops.

  The head measures the *actual* CE of the next-token prediction, NOT a
  hidden-state delta. That is the 0xMagnus delta trap: hidden deltas
  contract geometrically (each recurrent step damps the last) and can sit
  under any delta threshold while the head's distribution is still
  moving — delta-based halting fires early and often. CE gain is the
  observable the loop actually optimizes, so it is the only honest stop
  signal here.

* ``OverLoopGuard`` is the DeepSWE-style check: the loop is over-looping
  when the same state key recurs. A single repeat is a coincidence; a key
  seen ``cycle_repeat`` times means the trajectory is a closed orbit and
  no amount of additional steps will leave it. Halts with ``over_loop``.

Both are pure state machines — no torch, no model access; the caller
feeds per-step scalars/keys and reads ``HaltDecision``s, so the gate is
unit-testable and ~10 KB.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass

SCHEMA = "marginal-nll-halting/1"

DEFAULT_GAIN_THRESHOLD = 0.02  # nats of CE gain below which a step "costs" nothing
DEFAULT_PATIENCE = 2           # consecutive sub-threshold checks before halting
DEFAULT_MAX_STEPS = 4096       # hard cap — a halt is always emitted
DEFAULT_CYCLE_REPEAT = 2       # a key seen this many extra times is a confirmed orbit
RECENT_KEYS = 64               # sliding window for state-key dedup


@dataclass(frozen=True)
class HaltDecision:
    halt: bool
    reason: str = ""           # marginal_gain | over_loop | max_steps | ""
    gain: float | None = None  # last measured NLL gain, nats
    steps: int = 0


class MarginalNLLHalter:
    """Stop a decode/agent loop when marginal CE gain falls under threshold."""

    def __init__(self, *, gain_threshold: float = DEFAULT_GAIN_THRESHOLD,
                 patience: int = DEFAULT_PATIENCE,
                 max_steps: int = DEFAULT_MAX_STEPS) -> None:
        if not (0.0 < gain_threshold < 1.0):
            raise ValueError(
                f"gain_threshold must lie in (0, 1) nats, got {gain_threshold}")
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.gain_threshold = float(gain_threshold)
        self.patience = int(patience)
        self.max_steps = int(max_steps)
        self._prev_ce: float | None = None
        self._below = 0
        self._steps = 0

    def step(self, ce_nats: float) -> HaltDecision:
        """Feed the mean CE (nats/token) of the tokens added this step."""
        ce = float(ce_nats)
        if not math.isfinite(ce) or ce < 0.0:
            raise ValueError(f"ce_nats must be a finite non-negative float, got {ce_nats}")
        self._steps += 1
        if self._steps >= self.max_steps:
            return HaltDecision(True, "max_steps", None, self._steps)
        if self._prev_ce is None:
            self._prev_ce = ce
            return HaltDecision(False, "", None, self._steps)
        gain = self._prev_ce - ce
        self._prev_ce = ce
        if gain < self.gain_threshold:
            self._below += 1
            if self._below >= self.patience:
                return HaltDecision(True, "marginal_gain", gain, self._steps)
        else:
            self._below = 0
        return HaltDecision(False, "", gain, self._steps)


class OverLoopGuard:
    """DeepSWE anti-over-looping: halt when a state key starts repeating."""

    def __init__(self, *, cycle_repeat: int = DEFAULT_CYCLE_REPEAT,
                 window: int = RECENT_KEYS,
                 max_steps: int = DEFAULT_MAX_STEPS) -> None:
        if cycle_repeat < 1:
            raise ValueError(f"cycle_repeat must be >= 1, got {cycle_repeat}")
        if window < 2:
            raise ValueError(f"window must be >= 2, got {window}")
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.cycle_repeat = int(cycle_repeat)
        self.window = int(window)
        self.max_steps = int(max_steps)
        self._seen: dict[object, int] = {}
        self._order: list[object] = []
        self._steps = 0

    def step(self, state_key) -> HaltDecision:
        """Feed a hashable key for the loop state (hidden hash, action tuple…)."""
        try:
            hash(state_key)
        except TypeError as e:
            raise ValueError("state_key must be hashable") from e
        self._steps += 1
        if self._steps >= self.max_steps:
            return HaltDecision(True, "max_steps", None, self._steps)
        count = self._seen.get(state_key, 0) + 1
        self._seen[state_key] = count
        self._order.append(state_key)
        if len(self._order) > self.window:
            old = self._order.pop(0)
            self._seen[old] -= 1
            if self._seen[old] == 0:
                del self._seen[old]
        # Count after eviction: the key just pushed out may have been this same key.
        if self._seen[state_key] > self.cycle_repeat:
            return HaltDecision(True, "over_loop", None, self._steps)
        return HaltDecision(False, "", None, self._steps)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--demo", action="store_true",
                    help="run a synthetic converging CE trace through the halter")
    args = ap.parse_args()
    if not args.demo:
        print(json.dumps({"schema": SCHEMA,
                          "gain_threshold": DEFAULT_GAIN_THRESHOLD,
                          "patience": DEFAULT_PATIENCE,
                          "cycle_repeat": DEFAULT_CYCLE_REPEAT}, indent=2))
        return 0
    halter = MarginalNLLHalter()
    ce = 2.0
    trace = []
    for _ in range(50):
        ce *= 0.95  # gains shrink geometrically → the head should halt
        d = halter.step(ce)
        trace.append({"ce": round(ce, 4), "halt": d.halt, "reason": d.reason})
        if d.halt:
            break
    print(json.dumps({"halted_at": halter._steps, "trace_tail": trace[-4:]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
