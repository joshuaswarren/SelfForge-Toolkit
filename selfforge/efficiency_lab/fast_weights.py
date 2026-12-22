"""Surprise-gated nightly fast-weight consolidation (arm c) with a holdout guard.

Each night the fast LoRA is trained on one chunk of the budget with a high
learning rate. It is folded into the slow store only if two gates pass:

  surprise gate   the fast weights must have lowered the NLL on the chunk's
                  probe set by more than ``surprise_gain`` nats - a model that
                  was not surprised by the chunk has nothing to consolidate;
  holdout guard   after folding, the consolidated student is scored on the
                  unseen holdouts (OptBench-v5h + OptBench-Apple held-out in a
                  real run; any ``{name: score}`` evaluators in simulation).
                  If any holdout score dropped below its pre-night value the
                  night is rolled back to the pre-night snapshot.

Either gate failing restores the pre-night weights, so a consolidation can
never leave the student worse on a holdout than the night found it.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field


@dataclass
class NightReport:
    night: int
    chunk: int
    probe_nll_before: float
    probe_nll_after: float
    gain: float
    surprised: bool
    consolidated: bool = False
    rolled_back: bool = False
    holdout_before: dict[str, float] = field(default_factory=dict)
    holdout_after: dict[str, float] = field(default_factory=dict)
    retention_before: dict[str, float] = field(default_factory=dict)
    retention_after: dict[str, float] = field(default_factory=dict)
    regressions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class HoldoutGuard:
    """Scores a student on every holdout; ``ok`` refuses any regression beyond tolerance.

    ``evaluators`` is either ``{holdout: fn(student) -> score}`` or one callable
    ``fn(student) -> {holdout: score}`` (the runner's combined evaluator); every
    named score is checked, so a gain on one holdout cannot pay for a loss on another."""

    def __init__(self, evaluators: Mapping[str, Callable[[object], float]] | Callable[[object], Mapping[str, float]],
                 tolerance: float = 0.0):
        self._combined = callable(evaluators)
        if self._combined:
            self.evaluators = {"__combined__": evaluators}
        else:
            self.evaluators = dict(evaluators)  # type: ignore[call-overload]
            if not self.evaluators:
                raise ValueError("the holdout guard needs at least one evaluator")
        self.tolerance = float(tolerance)

    def scores(self, student) -> dict[str, float]:
        if self._combined:
            out = {str(k): float(v) for k, v in dict(self.evaluators["__combined__"](student)).items()}
            if not out:
                raise ValueError("the holdout evaluator returned no scores")
            return out
        return {name: float(fn(student)) for name, fn in self.evaluators.items()}

    def regressions(self, before: Mapping[str, float], after: Mapping[str, float]) -> list[str]:
        """Holdouts whose score dropped beyond tolerance.

        A score that vanished, or is not finite on either side, is a regression: ``nan < x`` is
        always False, so an unmeasurable holdout would otherwise read as "nothing regressed"."""
        dropped = []
        for name in set(before) | set(after):
            was, now = before.get(name, 0.0), after.get(name, float("-inf"))
            if not (math.isfinite(was) and math.isfinite(now)) or now < was - self.tolerance:
                dropped.append(name)
        return sorted(dropped)

    def ok(self, before: Mapping[str, float], after: Mapping[str, float]) -> bool:
        return not self.regressions(before, after)


class NightlyConsolidator:
    """Runs one ``night()`` per chunk; the student supplies the fast/slow stores."""

    def __init__(self, student, guard: HoldoutGuard, *, surprise_gain: float = 0.02,
                 truncate_rank: int | None = None,
                 retention: "Post128KRetentionGate | None" = None):
        self.student, self.guard = student, guard
        self.surprise_gain = float(surprise_gain)
        self.truncate_rank = truncate_rank
        self.retention = retention
        self.nights: list[NightReport] = []

    def night(self, index: int, chunk_size: int,
              train_chunk: Callable[[object], None], probe_nll: Callable[[object], float]) -> NightReport:
        student = self.student
        hold_before = self.guard.scores(student)                 # pre-night holdout scores
        ret_before = self.retention.scores(student) if self.retention else {}
        nll_before = float(probe_nll(student))
        snap = student.snapshot()
        train_chunk(student)                                     # fast (+ base) update on the chunk
        nll_after = float(probe_nll(student))
        gain = nll_before - nll_after
        report = NightReport(index, chunk_size, nll_before, nll_after, gain, surprised=gain > self.surprise_gain,
                             holdout_before=hold_before)
        if not report.surprised:
            student.restore(snap)                                # nothing worth keeping
            self.nights.append(report)
            return report
        student.consolidate(self.truncate_rank)
        hold_after = self.guard.scores(student)
        report.holdout_after = hold_after
        report.regressions = self.guard.regressions(hold_before, hold_after)
        if self.retention:
            ret_after = self.retention.scores(student)
            report.retention_before, report.retention_after = ret_before, ret_after
            report.regressions += [
                f"post128k:{n}" for n in self.retention.regressions(ret_before, ret_after)
            ]
        if report.regressions:
            student.restore(snap)
            report.rolled_back = True
        else:
            report.consolidated = True
        self.nights.append(report)
        return report


# ---------------------------------------------------------------------------
# WB #273 (KAIST TTT): strict 3-way On/Off/Baseline verdict + post-128K gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ThreeWayVerdict:
    """Strict 3-arm TTT evaluation verdict: on / off / baseline.

    ``passed`` requires the TTT-on arm to clear BOTH comparators — the
    fast-weights-off arm (so consolidation, not the eval harness, produced
    the gain) and the pre-night baseline (so the night actually helped).
    Every arm score must be finite; a missing or NaN arm fails closed.
    """

    on: float
    off: float
    baseline: float
    passed: bool
    reason: str


def three_way_verdict(on: float, off: float, baseline: float, *,
                      min_gain: float = 0.0, tolerance: float = 0.0) -> ThreeWayVerdict:
    """Compare the three arms: on >= off - tol AND on >= baseline + min_gain."""
    vals = {"on": float(on), "off": float(off), "baseline": float(baseline)}
    for name, v in vals.items():
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError(f"three-way arm {name!r} is not a finite score: {v}")
    if tolerance < 0.0 or min_gain < 0.0:
        raise ValueError("tolerance and min_gain must be >= 0")
    if vals["on"] < vals["off"] - tolerance:
        return ThreeWayVerdict(vals["on"], vals["off"], vals["baseline"], False,
                               "on arm regressed vs off arm")
    if vals["on"] < vals["baseline"] + min_gain:
        return ThreeWayVerdict(vals["on"], vals["off"], vals["baseline"], False,
                               "on arm failed to beat baseline by min_gain")
    return ThreeWayVerdict(vals["on"], vals["off"], vals["baseline"], True, "ok")


class Post128KRetentionGate(HoldoutGuard):
    """Long-context retention guard: evaluators score AFTER a 128K prefix.

    Same contract as ``HoldoutGuard`` — every named evaluator is checked
    and any drop beyond tolerance is a regression — but its evaluators are
    understood to probe post-128K-token retention specifically, so a night
    cannot trade long-context recall for short-probe NLL gains.
    """

    def __init__(self, evaluators, tolerance: float = 0.0,
                 prefix_tokens: int = 128_000):
        super().__init__(evaluators, tolerance)
        if prefix_tokens < 1:
            raise ValueError("prefix_tokens must be >= 1")
        self.prefix_tokens = int(prefix_tokens)
