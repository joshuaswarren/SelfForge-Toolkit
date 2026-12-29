#!/usr/bin/env python3
"""ArtRL trace-guided task rewriter & decoupled RSI-Audit verifier for OptBench.

ArtRL (arXiv:2612.21970) rewrites a training task whenever its rollout
group is all-pass or all-fail, so every task stays at the frontier of the
policy's ability. PROF-GRPO (arXiv:2612.22800) measured up to 70% of
fixed-task RLVR groups in that zero-variance state (our own OptBench-v4
Gen-3.4 eval sits at 73.3% zero-variance groups).

This module implements ArtRL's safeguards plus RSI-Audit
(arXiv:2612.22670) and Sage Evolve (arXiv:2612.24800) held-out isolation
for OptBench kernel tasks:

  * trace-grounded operators — a harder edit withdraws support first,
    then raises the target speedup toward the best passing trace; an
    easier edit lowers the target to the best correct-but-slow trace,
    or, when no trace was correct, adds support naming the dominant
    failure obstacle (banned call, crash, wrong values). Support points
    at the obstacle and never leaks code;
  * two-level task memory — lineage memory sizes each step from how
    this task answered earlier edits (overshoot halves the step,
    undershoot doubles it up to 1.0); peer memory pools correct
    solutions per task for alternative-solution unfair-test checks;
  * blind decoupled verification (RSI-Audit) — the verifier sees only
    the task's public view (task_id, family, target, support) and a
    candidate source, never rewriter traces, reference choice or memory.
    A revision enters training only if:
      (1) its reference solution passes the revised task,
      (2) an empty/stub solution fails (non-vacuous verifier),
      (3) every alternative valid peer solution meeting the target still
          passes — rejecting one flags an unfair test (RSI-Audit),
      (4) every recorded incorrect solution still fails,
      (5) support hints contain zero leaked implementation code, and
      (6) the verifier does not raise UnfairTask (e.g. nondeterministic
          reference);
  * black-box held-out isolation — task IDs in `held_out_ids` are never
    mutated, keeping the held-out eval slice strictly decoupled.

The verifier is any callable `verify(public_view, source) -> Grade`. Use
`RecordedVerifier` for logged OptBench results (offline) or wrap
`speedup_coverage_reward.grade_programs` for live online RL.
"""
from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from speedup_coverage_reward import (
    Grade,
    UnfairTask,
    finish,
    score_recorded_row,
)

EMPTY_SOLUTION = "def forward(*inputs):\n    raise NotImplementedError\n"
MIN_TARGET = 1.0      # never ask for "slower than the reference"
SATURATION = 1.05     # best trace within 5% of target: no harder edit

_CODE_LEAK_RE = re.compile(
    r"(?:^\s*def\s+\w+\s*\(|\breturn\s+|```|@triton\.jit|\bimport\s+torch\b)",
    re.MULTILINE,
)


@dataclass
class OptTask:
    task_id: str
    family: str
    target: float = 1.5
    support: list = field(default_factory=list)
    version: int = 0

    def public_view(self) -> dict:
        """All the blind verifier is permitted to see."""
        return {"task_id": self.task_id, "family": self.family,
                "target": self.target, "support": list(self.support)}


@dataclass
class Rollout:
    source: str
    grade: Grade


def group_signal(rollouts: list[Rollout], target: float) -> str:
    if not rollouts:
        return "all_fail"
    passed = [r.grade.passes(target) for r in rollouts]
    if all(passed):
        return "all_pass"
    if not any(passed):
        return "all_fail"
    return "mixed"


def failure_class(g: Grade) -> str:
    if g.correct:
        return "slow"
    r = g.reason.lower()
    if "banned" in r:
        return "banned"
    if "mismatch" in r or "!= golden" in r or "non-tensor" in r or "ulp" in r:
        return "wrong_values"
    return "crash"


def support_hint(family: str, cls: str, reasons: list[str]) -> str:
    """Targeted guidance from failing traces: names the obstacle the
    attempts hit, leaves the implementation to the policy."""
    top = Counter(r.split("\n")[0][:160] for r in reasons).most_common(1)
    seen = top[0][0] if top else ""
    if cls == "slow":
        return (f"Correct attempts ran slower than the reference ({seen}). "
                f"Timing covers the whole call, including allocations and transfers.")
    if cls == "banned":
        return (f"The verifier rejects library delegation (attempts hit: "
                f"{seen}). Build {family} from elementwise tensor ops.")
    if cls == "wrong_values":
        return (f"Attempts returned wrong values ({seen}). Hidden inputs "
                f"include extreme, sparse, and unaligned cases; output must "
                f"match reference on all of them.")
    return (f"Attempts crashed before producing output ({seen}). Check "
            f"argument types, devices, and shapes.")


def support_has_code_leak(support: list[str]) -> str | None:
    """Detect solution code leaked into task support hints."""
    for h in support:
        if _CODE_LEAK_RE.search(h):
            return f"support hint leaks code: {h[:80]!r}"
    return None


class TaskMemory:
    """Lineage memory per task id; peer memory of verified correct solutions."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.lineage: dict[str, list] = {}
        self.peers: dict[str, list] = {}
        if path and Path(path).exists():
            d = json.loads(Path(path).read_text())
            self.lineage, self.peers = d["lineage"], d["peers"]

    def save(self) -> None:
        if self.path:
            Path(self.path).write_text(json.dumps(
                {"lineage": self.lineage, "peers": self.peers}, indent=1))

    def observe(self, task: OptTask, rollouts: list[Rollout]) -> str:
        """Record a group: pool its correct solutions, close the last
        edit's outcome, return the group signal."""
        pool = self.peers.setdefault(task.task_id, [])
        known = {p["source"] for p in pool}
        for r in rollouts:
            if r.grade.correct and r.grade.speedup is not None \
                    and not isinstance(r.grade.speedup, bool) \
                    and isinstance(r.grade.speedup, (int, float)) \
                    and math.isfinite(r.grade.speedup) \
                    and r.grade.speedup > 0 \
                    and r.source not in known:
                pool.append({"source": r.source, "speedup": r.grade.speedup})
                known.add(r.source)
        sig = group_signal(rollouts, task.target)
        hist = self.lineage.get(task.task_id)
        if hist and hist[-1].get("outcome") is None:
            hist[-1]["outcome"] = sig
        return sig

    def step(self, task_id: str) -> float:
        """Geometric step exponent for target adjustments.

        Starts at 1/2; halves after each overshoot (edit flipped the
        group to the opposite extreme), doubles (capped at 1.0) after an
        undershoot (same extreme again).
        """
        s = 0.5
        for e in self.lineage.get(task_id, []):
            out = e.get("outcome")
            flipped = {"harder": "all_fail", "easier": "all_pass"}
            stuck = {"harder": "all_pass", "easier": "all_fail"}
            if out == flipped[e["direction"]]:
                s /= 2
            elif out == stuck[e["direction"]]:
                s = min(1.0, s * 2)
        return s

    def record_edit(self, before: OptTask, after: OptTask, direction: str,
                    op: str) -> None:
        self.lineage.setdefault(before.task_id, []).append({
            "version": after.version, "direction": direction, "op": op,
            "target_before": before.target, "target_after": after.target,
            "support_after": list(after.support), "outcome": None})

    def alternatives(self, task_id: str) -> list[dict]:
        return list(self.peers.get(task_id, []))


@dataclass
class Revision:
    task: OptTask
    direction: str
    op: str
    reference: str       # private to rewriter/audit; never in public_view


def floor4(x: float) -> float:
    """True floor to 4 decimals: guarantees floor4(x) <= x so the reference
    trace never lands strictly below the revised target due to float rounding."""
    if not math.isfinite(x) or not math.isfinite(x * 1e4):
        raise ValueError(f"floor4 cannot represent {x!r}")
    return math.floor(x * 1e4) / 1e4


def propose(task: OptTask, rollouts: list[Rollout],
            memory: TaskMemory) -> Revision | None:
    """Trace-grounded revision for an all-pass or all-fail group."""
    if not rollouts:
        return None
    sig = group_signal(rollouts, task.target)
    if sig == "mixed":
        return None
    direction = "harder" if sig == "all_pass" else "easier"
    scale = memory.step(task.task_id)
    correct = sorted(
        (r for r in rollouts
         if r.grade.correct and r.grade.speedup is not None
         and not isinstance(r.grade.speedup, bool)
         and isinstance(r.grade.speedup, (int, float))
         and math.isfinite(r.grade.speedup) and r.grade.speedup > 0),
        key=lambda r: r.grade.speedup, reverse=True,
    )

    def revised(**kw) -> OptTask:
        d = asdict(task)
        d.update(kw, version=task.version + 1)
        return OptTask(**d)

    if direction == "harder":
        if not correct:
            return None
        best = correct[0]
        if task.support:   # learned with help: withdraw support first
            return Revision(revised(support=task.support[:-1]), direction,
                            "withdraw_support", best.source)
        worst = correct[-1].grade.speedup
        if best.grade.speedup < worst * SATURATION:
            return None     # every trace runs alike: no non-trivial split
        # Anchor on the group's own spread so the bar splits it: slowest
        # fails, fastest (the reference) passes. A geometric step can still
        # overshoot past what floor4 can represent — decline instead.
        new_target = worst * (best.grade.speedup / worst) ** scale
        if not math.isfinite(new_target * 1e4) or new_target <= task.target:
            return None     # unrepresentable or no-op move
        new_target = floor4(new_target)
        return Revision(revised(target=new_target), direction,
                        "raise_target", best.source)

    # direction == "easier"
    if correct and correct[0].grade.speedup >= MIN_TARGET \
            and math.isfinite(correct[0].grade.speedup * 1e4):
        best = correct[0]   # correct but slow: lower bar to best trace
        new_target = floor4(best.grade.speedup)
        if new_target >= task.target:
            return None     # never raise target on an easier edit
        return Revision(revised(target=new_target), direction,
                        "lower_target", best.source)

    known = sorted(
        (p for p in memory.alternatives(task.task_id)
         if isinstance(p, dict)
         and isinstance(p.get("speedup"), (int, float))
         and not isinstance(p["speedup"], bool)
         and math.isfinite(p["speedup"])),
        key=lambda p: p["speedup"], reverse=True)
    passing = [p for p in known if p["speedup"] >= task.target]
    if not passing:
        return None         # no valid solution on record: cannot audit
    graded = [r.grade for r in rollouts]
    cls = Counter(failure_class(g) for g in graded).most_common(1)[0][0]
    hint = support_hint(task.family, cls,
                        [g.reason for g in graded if failure_class(g) == cls])
    if hint in task.support:
        return None         # repeating the same hint will not move the group
    return Revision(revised(support=[*task.support, hint]), direction,
                    f"add_support:{cls}", passing[0]["source"])


@dataclass
class Audit:
    ok: bool
    problems: list[str] = field(default_factory=list)


def audit(rev: Revision, verify, alternatives: list[dict],
          broken: list[str]) -> Audit:
    """Blind decoupled RSI-Audit checks.

    `verify` receives only `rev.task.public_view()` and candidate source
    code — never the rewriter's traces, reference identity, or memory.
    """
    view = rev.task.public_view()
    probs: list[str] = []

    leak = support_has_code_leak(rev.task.support)
    if leak:
        probs.append(leak)

    try:
        if not verify(view, rev.reference).passes(view["target"]):
            probs.append("reference solution fails the revised task")
        if verify(view, EMPTY_SOLUTION).correct:
            probs.append("an empty solution passes: vacuous verifier")
        for alt in alternatives:
            if alt["speedup"] >= view["target"] and \
                    not verify(view, alt["source"]).passes(view["target"]):
                probs.append(f"unfair test: rejects a valid solution "
                             f"({alt['speedup']:.3g}x)")
        for src in broken:
            if verify(view, src).correct:
                probs.append("a known-incorrect solution passes")
    except UnfairTask as exc:
        probs.append(f"unfair task verifier error: {exc}")

    return Audit(not probs, probs)


class RecordedVerifier:
    """Offline verifier over logged grades keyed by (task_id, source)
    (or plain source for single-task unit tests).

    Unknown sources fail closed. Reads nothing outside the public view.
    """

    def __init__(self, graded: dict):
        self.graded = graded

    def __call__(self, view: dict, source: str) -> Grade:
        tid = view.get("task_id")
        if (tid, source) in self.graded:
            return self.graded[(tid, source)]
        return self.graded.get(source, Grade(False, "not graded"))


def rewrite(task: OptTask, rollouts: list[Rollout], memory: TaskMemory,
            verify,
            held_out_ids: Iterable[str] = ()
            ) -> tuple[OptTask, Revision | None, Audit | None]:
    """One ArtRL step: observe the group, revise if zero-variance and
    not in the frozen held-out slice, audit blindly, and return the
    next training task."""
    if task.task_id in set(held_out_ids):
        return task, None, None
    memory.observe(task, rollouts)
    rev = propose(task, rollouts, memory)
    if rev is None:
        return task, None, None
    broken = [r.source for r in rollouts if not r.grade.correct]
    verdict = audit(rev, verify, memory.alternatives(task.task_id), broken)
    if not verdict.ok:
        return task, rev, verdict
    memory.record_edit(task, rev.task, rev.direction, rev.op)
    return rev.task, rev, verdict


def route_zero_variance_groups(
    tasks: list[OptTask],
    rollouts_by_task: dict[str, list[Rollout]],
    rewards_matrix,
    memory: TaskMemory,
    verify,
    held_out_ids: Iterable[str] = (),
    eps: float = 1e-6,
) -> tuple[object, object, list[tuple[OptTask, Revision | None, Audit | None]]]:
    """Bridge `delight.group_advantages` directly to ArtRL task rewriting.

    Computes GRPO advantages and the zero-variance mask `flat` over
    `rewards_matrix` (shape `[len(tasks), group_size]`). Groups where
    `flat[i]` is True carry zero gradient under both PG and DPG and are
    routed straight to `rewrite()` (respecting `held_out_ids`).
    """
    from delight import group_advantages

    adv, flat = group_advantages(rewards_matrix, eps=eps)
    held = set(held_out_ids)
    outcomes = []
    for idx, task in enumerate(tasks):
        rs = rollouts_by_task.get(task.task_id, [])
        if bool(flat[idx].item()):
            outcomes.append(rewrite(task, rs, memory, verify, held))
        else:
            memory.observe(task, rs)
            outcomes.append((task, None, None))
    return adv, flat, outcomes


def signal_share(groups: dict[str, list[Rollout]], target_of) -> dict:
    """Share of groups by signal: the PROF-GRPO zero-variance diagnostic."""
    c = Counter(group_signal(rs, target_of(t)) for t, rs in groups.items())
    n = sum(c.values()) or 1
    return {
        "all_pass": c["all_pass"] / n,
        "all_fail": c["all_fail"] / n,
        "mixed": c["mixed"] / n,
        "zero_variance": (c["all_pass"] + c["all_fail"]) / n,
    }


def aggregate(grades: list[Grade]) -> Grade:
    """Several grades of one source (Dragstrip §3.4): valid only if every
    grade is correct; speedup is the median across grades."""
    wrong = [g for g in grades if not g.correct]
    if wrong:
        return wrong[0]
    return finish(True, [statistics.median(g.speedup for g in grades)],
                  grades[0].reason)


def recorded_groups(rows: list[dict], key=lambda r: r["task_id"]) -> dict:
    """OptBench eval rows -> {task_id: [Rollout]}.

    Aggregates repeated measurements of the same (task_id, source) pair so
    re-measurement variance on the same task stays consistent, without ever
    contaminating grades across different tasks that happen to emit identical
    generic source code.
    """
    by_task_src: dict[tuple[str, str], list[Grade]] = {}
    for r in rows:
        if r.get("source"):
            by_task_src.setdefault((key(r), r["source"]), []).append(
                score_recorded_row(r))
    agg = {k: aggregate(g) for k, g in by_task_src.items()}
    groups: dict[str, list[Rollout]] = {}
    for r in rows:
        if r.get("source"):
            tid = key(r)
            groups.setdefault(tid, []).append(
                Rollout(r["source"], agg[(tid, r["source"])]))
    return groups


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        description="ArtRL trace-guided pass over recorded OptBench groups")
    ap.add_argument("jsonl", nargs="+", type=Path)
    ap.add_argument("--target", type=float, default=1.5)
    ap.add_argument("--memory", type=Path)
    ap.add_argument("--held-out-ids", type=Path,
                    help="newline-delimited frozen held-out task IDs to skip")
    a = ap.parse_args(argv)
    rows = [json.loads(x) for f in a.jsonl
            for x in f.read_text().splitlines() if x.strip()]
    held_out = (set(a.held_out_ids.read_text().splitlines())
                if a.held_out_ids else set())
    groups = recorded_groups(rows)
    graded = {(tid, r.source): r.grade
              for tid, rs in groups.items() for r in rs}
    verify = RecordedVerifier(graded)
    memory = TaskMemory(a.memory)
    fam = {r["task_id"]: r["family"] for r in rows}
    before = signal_share(groups, lambda _t: a.target)
    out = []
    targets_after = {tid: a.target for tid in groups}
    for tid, rs in sorted(groups.items()):
        task = OptTask(tid, fam[tid], a.target)
        new, rev, ver = rewrite(task, rs, memory, verify, held_out)
        if rev is not None:
            if ver.ok:
                targets_after[tid] = new.target
            out.append({"task_id": tid, "op": rev.op,
                        "target_before": task.target,
                        "target_after": new.target if ver.ok else task.target,
                        "accepted": ver.ok, "problems": ver.problems,
                        # recorded traces re-judged at the new target;
                        # support edits need fresh rollouts to show effect
                        "recorded_signal_after": group_signal(
                            rs, rev.task.target) if ver.ok else None})
    after = signal_share(groups, lambda t: targets_after[t])
    memory.save()
    print(json.dumps({
        "signal_share_before": before,
        "signal_share_after_recorded": after,
        "revisions_accepted": sum(1 for r in out if r["accepted"]),
        "revisions_rejected": sum(1 for r in out if not r["accepted"]),
        "revisions": out,
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
