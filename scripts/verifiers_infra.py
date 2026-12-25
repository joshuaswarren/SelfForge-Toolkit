#!/usr/bin/env python3
"""verifiers-style RL infrastructure ports for SelfForge (Workbook #166).

Clean-room implementations of three mechanisms from
PrimeIntellect-ai/verifiers (MIT license), shaped for SelfForge's
offline rollout pipeline — no verifiers dependency, no network calls:

1. ``AgenticJudge`` — rubric-driven judge for multi-turn agent trajectories.
   A pluggable ``judge_fn`` (any callable taking a prompt string and
   returning a verdict dict/JSON text) scores a trajectory against
   weighted criteria, including its tool-call steps, not just the final
   answer. ``build_rubric_prompt`` and ``parse_verdict`` keep the prompt
   contract explicit and the parsing tolerant.

2. ``prune_defective_tasks`` / ``prune_zero_signal_groups`` — defective-task
   pruning for rollout batches: malformed prompts, duplicate prompts
   (same prompt twice in one batch double-counts its gradient), empty
   completions, judge-error rows, and zero-variance reward groups (an
   all-solved or all-failed group carries no advantage signal in GRPO —
   training on it is wasted FLOPs).

3. ``kk_pack`` — FLOP-balanced micro-batch packing via generalized
   Karmarkar-Karp differencing. Rollout items carry a per-item FLOP
   estimate (tokens x per-token cost, or an explicit ``flops`` field);
   KK packing minimizes the heaviest micro-batch so the pipeline's
   straggler stage — not the average — sets step time.

Run ``python3 verifiers_infra.py --selftest`` for a smoke check.
"""
from __future__ import annotations

import heapq
import json
import math
import re
import sys
from dataclasses import dataclass

SOURCE_REPO = "PrimeIntellect-ai/verifiers"
SOURCE_LICENSE = "MIT"

# ---------------------------------------------------------------------------
# 1. Agentic judge
# ---------------------------------------------------------------------------

@dataclass
class Criterion:
    """One scored rubric line: name, what it means, relative weight."""
    name: str
    description: str
    weight: float = 1.0

    def __post_init__(self) -> None:
        if (not isinstance(self.weight, (int, float)) or isinstance(self.weight, bool)
                or not math.isfinite(self.weight) or self.weight < 0):
            raise ValueError(
                f"criterion {self.name!r} weight must be a finite non-negative number, "
                f"got {self.weight!r}")


@dataclass
class JudgeVerdict:
    """Per-criterion scores (0..1), weighted aggregate, judge's rationale."""
    scores: dict[str, float]
    aggregate: float
    rationale: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def _trajectory_text(trajectory: dict) -> str:
    """Flatten a multi-turn trajectory (incl. tool calls) for the judge."""
    lines = []
    for m in trajectory.get("messages", []):
        role = m.get("role", "?")
        content = m.get("content") or ""
        lines.append(f"[{role}] {content}")
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", tc)
            lines.append(f"[{role}/tool_call] {fn.get('name', '?')}"
                         f"({fn.get('arguments', '')})")
        if m.get("tool_call_id") or role == "tool":
            lines[-1] = f"[tool_result {m.get('name', '')}] {content}"
    return "\n".join(lines)


def build_rubric_prompt(criteria: list[Criterion], trajectory: dict,
                        answer: str | None = None) -> str:
    """The judge contract: rubric lines + the flattened trajectory.
    The judge must answer with a JSON object {criteria: {name: 0..1},
    rationale: str}."""
    lines = ["You are grading an agent trajectory. Score each criterion "
             "from 0.0 (absent/wrong) to 1.0 (fully satisfied).",
             "", "Criteria:"]
    for c in criteria:
        lines.append(f"- {c.name} (weight {c.weight:g}): {c.description}")
    lines += ["", f"Task: {trajectory.get('prompt', '')}"]
    if trajectory.get("reference") is not None:
        lines.append(f"Reference: {trajectory['reference']}")
    lines += ["", "Trajectory:", _trajectory_text(trajectory)]
    if answer is not None:
        lines += ["", f"Final answer: {answer}"]
    lines += ["", 'Reply with ONLY a JSON object: {"scores": {"<name>": '
                  '<0..1>, ...}, "rationale": "<one sentence>"}.']
    return "\n".join(lines)


_JSON_OBJ = re.compile(r"\{.*\}", re.S)


def parse_verdict(text, criteria: list[Criterion]) -> JudgeVerdict:
    """Tolerant verdict parsing: dict input, raw JSON text, or JSON inside
    prose. Scores are clipped to [0, 1]; a missing criterion scores 0."""
    if isinstance(text, dict):
        obj = text
    else:
        m = _JSON_OBJ.search(str(text))
        if not m:
            return JudgeVerdict({}, 0.0, error="no JSON object in judge reply")
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError as exc:
            return JudgeVerdict({}, 0.0, error=f"judge reply not JSON: {exc}")
    raw = obj.get("scores", obj.get("criteria", {}))
    if not isinstance(raw, dict):
        return JudgeVerdict({}, 0.0, error="verdict has no scores object")
    scores, num, den = {}, 0.0, 0.0
    for c in criteria:
        try:
            s = float(raw.get(c.name, 0.0))
        except (TypeError, ValueError, OverflowError):
            s = 0.0
        # min/max clipping cannot see NaN - it survives both comparisons and
        # poisons the aggregate with ok=True; score it like a missing criterion
        s = 0.0 if not math.isfinite(s) else min(max(s, 0.0), 1.0)
        scores[c.name] = s
        num += s * c.weight
        den += c.weight
    return JudgeVerdict(scores, num / den if den else 0.0,
                        str(obj.get("rationale", "")))


class AgenticJudge:
    """Rubric judge over full trajectories. ``judge_fn`` is the only
    injected dependency — a callable ``prompt -> str|dict`` so tests and
    offline scoring never need a network."""

    def __init__(self, judge_fn, criteria: list[Criterion],
                 *, max_turns: int | None = None):
        if not criteria:
            raise ValueError("judge needs at least one criterion")
        self.judge_fn = judge_fn
        self.criteria = list(criteria)
        self.max_turns = max_turns

    def score(self, trajectory: dict) -> JudgeVerdict:
        traj = dict(trajectory)
        if self.max_turns is not None:
            traj["messages"] = list(traj.get("messages", []))[: self.max_turns]
        prompt = build_rubric_prompt(self.criteria, traj,
                                     answer=traj.get("answer"))
        try:
            reply = self.judge_fn(prompt)
        except Exception as exc:
            return JudgeVerdict({}, 0.0, error=f"judge_fn raised: {exc}")
        return parse_verdict(reply, self.criteria)

    def score_batch(self, trajectories) -> list[JudgeVerdict]:
        return [self.score(t) for t in trajectories]


# ---------------------------------------------------------------------------
# 2. Defective-task pruning
# ---------------------------------------------------------------------------

def prune_defective_tasks(tasks) -> tuple[list, list[tuple[dict, str]]]:
    """Drop tasks that can never yield trainable signal:
    missing/empty/non-str prompt, or a duplicate prompt within the batch
    (the second copy double-counts its gradient contribution).
    Returns (kept, [(task, reason)])."""
    kept, pruned, seen = [], [], set()
    for t in tasks:
        if not isinstance(t, dict):
            pruned.append((t, "task is not a mapping"))
            continue
        prompt = t.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            pruned.append((t, "empty or missing prompt"))
            continue
        if prompt in seen:
            pruned.append((t, "duplicate prompt in batch"))
            continue
        seen.add(prompt)
        kept.append(t)
    return kept, pruned


def prune_zero_signal_groups(groups) -> tuple[list, list[tuple[dict, str]]]:
    """Drop rollout groups with no advantage signal (Workbook #166):
      - every reward identical  -> zero advantage for all members
      - all completions empty   -> degenerate rollout
      - any member flagged ``judge_error`` -> the group's rewards are
        untrustworthy (verifiers drops these from the train set)
    Returns (kept, [(group, reason)])."""
    kept, pruned = [], []
    for g in groups:
        raw_rewards = g.get("rewards", [])
        if not isinstance(raw_rewards, (list, tuple)):
            pruned.append((g, "rewards is not a list"))
            continue
        try:
            rewards = [float(r) for r in raw_rewards]
        except (TypeError, ValueError, OverflowError):
            pruned.append((g, "rewards are not all numeric"))
            continue
        comps = g.get("completions", [])
        if not rewards:
            pruned.append((g, "group has no rewards"))
            continue
        if g.get("judge_error"):
            pruned.append((g, "judge error — rewards untrustworthy"))
            continue
        if not all(math.isfinite(r) for r in rewards):
            # NaN is invisible to set() (nan != nan) and to every variance
            # comparison, so an all-NaN or mixed group reads as varying -
            # and inf/nan rewards propagate into GRPO advantages
            pruned.append((g, "non-finite reward — untrustworthy"))
            continue
        if comps and all(not (c or "").strip() for c in comps):
            pruned.append((g, "all completions empty"))
            continue
        if len(set(rewards)) == 1:
            pruned.append((g, f"zero reward variance (all {rewards[0]:g})"))
            continue
        kept.append(g)
    return kept, pruned


# ---------------------------------------------------------------------------
# 3. FLOP-balanced Karmarkar-Karp micro-batch packing
# ---------------------------------------------------------------------------

def item_flops(item: dict) -> float:
    """Per-item FLOP estimate: explicit ``flops`` wins, else tokens *
    ``flops_per_token`` (default 6*N for a dense model is the caller's
    job — pass flops or tokens*cost)."""
    if "flops" in item:
        return float(item["flops"])
    tokens = float(item.get("tokens", item.get("seq_len", 0)))
    return tokens * float(item.get("flops_per_token", 1.0))


def kk_pack(items, k: int, *, weight: str | None = None) -> list[list[int]]:
    """Partition item indices into ``k`` micro-batches minimizing the
    heaviest batch's total weight — generalized Karmarkar-Karp
    differencing:

      * each item starts as a one-bin partition ([item], [], ..., []);
      * the two partitions with the largest spread (max-min bin) are
        repeatedly merged by combining one's heaviest bin with the
        other's lightest (desc sorted bins zip asc sorted bins);
      * the last partition standing is near-optimal makespan for the
        sizes seen in rollout packing.

    ``weight``: item field name to balance (default: item_flops(item)).
    Returns a list of ``k`` index lists (some may be empty if k > items).
    """
    items = list(items)
    if k <= 0:
        raise ValueError("k must be >= 1")
    if not items:
        return [[] for _ in range(k)]

    def w(it):
        return float(it[weight]) if weight else item_flops(it)

    # heap entries: (-spread, tiebreak, bins, sums); bins = tuple of lists
    heap, tie = [], 0
    for i, it in enumerate(items):
        sums = [0.0] * k
        sums[0] = w(it)
        bins = tuple([tuple([i])] + [tuple() for _ in range(k - 1)])
        heapq.heappush(heap, (-sums[0], tie, bins, tuple(sums)))
        tie += 1
    while len(heap) > 1:
        _s1, _t1, bins_a, sums_a = heapq.heappop(heap)
        _s2, _t2, bins_b, sums_b = heapq.heappop(heap)
        # differencing merge: A's heaviest bin absorbs B's lightest and
        # vice-versa — sort A desc, B asc, zip element-wise.
        ia = sorted(range(k), key=lambda i: -sums_a[i])
        ib = sorted(range(k), key=lambda i: sums_b[i])
        new_bins, new_sums = [()] * k, [0.0] * k
        for rank in range(k):
            merged = bins_a[ia[rank]] + bins_b[ib[rank]]
            new_bins[rank] = merged
            new_sums[rank] = sums_a[ia[rank]] + sums_b[ib[rank]]
        spread = max(new_sums) - min(new_sums)
        heapq.heappush(heap, (-spread, tie, tuple(new_bins), tuple(new_sums)))
        tie += 1
    _s, _t, bins, _sums = heap[0]
    return [list(b) for b in bins]


def pack_report(items, k: int, *, weight: str | None = None) -> dict:
    """kk_pack + the balance stats a run sheet wants."""
    items = list(items)

    def w(it):
        return float(it[weight]) if weight else item_flops(it)

    weights = [w(it) for it in items]
    batches = kk_pack(items, k, weight=weight)
    loads = [sum(weights[i] for i in b) for b in batches]
    return {"batches": batches, "loads": loads,
            "max_load": max(loads, default=0.0),
            "min_load": min(loads, default=0.0),
            "ideal": sum(weights) / k if k else 0.0,
            "k": k, "n": len(items)}


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if "--selftest" in sys.argv:
        judge = AgenticJudge(
            lambda p: '{"scores": {"correct": 0.9, "tools": 0.5}, '
                      '"rationale": "partial"}',
            [Criterion("correct", "answer matches reference"),
             Criterion("tools", "tool calls well-formed")])
        v = judge.score({"prompt": "2+2?",
                         "messages": [{"role": "assistant",
                                       "content": "4"}]})
        print("verdict:", v.aggregate, v.scores, v.rationale)
        kept, pruned = prune_zero_signal_groups([
            {"rewards": [1, 1, 1]}, {"rewards": [0, 1, 0]}])
        print("groups kept:", len(kept), "pruned:", len(pruned))
        rep = pack_report([{"flops": f} for f in (10, 8, 6, 4, 3, 2)], 2)
        print("pack:", rep["batches"], rep["loads"])
