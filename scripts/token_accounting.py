#!/usr/bin/env python3
"""Total-tokens-to-solve accounting for SelfForge evaluation harnesses (#15595).

Tracks prompt, completion, reasoning, and total token spend per task alongside
solve outcome and wall-clock solve time so every benchmark compares models on
*total tokens needed to solve* (not just raw tok/s).

Pure stdlib so every harness and lightweight CI test can import it without
torch or third-party dependencies.
"""
from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class TokenSample:
    """Token counts extracted from one OpenAI-compatible chat response."""

    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    total_tokens: int
    estimated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TaskTokenRecord:
    """Per-task solve outcome, token spend, and wall-clock timing."""

    task_id: str
    solved: bool
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int = 0
    total_tokens: int = 0
    wall_s: float = 0.0
    gen_s: float = 0.0
    turns: int = 1
    estimated: bool = False

    def __post_init__(self) -> None:
        if self.total_tokens <= 0 and (self.prompt_tokens > 0 or self.completion_tokens > 0):
            object.__setattr__(self, "total_tokens", self.prompt_tokens + self.completion_tokens)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def completion_text(payload: object) -> tuple[str, str]:
    """Return text and reasoning from a well-formed text completion, even on HTTP 200."""
    if not isinstance(payload, Mapping):
        raise ValueError("invalid chat completion: expected a JSON object")
    if payload.get("error") is not None:
        # an error payload leaks no provider detail; it simply carries no choice
        raise ValueError("invalid chat completion: chat reply must contain a choice object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise ValueError("invalid chat completion: chat reply must contain a choice object")
    message = choices[0].get("message")
    if not isinstance(message, Mapping):
        raise ValueError("invalid chat completion: expected a message object")
    content, reasoning = message.get("content"), message.get("reasoning_content")
    if content is not None and not isinstance(content, str):
        raise ValueError("invalid chat completion: content must be text or null")
    if reasoning is not None and not isinstance(reasoning, str):
        raise ValueError("invalid chat completion: reasoning_content must be text or null")
    return content or reasoning or "", reasoning or ""


def _as_nonneg_int(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if isinstance(val, float) and not val.is_integer():
        return None  # includes non-finite values
    return int(val) if 0 <= val <= (1 << 63) - 1 else None


def _as_nonneg_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) and f >= 0.0 else None


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)


def extract_usage_tokens(
    payload_or_usage: Mapping[str, Any] | None,
    *,
    text: str = "",
    prompt_text: str = "",
    reasoning_text: str = "",
) -> TokenSample:
    """Extract token counts from an OpenAI response or `usage` dict.

    Supports:
    - OpenAI `usage`: `prompt_tokens`, `completion_tokens`, `total_tokens`,
      `completion_tokens_details.reasoning_tokens`, top-level `reasoning_tokens`.
    - llama-server `timings` fallback: `prompt_n`, `predicted_n`.
    - Character-based fallback (`len // 4`, flagged `estimated=True`) when the
      endpoint omits usage telemetry.
    """
    usage: Mapping[str, Any] = {}
    timings: Mapping[str, Any] = {}
    if isinstance(payload_or_usage, Mapping):
        if "usage" in payload_or_usage or "timings" in payload_or_usage:
            if isinstance(payload_or_usage.get("usage"), Mapping):
                usage = payload_or_usage["usage"]
            if isinstance(payload_or_usage.get("timings"), Mapping):
                timings = payload_or_usage["timings"]
        else:
            usage = payload_or_usage

    prompt_toks = _as_nonneg_int(usage.get("prompt_tokens"))
    if prompt_toks is None:
        prompt_toks = _as_nonneg_int(timings.get("prompt_n"))

    comp_toks = _as_nonneg_int(usage.get("completion_tokens"))
    if comp_toks is None:
        comp_toks = _as_nonneg_int(timings.get("predicted_n"))

    details = usage.get("completion_tokens_details")
    reason_toks = None
    if isinstance(details, Mapping):
        reason_toks = _as_nonneg_int(details.get("reasoning_tokens"))
    if reason_toks is None:
        reason_toks = _as_nonneg_int(usage.get("reasoning_tokens"))

    estimated = False
    if prompt_toks is None:
        prompt_toks = _estimate_tokens(prompt_text)
        if prompt_text:
            estimated = True
    if comp_toks is None:
        comp_toks = _estimate_tokens(text) + (_estimate_tokens(reasoning_text) if reasoning_text and reasoning_text not in text else 0)
        if text or reasoning_text:
            estimated = True
    if reason_toks is None:
        reason_toks = _estimate_tokens(reasoning_text) if reasoning_text else 0

    reported_total = _as_nonneg_int(usage.get("total_tokens"))
    summed = prompt_toks + comp_toks
    total_toks = reported_total if (reported_total is not None and reported_total >= summed) else summed

    return TokenSample(
        prompt_tokens=prompt_toks,
        completion_tokens=comp_toks,
        reasoning_tokens=reason_toks,
        total_tokens=total_toks,
        estimated=estimated,
    )


def _coerce_record(item: TaskTokenRecord | Mapping[str, Any]) -> TaskTokenRecord:
    if isinstance(item, TaskTokenRecord):
        return item
    p = _as_nonneg_int(item.get("prompt_tokens")) or 0
    c = _as_nonneg_int(item.get("completion_tokens")) or 0
    r = _as_nonneg_int(item.get("reasoning_tokens")) or 0
    t = _as_nonneg_int(item.get("total_tokens"))
    if t is None or t < p + c:
        t = p + c
    solved = bool(
        item.get("solved")
        if "solved" in item
        else item.get("passed", item.get("pass", item.get("verdict") == "pass"))
    )
    return TaskTokenRecord(
        task_id=str(item.get("task_id", item.get("eval_id", ""))),
        solved=solved,
        prompt_tokens=p,
        completion_tokens=c,
        reasoning_tokens=r,
        total_tokens=t,
        # Same tolerance as the token fields: a malformed value counts as 0,
        # it must not crash the aggregation or NaN-poison it. `or` is load-
        # bearing here: None and a real 0 both fall through to the next key.
        wall_s=_as_nonneg_float(item.get("wall_s")) or _as_nonneg_float(item.get("gen_s")) or 0.0,
        gen_s=_as_nonneg_float(item.get("gen_s")) or 0.0,
        turns=_as_nonneg_int(item.get("turns_used")) or _as_nonneg_int(item.get("turns")) or 1,
        estimated=bool(item.get("tokens_estimated") or item.get("estimated") or False),
    )


def aggregate_tokens_to_solve(
    records: Sequence[TaskTokenRecord | Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-task token & wall-clock solve metrics.

    Always emits the six primary #15595 fields:
      - ``prompt_tokens``
      - ``completion_tokens``
      - ``reasoning_tokens``
      - ``total_tokens``
      - ``tokens_per_solved_task`` (all-task total_tokens / solved count)
      - ``median_tokens_solved`` (median total_tokens across solved tasks)
    plus completion/wall-clock companions for side-by-side MoE vs Dense reports.
    """
    recs = [_coerce_record(r) for r in records]
    solved_recs = [r for r in recs if r.solved]
    n_tasks = len(recs)
    n_solved = len(solved_recs)

    prompt_sum = sum(r.prompt_tokens for r in recs)
    comp_sum = sum(r.completion_tokens for r in recs)
    reason_sum = sum(r.reasoning_tokens for r in recs)
    total_sum = sum(r.total_tokens for r in recs)

    solved_prompt = sum(r.prompt_tokens for r in solved_recs)
    solved_comp = sum(r.completion_tokens for r in solved_recs)
    solved_reason = sum(r.reasoning_tokens for r in solved_recs)
    solved_total = sum(r.total_tokens for r in solved_recs)

    wall_sum = round(sum(r.wall_s for r in recs), 3)
    gen_sum = round(sum(r.gen_s for r in recs), 3)

    if n_solved > 0:
        tokens_per_solved = round(total_sum / n_solved, 1)
        median_tokens_solved = round(
            float(statistics.median(r.total_tokens for r in solved_recs)), 1
        )
        comp_per_solved = round(comp_sum / n_solved, 1)
        median_comp_solved = round(
            float(statistics.median(r.completion_tokens for r in solved_recs)), 1
        )
        median_wall_solved = round(
            float(statistics.median(r.wall_s for r in solved_recs)), 3
        )
    else:
        tokens_per_solved = None
        median_tokens_solved = None
        comp_per_solved = None
        median_comp_solved = None
        median_wall_solved = None

    effective_solve_tps = (
        round(comp_sum / gen_sum, 2) if gen_sum > 0 and comp_sum > 0 else None
    )
    reasoning_share = (
        round(reason_sum / comp_sum, 4) if comp_sum > 0 else 0.0
    )

    return {
        "tasks": n_tasks,
        "solved": n_solved,
        "prompt_tokens": prompt_sum,
        "completion_tokens": comp_sum,
        "reasoning_tokens": reason_sum,
        "total_tokens": total_sum,
        "solved_prompt_tokens": solved_prompt,
        "solved_completion_tokens": solved_comp,
        "solved_reasoning_tokens": solved_reason,
        "solved_total_tokens": solved_total,
        "tokens_per_solved_task": tokens_per_solved,
        "median_tokens_solved": median_tokens_solved,
        "completion_tokens_per_solved_task": comp_per_solved,
        "median_completion_tokens_solved": median_comp_solved,
        "reasoning_share": reasoning_share,
        "total_wall_s": wall_sum,
        "total_gen_s": gen_sum,
        "median_wall_s_solved": median_wall_solved,
        "effective_solve_tps": effective_solve_tps,
        "estimated_tasks": sum(1 for r in recs if r.estimated),
    }


def merge_token_summaries(summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Combine multiple `total_tokens_to_solve` dicts across benchmark legs."""
    valid = [s for s in summaries if isinstance(s, Mapping) and s.get("tasks")]
    if not valid:
        return aggregate_tokens_to_solve([])
    tasks = sum(int(s.get("tasks") or 0) for s in valid)
    solved = sum(int(s.get("solved") or 0) for s in valid)
    prompt_sum = sum(int(s.get("prompt_tokens") or 0) for s in valid)
    comp_sum = sum(int(s.get("completion_tokens") or 0) for s in valid)
    reason_sum = sum(int(s.get("reasoning_tokens") or 0) for s in valid)
    total_sum = sum(int(s.get("total_tokens") or 0) for s in valid)
    wall_sum = round(sum(float(s.get("total_wall_s") or 0.0) for s in valid), 3)
    gen_sum = round(sum(float(s.get("total_gen_s") or 0.0) for s in valid), 3)
    meds = [
        float(s["median_tokens_solved"])
        for s in valid
        if s.get("median_tokens_solved") is not None
    ]
    return {
        "tasks": tasks,
        "solved": solved,
        "prompt_tokens": prompt_sum,
        "completion_tokens": comp_sum,
        "reasoning_tokens": reason_sum,
        "total_tokens": total_sum,
        "tokens_per_solved_task": round(total_sum / solved, 1) if solved > 0 else None,
        "median_tokens_solved": round(float(statistics.median(meds)), 1) if meds else None,
        "completion_tokens_per_solved_task": round(comp_sum / solved, 1) if solved > 0 else None,
        "reasoning_share": round(reason_sum / comp_sum, 4) if comp_sum > 0 else 0.0,
        "total_wall_s": wall_sum,
        "total_gen_s": gen_sum,
        "effective_solve_tps": round(comp_sum / gen_sum, 2) if gen_sum > 0 and comp_sum > 0 else None,
        "estimated_tasks": sum(int(s.get("estimated_tasks") or 0) for s in valid),
    }


def format_tokens_to_solve(summary: Mapping[str, Any]) -> str:
    """Compact Markdown cell for `total_tokens_to_solve`."""
    total = summary.get("total_tokens", summary.get("value"))
    if total is None:
        return "—"
    tps = summary.get("tokens_per_solved_task")
    med = summary.get("median_tokens_solved")
    est = " (est.)" if summary.get("estimated_tasks") else ""
    parts = [f"{int(round(float(total))):,} tok"]
    sub = []
    if tps is not None:
        sub.append(f"{float(tps):,.1f}/solved")
    if med is not None:
        sub.append(f"med {float(med):,.1f}")
    if sub:
        parts.append(f"({', '.join(sub)})")
    return " ".join(parts) + est
