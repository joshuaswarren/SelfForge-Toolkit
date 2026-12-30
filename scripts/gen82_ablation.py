#!/usr/bin/env python3
"""Gen-8.2 fixed-budget SFT ablation (Joshua #16167).

--dry-run runs a CPU toy, or validates and slices a scored --pool without training.
--model ID --pool FILE trains a fresh LoRA per cell and grades the OptBench holdouts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from functools import cache
from itertools import combinations
from pathlib import Path
from typing import Any

import sample_efficiency_ablation as lab
import winners_curse as wc
from sample_efficiency_ablation import BUDGETS, CAUSAL, Step, Trace

OUTCOME = "outcome_only_sft"
RANKED = "forward_verifier_ranked"
ARMS = (OUTCOME, CAUSAL, RANKED)
TrainEval = Callable[[int, Sequence[Step], Sequence[float]], Mapping[str, bool]]


def stratified_plan(
    pool: Sequence[Trace],
    budgets: Sequence[int] = BUDGETS,
    seed: int = 0,
) -> dict[int, list[Trace]]:
    """Merge seeded strata at evenly spaced quantiles; every budget is a prefix."""
    if not budgets or min(budgets) <= 0 or max(budgets) > len(pool):
        raise ValueError(f"pool of {len(pool)} traces cannot fill budgets {list(budgets)}")
    if len({t.trace_id for t in pool}) != len(pool):
        raise ValueError("duplicate trace IDs in training pool")
    strata = defaultdict(list)
    for trace in pool:
        key = hashlib.sha256(f"{seed}:{trace.trace_id}".encode()).digest()
        strata[trace.solved, len(trace.steps) > 1].append((key, trace))
    # Midpoints keep rare strata spread across the order, not all at its head.
    order = sorted(
        ((i + 0.5) / len(group), key, trace)
        for group in strata.values()
        for i, (key, trace) in enumerate(sorted(group))
    )
    return {n: [t for _, _, t in order[:n]] for n in sorted(set(budgets))}


def _score(trace: Trace) -> float:
    score = trace.forward_verifier_score
    if score is None:
        raise ValueError(f"{trace.trace_id}: missing forward_verifier_score")
    return score


def arm_weights(traces: Sequence[Trace]) -> dict[str, list[float]]:
    """Only the action weights change. Never rank candidates outside this budget."""
    scored = [(t, _score(t)) for t in traces]
    solved = sorted(score for t, score in scored if t.solved)
    if len(set(solved)) < 2:
        raise ValueError("need distinct forward scores among solved traces to test ranking")
    weights: dict[str, list[float]] = {arm: [] for arm in ARMS}
    for trace, score in scored:
        # Twice the midrank across ties; the common factor cancels in normalization.
        rank = bisect_left(solved, score) + 1 + bisect_right(solved, score)
        for step in trace.steps:
            weights[OUTCOME].append(float(trace.solved))
            weights[CAUSAL].append(float(step.ok is True))
            weights[RANKED].append(rank if trace.solved else 0.0)
    if weights[CAUSAL] == weights[OUTCOME]:
        raise ValueError("no localized errors distinguish causal credit from outcome SFT")
    for values in weights.values():
        scale = len(values) / sum(values)
        values[:] = [w * scale for w in values]
    return weights


def _compare(budget: int, wins: dict[str, set[str]], alpha: float) -> list[dict[str, Any]]:
    comparisons = []
    for other, arm in combinations(wins, 2):
        b = len(wins[arm] - wins[other])
        c = len(wins[other] - wins[arm])
        p = wc.mcnemar_exact_two_sided(b, c)
        comparisons.append(
            {
                "budget": budget,
                "arm": arm,
                "against": other,
                "arm_only": b,
                "other_only": c,
                "p_value": p,
                "significant": p < alpha,
            }
        )
    return comparisons


def _evaluate(
    train_eval: TrainEval,
    seeds: Sequence[int],
    tasks: set[str],
    steps: Sequence[Step],
    weights: Sequence[float],
) -> tuple[set[str], list[float]]:
    runs = []
    for seed in seeds:
        result = dict(train_eval(seed, steps, weights))
        if result.keys() != tasks or any(type(ok) is not bool for ok in result.values()):
            raise ValueError("expected one boolean per held-out task")
        runs.append(result)
    # Repeated seeds of a task are not independent observations.
    wins = {t for t in tasks if sum(r[t] for r in runs) > len(seeds) // 2}
    return wins, [sum(r.values()) / len(tasks) for r in runs]


def run_ablation(
    pool: Sequence[Trace],
    train_eval: TrainEval | None,
    *,
    holdout: Collection[str],
    budgets: Sequence[int] = BUDGETS,
    seeds: Sequence[int] = (0, 1, 2),
    seed: int = 0,
) -> dict[str, Any]:
    """Train a fresh student per call to train_eval, or just return a validated manifest."""
    tasks = set(holdout)
    if not tasks or len(tasks) != len(holdout) or tasks.intersection(t.task_id for t in pool):
        raise ValueError("need unique, nonempty held-out tasks disjoint from training")
    if len(seeds) % 2 == 0 or len(set(seeds)) != len(seeds):
        raise ValueError("use an odd number of distinct training seeds")
    plan = stratified_plan(pool, budgets, seed)
    weights = {n: arm_weights(traces) for n, traces in plan.items()}
    report = {
        "schema": "selfforge-gen82-ablation/1",
        "slice_seed": seed,
        "pool": len(pool),
        "slices": [
            {
                "budget": n,
                "trace_ids": [t.trace_id for t in traces],
                "solved": sum(t.solved for t in traces),
                "steps": sum(len(t.steps) for t in traces),
            }
            for n, traces in plan.items()
        ],
    }
    if train_eval is None:
        return report
    alpha = wc.holm_alpha(0.05, len(plan) * math.comb(len(ARMS), 2))
    results, comparisons = [], []
    for n, traces in plan.items():
        steps = tuple(step for t in traces for step in t.steps)
        wins = {}
        for arm in ARMS:
            wins[arm], rates = _evaluate(train_eval, seeds, tasks, steps, weights[n][arm])
            results.append(
                {
                    "budget": n,
                    "arm": arm,
                    "solve_rate": len(wins[arm]) / len(tasks),
                    "solve_rate_by_seed": rates,
                }
            )
        comparisons.extend(_compare(n, wins, alpha))
    return dict(
        report,
        seeds=list(seeds),
        holdout_tasks=len(tasks),
        results=results,
        comparisons=comparisons,
        alpha_per_comparison=alpha,
    )


def _lora(model: str, *, loaded: tuple[Any, Any] | None = None) -> TrainEval:
    from ablation_lora_policy import LoraPolicy, load_model, solve_heldout

    # Load once per run, only after every budget and signal has passed preflight.
    load = cache(load_model)

    def train_eval(seed: int, steps: Sequence[Step], weights: Sequence[float]) -> dict[str, bool]:
        base, tokenizer = loaded if loaded is not None else load(model, "cuda")
        policy = LoraPolicy(base, tokenizer, seed)
        try:
            policy.train(steps, weights, sft=True)
            return solve_heldout(policy.reply, max_tokens=1024)
        finally:
            policy.close()

    return train_eval


def _toy(seed: int, steps: Sequence[Step], weights: Sequence[float]) -> dict[str, bool]:
    policy = lab.ToyPolicy(seed)
    policy.train(steps, weights)
    return {task: policy.solve(task) for task in lab.synthetic_holdout()}


def _experiment(args: argparse.Namespace) -> dict[str, Any]:
    if args.pool:
        if args.output and args.output.exists() and args.pool.samefile(args.output):
            raise ValueError("--output must not overwrite --pool")
        pool = lab.load_pool(args.pool)
        tasks = lab.heldout_tasks()
        train_eval = _lora(args.model) if args.model else None
        source = "real" if args.model else "plan"
    else:
        # Synthetic verifier ranks are random fixtures, not evidence of quality.
        rng = random.Random("gen82")
        pool = [replace(t, forward_verifier_score=rng.random()) for t in lab.synthetic_pool(max(BUDGETS), 0)]
        tasks = lab.synthetic_holdout()
        train_eval = _toy
        source = "synthetic"
    report = run_ablation(
        pool, train_eval, holdout=tasks, budgets=args.budgets, seed=args.seed, seeds=range(args.seeds)
    )
    return dict(report, source=source, model=args.model)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--model", help="CUDA model for a real run (requires --pool)")
    parser.add_argument("--pool", type=Path, help="scored --trace-out or RSI-3 JSONL")
    parser.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    parser.add_argument("--seed", type=int, default=0, help="slice seed")
    parser.add_argument("--seeds", type=int, default=3, help="number of training seeds (odd)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.model and not args.pool:
        parser.error("--model requires --pool")
    try:
        rendered = json.dumps(_experiment(args), indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(rendered, encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
