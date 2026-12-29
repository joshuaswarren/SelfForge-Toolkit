#!/usr/bin/env python3
"""Gen-8.2: localize errors, strip hints, or reject failed self-samples (#16167).

--dry-run exercises the complete experiment on CPU with a synthetic student.
--model ID samples public OptBench-v5 tasks and trains fresh CUDA LoRAs. Use an
isolated machine: the benchmark verifiers execute generated code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import gen82_ablation as gen82
import gen8_dataset_hygiene as hygiene
import optbench_v5 as v5
import optbench_v5_eval as v5_eval
import sample_efficiency_ablation as lab
import winners_curse as wc
from eval_artifacts import atomic_text
from sample_efficiency_ablation import BUDGETS, CAUSAL, Step, Trace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfforge.frontier_sft import HINT_MARKER, _has_hint  # noqa: E402

DISTILL = "hint_stripped_distillation"
REJECT = "on_policy_self_rejection"
ARMS = (CAUSAL, DISTILL, REJECT)
Messages = list[dict[str, str]]


def collect(
    prompts: Mapping[str, str],
    sample: Callable[[Messages], str],
    verify: Callable[[str, str], Mapping[str, Any]],
    *,
    holdout: Mapping[str, str],
    count: int,
    seed: int,
) -> list[Trace]:
    """One unassisted draw, then at most one verifier-guided repair per trace.

    Freeze the sampler for the entire run. Never resample a failure or choose
    earlier budgets using outcomes from later ones. Even repeated draws cost one.
    """
    if count < 1:
        raise ValueError("need a positive number of traces")
    if not prompts or not holdout or prompts.keys() & holdout.keys():
        raise ValueError("need nonempty training and held-out splits with disjoint task IDs")
    benches = hygiene.heldout_benches()
    for task, prompt in prompts.items():
        if task.startswith(lab.HELD_OUT_PREFIXES) or hygiene.contamination_hits(
            {"task_id": task, "prompt": prompt}, benches
        ):
            raise ValueError(f"{task}: held-out or private training prompt")

    rng = random.Random(seed)
    order = sorted(prompts)
    traces = []
    for index in range(count):
        if index % len(order) == 0:
            rng.shuffle(order)
        task = order[index % len(order)]
        messages = [{"role": "user", "content": prompts[task]}]
        steps = []
        for attempt in range(2):
            action = sample(messages)
            # Screen each draw before the verifier can execute it, not just
            # the final trace after a failure has already prompted a retry.
            row = {"task_id": task, "messages": messages, "completion": action}
            if hygiene.contamination_hits(row, benches):
                raise ValueError(f"{task}: held-out content in sampled trace")
            verdict = verify(task, action)
            if not isinstance(verdict, Mapping) or verdict.get("verdict") not in ("pass", "fail"):
                raise ValueError(f"{task}: missing pass/fail verification")
            # OptBench encodes worker failures as 'fail' too. Do not train on
            # infrastructure errors or feed them back to the student as hints.
            if str(verdict.get("reason", "")).startswith(("verifier worker ", "verifier runtime error:")):
                raise ValueError(f"{task}: verifier unavailable: {verdict['reason']}")
            ok = verdict["verdict"] == "pass"
            steps.append(Step(messages, action, ok))
            if ok or attempt:
                break
            # Never expose expected values, even under SELFFORGE_VERIFIER_DEBUG.
            reason = v5.agent_visible_reason(verdict, environ={})
            messages = [
                *messages,
                {"role": "assistant", "content": action},
                {"role": "user", "content": f"{HINT_MARKER}\n{reason}"},
            ]
            if hygiene.contamination_hits({"task_id": task, "messages": messages}, benches):
                raise ValueError(f"{task}: held-out content in repair prompt")
        digest = hashlib.sha256(json.dumps([index, row, ok]).encode()).hexdigest()[:16]
        traces.append(Trace(digest, task, ok, tuple(steps)))
    return traces


def training_batches(traces: Sequence[Trace]) -> dict[str, tuple[list[Step], list[float]]]:
    """Keep identical attempt slots and mean-one loss scale, never refill a mask."""
    batches: dict[str, tuple[list[Step], list[float]]] = {arm: ([], []) for arm in ARMS}
    for trace in traces:
        first = trace.steps[0]
        if len(first.context) != 1 or len(trace.steps) != (1 if first.ok else 2):
            raise ValueError(f"{trace.trace_id}: expected one clean draw and a retry only on failure")
        if not first.ok:
            context = trace.steps[1].context
            prefix = [*first.context, {"role": "assistant", "content": first.action}]
            if context[:-1] != prefix or not context[-1]["content"].startswith(HINT_MARKER):
                raise ValueError(f"{trace.trace_id}: repair does not follow the original draw and hint")
        for i, step in enumerate(trace.steps):
            if type(step.ok) is not bool:
                raise ValueError(f"{trace.trace_id}: unverified attempt")
            clean = replace(step, context=first.context)
            if step.ok:
                hint = step.context[-1]["content"].removeprefix(HINT_MARKER).strip() if i else ""
                target = {"messages": [*clean.context, {"role": "assistant", "content": clean.action}]}
                if _has_hint(target, hint):
                    raise ValueError(f"{trace.trace_id}: hint leaked into distilled example")
            # Localization credits the correction where it was made. Distillation
            # changes only its context. Rejection never sees an assisted action.
            for arm, example in ((CAUSAL, step), (DISTILL, clean), (REJECT, first)):
                steps, weights = batches[arm]
                steps.append(example)
                weights.append(float(step.ok and (arm != REJECT or i == 0)))
    if not sum(batches[REJECT][1]) or batches[REJECT][1] == batches[CAUSAL][1]:
        raise ValueError("each budget needs both unaided passes and successful repairs")
    for _, weights in batches.values():
        scale = len(weights) / sum(weights)
        weights[:] = [w * scale for w in weights]
    return batches


def run_ablation(
    traces: Sequence[Trace],
    train_eval: gen82.TrainEval,
    *,
    holdout: Mapping[str, str],
    budgets: Sequence[int] = BUDGETS,
    seeds: Sequence[int] = (0, 1, 2),
) -> dict[str, Any]:
    """Evaluate the same nested prefixes on each benchmark, paired by task."""
    if not budgets or min(budgets) < 1 or max(budgets) > len(traces):
        raise ValueError("cannot fill requested verified trace budgets")
    if len({t.trace_id for t in traces}) != len(traces):
        raise ValueError("duplicate rollout ID")
    if not holdout or any(t.task_id in holdout for t in traces):
        raise ValueError("need disjoint, nonempty held-out tasks")
    if len(seeds) % 2 == 0 or len(set(seeds)) != len(seeds):
        raise ValueError("use an odd number of distinct training seeds")
    slices = {name: {t for t in holdout if holdout[t] == name} for name in sorted(set(holdout.values()))}
    plan = {n: training_batches(traces[:n]) for n in sorted(set(budgets))}
    alpha = wc.holm_alpha(0.05, len(plan) * math.comb(len(ARMS), 2) * len(slices))
    results, comparisons, manifest = [], [], []
    for n, batches in plan.items():
        manifest.append(
            {
                "budget": n,
                "trace_ids": [t.trace_id for t in traces[:n]],
                "verified_attempts": sum(len(t.steps) for t in traces[:n]),
            }
        )
        wins = {}
        for arm, (steps, weights) in batches.items():
            wins[arm], rates = gen82._evaluate(train_eval, seeds, set(holdout), steps, weights)
            results.append(
                {
                    "budget": n,
                    "arm": arm,
                    "accepted": sum(w > 0 for w in weights),
                    "solve_rate": len(wins[arm]) / len(holdout),
                    "solve_rate_by_seed": rates,
                    "solve_rate_by_benchmark": {
                        name: len(wins[arm] & tasks) / len(tasks) for name, tasks in slices.items()
                    },
                }
            )
        for name, tasks in slices.items():
            paired = {arm: solved & tasks for arm, solved in wins.items()}
            comparisons.extend(dict(row, benchmark=name) for row in gen82._compare(n, paired, alpha))
    return {
        "schema": "selfforge-gen82-recovery/1",
        "seeds": list(seeds),
        "slices": manifest,
        "holdout_tasks": {name: len(tasks) for name, tasks in slices.items()},
        "results": results,
        "comparisons": comparisons,
        "alpha_per_comparison": alpha,
    }


def _synthetic(count: int, seed: int):
    # Clean and guided prompts occupy separate tabular contexts. A retry
    # can use the failed binary choice; clean test prompts never see it.
    rng = random.Random(f"recovery:{seed}")
    prompts = {f"train-{k}": str(k) for k in range(lab.KINDS)}
    holdout = lab.synthetic_holdout()

    def sample(messages):
        return str(rng.randrange(2) if len(messages) == 1 else 1 - int(messages[1]["content"]))

    def verify(task, action):
        ok = int(action) == lab._RIGHT[int(prompts[task])]
        return {"verdict": "pass" if ok else "fail", "reason": "try the other choice"}

    def evaluate(seed, steps, weights):
        policy = lab.ToyPolicy(seed)
        policy.logits.extend([[0.0, 0.0] for _ in range(lab.KINDS)])
        examples = [
            Step(int(s.context[0]["content"]) + (lab.KINDS if len(s.context) > 1 else 0), int(s.action), s.ok)
            for s in steps
        ]
        policy.train(examples, weights)
        return {t: policy.solve(t) for t in holdout}

    return collect(prompts, sample, verify, holdout=holdout, count=count, seed=seed), evaluate, holdout


def _real(model: str, count: int, seed: int):
    from ablation_lora_policy import LoraPolicy, load_model

    public = {t.task_id: t for t in v5.load_tasks_v5()}
    prompts = {key: v5.task_prompt_v5(t) for key, t in public.items()}
    holdout = lab.heldout_tasks()
    loaded = load_model(model, "cuda")
    sampler = LoraPolicy(*loaded, seed)

    def verify(task, action):
        return v5.verify_v5_pair(v5_eval.extract_candidate_source(action), public[task])

    try:
        traces = collect(
            prompts,
            lambda m: sampler.reply(m, 1024, sample=True),
            verify,
            holdout=holdout,
            count=count,
            seed=seed,
        )
    finally:
        sampler.close()
    return traces, gen82._lora(model, loaded=loaded), holdout


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--model", help="starting checkpoint for sampling and all students")
    parser.add_argument("--budgets", type=int, nargs="+", choices=BUDGETS, default=BUDGETS)
    parser.add_argument("--seed", type=int, default=0, help="public task order and sampling seed")
    parser.add_argument("--seeds", type=int, default=3, help="odd number of training seeds")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.seeds < 1 or not args.seeds % 2:
        parser.error("use a positive odd number of training seeds")
    try:
        n = max(args.budgets)
        traces, evaluate, holdout = (
            _synthetic(n, args.seed) if args.dry_run else _real(args.model, n, args.seed)
        )
        report = run_ablation(
            traces, evaluate, holdout=holdout, budgets=args.budgets, seeds=range(args.seeds)
        )
        report.update(
            source="synthetic" if args.dry_run else "real", model=args.model, sampling_seed=args.seed
        )
        rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            with atomic_text(args.output) as out:
                out.write(rendered)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
