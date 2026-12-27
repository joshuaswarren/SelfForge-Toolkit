#!/usr/bin/env python3
"""Does step-level credit need fewer verified traces than outcome reward? (#16160/#16167)

Trains one policy per (seed, budget, arm) on exactly 100, 500 or 2,000 verified
traces of public tasks and scores it by solve rate on tasks it never saw: the 42
OptBench-v5h and 20 OptBench-Apple held-out tasks. All arms get the same nested
traces, policy seed and order. Only the credit of each step differs:

* ``sparse_outcome``         every step gets the final outcome (+1 / -1).
* ``causal_localization``    every step gets its own verifier verdict (+1 / -1);
                             a step the verifier did not judge gets 0.
* ``shuffled_localization``  the control: the same verdicts, randomly reassigned
                             to steps of the same trace. If causal beats sparse
                             but not this arm, location was not what helped.
* ``fisher_catalyzed``       the outcome credit, scaled per trace by the fresh
                             policy's Fisher engagement: the squared gradient
                             norm of that trace's summed action log-probability
                             over the update directions, mean-normalized over
                             the cell. The update concentrates on traces the
                             current policy is most sensitive to, at one extra
                             backward per trace (``fisher_backward_used``).

Credit is then centred and scaled to unit size over the cell, the same way for
every arm, so no arm wins by taking larger steps. Localization does use more
verifier verdicts per trace; ``verdicts_used`` reports that cost.

A real pool is the RSI-3 runner's ``all-attempts-*.jsonl`` or the output of
``optbench_apple_eval.py --turns N --trace-out``. A step is one attempt and its
verdict is already in the file. First-try solves are fine, but a pool with no
retries at all is refused: both signals are then the same number.

Usage:
    python3 scripts/sample_efficiency_ablation.py --synthetic      # CPU toy, seconds
    python3 scripts/sample_efficiency_ablation.py --pool t.jsonl   # check a real pool

``ablation_lora_policy.py`` runs it on a real model; see ``docs/efficiency-lab.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

sys.path.insert(0, str(Path(__file__).resolve().parent))

import winners_curse as wc  # noqa: E402

SCHEMA = "selfforge-causal-sample-efficiency/3"
BUDGETS = (100, 500, 2000)
CAUSAL, FISHER, SHUFFLED, SPARSE = ARMS = (
    "causal_localization",
    "fisher_catalyzed",
    "shuffled_localization",
    "sparse_outcome",
)
# arms whose credit comes from a mechanism other than the bare outcome; each is
# compared against both controls, so the Sidak alpha must cover all comparisons.
MECHANISM_ARMS = (CAUSAL, FISHER)
HELD_OUT_PREFIXES = ("v5-hld-", "v5-cfm-", "oa-cfm-", "apl-hld-", "apl-knw-")


@dataclass(frozen=True)
class Step:
    context: Any  # what the policy saw before acting
    action: Any
    ok: bool | None  # verifier verdict; None = not judged


@dataclass(frozen=True)
class Trace:
    trace_id: str
    task_id: str
    solved: bool
    steps: tuple[Step, ...]
    forward_verifier_score: float | None = None

    def __post_init__(self) -> None:
        score = self.forward_verifier_score
        if score is not None and type(score) is not int and not (type(score) is float and math.isfinite(score)):
            raise ValueError(f"{self.trace_id}: expected a finite forward_verifier_score")
        if not self.steps or (self.steps[-1].ok is True) != self.solved:
            raise ValueError(f"{self.trace_id}: solved must match the last step's verdict")
        if not self.solved and all(step.ok is not False for step in self.steps):
            raise ValueError(f"{self.trace_id}: unsolved but no failed step to blame")


class Policy(Protocol):
    def train(self, steps: Sequence[Step], credit: Sequence[float]) -> None:
        """Policy gradient: raise log p(action | context) in proportion to credit."""


class SensitivityPolicy(Protocol):
    """A policy the fisher_catalyzed arm can measure. ``sensitivity`` runs on
    the fresh, untrained policy and returns one number per trace: the squared
    gradient norm of that trace's summed action log-probability over the
    update directions (the empirical Fisher diagonal the trace estimates).
    Cost: one extra backward per trace, reported per cell as
    ``fisher_backward_used`` — the same honesty as causal's verdicts_used."""

    def sensitivity(self, traces: Sequence[Trace]) -> Sequence[float]: ...


# --- held-out tasks and the training pool -----------------------------------


def _heldout() -> Sequence[tuple[str, Any]]:
    import optbench_apple_heldout
    import optbench_v5h

    return [("optbench-v5h", t) for t in optbench_v5h.load_tasks_v5h()] + [
        ("optbench-apple-heldout", t) for t in optbench_apple_heldout.load_tasks_apple()
    ]


def heldout_tasks() -> dict[str, str]:
    """task id -> benchmark for every real held-out task."""
    return {task.task_id: benchmark for benchmark, task in _heldout()}


def _flat(text: str) -> str:
    return " ".join(text.split())


def _trace(row: Mapping[str, Any], heldout_texts: set[str]) -> Trace:
    task_id = str(row["task_id"])
    messages = row["trace"]["prompt_messages"]
    turns = row["trace"]["turns_detail"]
    text = _flat(" ".join([m["content"] for m in messages] + [t["response"] for t in turns]))
    # The text match catches a held-out task that was given another ID.
    if task_id.startswith(HELD_OUT_PREFIXES) or any(t in text for t in heldout_texts):
        raise ValueError(f"{task_id}: held-out or private task in the training pool")
    if len(messages) != 2 * len(turns) - 1:
        raise ValueError(f"{task_id}: {len(messages)} messages do not fit {len(turns)} attempts")
    verdicts = [turn["verdict"] for turn in turns]
    if not set(verdicts) <= {"pass", "fail"}:
        raise ValueError(f"{task_id}: verdict must be pass or fail, got {verdicts}")
    return Trace(
        trace_id=hashlib.sha256(json.dumps([task_id, [t["response"] for t in turns]]).encode()).hexdigest()[:16],
        task_id=task_id,
        solved=row["trace"]["solved"],
        forward_verifier_score=row.get("forward_verifier_score"),
        steps=tuple(
            Step(messages[: 2 * i + 1], turn["response"], turn["verdict"] == "pass")
            for i, turn in enumerate(turns)
        ),
    )


def _rsi_episode(attempts: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """One RSI-3 episode as a ``--trace-out`` row, or None if it would mislead training."""
    messages = [{"role": "user", "content": attempts[0]["prompt"]}]
    for turn, attempt in enumerate(attempts, 1):
        reason = attempt["reason"] or ""
        if (
            attempt["turn"] != turn
            or not attempt["source"]  # a reply without code is not kept in the log
            or "cudaGetDeviceCount" in reason  # the verifier lost its GPU; not the model's error
            or reason.startswith("speedup")  # its feedback quoted timings the log does not keep
        ):
            return None
        messages += [
            {"role": "assistant", "content": attempt["source"]},
            # Same text as the runner's feedback_msg (bestofn_miner.py).
            {"role": "user", "content": f"Verification failed: {reason}. Rewrite forward() completely to fix it — "
                                        "output ONLY the function, no explanation, no markdown fences."},
        ]
    return {
        "task_id": attempts[0]["task_id"],
        "forward_verifier_score": attempts[-1].get("forward_verifier_score"),
        "trace": {
            "prompt_messages": messages[:-2],
            "turns_detail": [{"response": a["source"], "verdict": a["verdict"]} for a in attempts],
            "solved": attempts[-1]["verdict"] == "pass",
        },
    }


def _rsi_episodes(log: Sequence[Mapping[str, Any]]) -> list[dict[str, Any] | None]:
    """The log has one row per attempt and reuses (task, sample) every epoch."""
    episodes: list[list[Mapping[str, Any]]] = []
    current: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for attempt in sorted(log, key=lambda a: a["ts"]):
        key = (attempt["task_id"], attempt["sample"])
        if attempt["turn"] == 1 or key not in current:
            current[key] = []
            episodes.append(current[key])
        current[key].append(attempt)
    return [_rsi_episode(attempts) for attempts in episodes]


def load_pool(path: str | Path) -> list[Trace]:
    """Distinct training traces from an RSI-3 attempt log or ``--trace-out`` JSONL."""
    heldout_texts = {_flat(text) for _, t in _heldout() for text in (t.spec, t.ref_impl)}
    pool: dict[str, Trace] = {}
    try:
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        if rows and "turn" in rows[0]:
            rows = _rsi_episodes(rows)
        usable = [_trace(row, heldout_texts) for row in rows if row is not None]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{path}: neither an RSI-3 attempt log nor --trace-out rows with a trace ({exc!r})") from exc
    for trace in usable:
        previous = pool.setdefault(trace.trace_id, trace)
        if previous != trace and (previous.forward_verifier_score is not None or trace.forward_verifier_score is not None):
            raise ValueError(f"{trace.trace_id}: conflicting copies of a scored trace")
    print(
        f"{path}: kept {len(pool)} of {len(rows)} traces "
        f"({len(usable) - len(pool)} duplicate, {len(rows) - len(usable)} unusable)",
        file=sys.stderr,
    )
    return list(pool.values())


def nested_plan(pool: Sequence[Trace], budgets: Sequence[int], seed: int) -> dict[int, list[Trace]]:
    """Seeded selection where each budget contains the smaller ones."""
    if min(budgets) <= 0 or max(budgets) > len(pool):
        raise ValueError(f"pool of {len(pool)} traces cannot fill budgets {list(budgets)}")
    order = sorted(pool, key=lambda t: hashlib.sha256(f"{seed}:{t.trace_id}".encode()).digest())
    plan = {budget: order[:budget] for budget in sorted(set(budgets))}
    for budget, traces in plan.items():
        if not credited_differently(traces):
            raise ValueError(f"budget {budget}: every step gets the same credit in both arms")
    return plan


# --- credit -----------------------------------------------------------------


def raw_credit(trace: Trace, arm: str, seed: int) -> list[float]:
    if arm in (SPARSE, FISHER):
        return [1.0 if trace.solved else -1.0] * len(trace.steps)
    credit = [0.0 if step.ok is None else 1.0 if step.ok else -1.0 for step in trace.steps]
    if arm == SHUFFLED:
        random.Random(f"{seed}:{trace.trace_id}").shuffle(credit)
    elif arm != CAUSAL:
        raise ValueError(f"unknown arm {arm!r}")
    return credit


def advantages(
    traces: Sequence[Trace], arm: str, seed: int,
    engagement: Sequence[float] | None = None,
) -> list[float]:
    """Raw credit centred and scaled over the judged steps; unjudged steps stay 0.

    The fisher_catalyzed arm scales the outcome credit per trace by its
    engagement — the pre-update policy's squared gradient norm on that trace,
    normalized to mean 1 over the cell so only the relative weights differ
    from sparse_outcome. Every other cell property is the baseline's."""
    if arm == FISHER:
        if engagement is None or len(engagement) != len(traces):
            raise ValueError(
                f"{FISHER} needs one engagement number per trace, from "
                "policy.sensitivity(traces) on the fresh, untrained policy")
        if any(e < 0 or not math.isfinite(e) for e in engagement):
            raise ValueError(f"{FISHER} engagement must be finite and non-negative")
        mean = statistics.fmean(engagement) if engagement else 0.0
        if mean <= 0.0:
            raise ValueError(f"{FISHER} engagement is identically zero: the policy "
                             "has no sensitivity to any trace, so there is nothing to catalyze")
        scaled = [e / mean for e in engagement]
        raw = [c * scaled[i] for i, trace in enumerate(traces) for c in raw_credit(trace, arm, seed)]
    else:
        raw = [c for trace in traces for c in raw_credit(trace, arm, seed)]
    judged = [c for c in raw if c]
    mean, spread = statistics.fmean(judged), statistics.pstdev(judged)
    # No spread (e.g. nothing solved yet) means this arm has learned nothing to act on.
    return [(c - mean) / spread if c and spread else 0.0 for c in raw]


def credited_differently(traces: Sequence[Trace]) -> int:
    """Steps where localization and outcome disagree: the ablation's only signal."""
    return sum(
        a != b for t in traces for a, b in zip(raw_credit(t, CAUSAL, 0), raw_credit(t, SPARSE, 0), strict=True)
    )


# --- the run ----------------------------------------------------------------


def run_ablation(
    pool: Sequence[Trace],
    policy_factory: Callable[[int], Policy],
    evaluate: Callable[[Any], Mapping[str, bool]],
    *,
    holdout: Mapping[str, str] | None = None,
    budgets: Sequence[int] = BUDGETS,
    seeds: Sequence[int] = (0, 1, 2),
    source: str = "real",
    policy_name: str = "",
    checkpoint: Path | None = None,
) -> dict[str, Any]:
    """``evaluate(policy)`` returns {held-out task id: solved} for every held-out task.

    ``checkpoint`` is a JSONL file of finished cells. A rerun with the same pool and
    ``policy_name`` skips them, so the name must cover every setting of the policy."""
    holdout = heldout_tasks() if holdout is None else holdout
    if leaked := {t.task_id for t in pool} & set(holdout):
        raise ValueError(f"held-out tasks in the training pool: {sorted(leaked)[:3]}")
    if len(seeds) % 2 == 0 or len(set(seeds)) != len(seeds):
        raise ValueError("use an odd number of distinct seeds, so each task has a majority result")
    run_id = hashlib.sha256(json.dumps([policy_name, sorted(t.trace_id for t in pool)]).encode()).hexdigest()[:16]
    done = {}
    if checkpoint and checkpoint.exists():
        rows = map(json.loads, checkpoint.read_text(encoding="utf-8").splitlines())
        done = {tuple(row["cell"]): row for row in rows}
    solved: dict[tuple[int, str], list[Mapping[str, bool]]] = {}
    costs: dict[tuple[int, str], list[int]] = {}
    fisher_costs: dict[tuple[int, str], list[float]] = {}
    for seed in seeds:
        for budget, traces in nested_plan(pool, budgets, seed).items():
            steps = [step for trace in traces for step in trace.steps]
            for arm in ARMS:
                cell = (run_id, seed, budget, arm)
                record = done.get(cell)
                if record is not None:
                    result, fisher_backward_used = record["solved"], float(
                        record.get("fisher_backward_used", 0.0))
                else:
                    result = None
                    fisher_backward_used = 0.0
                if result is None:
                    policy = policy_factory(seed)
                    if arm == FISHER:
                        measure = getattr(policy, "sensitivity", None)
                        if measure is None:
                            raise ValueError(
                                "the fisher_catalyzed arm needs a policy with a "
                                "sensitivity(traces) method (see SensitivityPolicy); "
                                f"{type(policy).__name__} has none")
                        engagement = list(measure(traces))
                        policy.train(steps, advantages(traces, arm, seed, engagement))
                        fisher_backward_used = float(len(traces))
                    else:
                        policy.train(steps, advantages(traces, arm, seed))
                        fisher_backward_used = 0.0
                    result = dict(evaluate(policy))
                if set(result) != set(holdout):
                    raise ValueError(f"held-out results cover {len(result)} tasks, expected all {len(holdout)}")
                if record is None and checkpoint:
                    with checkpoint.open("a", encoding="utf-8") as log:
                        log.write(json.dumps({"cell": cell, "solved": result,
                                              "fisher_backward_used": fisher_backward_used}) + "\n")
                solved.setdefault((budget, arm), []).append(result)
                judged = budget if arm in (SPARSE, FISHER) else sum(step.ok is not None for step in steps)
                costs.setdefault((budget, arm), []).append(judged)
                fisher_costs.setdefault((budget, arm), []).append(fisher_backward_used)

    def rate(runs: Sequence[Mapping[str, bool]], tasks: Sequence[str]) -> float:
        return statistics.fmean(run[task] for run in runs for task in tasks)

    tasks = list(holdout)
    rates = {cell: rate(runs, tasks) for cell, runs in solved.items()}
    ordered = sorted(set(budgets))
    # each mechanism arm is compared against both controls at every budget
    alpha = wc.sidak_alpha(0.05, 2 * len(MECHANISM_ARMS) * len(ordered))
    comparisons = []
    for budget in ordered:
        # One vote per task: seeds of the same task are not independent samples.
        wins = {
            arm: {t: 2 * sum(run[t] for run in solved[budget, arm]) > len(seeds) for t in tasks} for arm in ARMS
        }
        for arm, label in ((CAUSAL, "causal_only"), (FISHER, "fisher_only")):
            for other in (SPARSE, SHUFFLED):
                b = sum(wins[arm][t] and not wins[other][t] for t in tasks)
                c = sum(wins[other][t] and not wins[arm][t] for t in tasks)
                p = wc.mcnemar_exact_two_sided(b, c)
                comparisons.append(
                    {
                        "budget": budget,
                        "arm": arm,
                        "against": other,
                        "solve_rate_gain": rates[budget, arm] - rates[budget, other],
                        label: b,
                    "other_only": c,
                    "p_value": p,
                    "significant": p < alpha,
                }
            )
    bar = rates[ordered[-1], SPARSE]
    return {
        "schema": SCHEMA,
        "source": source,
        "policy": policy_name,
        "seeds": list(seeds),
        "pool": len(pool),
        "holdout_tasks": len(holdout),
        "alpha_per_comparison": alpha,
        "results": [
            {
                "budget": budget,
                "arm": arm,
                "solve_rate": rates[budget, arm],
                "solve_rate_by_seed": [rate([run], tasks) for run in solved[budget, arm]],
                "solve_rate_by_benchmark": {
                    name: rate(solved[budget, arm], [t for t in tasks if holdout[t] == name])
                    for name in sorted(set(holdout.values()))
                },
                "verdicts_used": statistics.fmean(costs[budget, arm]),
                "fisher_backward_used": statistics.fmean(fisher_costs[budget, arm]),
            }
            for budget in ordered
                for arm in ARMS
        ],
        "comparisons": comparisons,
        # Smallest budget at which each arm reaches sparse reward's best-budget score.
        "budget_to_match_sparse_max": {
            arm: next((b for b in ordered if rates[b, arm] >= bar), None) for arm in ARMS
        },
        "note": "Toy policy on synthetic tasks; not an OptBench result." if source == "synthetic" else "",
    }


# --- synthetic task family and toy policy (CPU, stdlib) ---------------------
# A task is SLOTS decisions. Each has one of KINDS contexts and one right action,
# fixed per kind, so an unseen task is a new combination of known decisions. The
# traces act uniformly at random: copying them teaches nothing, only credit does.

SLOTS, KINDS, ACTIONS = 4, 32, 2
_RIGHT = [random.Random(f"right:{kind}").randrange(ACTIONS) for kind in range(KINDS)]


def _task_id(kinds: Sequence[int]) -> str:
    return "syn-" + "-".join(map(str, kinds))


def synthetic_holdout(n: int = 62) -> dict[str, str]:
    rng = random.Random("holdout")
    tasks: dict[str, str] = {}
    while len(tasks) < n:
        tasks[_task_id([rng.randrange(KINDS) for _ in range(SLOTS)])] = "synthetic"
    return tasks


def synthetic_pool(n: int, seed: int) -> list[Trace]:
    """Steps are verified in order; after the first error the rest cannot be judged."""
    rng, holdout, pool = random.Random(f"pool:{seed}"), synthetic_holdout(), []
    while len(pool) < n:
        kinds = [rng.randrange(KINDS) for _ in range(SLOTS)]
        if _task_id(kinds) in holdout:
            continue
        steps, alive = [], True
        for kind in kinds:
            action = rng.randrange(ACTIONS)
            right = action == _RIGHT[kind]
            steps.append(Step(kind, action, right if alive else None))
            alive = alive and right
        pool.append(Trace(f"syn-{seed}-{len(pool)}", _task_id(kinds), alive, tuple(steps)))
    return pool


class ToyPolicy:
    """Softmax over actions per context, trained by one pass of policy gradient."""

    def __init__(self, seed: int, lr: float = 0.3) -> None:
        rng = random.Random(f"init:{seed}")
        self.lr = lr
        self.logits = [[rng.gauss(0, 1e-3) for _ in range(ACTIONS)] for _ in range(KINDS)]

    def train(self, steps: Sequence[Step], credit: Sequence[float]) -> None:
        for step, advantage in zip(steps, credit, strict=True):
            row = self.logits[step.context]
            weights = [math.exp(v - max(row)) for v in row]
            for action, weight in enumerate(weights):
                row[action] += self.lr * advantage * ((action == step.action) - weight / sum(weights))

    def sensitivity(self, traces: Sequence[Trace]) -> list[float]:
        """Exact squared gradient norm of each trace's summed action log-prob
        over the logits, on the untrained policy: d logp(a|row)/d row[a'] is
        1[a' == a] - softmax(row)[a'], and gradients add across steps of the
        same context. Pure function of the policy and the traces."""
        out = []
        for trace in traces:
            grads: dict[int, list[float]] = {}
            for step in trace.steps:
                row = self.logits[step.context]
                top = max(row)
                total = sum(math.exp(v - top) for v in row)
                probs = [math.exp(v - top) / total for v in row]
                grad = grads.setdefault(step.context, [0.0] * ACTIONS)
                for action in range(ACTIONS):
                    grad[action] += (1.0 if action == step.action else 0.0) - probs[action]
            out.append(sum(value * value for grad in grads.values() for value in grad))
        return out

    def solve(self, task_id: str) -> bool:
        kinds = map(int, task_id.split("-")[1:])
        return all(max(range(ACTIONS), key=self.logits[k].__getitem__) == _RIGHT[k] for k in kinds)


def run_synthetic(seeds: Sequence[int], budgets: Sequence[int] = BUDGETS) -> dict[str, Any]:
    holdout = synthetic_holdout()
    return run_ablation(
        synthetic_pool(max(budgets), seed=0),
        ToyPolicy,
        lambda policy: {task: policy.solve(task) for task in holdout},
        holdout=holdout,
        budgets=budgets,
        seeds=seeds,
        source="synthetic",
    )


def describe_pool(pool: Sequence[Trace], budgets: Sequence[int] = BUDGETS) -> dict[str, Any]:
    """Can this pool fill the budgets and tell the arms apart? Trains nothing."""
    return {
        "schema": SCHEMA,
        "traces": len(pool),
        "tasks": len({t.task_id for t in pool}),
        "budgets": [
            {
                "budget": budget,
                "solved": sum(t.solved for t in traces),
                "steps": sum(len(t.steps) for t in traces),
                "steps_credited_differently": credited_differently(traces),
            }
            for budget, traces in nested_plan(pool, budgets, 0).items()
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="run the CPU toy end to end")
    mode.add_argument("--pool", type=Path, help="check a real trace pool; trains nothing")
    parser.add_argument("--seeds", type=int, default=9, help="number of seeds for --synthetic (odd)")
    parser.add_argument("--budgets", type=int, nargs="+", default=BUDGETS, help="trace budgets")
    parser.add_argument("--output", type=Path, help="also write the JSON report here")
    args = parser.parse_args(argv)
    try:
        if args.synthetic:
            report = run_synthetic(range(args.seeds), args.budgets)
        else:
            report = describe_pool(load_pool(args.pool), args.budgets)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
