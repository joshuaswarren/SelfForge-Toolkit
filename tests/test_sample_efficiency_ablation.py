"""CPU tests for the held-out causal-localization vs sparse-outcome ablation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import optbench_apple  # noqa: E402
import optbench_apple_eval  # noqa: E402
import optbench_apple_heldout  # noqa: E402
import optbench_v5  # noqa: E402
import optbench_v5h  # noqa: E402
import sample_efficiency_ablation as ablation  # noqa: E402
from token_accounting import TokenSample  # noqa: E402

Step, Trace = ablation.Step, ablation.Trace


def _row(task_id="oa-pub-001", verdicts=("fail", "pass"), prompt="write a kernel", tag=""):
    """One ``optbench_apple_eval.py --trace-out`` row."""
    messages = [{"role": "user", "content": prompt}]
    turns = []
    for i, verdict in enumerate(verdicts):
        turns.append({"turn": i + 1, "response": f"try {i}{tag}", "verdict": verdict, "reason": None})
        if i + 1 < len(verdicts):
            messages += [
                {"role": "assistant", "content": f"try {i}{tag}"},
                {"role": "user", "content": "it failed"},
            ]
    solved = verdicts[-1] == "pass"
    return {
        "task_id": task_id,
        "solved": solved,
        "trace": {"prompt_messages": messages, "turns_detail": turns, "solved": solved},
    }


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


# --- what may be trained on, and what is scored -----------------------------


def test_holdout_is_every_v5h_and_apple_heldout_task():
    holdout = ablation.heldout_tasks()
    assert sorted(holdout) == sorted(
        [f"v5-hld-{i:03d}" for i in range(1, 43)] + [f"apl-hld-{i:03d}" for i in range(1, 21)]
    )
    assert set(holdout.values()) == {"optbench-v5h", "optbench-apple-heldout"}


@pytest.mark.parametrize(
    "task_id", ["v5-hld-001", "v5-cfm-001", "oa-cfm-001", "apl-hld-001", "apl-knw-001"]
)
def test_pool_refuses_held_out_and_private_task_ids(tmp_path, task_id):
    with pytest.raises(ValueError, match="held-out"):
        ablation.load_pool(_write(tmp_path / "p.jsonl", [_row(task_id)]))


def test_pool_refuses_held_out_text_under_another_id(tmp_path):
    for prompt in (
        optbench_v5.task_prompt_v5(optbench_v5h.load_tasks_v5h()[0]),
        optbench_apple_heldout.task_prompt(optbench_apple_heldout.load_tasks_apple()[0]),
    ):
        with pytest.raises(ValueError, match="held-out"):
            ablation.load_pool(_write(tmp_path / "p.jsonl", [_row(prompt=prompt)]))


def test_pool_accepts_every_public_task_prompt(tmp_path):
    rows = [_row(t.task_id, prompt=optbench_apple.task_prompt_apple(t)) for t in optbench_apple.load_tasks_apple()]
    rows += [_row(t.task_id, prompt=optbench_v5.task_prompt_v5(t)) for t in optbench_v5.load_tasks_v5()]
    assert len(ablation.load_pool(_write(tmp_path / "p.jsonl", rows))) == len(rows) == 273


def test_pool_reads_what_the_apple_eval_really_writes(tmp_path):
    task = optbench_apple.load_tasks_apple()[0]
    replies = iter(["```python\nbad\n```", "```python\ngood\n```"])
    sample = TokenSample(1, 1, 0, 2, False)
    row = optbench_apple_eval.run_task_eval(
        task,
        lambda messages, max_tokens: (next(replies), sample, 0.0),
        lambda source, _task: {"verdict": "pass" if "good" in source else "fail", "speedup": 99.0},
        turns=3,
        include_trace=True,
    )
    (trace,) = ablation.load_pool(_write(tmp_path / "p.jsonl", [row]))
    assert trace.task_id == task.task_id and trace.solved
    assert [s.ok for s in trace.steps] == [False, True]
    assert [len(s.context) for s in trace.steps] == [1, 3]  # each attempt sees only what came before it
    assert "bad" in trace.steps[0].action and "good" in trace.steps[1].action


def _attempt(turn, verdict, source, *, sample=0, minute=0, reason=None, task_id="rsi3-train-001"):
    """One row of the RSI-3 runner's ``all-attempts-*.jsonl``."""
    return {
        "ts": f"2026-12-22T00:{minute:02d}:{turn:02d}+00:00", "task_id": task_id, "sample": sample, "turn": turn,
        "verdict": verdict, "reason": reason, "prompt": "write a kernel", "source": source,
    }


def test_pool_rebuilds_episodes_from_the_rsi_attempt_log(tmp_path):
    rows = [  # interleaved samples, and the same (task, sample) again in a later epoch
        _attempt(1, "fail", "a1", reason="uniform: output mismatch"),
        _attempt(1, "pass", "b1", sample=1),
        _attempt(2, "pass", "a2"),
        _attempt(1, "fail", "c1", minute=9, reason="no"),
        _attempt(2, "fail", "c2", minute=9, reason="no"),
    ]
    pool = ablation.load_pool(_write(tmp_path / "p.jsonl", rows[::-1]))  # file order does not matter
    assert sorted(([s.action for s in t.steps], [s.ok for s in t.steps], t.solved) for t in pool) == [
        (["a1", "a2"], [False, True], True),
        (["b1"], [True], True),
        (["c1", "c2"], [False, False], False),
    ]
    second = next(t for t in pool if t.steps[0].action == "a1").steps[1]
    assert [m["role"] for m in second.context] == ["user", "assistant", "user"]
    assert second.context[1]["content"] == "a1"
    assert second.context[2]["content"] == (  # what the runner's feedback_msg sent
        "Verification failed: uniform: output mismatch. Rewrite forward() completely to fix it — output ONLY "
        "the function, no explanation, no markdown fences."
    )


def test_rsi_episodes_that_would_mislead_training_are_left_out(tmp_path, capsys):
    gpu = "RuntimeError: Unexpected error from cudaGetDeviceCount(). Error 101: invalid device ordinal"
    rows = [
        _attempt(1, "fail", "good code", minute=1, reason=gpu),  # the verifier's fault, not the model's
        _attempt(1, "fail", "", minute=2, reason="no_forward"),  # the reply was not kept
        _attempt(1, "fail", "slow", minute=3, reason="speedup 0.9x"),  # its feedback cannot be rebuilt
        _attempt(2, "pass", "faster", minute=3),
        _attempt(2, "pass", "orphan", minute=4, sample=7),  # first attempt missing
        _attempt(1, "pass", "kept", minute=5),
        _attempt(1, "pass", "kept", minute=6),  # duplicate
    ]
    (trace,) = ablation.load_pool(_write(tmp_path / "p.jsonl", rows))
    assert trace.steps[0].action == "kept"
    assert "kept 1 of 6 traces (1 duplicate, 4 unusable)" in capsys.readouterr().err


def test_pool_drops_duplicates_and_refuses_malformed_rows(tmp_path):
    assert len(ablation.load_pool(_write(tmp_path / "p.jsonl", [_row(), _row()]))) == 1
    with pytest.raises(ValueError, match="trace"):
        ablation.load_pool(_write(tmp_path / "p.jsonl", [{"task_id": "oa-pub-001", "solved": True}]))
    odd = _row()
    odd["trace"]["turns_detail"][0]["verdict"] = "timeout"
    with pytest.raises(ValueError, match="verdict"):
        ablation.load_pool(_write(tmp_path / "p.jsonl", [odd]))
    short = _row()
    short["trace"]["prompt_messages"].pop()
    with pytest.raises(ValueError, match="messages"):
        ablation.load_pool(_write(tmp_path / "p.jsonl", [short]))


def test_trace_outcome_must_match_its_steps():
    with pytest.raises(ValueError, match="solved"):
        Trace("t", "a", True, (Step(0, 0, False),))
    with pytest.raises(ValueError, match="solved"):
        Trace("t", "a", False, (Step(0, 0, True),))
    with pytest.raises(ValueError, match="no failed step"):
        Trace("t", "a", False, (Step(0, 0, True), Step(0, 0, None)))


# --- the arms ---------------------------------------------------------------


def test_only_credit_differs_between_arms():
    trace = Trace("t", "a", False, (Step(0, 0, True), Step(1, 0, False), Step(2, 0, None)))
    assert ablation.raw_credit(trace, "sparse_outcome", 0) == [-1.0, -1.0, -1.0]
    assert ablation.raw_credit(trace, "causal_localization", 0) == [1.0, -1.0, 0.0]
    shuffles = {tuple(ablation.raw_credit(trace, "shuffled_localization", s)) for s in range(50)}
    assert all(sorted(s) == [-1.0, 0.0, 1.0] for s in shuffles)
    assert len(shuffles) == 6  # every placement occurs, so location carries no information


def test_credit_is_centred_and_scaled_the_same_way_for_every_arm():
    pool = ablation.synthetic_pool(300, seed=0)
    engagement = [1.0 + (i % 7) / 10 for i, _ in enumerate(pool)]
    for arm in ablation.ARMS:
        extra = {"engagement": engagement} if arm == "fisher_catalyzed" else {}
        used = [c for c in ablation.advantages(pool, arm, 0, **extra) if c]
        assert sum(used) / len(used) == pytest.approx(0, abs=1e-9)
        assert sum(c * c for c in used) / len(used) == pytest.approx(1)


def test_constant_fisher_engagement_reduces_to_sparse_outcome():
    pool = ablation.synthetic_pool(120, seed=0)
    flat = ablation.advantages(pool, "fisher_catalyzed", 0, [2.5] * len(pool))
    assert flat == ablation.advantages(pool, "sparse_outcome", 0)


def test_all_failed_sparse_cell_gives_no_signal_instead_of_crashing():
    pool = [Trace(str(i), "a", False, (Step(0, 0, True), Step(1, 0, False))) for i in range(3)]
    assert ablation.advantages(pool, "sparse_outcome", 0) == [0.0] * 6


def test_all_unjudged_cell_gives_no_signal_instead_of_crashing():
    # Every step unjudged (ok is None, e.g. the first error stopped the
    # verifier): the judged set is empty, so there is nothing to centre.
    pool = [Trace(str(i), "a", False, (Step(0, 0, None), Step(1, 0, None))) for i in range(3)]
    for arm in ("causal_localization", "shuffled_localization"):
        assert ablation.advantages(pool, arm, 0) == [0.0] * 6


# --- the run ----------------------------------------------------------------


class Recorder:
    """A policy that records what it was trained on. The constant sensitivity
    makes the fisher_catalyzed arm an exact upscale of sparse_outcome: the
    runner wiring is what these tests check, not the mechanism."""

    def __init__(self, seed):
        self.seed = seed
        self.sensitivity_calls = []

    def train(self, steps, credit):
        self.steps, self.credit = list(steps), list(credit)

    def sensitivity(self, traces):
        self.sensitivity_calls.append(list(traces))
        return [2.5] * len(traces)


def test_arms_share_traces_seed_and_exact_budget():
    pool = ablation.synthetic_pool(60, seed=0)
    seen = []

    def evaluate(policy):
        seen.append(policy)
        return {"h1": True}

    ablation.run_ablation(pool, Recorder, evaluate, holdout={"h1": "x"}, budgets=(10, 50), seeds=(3,))
    assert len(seen) == 2 * len(ablation.ARMS)
    for cells, budget in ((seen[: len(ablation.ARMS)], 10), (seen[len(ablation.ARMS):], 50)):
        assert {p.seed for p in cells} == {3}
        assert len({tuple(map(str, p.steps)) for p in cells}) == 1  # same traces for every arm
        assert len(cells[0].steps) == budget * ablation.SLOTS
        assert cells[0].credit != cells[1].credit
    assert seen[len(ablation.ARMS)].steps[: 10 * ablation.SLOTS] == seen[0].steps  # nesting


def test_run_refuses_incomplete_or_leaky_evaluation():
    pool = ablation.synthetic_pool(20, seed=0)
    run = ablation.run_ablation
    with pytest.raises(ValueError, match="held-out results"):
        run(pool, Recorder, lambda p: {"h1": True}, holdout={"h1": "x", "h2": "x"}, budgets=(10,), seeds=(0,))
    with pytest.raises(ValueError, match="held-out results"):  # the default is all 62 real tasks
        run(pool, Recorder, lambda p: {"v5-hld-001": True}, budgets=(10,), seeds=(0,))
    with pytest.raises(ValueError, match="in the training pool"):
        run(pool, Recorder, lambda p: {}, holdout={pool[0].task_id: "x"}, budgets=(10,), seeds=(0,))
    with pytest.raises(ValueError, match="cannot fill"):
        run(pool, Recorder, lambda p: {}, holdout={"h": "x"}, budgets=(21,), seeds=(0,))
    with pytest.raises(ValueError, match="odd"):
        run(pool, Recorder, lambda p: {}, holdout={"h": "x"}, budgets=(10,), seeds=(0, 1))


def test_an_interrupted_run_resumes_without_repeating_finished_cells(tmp_path):
    pool, log = ablation.synthetic_pool(60, seed=0), tmp_path / "cells.jsonl"
    calls = []

    def run(stop_after=99, **kwargs):
        calls.clear()

        def evaluate(policy):
            if len(calls) == stop_after:
                raise KeyboardInterrupt
            calls.append(policy)
            return {"h1": policy.credit[0] > 0, "h2": True}

        return ablation.run_ablation(
            pool, Recorder, evaluate, holdout={"h1": "x", "h2": "x"}, budgets=(10, 50), seeds=(0,), **kwargs)

    whole = run(policy_name="m")
    assert len(calls) == 2 * len(ablation.ARMS) and whole["policy"] == "m"
    with pytest.raises(KeyboardInterrupt):
        run(stop_after=4, policy_name="m", checkpoint=log)
    resumed = run(policy_name="m", checkpoint=log)
    assert resumed == whole and len(calls) == 2 * len(ablation.ARMS) - 4
    run(policy_name="other model", checkpoint=log)
    assert len(calls) == 2 * len(ablation.ARMS)  # another policy never reuses these results


def test_pool_where_the_arms_agree_is_refused():
    # One attempt per trace: localization and outcome are the same signal.
    pool = [Trace(str(i), "a", bool(i % 2), (Step(i, 0, bool(i % 2)),)) for i in range(10)]
    with pytest.raises(ValueError, match="same credit"):
        ablation.run_ablation(pool, Recorder, lambda p: {}, holdout={"h": "x"}, budgets=(10,), seeds=(0,))


def test_comparison_uses_tasks_not_seeds_as_the_sample():
    pool = ablation.synthetic_pool(20, seed=0)
    holdout = {f"h{i}": "x" for i in range(10)}
    calls = iter(range(99))

    def evaluate(policy):  # causal is the first arm of each seed and solves everything
        return dict.fromkeys(holdout, next(calls) % 4 == 0)  # 4 arms: cells 0 and 4

    report = ablation.run_ablation(pool, Recorder, evaluate, holdout=holdout, budgets=(10,), seeds=(0, 1, 2))
    vs_sparse = next(c for c in report["comparisons"]
                     if c["arm"] == "causal_localization" and c["against"] == "sparse_outcome")
    assert (vs_sparse["causal_only"], vs_sparse["other_only"]) == (10, 0)  # 10 tasks, not 30 task-seeds
    assert vs_sparse["p_value"] == pytest.approx(2 / 2**10)
    assert vs_sparse["significant"] is True
    assert report["budget_to_match_sparse_max"]["causal_localization"] == 10
    # the fourth arm is compared against both controls too, under the widened alpha
    fisher = [c for c in report["comparisons"] if c["arm"] == "fisher_catalyzed"]
    assert {c["against"] for c in fisher} == {"sparse_outcome", "shuffled_localization"}
    assert report["alpha_per_comparison"] == pytest.approx(ablation.wc.sidak_alpha(0.05, 4))


def test_synthetic_run_is_deterministic_and_scored_on_unseen_tasks():
    pool = ablation.synthetic_pool(2000, seed=0)
    holdout = ablation.synthetic_holdout()
    assert not {t.task_id for t in pool} & set(holdout)
    first = ablation.run_synthetic(seeds=(0, 1, 2))
    assert first == ablation.run_synthetic(seeds=(0, 1, 2))
    rate = {(r["budget"], r["arm"]): r["solve_rate"] for r in first["results"]}
    assert set(rate) == {(b, a) for b in (100, 500, 2000) for a in ablation.ARMS}
    assert rate[2000, "sparse_outcome"] > rate[100, "sparse_outcome"]  # the toy policy really learns
    assert first["source"] == "synthetic" and "not an OptBench result" in first["note"]


# --- CLI --------------------------------------------------------------------


def _cli(*args):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "sample_efficiency_ablation.py"), *map(str, args)],
        capture_output=True, text=True, timeout=120, check=False,
    )


def test_cli_checks_a_real_pool_without_training(tmp_path):
    rows = [_row(verdicts=("fail", "pass") if i % 2 else ("fail", "fail"), tag=f" {i}") for i in range(2000)]
    result = _cli("--pool", _write(tmp_path / "p.jsonl", rows))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["traces"] == 2000 and [b["budget"] for b in report["budgets"]] == [100, 500, 2000]
    last = report["budgets"][-1]
    assert (last["solved"], last["steps"], last["steps_credited_differently"]) == (1000, 4000, 1000)
    small = _cli("--pool", _write(tmp_path / "small.jsonl", rows[:50]))
    assert small.returncode == 2 and "cannot fill" in small.stderr
    smaller = _cli("--pool", tmp_path / "small.jsonl", "--budgets", 10, 50)
    assert smaller.returncode == 0, smaller.stderr
    assert [b["budget"] for b in json.loads(smaller.stdout)["budgets"]] == [10, 50]
    single = _cli("--pool", _write(tmp_path / "single.jsonl", [_row(verdicts=("pass",), tag=f" {i}") for i in range(2000)]))
    assert single.returncode == 2 and "same credit" in single.stderr


def test_cli_synthetic_writes_the_report(tmp_path):
    out = tmp_path / "r.json"
    result = _cli("--synthetic", "--seeds", 1, "--output", out)
    assert result.returncode == 0, result.stderr
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads(result.stdout)


# --- the fisher_catalyzed arm (G15) -----------------------------------------


def test_fisher_raw_credit_is_outcome_credit_until_scaled():
    trace = Trace("t", "a", False, (Step(0, 0, True), Step(1, 0, False), Step(2, 0, None)))
    assert ablation.raw_credit(trace, "fisher_catalyzed", 0) == \
        ablation.raw_credit(trace, "sparse_outcome", 0)
    with pytest.raises(ValueError, match="unknown arm"):
        ablation.raw_credit(trace, "fisher", 0)


def test_fisher_advantages_requires_per_trace_engagement():
    pool = ablation.synthetic_pool(20, seed=0)
    with pytest.raises(ValueError, match="engagement"):
        ablation.advantages(pool, "fisher_catalyzed", 0)
    with pytest.raises(ValueError, match="engagement"):
        ablation.advantages(pool, "fisher_catalyzed", 0, [1.0] * (len(pool) - 1))
    with pytest.raises(ValueError, match="non-negative"):
        ablation.advantages(pool, "fisher_catalyzed", 0, [1.0] * (len(pool) - 1) + [-2.0])
    with pytest.raises(ValueError, match="non-negative"):
        ablation.advantages(pool, "fisher_catalyzed", 0, [float("nan")] * len(pool))
    with pytest.raises(ValueError, match="identically zero"):
        ablation.advantages(pool, "fisher_catalyzed", 0, [0.0] * len(pool))


def test_fisher_scaling_moves_sensitive_traces_more():
    # same structure, different engagement: a sensitive solved trace earns a
    # larger positive advantage than an insensitive solved one, and a
    # sensitive failed trace a larger negative one — ordering, not magnitude,
    # because the shared centering/scaling is affine.
    pool = [Trace("lo", "a", True, (Step(0, 0, True),)),
            Trace("hi", "a", True, (Step(1, 0, True),)),
            Trace("bad", "a", False, (Step(2, 0, True), Step(3, 0, False)))]
    got = ablation.advantages(pool, "fisher_catalyzed", 0, [1.0, 3.0, 2.0])
    assert got[1] > got[0] > 0.0  # the sensitive solve moved further up
    assert got[2] < 0.0


def test_toy_sensitivity_is_the_exact_squared_gradient():
    import math as m

    policy = ablation.ToyPolicy(seed=11)
    trace = Trace("t", "a", True, (Step(0, 1, True), Step(0, 0, True)))
    got = policy.sensitivity([trace])[0]
    # hand computation: both steps sit on context 0, so their d logp / d row
    # gradients add on that one row before squaring
    row = policy.logits[0]
    top = max(row)
    probs = [m.exp(v - top) / sum(m.exp(v - top) for v in row) for v in row]
    grad = [0.0] * ablation.ACTIONS
    for action in (1, 0):
        for a in range(ablation.ACTIONS):
            grad[a] += (1.0 if a == action else 0.0) - probs[a]
    assert got == pytest.approx(sum(v * v for v in grad))


def test_runner_refuses_a_policy_without_sensitivity():
    pool = ablation.synthetic_pool(20, seed=0)
    holdout = {f"h{i}": "x" for i in range(5)}

    class NoSensitivity:
        def __init__(self, seed):
            self.seed = seed

        def train(self, steps, credit):
            pass

    with pytest.raises(ValueError, match="sensitivity"):
        ablation.run_ablation(pool, NoSensitivity, lambda p: dict.fromkeys(holdout, True),
                              holdout=holdout, budgets=(10,), seeds=(0,))


def test_runner_measures_sensitivity_before_training_the_fresh_policy(tmp_path):
    pool = ablation.synthetic_pool(30, seed=0)
    holdout = {f"h{i}": "x" for i in range(4)}
    order = []

    class Measured(Recorder):
        def __init__(self, seed):
            super().__init__(seed)
            self.local = []

        def sensitivity(self, traces):
            self.local.append("sensitivity")
            return [1.0 + i / len(traces) for i, _ in enumerate(traces)]

        def train(self, steps, credit):
            self.local.append("train")
            super().train(steps, credit)

    checkpoint = tmp_path / "cells.jsonl"
    policies = []
    report = ablation.run_ablation(pool, Measured,
                                   lambda p: (policies.append(p), dict.fromkeys(holdout, True))[1],
                                   holdout=holdout, budgets=(10,), seeds=(0,),
                                   checkpoint=checkpoint)
    # exactly one policy is the fisher cell: sensitivity ran, then training,
    # and nothing else on that policy before or between
    measured = [p for p in policies if p.local and p.local[0] == "sensitivity"]
    assert len(measured) == 1
    assert measured[0].local == ["sensitivity", "train"]
    assert all(p.local == ["train"] for p in policies if p is not measured[0])
    order.clear()
    order.extend(measured[0].local)
    row = next(r for r in report["results"] if r["arm"] == "fisher_catalyzed")
    assert row["fisher_backward_used"] == pytest.approx(10.0)  # 10 traces at budget 10
    assert row["verdicts_used"] == pytest.approx(10.0)  # outcome verdicts, as sparse
    # the checkpoint carries the cost, so a resumed run reports it too
    rerun = ablation.run_ablation(pool, Measured, lambda p: dict.fromkeys(holdout, True),
                                  holdout=holdout, budgets=(10,), seeds=(0,),
                                  checkpoint=checkpoint)
    rerun_row = next(r for r in rerun["results"] if r["arm"] == "fisher_catalyzed")
    assert rerun_row["fisher_backward_used"] == pytest.approx(10.0)
    assert len(json.loads(checkpoint.read_text().splitlines()[0])["cell"]) == 4
