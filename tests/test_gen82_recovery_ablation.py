"""Matched, verified self-samples; held-out tasks never supply training signals."""

import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import gen82_recovery_ablation as runner

HOLDOUT = {"h1": "one", "h2": "one", "h3": "two"}


def episodes():
    # A first-try solve, a recovered failure, and a failure even with guidance.
    answers = iter(["accepted", "broken", "fixed", "wrong", "still wrong"])

    def verify(task, action):
        good = action in {"accepted", "fixed"}
        return {"verdict": "pass" if good else "fail", "reason": "uniform: shape (3,) != (5,)"}

    return runner.collect(
        {"public": "solve"}, lambda _: next(answers), verify, holdout=HOLDOUT, count=3, seed=1
    )


def test_equal_slots_localize_strip_and_reject_without_refill(monkeypatch):
    monkeypatch.setenv("SELFFORGE_VERIFIER_DEBUG", "1")
    traces = episodes()
    assert [t.solved for t in traces] == [True, True, False]
    batches = runner.training_batches(traces)
    causal, distill, reject = (batches[arm] for arm in runner.ARMS)
    assert causal[1] == distill[1] == [2.5, 0, 2.5, 0, 0]
    assert reject[1] == [5, 0, 0, 0, 0]
    assert causal[0][2].action == distill[0][2].action == "fixed"
    assert [m["content"] for m in causal[0][2].context] == [
        "solve",
        "broken",
        runner.HINT_MARKER + "\nuniform: shape mismatch",
    ]
    for steps, weights in [distill, reject]:
        assert all(step.context == [{"role": "user", "content": "solve"}] for step in steps)
        assert len(steps) == len(weights) == 5
    assert "fixed" not in [step.action for step in reject[0]]
    assert all(sum(weights) == pytest.approx(5) for _, weights in batches.values())


@pytest.mark.parametrize("echo", [runner.HINT_MARKER, "Uniform: SHAPE_misMatch!"])
def test_distillation_refuses_echoes_even_if_verified(echo):
    first, repair, _ = episodes()
    leaked = replace(repair, steps=(repair.steps[0], replace(repair.steps[1], action=echo)))
    with pytest.raises(ValueError, match="hint leaked"):
        runner.training_batches([first, leaked])


def test_only_verified_attempts_count_and_repeats_are_charged():
    def collect(verdict):
        return runner.collect(
            {"public": "solve"}, lambda _: "repeat", lambda *_: verdict, holdout=HOLDOUT, count=3, seed=0
        )

    for bad in [None, {}, {"verdict": True}, {"verdict": "unknown"}]:
        with pytest.raises(ValueError, match="verification"):
            collect(bad)
    with pytest.raises(ValueError, match="verifier unavailable"):
        collect({"verdict": "fail", "reason": "verifier worker could not start: out of memory"})
    traces = collect({"verdict": "fail"})
    assert len({t.trace_id for t in traces}) == 3
    assert sum(len(t.steps) for t in traces) == 6
    with pytest.raises(ValueError, match="unaided passes"):
        runner.training_batches(traces)


@pytest.mark.parametrize("prompts", [{"h1": "train"}, {"v5-hld-011": "other"}, {"public": "see apl-hld-001"}])
def test_holdout_leaks_fail_before_sampling(prompts):
    with pytest.raises(ValueError, match="held-out"):
        runner.collect(prompts, pytest.fail, pytest.fail, holdout=HOLDOUT, count=2, seed=0)


def test_repair_cannot_be_reattributed_to_another_prompt():
    first, repair, _ = episodes()
    clean, guided = repair.steps
    wrong = replace(clean, context=[{"role": "user", "content": "another task"}])
    with pytest.raises(ValueError, match="original draw"):
        runner.training_batches([first, replace(repair, steps=(wrong, guided))])


@pytest.mark.parametrize("leak", ["first", "feedback", "repair"])
def test_heldout_content_never_reaches_verifier_or_retry(leak):
    def sample(messages):
        if len(messages) > 1:
            assert leak == "repair", "contaminated context reached the sampler"
        return "apl-hld-001" if leak == "first" or len(messages) > 1 else "broken"

    def verify(task, action):
        assert action == "broken", "contaminated action reached the verifier"
        return {"verdict": "fail", "reason": "apl-hld-001" if leak == "feedback" else "wrong"}

    with pytest.raises(ValueError, match="held-out"):
        runner.collect({"public": "solve"}, sample, verify, holdout=HOLDOUT, count=1, seed=0)


def test_task_order_is_seeded_by_pass_not_by_repair_outcomes():
    prompts = {f"public-{i}": f"solve {i}" for i in range(7)}

    def order(verdict, count):
        traces = runner.collect(
            prompts, lambda _: "draw", lambda *_: {"verdict": verdict},
            holdout=HOLDOUT, count=count, seed=7,
        )
        return [t.task_id for t in traces]

    tasks = order("fail", 14)
    assert set(tasks[:7]) == set(tasks[7:]) == set(prompts)
    assert order("pass", 10) == tasks[:10]


def test_preflight_all_cells_before_training():
    traces = episodes()
    for pool, budgets, seeds, tasks in [
        (traces, [4], [0], HOLDOUT),
        (traces, [1, 3], [0], HOLDOUT),  # no recoveries in first budget
        (traces + traces, [3], [0], HOLDOUT),
        (traces, [3], [0, 1], HOLDOUT),
        (traces, [3], [1, 1, 1], HOLDOUT),
        (traces, [3], [0], {"public": "held"}),
    ]:
        with pytest.raises(ValueError):
            runner.run_ablation(pool, pytest.fail, holdout=tasks, budgets=budgets, seeds=seeds)


def test_paired_majority_by_benchmark_not_seed_or_task_order():
    seen = []

    def train_eval(seed, steps, weights):
        seen.append(seed)
        guided = len(steps[2].context) > 1
        return {"h3": not guided, "h2": False, "h1": guided and seed != 2}

    report = runner.run_ablation(episodes(), train_eval, holdout=HOLDOUT, budgets=[3])
    assert seen == [0, 1, 2] * 3
    assert report["holdout_tasks"] == {"one": 2, "two": 1}
    assert report["slices"][0]["verified_attempts"] == 5
    causal, distill, reject = report["results"]
    assert [r["accepted"] for r in [causal, distill, reject]] == [2, 2, 1]
    assert causal["solve_rate_by_seed"] == [1 / 3, 1 / 3, 0]
    assert causal["solve_rate_by_benchmark"] == {"one": 0.5, "two": 0}
    assert distill["solve_rate_by_benchmark"] == {"one": 0, "two": 1}
    assert len(report["comparisons"]) == 6
    assert report["alpha_per_comparison"] == pytest.approx(0.05 / 6)
    pairs = {
        c["benchmark"]: (c["arm_only"], c["other_only"])
        for c in report["comparisons"]
        if c["arm"] == runner.DISTILL and c["against"] == runner.CAUSAL
    }
    assert pairs == {"one": (0, 1), "two": (1, 0)}


@pytest.mark.parametrize("result", [{}, {"h1": 1, "h2": False, "h3": True}])
def test_incomplete_or_ambiguous_grades_rejected(result):
    with pytest.raises(ValueError, match="held-out"):
        runner.run_ablation(episodes(), lambda *_: result, holdout=HOLDOUT, budgets=[3])


def test_real_path_samples_frozen_student_then_fresh_adapters(monkeypatch):
    public = SimpleNamespace(task_id="public")
    base = object()
    answers = iter(["good", "bad", "repaired"])
    events = []

    class Policy:
        def __init__(self, model, tokenizer, seed):
            assert model is base
            events.append(("open", seed))

        def reply(self, messages, limit, *, sample=False):
            assert sample and limit == 1024 and messages[0]["content"] == "train"
            events.append("sample")
            return next(answers)

        def train(self, steps, weights, *, sft):
            assert sft and len(steps) == 3
            events.append("train")

        def close(self):
            events.append("close")

    def verify(action, task):
        assert task is public
        return {"verdict": "fail" if action == "bad" else "pass"}

    monkeypatch.setattr(runner.v5, "load_tasks_v5", lambda: [public])
    monkeypatch.setattr(runner.v5, "task_prompt_v5", lambda task: "train")
    monkeypatch.setattr(runner.v5, "verify_v5_pair", verify)
    monkeypatch.setattr(runner.lab, "heldout_tasks", lambda: HOLDOUT)
    monkeypatch.setitem(
        sys.modules,
        "ablation_lora_policy",
        SimpleNamespace(
            load_model=lambda *_: (base, None),
            LoraPolicy=Policy,
            solve_heldout=lambda *_args, **_kwargs: dict.fromkeys(HOLDOUT, False),
        ),
    )
    traces, evaluate, tasks = runner._real("checkpoint", count=2, seed=7)
    runner.run_ablation(traces, evaluate, holdout=tasks, budgets=[2], seeds=[42])
    assert (
        events == [("open", 7), "sample", "sample", "sample", "close"] + [("open", 42), "train", "close"] * 3
    )


def test_cli_deterministic_nine_cells_exact_nested_prefixes(tmp_path, capsys):
    path = tmp_path / "result.json"
    assert runner.main(["--dry-run", "--output", str(path)]) == 0
    assert path.read_text() == capsys.readouterr().out
    report = json.loads(path.read_text())
    assert report["source"] == "synthetic" and report["model"] is None
    assert Counter((r["arm"], r["budget"]) for r in report["results"]) == Counter(
        (arm, n) for arm in runner.ARMS for n in [100, 500, 2000]
    )
    ids = report["slices"][-1]["trace_ids"]
    assert len(set(ids)) == 2000
    for n, entry in zip([100, 500, 2000], report["slices"], strict=True):
        assert entry["budget"] == n and entry["trace_ids"] == ids[:n]
    runner.main(["--dry-run", "--budgets", "100"])
    small = json.loads(capsys.readouterr().out)
    assert small["slices"] == report["slices"][:1]
    assert small["results"] == report["results"][:3]
    assert len(report["comparisons"]) == 9


@pytest.mark.parametrize(
    "args", [[], ["--dry-run", "--budgets", "99"], ["--model", "unused", "--seeds", "2"]]
)
def test_invalid_cli_refused(args):
    with pytest.raises(SystemExit) as exc:
        runner.main(args)
    assert exc.value.code == 2
