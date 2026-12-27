"""Gen-8.2: the trace budget, not the number of attempts, is the unit of cost."""

import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import gen82_ablation as lab
from sample_efficiency_ablation import Step, Trace, load_pool


def trace(i):
    solved = i % 5 < 2
    steps = (Step(i, "last", solved),)
    if i % 2:
        steps = (Step(i, "retry", False), *steps)
    return Trace(str(i), "train", solved, steps, forward_verifier_score=i)


def test_stratified_nested_budgets_independent_of_file_order():
    pool = [trace(i) for i in range(3000)]
    plan = lab.stratified_plan(pool, seed=7)
    assert list(plan) == [100, 500, 2000]
    assert plan == lab.stratified_plan(pool[::-1], seed=7)
    assert plan[100] != lab.stratified_plan(pool, seed=8)[100]
    for n, sample in plan.items():
        assert len(sample) == len({t.trace_id for t in sample}) == n
        assert sample == plan[2000][:n]
        assert Counter((t.solved, len(t.steps)) for t in sample) == {
            (True, 1): n // 5,
            (True, 2): n // 5,
            (False, 1): 3 * n // 10,
            (False, 2): 3 * n // 10,
        }


def test_single_rare_trace_is_not_forced_into_every_budget():
    pool = [trace(1)] + [trace(10 * i) for i in range(1999)]
    plan = lab.stratified_plan(pool)
    assert pool[0] not in plan[500] and pool[0] in plan[2000]


def test_slicer_refuses_underfill_or_reuse():
    pool = [trace(i) for i in range(100)]
    assert len(lab.stratified_plan(pool, (1,))[1]) == 1
    with pytest.raises(ValueError, match="cannot fill"):
        lab.stratified_plan(pool)
    with pytest.raises(ValueError, match="duplicate"):
        lab.stratified_plan(pool + pool, budgets=(100,))
    with pytest.raises(ValueError, match="budget"):
        lab.stratified_plan(pool, budgets=(0,))


def test_real_forward_score_survives_loading_and_conflicts_are_refused(tmp_path):
    row = {
        "task_id": "public",
        "forward_verifier_score": 0.75,
        "trace": {
            "prompt_messages": [{"role": "user", "content": "question"}],
            "turns_detail": [{"response": "answer", "verdict": "pass"}],
            "solved": True,
        },
    }
    path = tmp_path / "pool.jsonl"
    path.write_text(json.dumps(row) + "\n")
    assert load_pool(path)[0].forward_verifier_score == 0.75
    with path.open("a") as out:
        print(json.dumps(dict(row, forward_verifier_score=0.1)), file=out)
    with pytest.raises(ValueError, match="conflicting"):
        load_pool(path)
    # JSON true compares equal to 1; it is not a verifier score.
    path.write_text("\n".join(json.dumps(dict(row, forward_verifier_score=s)) for s in [1, True]))
    with pytest.raises(ValueError, match="forward_verifier_score"):
        load_pool(path)


def test_only_the_training_signal_changes_and_tied_ranks_get_equal_weight():
    pool = [trace(0), trace(1), trace(2), replace(trace(6), forward_verifier_score=1)]
    weights = lab.arm_weights(pool)
    outcome, causal, ranked = (weights[arm] for arm in lab.ARMS)
    # A failed attempt in a solved trajectory is imitated only with outcome credit.
    assert outcome[0] == outcome[1] == outcome[2] == outcome[4] > 0
    assert causal[0] == causal[2] == causal[4] > 0 and causal[1] == 0
    assert ranked[1] == ranked[2] == ranked[4] == pytest.approx(2.5 * ranked[0])
    for values in weights.values():
        assert values[3] == 0
        assert sum(values) == pytest.approx(5)


@pytest.mark.parametrize("score", [None, True, "1.0", float("nan"), float("inf")])
def test_no_fallback_to_outcome_when_forward_score_is_bad(score):
    with pytest.raises(ValueError, match="forward_verifier_score"):
        lab.arm_weights([trace(0), trace(1), replace(trace(5), forward_verifier_score=score)])


@pytest.mark.parametrize(
    "tasks, seeds",
    [
        ([], [1]),
        (["h", "h"], [1]),
        (["train"], [1]),
        (["h"], [1, 1, 2]),
        (["h"], [1, 2]),
    ],
)
def test_invalid_pairs_rejected_before_training(tasks, seeds):
    with pytest.raises(ValueError, match="held-out|seeds"):
        lab.run_ablation([trace(i) for i in range(100)], None, holdout=tasks, seeds=seeds, budgets=(100,))


def test_indistinguishable_arms_refused():
    with pytest.raises(ValueError, match="distinct forward"):
        lab.arm_weights([trace(0), replace(trace(1), forward_verifier_score=0)])
    with pytest.raises(ValueError, match="localized"):
        lab.arm_weights([trace(0), trace(6)])


def test_exact_mcnemar_pairs_by_task_not_seed_or_mapping_order():
    pool = [trace(i) for i in range(100)]
    tasks = [f"h{i}" for i in range(10)]
    seen = []

    def train_eval(seed, steps, weights):
        seen.append((seed, list(steps)))
        # Causal wins two seeds, both controls win one: 10 pairs, not 30.
        causal = weights == expected[lab.CAUSAL]
        return dict.fromkeys(reversed(tasks) if causal else tasks, causal == (seed != 2))

    expected = lab.arm_weights(lab.stratified_plan(pool, (100,))[100])
    report = lab.run_ablation(pool, train_eval, holdout=tasks, budgets=(100,))
    assert len(seen) == 9
    assert Counter(s for s, _ in seen) == {0: 3, 1: 3, 2: 3}
    assert all(steps == seen[0][1] and len(steps) == 150 for _, steps in seen)
    assert len(report["comparisons"]) == 3
    assert [r["solve_rate"] for r in report["results"]] == [0, 1, 0]
    assert report["results"][1]["solve_rate_by_seed"] == [1, 1, 0]
    causal = next(c for c in report["comparisons"] if c["arm"] == lab.CAUSAL and c["against"] == lab.OUTCOME)
    assert (causal["arm_only"], causal["other_only"]) == (10, 0)
    assert causal["p_value"] == 2 / 2**10 and causal["significant"]
    assert report["alpha_per_comparison"] == pytest.approx(0.05 / 3)
    tie = next(c for c in report["comparisons"] if c["arm"] == lab.RANKED and c["against"] == lab.OUTCOME)
    assert tie["p_value"] == 1 and not tie["significant"]


def test_paired_discordance_excludes_shared_wins_and_threshold_is_strict():
    wins = {lab.OUTCOME: {"a"}, lab.CAUSAL: {"a", "b", "c", "d"}, lab.RANKED: {"d"}}
    causal, ranked, _ = lab._compare(100, wins, alpha=0.25)
    assert causal["p_value"] == 0.25 and not causal["significant"]
    assert ranked["arm_only"] == ranked["other_only"] == 1


@pytest.mark.parametrize("result", [{}, {"wrong": True}, {"h": 1}])
def test_incomplete_or_non_boolean_results_refused(result):
    with pytest.raises(ValueError, match="held-out"):
        lab.run_ablation([trace(i) for i in range(100)], lambda *_: result, holdout=["h"], budgets=(100,))


@pytest.mark.parametrize("args", [[], ["--model", "no-pool"], ["--dry-run", "--seeds", "2"]])
def test_cli_rejects_missing_mode_missing_pool_or_ambiguous_votes(args):
    with pytest.raises(SystemExit) as exc:
        lab.main(args)
    assert exc.value.code == 2


def test_cli_does_not_publish_a_nonfinite_report(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    monkeypatch.setattr(lab, "_experiment", lambda args: {"solve_rate": float("nan")})
    with pytest.raises(SystemExit):
        lab.main(["--dry-run", "--output", str(path)])
    assert not path.exists()


def test_real_pool_dry_run_only_emits_slices(tmp_path, capsys):
    path = tmp_path / "pool.jsonl"
    with path.open("w") as f:
        for i in range(100):
            print(
                json.dumps(
                    {
                        "task_id": "public",
                        "forward_verifier_score": i,
                        "trace": {
                            "prompt_messages": [{"content": x} for x in ["q", "error", "retry"]],
                            "turns_detail": [
                                {"response": "error", "verdict": "fail"},
                                {"response": str(i), "verdict": "pass"},
                            ],
                            "solved": True,
                        },
                    }
                ),
                file=f,
            )
    lab.main(["--pool", str(path), "--budgets", "100", "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert len(set(plan["slices"][0]["trace_ids"])) == 100
    assert "results" not in plan and "comparisons" not in plan
    with pytest.raises(SystemExit):
        lab.main(["--pool", str(path), "--budgets", "100", "--dry-run", "--output", str(path)])
    assert len(path.read_text().splitlines()) == 100


def test_model_run_reuses_only_the_base_and_unloads_on_grading_failure(monkeypatch):
    loads, cells, closed = [], [], []

    class Policy:
        def __init__(self, base, tokenizer, seed):
            cells.append(self)
            self.reply = seed

        def train(self, steps, weights, *, sft):
            assert sft and len(steps) == len(weights) == 1

        def close(self):
            closed.append(self)

    def load_model(model, device):
        loads.append(model)
        return object(), object()

    def grade(reply, max_tokens):
        if reply:
            raise RuntimeError("grader unavailable")
        return {"h": True}

    monkeypatch.setitem(
        sys.modules,
        "ablation_lora_policy",
        SimpleNamespace(
            LoraPolicy=Policy,
            load_model=load_model,
            solve_heldout=grade,
        ),
    )
    evaluate = lab._lora("test")
    assert evaluate(0, trace(0).steps, [1]) == {"h": True}
    with pytest.raises(RuntimeError, match="grader"):
        evaluate(1, trace(0).steps, [1])
    assert loads == ["test"] and len(cells) == 2 and cells == closed


def test_dry_run_all_nine_cells_deterministic(tmp_path, capsys):
    path = tmp_path / "report.json"
    assert lab.main(["--dry-run", "--output", str(path)]) == 0
    assert path.read_text() == capsys.readouterr().out
    lab.main(["--dry-run"])
    assert path.read_text() == capsys.readouterr().out
    report = json.loads(path.read_text())
    assert report["source"] == "synthetic"
    assert report["slice_seed"] == 0
    assert all(t.startswith("syn-0-") for t in report["slices"][0]["trace_ids"])
    assert {r["arm"] for r in report["results"]} == {
        "outcome_only_sft",
        "causal_localization",
        "forward_verifier_ranked",
    }
    assert Counter(r["budget"] for r in report["results"]) == {100: 3, 500: 3, 2000: 3}
    assert len(report["comparisons"]) == 9
    assert len({r["solve_rate"] for r in report["results"]}) > 1
