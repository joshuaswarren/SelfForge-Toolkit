"""Gen-8.2: the trace budget, not the number of attempts, is the unit of cost."""

import json
import sys
from collections import Counter
from pathlib import Path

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
            (True, 1): n // 5, (True, 2): n // 5,
            (False, 1): 3 * n // 10, (False, 2): 3 * n // 10,
        }


def test_slicer_refuses_underfill_or_reuse():
    pool = [trace(i) for i in range(100)]
    with pytest.raises(ValueError, match="cannot fill"):
        lab.stratified_plan(pool)
    with pytest.raises(ValueError, match="duplicate"):
        lab.stratified_plan(pool + pool, budgets=(100,))
    with pytest.raises(ValueError, match="budget"):
        lab.stratified_plan(pool, budgets=(0,))


def test_real_forward_score_survives_loading_and_conflicts_are_refused(tmp_path):
    row = {"task_id": "public", "forward_verifier_score": 0.75, "trace": {
        "prompt_messages": [{"role": "user", "content": "question"}],
        "turns_detail": [{"response": "answer", "verdict": "pass"}], "solved": True,
    }}
    path = tmp_path / "pool.jsonl"
    path.write_text(json.dumps(row) + "\n")
    assert load_pool(path)[0].forward_verifier_score == 0.75
    with path.open("a") as out:
        print(json.dumps(dict(row, forward_verifier_score=0.1)), file=out)
    with pytest.raises(ValueError, match="conflicting"):
        load_pool(path)
