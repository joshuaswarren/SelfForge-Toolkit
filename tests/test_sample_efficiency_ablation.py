"""Deterministic synthetic CPU tests for the causal sample-efficiency ablation."""

from __future__ import annotations

import importlib.util
import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "sample_efficiency_ablation.py"
SPEC = importlib.util.spec_from_file_location("sample_efficiency_ablation", SCRIPT)
assert SPEC and SPEC.loader
ablation = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ablation
SPEC.loader.exec_module(ablation)


def _row(task_id: str, schema: str, dataset: str, solved: bool = False):
    return {
        "schema": schema,
        "dataset": dataset,
        "trace_id": f"trace-{task_id}",
        "task_id": task_id,
        "solved": solved,
        "steps": [
            {"action_id": "setup", "causal_error": False},
            {"action_id": "unsafe_math", "causal_error": not solved},
            {"action_id": "writeback", "causal_error": False},
        ],
    }


def test_default_budgets_are_exact_and_nested():
    traces = ablation.synthetic_traces(2000)
    plans = ablation.nested_plan(traces)
    assert ablation.BUDGETS == (100, 500, 2000)
    assert {budget: len(indices) for budget, indices in plans.items()} == {
        100: 100,
        500: 500,
        2000: 2000,
    }
    assert set(plans[100]) < set(plans[500]) < set(plans[2000])
    assert plans == ablation.nested_plan(traces, seed=0)
    assert plans != ablation.nested_plan(traces, seed=1)


def test_schema_adapters_accept_v5h_and_apple_eval_rows():
    v5h = ablation.trace_from_row(
        _row("v5-hld-001", "optbench-v5-eval/1", "joshuaswarren/OptBench-v5"),
        "fallback",
    )
    apple = ablation.trace_from_row(
        _row(
            "oa-hld-001", "optbench-apple-eval/1", "joshuaswarren/OptBench-Apple", True
        ),
        "fallback",
    )
    assert v5h.benchmark == ablation.V5H and v5h.outcome == 0
    assert apple.benchmark == ablation.APPLE and apple.outcome == 1
    assert [step.causal_error for step in v5h.steps] == [False, True, False]
    assert not any(step.causal_error for step in apple.steps)


@pytest.mark.parametrize(
    "row",
    [
        _row("v5-hld-001", "optbench-apple-eval/1", "joshuaswarren/OptBench-v5"),
        _row("oa-hld-001", "optbench-apple-eval/1", "joshuaswarren/OptBench-v5"),
        _row("v5-pub-001", "optbench-v5-eval/1", "joshuaswarren/OptBench-v5"),
    ],
)
def test_schema_adapters_reject_mismatched_task_and_dataset(row):
    with pytest.raises(ValueError):
        ablation.trace_from_row(row, "bad")


def test_schema_adapter_requires_dataset():
    row = _row("v5-hld-001", "optbench-v5-eval/1", "joshuaswarren/OptBench-v5")
    del row["dataset"]
    with pytest.raises(ValueError, match="wrong dataset"):
        ablation.trace_from_row(row, "missing-dataset")


def test_only_credit_assignment_changes_between_arms():
    failed = ablation.trace_from_row(
        _row("v5-hld-001", "optbench-v5-eval/1", "joshuaswarren/OptBench-v5"),
        "fallback",
    )
    sparse = ablation.credit_targets(failed, "sparse_outcome")
    causal = ablation.credit_targets(failed, "causal_localization")
    assert [target for _, _, target in sparse] == [0.0, 0.0, 0.0]
    assert [target for _, _, target in causal] == [1.0, 0.0, 1.0]
    assert [(b, a) for b, a, _ in sparse] == [(b, a) for b, a, _ in causal]


def test_missing_step_label_is_not_inferred_as_correct():
    row = _row("v5-hld-001", "optbench-v5-eval/1", "joshuaswarren/OptBench-v5")
    del row["steps"][0]["causal_error"]
    with pytest.raises(ValueError, match="explicit bool"):
        ablation.trace_from_row(row, "missing-label")


def test_failed_trace_without_causal_annotation_fails_closed():
    row = _row("v5-hld-001", "optbench-v5-eval/1", "joshuaswarren/OptBench-v5")
    for step in row["steps"]:
        step["causal_error"] = False
    with pytest.raises(ValueError, match="lacks a causal error"):
        ablation.trace_from_row(row, "missing-label")


def test_train_holdout_trace_and_task_leakage_are_rejected():
    train = ablation.synthetic_traces(100)
    trace_overlap = [
        ablation.Trace(
            train[0].trace_id,
            "v5-hld-042",
            ablation.V5H,
            1.0,
            (ablation.Step("setup", False),),
        )
    ]
    with pytest.raises(ValueError, match="trace_id overlap"):
        ablation.run_ablation(train, trace_overlap)
    task_overlap = [
        ablation.Trace(
            "new-trace",
            train[0].task_id,
            train[0].benchmark,
            1.0,
            (ablation.Step("setup", False),),
        )
    ]
    with pytest.raises(ValueError, match="task_id overlap"):
        ablation.run_ablation(train, task_overlap)


def test_full_default_budget_ablation_is_deterministic_cpu_and_offline(monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("synthetic ablation must not use the network")

    monkeypatch.setattr(socket, "create_connection", no_network)
    train = ablation.synthetic_traces(2000)
    holdout = ablation.synthetic_traces(64, seed=1, holdout=True)
    first = ablation.run_ablation(train, holdout, source="synthetic")
    second = ablation.run_ablation(train, holdout, source="synthetic")
    assert first == second
    assert len(first["results"]) == 6
    assert {
        (row["arm"], row["budget"], row["traces_used"]) for row in first["results"]
    } == {(arm, budget, budget) for arm in ablation.ARMS for budget in ablation.BUDGETS}
    assert first["source"] == "synthetic"
    for row in first["results"]:
        assert set(row["by_benchmark"]) == {ablation.V5H, ablation.APPLE}
        assert row["steps_seen"] == row["budget"] * 4
        assert "macro_step_label_brier" in row
        assert "brier_score" not in row


def _write_real_rows(path: Path, traces, task_number: int):
    rows = []
    for trace in traces:
        is_v5h = trace.benchmark == ablation.V5H
        rows.append(
            {
                "schema": "optbench-v5-eval/1" if is_v5h else "optbench-apple-eval/1",
                "dataset": "joshuaswarren/OptBench-v5"
                if is_v5h
                else "joshuaswarren/OptBench-Apple",
                "trace_id": trace.trace_id,
                "task_id": f"v5-hld-{task_number:03d}"
                if is_v5h
                else f"oa-hld-{task_number:03d}",
                "outcome": trace.outcome,
                "steps": [
                    {"action_id": step.action_id, "causal_error": step.causal_error}
                    for step in trace.steps
                ],
            }
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_default_jsonl_loader_to_runner_rejects_task_overlap(tmp_path):
    train_path = tmp_path / "overlap-train.jsonl"
    holdout_path = tmp_path / "overlap-holdout.jsonl"
    _write_real_rows(train_path, ablation.synthetic_traces(2000), 1)
    _write_real_rows(
        holdout_path, ablation.synthetic_traces(1, seed=1, holdout=True), 1
    )
    train = ablation.load_traces(train_path)
    holdout = ablation.load_traces(holdout_path)
    with pytest.raises(ValueError, match="task_id overlap"):
        ablation.run_ablation(train, holdout)


def test_cli_real_jsonl_enforces_disjoint_tasks_and_marks_source(tmp_path):
    train_path = tmp_path / "train.jsonl"
    holdout_path = tmp_path / "holdout.jsonl"
    _write_real_rows(train_path, ablation.synthetic_traces(2000), 1)
    _write_real_rows(
        holdout_path, ablation.synthetic_traces(8, seed=1, holdout=True), 2
    )
    output = tmp_path / "real-report.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--train",
            str(train_path),
            "--holdout",
            str(holdout_path),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["source"] == "jsonl"
    assert "supplied JSONL" in report["note"]
    assert len(report["results"]) == 6


def test_cli_synthetic_writes_strict_json_without_weight_downloads(tmp_path):
    output = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--synthetic", "--output", str(output)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["schema"] == ablation.SCHEMA
    assert report["train_pool"] == 2000
    assert report["source"] == "synthetic"
    assert json.loads(result.stdout) == report
