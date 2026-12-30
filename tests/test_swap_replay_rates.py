"""scripts/swap_replay_rates.py: three pass rates of one swap, gated on the committed baseline."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "data/receipts/swap_replay_qwen2_pass_rate_2026-12-29.json"
MODEL = "Qwen/Qwen2-7B"
spec = importlib.util.spec_from_file_location("swap_replay_rates", ROOT / "scripts/swap_replay_rates.py")
rates = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rates)


@pytest.fixture
def run(tmp_path, capsys):
    baseline = json.loads(BASELINE.read_text())
    parity, rate = copy.deepcopy(baseline["receipt"]), copy.deepcopy(baseline["frozen_replay"])

    def call(model=MODEL):
        for name, report in (("parity", parity), ("rate", rate)):
            (tmp_path / f"{name}.json").write_text(json.dumps(report))
        out = tmp_path / "out.json"
        code = rates.main([str(tmp_path / "parity.json"), str(tmp_path / "rate.json"), "--model", model,
                           "--baseline", str(BASELINE), "--out", str(out)])
        return code, json.loads(out.read_text()) if out.exists() else None, capsys.readouterr()

    return parity, rate, call


def test_the_committed_baseline_logs_all_three_rates(run):
    code, result, printed = run[2]()
    assert code == 0 and result["pass"] and result["same_pack_as_baseline"]
    assert "| Workflow evals | 155/158 | 98.10% |" in printed.out
    assert "| Failure datasets | 3/3 | 100.00% |" in printed.out
    assert "| Remnic memory recall | 4/4 | 100.00% |" in printed.out
    assert "not run" in printed.out


@pytest.mark.parametrize("component", list(rates.COMPONENTS))
def test_a_drop_in_any_component_fails_and_names_it(run, component):
    parity, rate, call = run
    {"workflow_evals": rate["aggregate"], "failure_datasets": parity["failures"],
     "remnic_recall": parity["memory"]}[component]["passed"] -= 1
    code, result, printed = call()
    assert code == 4 and not result["pass"]
    assert [name for name, row in result["rates"].items() if row["below_baseline"]] == [component]
    assert printed.out.count("below baseline") == 1


def test_a_parity_miss_fails_even_with_every_rate_at_baseline(run):
    parity, _, call = run
    parity["swaps"][0].update(parity=0.99, **{"pass": False})
    code, result, _ = call()
    assert code == 4 and not any(row["below_baseline"] for row in result["rates"].values())


@pytest.mark.parametrize("component", list(rates.COMPONENTS))
def test_equal_rates_with_different_sample_counts_are_refused(run, component):
    parity, rate, call = run
    rows, total = {"workflow_evals": (rate["aggregate"], "cases"),
                   "failure_datasets": (parity["failures"], "records"),
                   "remnic_recall": (parity["memory"], "probes")}[component]
    rows["passed"] *= 2
    rows[total] *= 2
    code, result, printed = call()
    assert code == 1 and result is None
    assert f"{component} has {rows[total]} rows; frozen baseline has" in printed.err


def test_a_changed_pack_with_the_same_counts_is_reported(run):
    parity, rate, call = run
    parity["pack"]["manifest_sha256"] = rate["manifest_sha256"] = "0" * 64
    code, result, printed = call()
    assert code == 0 and not result["same_pack_as_baseline"]
    assert "The pack differs" in printed.out


def test_reports_that_cannot_be_compared_are_refused(run):
    parity, rate, call = run
    code, _, printed = call("Qwen/Qwen2-72B")
    assert code == 1 and "no swap onto Qwen/Qwen2-72B" in printed.err
    rate["manifest_sha256"] = "0" * 64
    code, _, printed = call()
    assert code == 1 and "different packs" in printed.err
    rate["manifest_sha256"] = parity["pack"]["manifest_sha256"]
    parity["memory"].update(passed=0, probes=0)
    code, _, printed = call()
    assert code == 1 and "remnic_recall has nothing to score" in printed.err


def test_recall_is_read_from_the_swaps_own_replay(run):
    parity, _, call = run
    parity["swaps"][0]["memory"] = {**parity["memory"], "passed": 3}
    code, result, _ = call()
    assert code == 4 and result["rates"]["remnic_recall"]["passed"] == 3
