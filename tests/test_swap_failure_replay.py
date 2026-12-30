"""The failure-dataset replay of each swap: selfforge.swap_replay's counts and scripts/swap_failure_replay.py."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

import test_swap_replay as base
from test_swap_replay import LLAMA, OTHER, QWEN, llama3, made, qwen2  # noqa: F401 - pytest fixtures

pytest.importorskip("tokenizers")

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("swap_failure_replay", ROOT / "scripts/swap_failure_replay.py")
step = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step)

# Compares the output with text the tokenizer never touches, so a lossy tokenizer flips the verdict.
STRICT = "def grade(output, case):\n    return output == 'C' + case['id'][1:]\n"


@pytest.fixture
def check(tmp_path, capsys):
    def call(receipt, *swaps):
        (tmp_path / "parity.json").write_text(json.dumps(receipt))
        out = tmp_path / "failure-replay.json"
        out.unlink(missing_ok=True)
        code = step.main([str(tmp_path / "parity.json"), "--out", str(out),
                          *(part for swap in swaps or (LLAMA, QWEN) for part in ("--swap", swap))])
        return code, json.loads(out.read_text()) if out.exists() else None, capsys.readouterr()
    return call


def freeze(made, record: dict) -> None:  # noqa: F811
    """Point failure record f1 at something else, under the strict grader."""
    (made.dir / "evals/sixcat/graders/exact.py").write_text(STRICT)
    path = made.dir / "failures/curated/records.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0].update(record)
    base.put_rows(path, rows)
    base.reseal(made.dir, repair=True)


def test_each_swap_records_its_failure_rate_beside_the_other_two(made, check):  # noqa: F811
    code, receipt, err = base.run(made.tar, made.probes)
    assert code == 0, err
    code, result, printed = check(receipt)
    assert code == 0 and result["pass"]
    assert [swap["model"] for swap in result["swaps"]] == [LLAMA, QWEN]
    for swap in result["swaps"]:
        assert {name: (rate["passed"], rate["total"]) for name, rate in swap["rates"].items()} == {
            "workflow_evals": (2, 3), "failure_datasets": (2, 2), "remnic_recall": (2, 2)}
        assert swap["regraded"] == 1  # f2 names no case
        assert f"| {swap['model']} | 2/2 (100.00%) | 1 | 2/3 (66.67%) | 2/2 (100.00%) |" in printed.out


@pytest.mark.parametrize("dropped", [LLAMA, QWEN])
def test_a_case_that_regresses_under_one_swap_fails_that_swaps_record(made, check, tmp_path, dropped):  # noqa: F811
    freeze(made, {"case_id": "c1"})
    assert base.run(made.dir, made.probes)[0] == 0
    make, option = {LLAMA: (base.llama3_file, "tokenizer"), QWEN: (base.qwen2_file, "qwen_tokenizer")}[dropped]
    code, receipt, err = base.run(made.dir, made.probes, **{option: make(tmp_path / "lossy.json", without="C")})
    assert code == 4, err
    assert receipt["failures"]["passed"] == 2  # the untokenized replay cannot see the drop
    code, result, printed = check(receipt)
    assert code == 4 and not result["pass"]
    for swap in result["swaps"]:
        assert swap["rates"]["failure_datasets"]["passed"] == (1 if swap["model"] == dropped else 2)
    assert f"- {dropped}: `curated/f1` failed: case 'c1' no longer re-grades to its frozen verdict\n" in printed.out


def test_a_record_whose_text_is_lost_fails(made, check, tmp_path):  # noqa: F811
    lossy = base.llama3_file(tmp_path / "lossy.json", without="w")  # only f2's "call two tools" matters here
    _, receipt, _ = base.run(made.tar, made.probes, tokenizer=lossy)
    code, result, printed = check(receipt)
    assert code == 4
    assert [row["record"] for row in result["swaps"][0]["failing"]] == ["f2"]
    assert result["swaps"][1]["failing"] == [] and "does not survive" in printed.out


def test_each_row_reports_that_swaps_recall_without_gating_on_it(made, check, tmp_path):  # noqa: F811
    lossy = base.qwen2_file(tmp_path / "lossy.json", without="T")  # damages tools.md, not a failure record
    _, receipt, _ = base.run(made.tar, made.probes, qwen_tokenizer=lossy)
    code, result, _ = check(receipt)
    assert code == 0
    assert [swap["rates"]["remnic_recall"]["passed"] for swap in result["swaps"]] == [2, 1]


def test_a_replay_that_asserts_nothing_is_refused(made, check):  # noqa: F811
    receipt = base.run(made.tar, made.probes, "--swap", OTHER)[1]
    code, result, printed = check(receipt, LLAMA, "Qwen/Qwen2-72B")
    assert code == 1 and result is None and "no swap onto Qwen/Qwen2-72B" in printed.err
    code, _, printed = check(receipt, OTHER)  # not tokenized
    assert code == 1 and f"did not replay the failure datasets under {OTHER}" in printed.err
    receipt["swaps"][1]["failures"]["regraded"] = 0
    code, _, printed = check(receipt)
    assert code == 1 and f"no failure record names a graded case under {QWEN}" in printed.err
    del receipt["swaps"][1]["failures"]  # a receipt from before each swap replayed its own
    code, _, printed = check(receipt)
    assert code == 1 and "did not replay the failure datasets" in printed.err


def test_ci_runs_the_step_and_does_not_mask_it():
    yaml = pytest.importorskip("yaml")
    job = yaml.safe_load((ROOT / ".github/workflows/swap-replay.yml").read_text())["jobs"]["replay"]
    found = next(entry for entry in job["steps"] if entry.get("id") == "failures")
    assert "scripts/swap_failure_replay.py" in found["run"] and 'exit "$rc"' in found["run"]
    assert f"--swap {LLAMA} --swap {QWEN}" in found["run"]
    assert not found.get("continue-on-error")
