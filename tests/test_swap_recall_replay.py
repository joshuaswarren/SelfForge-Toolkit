"""The Remnic recall replay of each swap: selfforge.swap_replay's counts and scripts/swap_recall_replay.py."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

import test_swap_replay as base
from test_swap_replay import LLAMA, OTHER, QWEN, llama3, made, qwen2  # noqa: F401 - pytest fixtures

pytest.importorskip("tokenizers")

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("swap_recall_replay", ROOT / "scripts/swap_recall_replay.py")
step = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step)

LOSSY = {LLAMA: (base.llama3_file, "tokenizer"), QWEN: (base.qwen2_file, "qwen_tokenizer")}


@pytest.fixture
def check(tmp_path, capsys):
    def call(receipt, *swaps):
        (tmp_path / "parity.json").write_text(json.dumps(receipt))
        out = tmp_path / "recall.json"
        out.unlink(missing_ok=True)
        code = step.main([str(tmp_path / "parity.json"), "--out", str(out),
                          *(part for swap in swaps or (LLAMA, QWEN) for part in ("--swap", swap))])
        return code, json.loads(out.read_text()) if out.exists() else None, capsys.readouterr()
    return call


def drop(made, tmp_path, model: str, without: str) -> dict:  # noqa: F811
    """The receipt of a replay in which `model`'s tokenizer loses the characters in `without`."""
    make, option = LOSSY[model]
    code, receipt, err = base.run(made.tar, made.probes, **{option: make(tmp_path / "lossy.json", without=without)})
    assert code == 4, err
    return receipt


def test_every_swap_reports_its_own_recall_rate(made, check):  # noqa: F811
    code, receipt, err = base.run(made.tar, made.probes)
    assert code == 0, err
    code, result, printed = check(receipt)
    assert code == 0 and result["pass"]
    assert [(swap["model"], swap["passed"], swap["total"]) for swap in result["swaps"]] == [(LLAMA, 2, 2), (QWEN, 2, 2)]
    assert f"| {LLAMA} | 2/2 | 100.00% |" in printed.out and f"| {QWEN} | 2/2 | 100.00% |" in printed.out


@pytest.mark.parametrize("dropped", [LLAMA, QWEN])
def test_a_memory_lost_under_one_swap_fails_that_swaps_probe(made, check, tmp_path, dropped):  # noqa: F811
    # "T" is in the text of tools.md and in no query: the lookup still finds the record, but damaged.
    receipt = drop(made, tmp_path, dropped, "T")
    assert receipt["memory"]["passed"] == 2  # the untokenized replay cannot see the drop
    code, result, printed = check(receipt)
    assert code == 4 and not result["pass"]
    assert {swap["model"]: swap["passed"] for swap in result["swaps"]} == {LLAMA: 2, QWEN: 2, dropped: 1}
    failing = next(swap for swap in result["swaps"] if swap["model"] == dropped)["failing"]
    assert [(row["probe"], row["changed_by_tokenizer"]) for row in failing] == [("p1", ["facts/2026-12-01/tools.md"])]
    assert f"- {dropped}: `remnic/p1` failed" in printed.out


def test_a_query_the_tokenizer_breaks_recalls_nothing(made, check, tmp_path):  # noqa: F811
    base.put_rows(made.probes, [{"id": "p1", "snapshot": "remnic", "query": "q8", "expect": []},
                                {"id": "p2", "snapshot": "remnic", "query": "gen8", "expect": ["facts/2026-12-01/tools.md"]},
                                {"id": "p3", "snapshot": "remnic", "query": "e", "expect": sorted(base.MEMORY)}])
    # Without "q", p1 becomes "8" and recalls a record it must not.
    result = check(drop(made, tmp_path, LLAMA, "q"))[1]
    assert [(row["probe"], row["recalled"]) for row in result["swaps"][0]["failing"]] == [
        ("p1", ["facts/2026-12-01/tools.md"])]
    # Without "e", p3 is empty. An empty query must not count as recalling every record.
    result = check(drop(made, tmp_path, LLAMA, "e"))[1]
    assert {row["probe"]: row["recalled"] for row in result["swaps"][0]["failing"]}["p3"] == []


def test_a_replay_that_asserts_nothing_is_refused(made, check):  # noqa: F811
    receipt = base.run(made.tar, made.probes, "--swap", OTHER)[1]
    code, result, printed = check(receipt, LLAMA, "Qwen/Qwen2-72B")
    assert code == 1 and result is None and "no swap onto Qwen/Qwen2-72B" in printed.err
    code, _, printed = check(receipt, OTHER)  # not tokenized
    assert code == 1 and f"did not replay memory recall under {OTHER}" in printed.err
    receipt["swaps"][1]["memory"].update(passed=0, probes=0)
    code, _, printed = check(receipt)
    assert code == 1 and f"no recall probe ran under {QWEN}" in printed.err
    del receipt["swaps"][1]["memory"]  # a receipt from before each swap replayed its own
    code, _, printed = check(receipt)
    assert code == 1 and f"did not replay memory recall under {QWEN}" in printed.err


def test_ci_runs_the_step_and_does_not_mask_it():
    yaml = pytest.importorskip("yaml")
    job = yaml.safe_load((ROOT / ".github/workflows/swap-replay.yml").read_text())["jobs"]["replay"]
    found = next(entry for entry in job["steps"] if entry.get("id") == "recall")
    assert "scripts/swap_recall_replay.py" in found["run"] and 'exit "$rc"' in found["run"]
    assert f"--swap {LLAMA} --swap {QWEN}" in found["run"]
    assert not found.get("continue-on-error")
