"""scripts/swap_parity_receipt.py: one pass or fail per suite from two or more committed swap receipts."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RECEIPTS = ROOT / "data/receipts"
GATE = RECEIPTS / "swap_replay_gate_52798309647.json"  # a bare receipt, two swaps
FOUR = RECEIPTS / "swap_replay_four_model_2027-01-01.json"  # a run record around one, four swaps, same pack
COMMITTED = RECEIPTS / "swap_parity_receipt_2027-01-01.json"
spec = importlib.util.spec_from_file_location("swap_parity_receipt", ROOT / "scripts/swap_parity_receipt.py")
parity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parity)


@pytest.fixture
def run(tmp_path):
    """Run the CLI on GATE and an edited copy of FOUR's inner receipt."""
    out = tmp_path / "parity.json"

    def call(edit=lambda receipt: None):
        receipt = copy.deepcopy(json.loads(FOUR.read_text())["receipt"])
        edit(receipt)
        (tmp_path / "edited.json").write_text(json.dumps(receipt))
        code = parity.main([str(GATE), str(tmp_path / "edited.json"), "--out", str(out)])
        return code, json.loads(out.read_text()) if out.exists() else None

    return call


def verdicts(result):
    return {suite["suite"]: suite["pass"] for suite in result["suites"]}


def test_two_committed_receipts_give_the_committed_parity_receipt(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    committed = json.loads(COMMITTED.read_text())
    out = tmp_path / "parity.json"
    inputs = [entry["path"] for entry in committed["inputs"]]
    assert parity.main([*inputs, "--out", str(out), "--created-at", committed["created_at"]]) == 0
    assert out.read_bytes() == COMMITTED.read_bytes()
    assert committed["pass"] and verdicts(committed) == {"preexec": True, "curated": True, "remnic": True}
    assert [[row["total"] for row in suite["swaps"]] for suite in committed["suites"]] == [[158] * 6, [3] * 6, [4] * 6]


@pytest.mark.parametrize("suite, part", [
    ("preexec", lambda swap: swap["tokenization"]["evals"]["detail"]["preexec-reference-v2"]),
    ("curated", lambda swap: swap["failures"]["detail"]["curated"]),
    ("remnic", lambda swap: swap["memory"]["detail"]["remnic"])])
def test_one_miss_on_one_swap_fails_only_its_suite_whatever_the_summary_says(run, capsys, suite, part):
    def miss(receipt):
        detail = part(receipt["swaps"][3])
        detail["matched" if "matched" in detail else "passed"] -= 1

    code, result = run(miss)
    assert code == 4 and not result["pass"]
    assert [name for name, passed in verdicts(result).items() if not passed] == [suite]
    reasons = next(entry["reasons"] for entry in result["suites"] if entry["suite"] == suite)
    assert len(reasons) == 1 and reasons[0].startswith("google/gemma-4-12B-it in ")
    assert reasons[0] in capsys.readouterr().out


def test_a_suite_one_swap_did_not_replay_fails(run):
    def rename(receipt):
        detail = receipt["swaps"][0]["memory"]["detail"]
        detail["other"] = detail.pop("remnic")

    code, result = run(rename)
    assert code == 4 and verdicts(result) == {"preexec": True, "curated": True, "remnic": False, "other": False}


def test_fewer_checks_at_full_parity_fail(run):
    code, result = run(lambda r: r["swaps"][0]["memory"]["detail"]["remnic"].update(probes=3, passed=3))
    assert code == 4 and verdicts(result) == {"preexec": True, "curated": True, "remnic": False}


def test_a_swap_recorded_below_parity_fails_although_its_suites_match(run):
    code, result = run(lambda r: r["swaps"][1].update({"parity": 0.99, "pass": False}))
    assert code == 4 and not result["pass"] and all(verdicts(result).values())


@pytest.mark.parametrize("edit, reason", [
    (lambda r: r["pack"].update(manifest_sha256="0" * 64), "different packs"),
    (lambda r: r.pop("pack"), "does not name the pack"),
    (lambda r: r.update(schema="other"), "holds no"),
    (lambda r: r.update(swaps=[]), "lists no swap"),
    (lambda r: r["swaps"][0]["memory"].pop("detail"), "no per-suite detail"),
    (lambda r: r["swaps"][0]["memory"]["detail"]["remnic"].update(passed=5), "impossible counts"),
    (lambda r: r["swaps"][0].pop("parity"), "KeyError")])
def test_inputs_that_cannot_be_compared_are_refused_and_leave_no_receipt(run, tmp_path, capsys, edit, reason):
    (tmp_path / "parity.json").write_text("an earlier receipt")
    assert run(edit) == (1, None)
    assert reason in capsys.readouterr().err


def test_the_same_replay_twice_is_refused_also_inside_a_run_record(tmp_path, capsys):
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps(json.loads(FOUR.read_text())["receipt"]))
    assert parity.main([str(FOUR), str(bare), "--out", str(tmp_path / "out.json")]) == 1
    assert "the same replay" in capsys.readouterr().err


def test_an_edited_run_record_is_refused(tmp_path, capsys):
    record = json.loads(FOUR.read_text())
    record["receipt"]["swaps"].pop()
    (tmp_path / "record.json").write_text(json.dumps(record))
    assert parity.main([str(GATE), str(tmp_path / "record.json"), "--out", str(tmp_path / "out.json")]) == 1
    assert "receipt_sha256" in capsys.readouterr().err


def test_untokenized_results_are_marked(tmp_path):
    out = tmp_path / "parity.json"
    inputs = [RECEIPTS / "swap_replay_llama3_2026-12-28.json", RECEIPTS / "swap_replay_qwen2_2026-12-29.json"]
    assert parity.main([*map(str, inputs), "--out", str(out)]) == 0
    rows = {suite["suite"]: [row["tokenized"] for row in suite["swaps"]] for suite in json.loads(out.read_text())["suites"]}
    assert rows == {"preexec": [True, False, False], "curated": [False] * 3, "remnic": [False] * 3}


def test_one_receipt_or_an_output_over_an_input_is_a_usage_error(tmp_path):
    for argv in ([str(GATE), "--out", str(tmp_path / "out.json")], [str(GATE), str(FOUR), "--out", str(GATE)]):
        with pytest.raises(SystemExit) as stop:
            parity.main(argv)
        assert stop.value.code == 2
    assert GATE.exists()
