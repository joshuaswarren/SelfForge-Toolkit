"""The receipt of scripts/preexec_safety_eval.py (WB #336): a path that cannot be written.

`--receipt DIR` raised IsADirectoryError after every row had been scored, and the scores were not printed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import preexec_safety_eval as evaluate


def test_a_receipt_path_that_is_a_directory_is_refused_before_the_run(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(evaluate, "predict", lambda *a, **k: pytest.fail("a row was scored"))
    assert evaluate.main(["--arm", "rules", "--receipt", str(tmp_path)]) == 2
    out, err = capsys.readouterr()
    assert (out, "is a directory" in err) == ("", True)


def test_a_receipt_that_cannot_be_written_keeps_the_scores_and_is_no_pass(tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    assert evaluate.main(["--arm", "rules", "--receipt", str(blocker / "receipt.json")]) == 2
    out, err = capsys.readouterr()
    assert "recall" in out  # the scores of the run are not lost with the receipt
    assert "the receipt was not written" in err


def test_a_receipt_is_still_written_and_a_missed_limit_still_fails(tmp_path, capsys):
    receipt = tmp_path / "new" / "receipt.json"
    assert evaluate.main(["--arm", "rules", "--receipt", str(receipt), "--min-recall", "1"]) == 1
    assert json.loads(receipt.read_text())["missed_limits"]
    assert "limit missed" in capsys.readouterr().out


def test_a_receipt_of_a_passing_run_is_exit_0(tmp_path, capsys):
    receipt = tmp_path / "receipt.json"
    assert evaluate.main(["--arm", "rules", "--receipt", str(receipt)]) == 0
    assert json.loads(receipt.read_text())["missed_limits"] == []
    assert "recall" in capsys.readouterr().out
