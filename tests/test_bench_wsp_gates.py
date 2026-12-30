"""Tests for scripts/bench_wsp_gates.py: every gate gives the known answer,
and every broken gate is noticed. 512-token fixtures; the CLI default is the
full 5,120 / 4,096."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import bench_wsp_gates as bench

SMALL = {"closed_ctx": 512, "niah_ctx": 512, "n_tasks": 6}


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize("suite", bench.SUITES)
def test_gates_give_the_known_answers(suite):
    report = bench.run_suite(suite, **SMALL)
    assert report["failed"] == [] and report["pass"] is True


@pytest.mark.parametrize("name", bench._sabotages())
def test_a_broken_gate_is_noticed(name):
    suite, owner, attribute, broken = bench._sabotages()[name]
    with mock.patch.object(owner, attribute, broken):
        assert bench.run_suite(suite, **SMALL)["pass"] is False


def test_cli_reports_and_exits_nonzero_on_a_wrong_gate(tmp_path: Path):
    out = tmp_path / "receipts" / "bench.json"
    argv = ["--suite", "niah", "--niah-ctx", "512", "--out", str(out)]
    assert bench.main(argv) == 0
    assert json.loads(out.read_text())["verdict"] == "pass"
    _, owner, attribute, broken = bench._sabotages()["NIAH gate on the rate alone"]
    with mock.patch.object(owner, attribute, broken):
        assert bench.main(argv) == bench.FAILED
    assert json.loads(out.read_text())["verdict"] == "fail"
