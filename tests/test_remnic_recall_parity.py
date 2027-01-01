"""Unit tests of the Remnic recall parity verdict, swap_recall_replay.evaluate_swap_recall (G07).

The fixtures are inline and the module under test is stdlib only: no pack, tokenizer or model is read.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from swap_recall_replay import evaluate_swap_recall

MODEL = "Qwen/Qwen2-7B"
MISS = {"probe": "runbook-offline", "expect": ["facts/runbook.md"], "recalled": []}


def swap_with(passed: int, failing: list[dict]) -> dict:
    """One swap of a selfforge.swap_replay report, with `passed` of its 4 recall probes passing."""
    return {"model": MODEL, "memory_parity": passed / 4, "tokenization": {"evals": {"cases": 1, "passed": 1}},
            "memory": {"passed": passed, "probes": 4, "parity": passed / 4,
                       "detail": {"remnic": {"passed": passed, "probes": 4, "failing": failing}}}}


def frozen(passed: int) -> dict:
    return {"swaps": [{"model": MODEL, "memory": {"passed": passed, "probes": 4}}]}


@pytest.fixture
def passing_swap():
    return swap_with(4, [])


@pytest.fixture
def failing_swap():
    return swap_with(3, [MISS])


def test_full_recall_at_the_frozen_baseline_passes(passing_swap):
    assert evaluate_swap_recall(passing_swap, MODEL, frozen(4)) == {
        "model": MODEL, "passed": 4, "total": 4, "pass_rate": 1.0, "parity": 1.0,
        "baseline_passed": 4, "baseline_total": 4, "baseline_pass_rate": 1.0,
        "below_baseline": False, "failing": [], "pass": True,
    }


def test_a_lost_memory_fails_and_names_the_probe(failing_swap):
    assert evaluate_swap_recall(failing_swap, MODEL, frozen(4)) == {
        "model": MODEL, "passed": 3, "total": 4, "pass_rate": 0.75, "parity": 0.75,
        "baseline_passed": 4, "baseline_total": 4, "baseline_pass_rate": 1.0,
        "below_baseline": True, "failing": [{"snapshot": "remnic", **MISS}], "pass": False,
    }


def test_matching_an_imperfect_baseline_does_not_excuse_a_miss(failing_swap):
    result = evaluate_swap_recall(failing_swap, MODEL, frozen(3))
    assert result["below_baseline"] is False and result["pass"] is False


def test_a_miss_reported_as_full_parity_is_refused(failing_swap):
    failing_swap["memory_parity"] = 1.0
    with pytest.raises(ValueError, match="memory_parity .* inconsistent with 3/4"):
        evaluate_swap_recall(failing_swap, MODEL, frozen(4))
