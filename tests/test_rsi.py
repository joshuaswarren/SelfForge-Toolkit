import json
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from selfforge import fireworks_free, rsi

TEACHER = "accounts/fireworks/models/inkling-2-small"
ROUTE = ["route", "--base-model", TEACHER]


@pytest.fixture
def clock(monkeypatch):
    clock = Mock()
    clock.now.return_value = datetime(2027, 1, 6, 23, 59, 59, tzinfo=UTC)
    monkeypatch.setattr(fireworks_free, "datetime", clock)
    return clock


def test_route_at_utc_cutoff(clock, capsys, monkeypatch):
    assert rsi.main(ROUTE) == 0
    assert json.loads(capsys.readouterr().out) == {
        "backends": ["fireworks-free", "colab-g4", "local"]
    }
    clock.now.assert_called_with(UTC)
    clock.now.return_value = datetime(2027, 1, 7, tzinfo=UTC)
    monkeypatch.setenv("FIREWORKS_TRAINING_TIER", "paid")
    assert rsi.main(ROUTE) == 0
    assert json.loads(capsys.readouterr().out) == {"backends": ["colab-g4", "local"]}
    assert rsi.main([*ROUTE, "--paid-budget-usd", "2.50"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "backends": ["fireworks-paid", "colab-g4", "local"],
        "paid_budget_usd": "2.50",
    }


@pytest.mark.parametrize(
    "args",
    [["--base-model", "35B"], ["--base-model", TEACHER, "--operation", "rollout"]],
)
def test_no_free_claim_for_students_or_sampler(clock, capsys, args):
    assert rsi.main(["route", *args]) == 0
    assert json.loads(capsys.readouterr().out) == {"backends": ["colab-g4", "local"]}


@pytest.mark.parametrize(
    "flag",
    [
        "--paid-budget-usd=0",
        "--paid-budget-usd=-1",
        "--paid-budget-usd=nan",
        "--paid-budget-usd=inf",
        "--paid-budget-usd=bad",
        "--paid=1",
    ],
)
def test_require_explicit_positive_budget(flag, capsys):
    with pytest.raises(SystemExit) as exc:
        rsi.main([*ROUTE, flag])
    assert exc.value.code == 2
    assert not capsys.readouterr().out


RECEIPT = {
    "model": "35B",
    "candidate_score": 81.5,
    "coding_canary": 48,
    "prefix_leaks": 0,
}


@pytest.fixture
def receipt(tmp_path):
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(RECEIPT))
    return path


def gate(receipt, model="35B", score="81"):
    return rsi.main(
        [
            "gate",
            "--model",
            model,
            "--receipt",
            str(receipt),
            "--incumbent-score",
            score,
        ]
    )


@pytest.mark.parametrize("model", ["30B-Dense", "35B", "12B-Dense"])
def test_gate_promotes_each_model_at_canary_threshold(receipt, capsys, model):
    receipt.write_text(json.dumps(RECEIPT | {"model": model}))
    assert gate(receipt, model) == 0
    assert json.loads(capsys.readouterr().out) == {"model": model, "promote": True}


@pytest.mark.parametrize(
    "change",
    [
        {"candidate_score": 81},
        {"candidate_score": 80},
        {"coding_canary": 47},
        {"prefix_leaks": 1},
    ],
)
def test_gate_requires_all_three_checks(receipt, capsys, change):
    receipt.write_text(json.dumps(RECEIPT | change))
    assert gate(receipt) == 1
    assert json.loads(capsys.readouterr().out) == {"model": "35B", "promote": False}


@pytest.mark.parametrize(
    "change",
    [
        {"model": "12B-Dense"},
        {"candidate_score": True},
        {"candidate_score": "90"},
        {"candidate_score": float("inf")},
        {"candidate_score": float("nan")},
        {"coding_canary": 51},
        {"coding_canary": 48.5},
        {"coding_canary": -1},
        {"canary_n": 49},
        {"prefix_leaks": False},
        {"prefix_leaks": -1},
    ],
)
def test_gate_refuses_bad_or_mismatched_evidence(receipt, capsys, change):
    receipt.write_text(json.dumps(RECEIPT | change))
    with pytest.raises(SystemExit) as exc:
        gate(receipt)
    assert exc.value.code == 2
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    "payload", ["{", "[]", "{}", '{"prefix_leaks":1,' + json.dumps(RECEIPT)[1:]]
)
def test_gate_refuses_invalid_missing_or_duplicate_fields(receipt, payload):
    receipt.write_text(payload)
    with pytest.raises(SystemExit) as exc:
        gate(receipt)
    assert exc.value.code == 2


@pytest.mark.parametrize("score", ["NaN", "-Infinity", "invalid"])
def test_pin_must_be_finite(receipt, score):
    with pytest.raises(SystemExit) as exc:
        gate(receipt, score=score)
    assert exc.value.code == 2
