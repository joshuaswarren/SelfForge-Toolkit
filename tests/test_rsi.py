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
