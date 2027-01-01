"""Offline dispatch counts and UTC boundary for the G21 594B budget."""
from contextlib import closing
from datetime import UTC, datetime
import io
import json
import sqlite3
import sys
from unittest.mock import Mock, call

import pytest

from selfforge import fireworks_free
from tools import fireworks_sampler as sampler


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    clock = Mock()
    clock.now.return_value = datetime(2027, 1, 6, 23, 59, 59, tzinfo=UTC)
    monkeypatch.setattr(fireworks_free, "datetime", clock)
    return clock


def test_cli_stops_requesting_after_300_even_on_restart(tmp_path, monkeypatch, capsys):
    inputs = io.StringIO("".join(f"{i}\n" for i in range(305)))
    monkeypatch.setattr(sys, "stdin", inputs)
    monkeypatch.setenv("FIREWORKS_FREE_API_KEY", "training-only")
    send = Mock(return_value=Mock(stdout='{"ok":true}'))
    monkeypatch.setattr(sampler.subprocess, "run", send)
    args = ["--session", str(tmp_path / "session.db"), "--max-rollouts", "300", "--sampler-cmd", "fake"]

    assert sampler.main(args) == 0
    assert send.call_count == 300
    assert all("FIREWORKS_FREE_API_KEY" not in c.kwargs["env"] for c in send.call_args_list)
    payloads = [json.loads(c.kwargs["input"]) for c in send.call_args_list]
    assert [p["request"] for p in payloads] == list(range(300))
    assert all(p["teacher"] == sampler.INKLING_2_SMALL_594B_MODEL for p in payloads)
    output = capsys.readouterr()
    assert len(output.out.splitlines()) == 300
    assert json.loads(output.err) == {
        "teacher": sampler.INKLING_2_SMALL_594B_MODEL,
        "max_rollouts": 300,
        "used": 300,
        "remaining": 0,
        "expired": False,
        "expires_at": "2027-01-07T00:00:00Z",
    }

    assert sampler.main(args) == 0
    assert send.call_count == 300
    assert inputs.readline() == "300\n"  # no read-ahead or dispatch of request 301


def test_failed_attempt_is_not_refunded_on_resume(tmp_path, capsys):
    path = tmp_path / "session.db"
    with closing(sqlite3.connect(path)) as db:
        session = sampler.RolloutSession(db, 2)
        with pytest.raises(TimeoutError):
            list(session.sample([1, 2], Mock(side_effect=TimeoutError)))
    assert sampler.main(["--session", str(path), "--status"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert (status["used"], status["remaining"]) == (1, 1)
    with closing(sqlite3.connect(path)) as db:
        with pytest.raises(ValueError, match="already has"):
            sampler.RolloutSession(db, 300)
        assert list(sampler.RolloutSession(db).sample([2, 3], str)) == ["2"]


def test_utc_expiry_mid_session_stops_new_requests(clock):
    def cross_midnight(request):
        clock.now.return_value = datetime(2027, 1, 7, tzinfo=UTC)
        return request

    send = Mock(side_effect=cross_midnight)
    with closing(sqlite3.connect(":memory:")) as db:
        session = sampler.RolloutSession(db)
        assert session.status()["remaining"] == 300
        assert list(session.sample([1, 2, 3], send)) == [1]
        assert session.status()["expired"] is True
        assert session.status()["remaining"] == 0
        assert list(session.sample([4], send)) == []
    send.assert_called_once_with(1)


def test_expiry_while_waiting_for_input_does_not_spend_quota(clock):
    def pending():
        clock.now.return_value = datetime(2027, 1, 7, tzinfo=UTC)
        yield 1

    send = Mock()
    with closing(sqlite3.connect(":memory:")) as db:
        session = sampler.RolloutSession(db)
        assert list(session.sample(pending(), send)) == []
        assert session.status()["used"] == 0
    send.assert_not_called()


def test_expiry_during_commit_prevents_dispatch(clock):
    def on_commit(statement):
        if statement == "COMMIT":
            clock.now.return_value = datetime(2027, 1, 7, tzinfo=UTC)

    send = Mock()
    with closing(sqlite3.connect(":memory:")) as db:
        session = sampler.RolloutSession(db)
        db.set_trace_callback(on_commit)
        assert list(session.sample([1], send)) == []
        assert session.status()["remaining"] == 0
    send.assert_not_called()


def test_workers_cannot_both_reserve_the_last_slot(tmp_path):
    path = tmp_path / "shared.db"
    send = Mock(return_value="result")
    with closing(sqlite3.connect(path)) as a, closing(sqlite3.connect(path)) as b:
        first = sampler.RolloutSession(a, 1)
        second = sampler.RolloutSession(b)

        def pending():
            # Another worker wins the slot after our initial quota check.
            assert list(second.sample(["winner"], send)) == ["result"]
            yield "late"

        assert list(first.sample(pending(), send)) == []
        assert first.status()["remaining"] == 0
    assert send.call_args_list == [call("winner")]


@pytest.mark.parametrize("limit", [-1, 301])
def test_cli_refuses_out_of_range_budget_before_sending(limit, tmp_path, monkeypatch):
    send = Mock()
    monkeypatch.setattr(sampler.subprocess, "run", send)
    with pytest.raises(SystemExit, match="2"):
        sampler.main(["--session", str(tmp_path / "s.db"), "--max-rollouts", str(limit), "--sampler-cmd", "fake"])
    send.assert_not_called()
