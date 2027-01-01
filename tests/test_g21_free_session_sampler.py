"""Offline rehearsal of the G21 Fireworks free-session rollout queue (no network)."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import date
from pathlib import Path
import tomllib
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

from selfforge import fireworks_free
import g21_free_session_sampler as sampler


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    clock = Mock()
    clock.now.return_value.date.return_value = date(2027, 1, 6)
    monkeypatch.setattr(fireworks_free, "datetime", clock)
    return clock


@pytest.fixture()
def config_path():
    return sampler.CONFIG_PATH


def load(config_path) -> dict:
    return tomllib.loads(Path(config_path).read_text(encoding="utf-8"))


def dump_toml(cfg: dict) -> str:
    """Write simple TOML the stdlib tomllib cannot serialize."""
    lines = []
    for key, value in cfg.items():
        if isinstance(value, list):
            lines.append(f"{key} = [")
            lines.extend(f'    "{item}",' for item in value)
            lines.append("]")
        elif isinstance(value, str):
            lines.append(f'{key} = "{value}"')
        else:
            lines.append(f"{key} = {value}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Config gates
# ---------------------------------------------------------------------------


def test_config_pins_free_inkling_checkpoints_within_the_300_slot_ceiling(config_path):
    cfg = load(config_path)
    assert cfg["base_model"] == "accounts/fireworks/models/inkling-2-small"
    assert cfg["training_tier"] == "free"
    assert cfg["sampling"] == "active-run-checkpoint"
    count = len(cfg["prompts"]) * cfg["samples_per_prompt"]
    assert 300 <= count <= 300


def test_expired_window_fails_closed(clock, config_path):
    clock.now.return_value.date.return_value = date(2027, 1, 7)
    with pytest.raises(fireworks_free.FreeTierError):
        sampler.rehearse(config_path)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda cfg: cfg.update(base_model="accounts/fireworks/models/muse-glimmer-594b"),
        lambda cfg: cfg.update(training_tier="paid"),
        lambda cfg: cfg.update(sampling="saved-checkpoint-after-expiry"),
        lambda cfg: cfg.update(samples_per_prompt=7),
        lambda cfg: cfg.update(samples_per_prompt=0),
    ],
)
def test_paid_or_miscounted_configs_are_refused(tmp_path, config_path, mutate):
    cfg = load(config_path)
    mutate(cfg)
    path = tmp_path / "cfg.toml"
    path.write_text(dump_toml(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        sampler.rehearse(path)


def test_extra_or_missing_keys_are_refused(tmp_path, config_path):
    cfg = load(config_path)
    cfg["n"] = 4
    path = tmp_path / "extra.toml"
    path.write_text(dump_toml(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        sampler.rehearse(path)


@pytest.mark.parametrize(
    "prompts",
    [[], ["", "second"], ["same", "same"], ["ok", 7], "one-string"],
)
def test_bad_prompt_lists_are_refused(tmp_path, config_path, prompts):
    cfg = load(config_path)
    cfg["prompts"] = prompts
    path = tmp_path / "cfg.toml"
    path.write_text(dump_toml(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        sampler.rehearse(path)


# ---------------------------------------------------------------------------
# Local queue: real slot reservations, no dispatch
# ---------------------------------------------------------------------------


def test_rehearsal_reserves_actual_local_slots_and_queues_them(config_path):
    queue, receipt = sampler.rehearse(config_path)
    rows = [json.loads(line) for line in queue.decode().splitlines()]
    assert receipt["rollout_slots_queued_locally"] == len(rows) == 300
    assert [row["slot"] for row in rows] == list(range(300))
    assert all(row["model_source"] == "active-run-checkpoint" for row in rows)
    assert all(row["num_samples"] == 1 for row in rows)
    assert all(row["prompt"] == load(config_path)["prompts"][0] for row in rows)
    assert receipt["prompt_count"] == 1
    assert receipt["samples_per_prompt"] == 300
    assert receipt["queue_sha256"] == hashlib.sha256(queue).hexdigest()


def test_receipt_reports_zero_calls_zero_debit_and_no_live_session(config_path):
    queue, receipt = sampler.rehearse(config_path)
    assert receipt["requests_sent"] == 0
    assert receipt["rollouts_completed"] == 0
    assert receipt["paid_token_debit"] == 0
    assert receipt["mode"] == "offline-dry-run"
    assert receipt["live_session_verified"] is False
    assert receipt["model_source"] == "active-run-checkpoint"
    assert receipt["endpoint"] == "https://api.fireworks.ai/training/v1/serverless"
    assert receipt["training_tier"] == "free"
    assert receipt["sdk_plan"] == [
        "create_lora_training_client",
        "save_weights_for_sampler",
        "create_sampling_client",
        "sample",
    ]
    assert receipt["promo_expires_at_utc"] == "2027-01-07T00:00:00Z"
    assert receipt["max_rollouts"] == 300
    assert receipt["prompt_count"] == 1
    assert receipt["samples_per_prompt"] == 300


def test_rollout_slots_pass_through_the_shared_session_budget(config_path, monkeypatch):
    recorded = {}
    real_sample = sampler.RolloutSession.sample

    def spy(self, requests, send):
        recorded["max_rollouts"] = self.limit
        return real_sample(self, requests, send)

    monkeypatch.setattr(sampler.RolloutSession, "sample", spy)
    queue, receipt = sampler.rehearse(config_path)
    assert recorded["max_rollouts"] == receipt["max_rollouts"] == 300
    assert len(queue.decode().splitlines()) == 300


def test_no_paid_fallback_is_wired(tmp_path, config_path, monkeypatch):
    # Only the training base URL and the free tier appear anywhere in the plan.
    queue, receipt = sampler.rehearse(config_path)
    blob = json.dumps(receipt) + queue.decode()
    assert "inference/v1" not in blob
    assert receipt["training_tier"] == "free"


def test_no_key_is_read_and_no_transport_exists(tmp_path, config_path, monkeypatch):
    for name in ("FIREWORKS_API_KEY", "FIREWORKS_FREE_API_KEY"):
        monkeypatch.setenv(name, "fw_probe")
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", Mock(side_effect=AssertionError))
    queue, receipt = sampler.rehearse(config_path)
    assert len(queue.decode().splitlines()) == 300


# ---------------------------------------------------------------------------
# CLI contract
# ---------------------------------------------------------------------------


def test_cli_writes_queue_and_receipt_and_checks_bytes(tmp_path, capsys, config_path):
    assert sampler.main(["--out-dir", str(tmp_path), "--config", str(config_path)]) == 0
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert receipt["rollout_slots_queued_locally"] == 300
    assert receipt["paid_token_debit"] == 0
    assert "0 paid tokens debited" in capsys.readouterr().out
    assert sampler.main(["--check", str(tmp_path / "receipt.json"), "--config", str(config_path)]) == 0
    capsys.readouterr()

    (tmp_path / "receipt.json").write_text("{}\n")
    assert sampler.main(["--check", str(tmp_path / "receipt.json"), "--config", str(config_path)]) == 1


def test_cli_refuses_an_expired_window(tmp_path, capsys, config_path, clock):
    clock.now.return_value.date.return_value = date(2027, 1, 7)
    rc = sampler.main(["--out-dir", str(tmp_path), "--config", str(config_path)])
    assert rc == 2
    assert "free training window" in capsys.readouterr().err
    assert not (tmp_path / "receipt.json").exists()
