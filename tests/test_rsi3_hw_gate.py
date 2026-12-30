"""Tests for scripts/rsi3_hw_gate.py — thermal/power gate samplers + verdict.

Run: python3 -m pytest tests/test_rsi3_hw_gate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rsi3_hw_gate as hg


# --- nvidia-smi ------------------------------------------------------------

NVIDIA_CSV = """0, 215.5, 62, 87, 0x0
1, 198.0, 71, 44, 0x4
"""


def _runner_nvidia(cmd):
    assert cmd[0] == "nvidia-smi"
    return 0, NVIDIA_CSV


def test_sample_nvidia_parses_rows():
    rows = hg.sample_nvidia(_runner_nvidia)
    assert len(rows) == 2
    assert rows[0]["device"] == "gpu0"
    assert rows[0]["power_w"] == 215.5
    assert rows[0]["temp_c"] == 62.0
    assert rows[0]["util_pct"] == 87.0
    assert rows[0]["throttle"] is False
    assert rows[1]["throttle"] is True  # 0x4 throttle bitmask


def test_sample_nvidia_unavailable():
    assert hg.sample_nvidia(lambda cmd: (9, "")) == []
    assert hg.sample_nvidia(lambda cmd: (0, "")) == []


def test_sample_nvidia_na_fields():
    rows = hg.sample_nvidia(lambda cmd: (0, "0, [N/A], 55, 0, N/A\n"))
    assert rows[0]["power_w"] is None
    assert rows[0]["temp_c"] == 55.0
    assert rows[0]["throttle"] is False


# --- DRM hwmon -------------------------------------------------------------


def _mk_hwmon(root: Path, card: str, files: dict[str, str]) -> None:
    hw = root / "class" / "drm" / card / "device" / "hwmon" / "hwmon1"
    hw.mkdir(parents=True)
    for name, value in files.items():
        (hw / name).write_text(value)


def test_sample_drm_hwmon(tmp_path):
    _mk_hwmon(
        tmp_path,
        "card1",
        {
            "power1_average": "215500000",  # uW -> 215.5 W
            "temp1_input": "62000",  # mC -> 62 C
        },
    )
    _mk_hwmon(
        tmp_path,
        "card2",
        {
            "power1_average": "9500",  # 9.5 W
            "temp1_input": "41000",
            "temp2_input": "44000",
        },
    )
    rows = hg.sample_drm_hwmon(str(tmp_path))
    assert len(rows) == 2
    by_card = {r["device"]: r for r in rows}
    assert by_card["card1"]["power_w"] == 215.5
    assert by_card["card1"]["temp_c"] == 62.0
    assert by_card["card2"]["temp_c"] == 44.0  # max across temp sensors


def test_sample_drm_hwmon_empty(tmp_path):
    (tmp_path / "class" / "drm").mkdir(parents=True)
    assert hg.sample_drm_hwmon(str(tmp_path)) == []


# --- Apple powermetrics ----------------------------------------------------

POWM_TEXT = """Some header
GPU Power: 512.34mW
GPU Frequency: 300 MHz
GPU Power: 498.10mW
"""


def _runner_powermetrics(cmd):
    assert "powermetrics" in cmd
    return 0, POWM_TEXT


def test_sample_apple_parses_last_power():
    rows = hg.sample_apple(_runner_powermetrics)
    assert len(rows) == 1
    assert rows[0]["power_w"] == pytest.approx(0.4981)  # last GPU Power line wins
    assert rows[0]["temp_c"] is None


def test_sample_apple_sudo_fallback():
    calls = []

    def runner(cmd):
        calls.append(cmd)
        if cmd[:2] == ["sudo", "-n"]:
            return 1, "sudo: a password is required"
        return 0, POWM_TEXT

    rows = hg.sample_apple(runner)
    assert len(rows) == 1
    assert calls[0][:2] == ["sudo", "-n"]
    assert calls[1][0] == "powermetrics"


def test_sample_apple_unavailable():
    assert hg.sample_apple(lambda cmd: (1, "")) == []


# --- detect + collect + evaluate -------------------------------------------


def test_detect_backend_order():
    # nvidia wins when nvidia-smi answers
    def run(cmd):
        if cmd[0] == "nvidia-smi":
            return 0, "0, 100, 50, 10, 0x0\n"
        return 1, ""

    assert hg.detect_backend(run=run, sysroot="/nonexistent") == "nvidia"


def test_detect_backend_drm(tmp_path):
    _mk_hwmon(tmp_path, "card0", {"power1_average": "50000000", "temp1_input": "30000"})

    def run(cmd):
        return 1, ""

    assert hg.detect_backend(run=run, sysroot=str(tmp_path)) == "amdgpu"


def test_collect_samples_until_deadline():
    ticks = iter([0.0, 0.4, 0.8, 1.2, 1.6])
    slept = []

    def fake_now():
        return next(ticks, 99.0)

    def fake_sleep(s):
        slept.append(s)

    calls = {"n": 0}

    def sampler():
        calls["n"] += 1
        return [
            {
                "device": "gpu0",
                "power_w": 100.0 + calls["n"],
                "temp_c": 60.0,
                "util_pct": 50.0,
                "throttle": False,
                "raw": {},
            }
        ]

    receipt = hg.collect(
        "nvidia", 1.0, 500, sampler=sampler, sleep=fake_sleep, now=fake_now
    )
    assert receipt["schema"] == hg.SCHEMA_GATE
    assert receipt["backend"] == "nvidia"
    assert len(receipt["samples"]) >= 2
    assert all("t_s" in s for s in receipt["samples"])


def _receipt(samples):
    return {"schema": hg.SCHEMA_GATE, "backend": "nvidia", "samples": samples}


def test_evaluate_pass():
    receipt = _receipt(
        [
            {
                "device": "gpu0",
                "power_w": 200.0,
                "temp_c": 70.0,
                "util_pct": 90.0,
                "throttle": False,
                "raw": {},
            },
            {
                "device": "gpu0",
                "power_w": 210.0,
                "temp_c": 72.0,
                "util_pct": 91.0,
                "throttle": False,
                "raw": {},
            },
        ]
    )
    v = hg.evaluate(
        receipt,
        {
            "max_temp_c": 85.0,
            "max_power_w": 300.0,
            "min_mean_power_w": 50.0,
            "fail_on_throttle": True,
        },
    )
    assert v["verdict"] == "pass"
    assert v["max_temp_c"] == 72.0
    assert v["mean_power_w"] == 205.0


def test_evaluate_temp_breach():
    receipt = _receipt(
        [
            {
                "device": "gpu0",
                "power_w": 200.0,
                "temp_c": 90.0,
                "util_pct": None,
                "throttle": False,
                "raw": {},
            },
        ]
    )
    v = hg.evaluate(
        receipt,
        {
            "max_temp_c": 85.0,
            "max_power_w": None,
            "min_mean_power_w": None,
            "fail_on_throttle": True,
        },
    )
    assert v["verdict"] == "fail"
    assert any("temp" in b for b in v["breaches"])


def test_evaluate_throttle_and_idle():
    receipt = _receipt(
        [
            {
                "device": "gpu0",
                "power_w": 5.0,
                "temp_c": 40.0,
                "util_pct": 1.0,
                "throttle": True,
                "raw": {},
            },
        ]
    )
    v = hg.evaluate(
        receipt,
        {
            "max_temp_c": None,
            "max_power_w": None,
            "min_mean_power_w": 50.0,
            "fail_on_throttle": True,
        },
    )
    assert v["verdict"] == "fail"
    assert v["throttle_samples"] == 1
    assert any("idle" in b for b in v["breaches"])


def test_evaluate_empty_fails():
    v = hg.evaluate(_receipt([]), {})
    assert v["verdict"] == "fail"
    assert v["n_samples"] == 0


def test_evaluate_missing_sensors_skips_checks():
    # apple backend: power only, temp null -> temp threshold must not fire
    receipt = _receipt(
        [
            {
                "device": "gpu",
                "power_w": 30.0,
                "temp_c": None,
                "util_pct": None,
                "throttle": None,
                "raw": {},
            },
        ]
    )
    v = hg.evaluate(
        receipt,
        {
            "max_temp_c": 1.0,
            "max_power_w": 100.0,
            "min_mean_power_w": None,
            "fail_on_throttle": True,
        },
    )
    assert v["verdict"] == "pass"


def test_evaluate_nan_temp_fails_closed():
    # json.loads accepts NaN: nan > 85 is False, so an unmeasurable
    # temperature used to pass the thermal envelope without a breach.
    receipt = _receipt(
        [
            {
                "device": "gpu0",
                "power_w": 200.0,
                "temp_c": float("nan"),
                "util_pct": 90.0,
                "throttle": False,
                "raw": {},
            },
        ]
    )
    v = hg.evaluate(
        receipt,
        {
            "max_temp_c": 85.0,
            "max_power_w": None,
            "min_mean_power_w": None,
            "fail_on_throttle": True,
        },
    )
    assert v["verdict"] == "fail"
    assert any("finite" in b for b in v["breaches"])


def test_evaluate_nan_and_string_power_fail_closed():
    # A NaN power also poisons mean_power: nan < floor is False, so an
    # idle-looking receipt passed the anti-idle check. A non-numeric
    # reading must refuse by name, not crash on the comparison.
    for bad in (float("nan"), "hot"):
        receipt = _receipt(
            [
                {
                    "device": "gpu0",
                    "power_w": bad,
                    "temp_c": 60.0,
                    "util_pct": 90.0,
                    "throttle": False,
                    "raw": {},
                },
            ]
        )
        v = hg.evaluate(
            receipt,
            {
                "max_temp_c": 85.0,
                "max_power_w": 400.0,
                "min_mean_power_w": 50.0,
                "fail_on_throttle": True,
            },
        )
        assert v["verdict"] == "fail", bad
        assert any("finite" in b for b in v["breaches"]), bad


def test_cli_sample_and_evaluate(tmp_path, monkeypatch):
    monkeypatch.setattr(hg, "_default_run", lambda cmd: (0, "0, 215.5, 62, 87, 0x0\n"))
    out = tmp_path / "gate.json"
    rc = hg.main(
        [
            "sample",
            "--backend",
            "nvidia",
            "--seconds",
            "0.2",
            "--interval-ms",
            "50",
            "--max-temp-c",
            "90",
            "--max-power-w",
            "400",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    doc = json.loads(out.read_text())
    assert doc["schema"] == hg.SCHEMA_GATE
    assert doc["evaluation"]["verdict"] == "pass"

    out2 = tmp_path / "gate2.json"
    rc = hg.main(
        ["evaluate", "--receipt", str(out), "--max-temp-c", "1", "--out", str(out2)]
    )
    assert rc == 1
    assert json.loads(out2.read_text())["evaluation"]["verdict"] == "fail"
