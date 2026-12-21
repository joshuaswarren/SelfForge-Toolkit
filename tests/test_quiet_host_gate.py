"""Tests for scripts/quiet_host_gate.py (Workbook #225 quiet-host gates)."""
from __future__ import annotations

import sys
from types import SimpleNamespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import quiet_host_gate as qhg  # noqa: E402


def _sample(**kw) -> qhg.GpuSample:
    base = dict(gpu_index=0, vram_used_bytes=2 * 2**30,
                vram_total_bytes=16 * 2**30, util_pct=0.0,
                sm_clock_mhz=2400.0, temp_c=40.0, power_w=70.0)
    base.update(kw)
    return qhg.GpuSample(**base)


def test_parse_nvidia_smi_csv_units_and_na():
    out = qhg.parse_nvidia_smi_csv(
        "0, 2048, 16384, 3, 2400, 41, 72.50\n"
        "1, N/A, 16384, N/A, N/A, 38, 65.0\n")
    assert len(out) == 2
    a, b = out
    assert a.gpu_index == 0 and a.util_pct == 3.0
    assert a.vram_used_bytes == 2048 * 2**20
    assert a.vram_total_bytes == 16384 * 2**20
    assert a.sm_clock_mhz == 2400.0 and a.temp_c == 41.0 and a.power_w == 72.5
    # N/A fields stay None, never fabricated
    assert b.vram_used_bytes is None and b.util_pct is None
    assert b.vram_free_bytes is None
    assert qhg.parse_nvidia_smi_csv("") == []
    assert qhg.parse_nvidia_smi_csv("garbage\n") == []


def test_preflight_passes_on_idle_gpus():
    rec = qhg.preflight(probe_fn=lambda: [_sample()],
                        min_free_vram_gib=4, max_util_pct=10)
    assert rec["ok"] and not rec["violations"] and len(rec["samples"]) == 1


def test_preflight_flags_low_vram_and_busy_util():
    low_vram = _sample(vram_used_bytes=14 * 2**30)  # 2 GiB free
    rec = qhg.preflight(probe_fn=lambda: [low_vram],
                        min_free_vram_gib=4, max_util_pct=10)
    assert not rec["ok"]
    assert rec["violations"][0]["check"] == "free_vram"

    busy = _sample(util_pct=37.0)
    rec = qhg.preflight(probe_fn=lambda: [busy],
                        min_free_vram_gib=4, max_util_pct=10)
    assert not rec["ok"]
    assert rec["violations"][0]["check"] == "gpu_util"


def test_preflight_fails_closed_without_a_probe():
    def dead():
        raise RuntimeError("nvidia-smi not found on PATH")
    rec = qhg.preflight(probe_fn=dead)
    assert not rec["ok"]
    assert rec["violations"][0]["check"] == "probe"


def test_preflight_unreported_fields_warn_not_fail():
    s = _sample(vram_used_bytes=None, vram_total_bytes=None, util_pct=None)
    rec = qhg.preflight(probe_fn=lambda: [s],
                        min_free_vram_gib=4, max_util_pct=10)
    assert rec["ok"]
    assert len(rec["warnings"]) == 2


def _series(field_values: dict) -> list[qhg.GpuSample]:
    """zip per-field value lists into a sample series at 1 s spacing."""
    n = max(len(v) for v in field_values.values())
    out = []
    for i in range(n):
        kw = {f: (v[i] if i < len(v) else None)
              for f, v in field_values.items()}
        out.append(_sample(ts=100.0 + i, **kw))
    return out


def test_drift_report_flags_a_clock_sag():
    samples = _series({"sm_clock_mhz": [2400, 2380, 1800, 1750],
                       "temp_c": [40, 41, 42, 42],
                       "power_w": [70, 70, 55, 54]})
    rep = qhg.drift_report(samples)
    assert not rep["ok"]
    assert any("sm_clock_mhz" in w for w in rep["warnings"])
    assert any("power_w" in w for w in rep["warnings"])
    assert rep["gpus"]["0"]["sm_clock_mhz"]["min"] == 1750


def test_drift_report_flags_a_temp_ramp():
    samples = _series({"sm_clock_mhz": [2400, 2400, 2400],
                       "temp_c": [40, 55, 72],
                       "power_w": [70, 70, 69]})
    rep = qhg.drift_report(samples)
    assert not rep["ok"]
    assert any("temp_c" in w for w in rep["warnings"])


def test_drift_report_stable_series_is_clean():
    samples = _series({"sm_clock_mhz": [2400, 2395, 2405],
                       "temp_c": [40, 41, 40],
                       "power_w": [70, 71, 70]})
    rep = qhg.drift_report(samples)
    assert rep["ok"] and not rep["warnings"]
    assert rep["gpus"]["0"]["samples"] == 3


def test_drift_report_too_few_samples_records_not_fails():
    rep = qhg.drift_report([_sample(ts=1.0)])
    assert rep["ok"]
    assert rep["gpus"]["0"]["sm_clock_mhz"]["drift"] == "unverified"


def test_monitor_collects_samples_and_counts_errors():
    rounds = [[_sample()], Exception("hiccup"), [_sample(temp_c=41.0)]]

    def probe():
        item = rounds.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    sleeps = []

    def fake_sleep(period):
        sleeps.append(period)
        if len(sleeps) >= 3:
            mon._stop.set()

    mon = qhg.TelemetryMonitor(probe_fn=probe, period_s=0.01,
                               sleep_fn=fake_sleep)
    mon.start()
    mon.stop()
    assert len(mon.samples) == 2
    assert mon.probe_errors == 1
    rep = mon.report()
    assert rep["probe_errors"] == 1
    assert rep["gpus"]["0"]["samples"] == 2


def test_probe_runner_maps_failures():
    def missing(cmd, **kw):
        raise FileNotFoundError(cmd[0])
    with pytest.raises(RuntimeError, match="nvidia-smi not found"):
        qhg.nvidia_smi_probe(runner=missing)

    def nonzero(cmd, **kw):
        class P:
            returncode = 3
            stderr = "driver unhappy"
            stdout = ""
        return P()
    with pytest.raises(RuntimeError, match="exit 3"):
        qhg.nvidia_smi_probe(runner=nonzero)


def _smi_runner(stdout="", returncode=0, stderr=""):
    def run(cmd, **kw):
        return SimpleNamespace(stdout=stdout, stderr=stderr,
                               returncode=returncode)
    return run


def test_gpu_names_queries_live_driver():
    names = qhg.gpu_names(runner=_smi_runner(
        "NVIDIA GB10\nNVIDIA GeForce RTX 5090\n"))
    assert names == ["NVIDIA GB10", "NVIDIA GeForce RTX 5090"]


def test_gpu_names_unknown_without_driver():
    def no_smi(cmd, **kw):
        raise FileNotFoundError("nvidia-smi")
    assert qhg.gpu_names(runner=no_smi) == ["unknown"]
    assert qhg.gpu_names(runner=_smi_runner(returncode=9)) == ["unknown"]
    assert qhg.gpu_names(runner=_smi_runner("")) == ["unknown"]
