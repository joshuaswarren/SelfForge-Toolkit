"""Tests for scripts/tco_metrics.py (throughput-per-dollar TCO rows)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import tco_metrics as tco  # noqa: E402


def test_every_dispatched_device_is_priced():
    for name in ("apple_m1", "apple_m2", "apple_m5", "arc_b60",
                 "rx_9070", "rx_7600", "gb10", "rtx_5060_ti",
                 "h100_sxm", "gb300_nvl72"):
        assert tco.cost_per_hour_usd(name) > 0


def test_cost_model_components_and_overrides():
    want = (500.0 / 26280 + 0.030 * 0.15) * 1.10  # apple_m2
    assert tco.cost_per_hour_usd("apple_m2") == pytest.approx(want)
    assert tco.cost_per_hour_usd("apple_m2", usd_per_kwh=0.0) < want
    assert tco.cost_per_hour_usd("apple_m2",
                                 amort_hours=26280 * 2) < want
    # datacenter parts outprice desk parts per hour
    assert (tco.cost_per_hour_usd("h100_sxm")
            > tco.cost_per_hour_usd("rtx_5060_ti"))
    assert (tco.cost_per_hour_usd("gb300_nvl72")
            > tco.cost_per_hour_usd("h100_sxm"))


def test_unknown_device_is_refused():
    with pytest.raises(ValueError, match="unknown device"):
        tco.cost_per_hour_usd("a100")


def test_row_math_and_multiplier_direction():
    row = tco.tco_row(100.0, "rtx_5060_ti")
    assert row["prov"] == "modeled" and row["device"] == "rtx_5060_ti"
    h = row["vs"]["h100_sxm"]
    # multiplier * ref-tpd reproduces device tpd (within rounding)
    assert (h["tokens_per_dollar"] * h["effective_cluster_cost_multiplier"]
            == pytest.approx(row["tokens_per_dollar"], rel=1e-3))
    # same rate on a desk card is far more tokens per dollar than an H100
    assert h["effective_cluster_cost_multiplier"] > 10


def test_zero_rate_keeps_none_fields():
    row = tco.tco_row(0.0, "apple_m5")
    assert row["tokens_per_dollar"] is None
    assert row["vs"]["gb300_nvl72"]["effective_cluster_cost_multiplier"] is None
    assert row["cost_per_hour_usd"] > 0  # the device cost is still modeled


def test_receipt_declares_assumptions_and_refs():
    rec = tco.tco_receipt([tco.tco_row(10.0, "gb10")], refs=("h100_sxm",))
    assert rec["schema"] == tco.SCHEMA and rec["prov"] == "modeled"
    assert rec["assumptions"]["amortization_hours"] == 26280
    assert rec["refs"] == ["h100_sxm"]


def test_summary_line_reads_cleanly():
    line = tco.summary_line(tco.tco_row(45.0, "apple_m2"))
    assert "apple_m2" in line and "tok/$" in line and "h100_sxm x" in line


def test_cli_lists_and_prices(capsys):
    assert tco.main(["--list-devices"]) == 0
    out = capsys.readouterr().out
    assert "apple_m2" in out and "h100_sxm" in out
    assert tco.main(["--tok-s", "45", "--device", "apple_m2"]) == 0
    out = capsys.readouterr().out
    assert "tco-throughput-per-dollar/1" in out
    with pytest.raises(SystemExit):
        tco.main(["--tok-s", "0", "--device", "apple_m2"])
