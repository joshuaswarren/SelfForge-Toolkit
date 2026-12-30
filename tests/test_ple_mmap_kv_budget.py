"""Tests for tools/ple_mmap_kv_budget.py (EXP-016 / WB #301 clean-room transfer)."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parent.parent / "tools" / "ple_mmap_kv_budget.py"
_spec = importlib.util.spec_from_file_location("ple_mmap_kv_budget", TOOL)
assert _spec is not None and _spec.loader is not None
pmb = importlib.util.module_from_spec(_spec)
sys.modules["ple_mmap_kv_budget"] = pmb
_spec.loader.exec_module(pmb)


def make_table(rows=128256, cols=4096, dt=2, name="ple"):
    return pmb.PLETable(name=name, n_rows=rows, n_cols=cols, dtype_bytes=dt)


def make_kv(layers=80, kv_heads=8, head_dim=128, dt=2):
    return pmb.KVPlan(layers, kv_heads, head_dim, dt)


# ---- table_bytes -----------------------------------------------------------

def test_table_bytes_exact():
    t = make_table()
    assert t.table_bytes == 128256 * 4096 * 2


# ---- mmap residency --------------------------------------------------------

def test_mmap_resident_is_fraction_of_table():
    t = make_table()
    assert pmb.mmap_resident_bytes([t], 0.0) == 0
    assert pmb.mmap_resident_bytes([t], 0.10) == int(t.table_bytes * 0.10)
    assert pmb.mmap_resident_bytes([t], 1.0) == t.table_bytes


def test_mmap_resident_rejects_bad_fraction():
    with pytest.raises(ValueError):
        pmb.mmap_resident_bytes([make_table()], 1.5)
    with pytest.raises(ValueError):
        pmb.mmap_resident_bytes([make_table()], -0.1)


# ---- KV bytes per token ----------------------------------------------------

def test_kv_bytes_per_token_counts_k_and_v():
    kv = make_kv()  # 80 layers, 8 heads, 128 dim, fp16
    assert kv.bytes_per_token() == 80 * 8 * 128 * 2 * 2


# ---- budget report ---------------------------------------------------------

def test_fit_on_64gb_host_with_streaming():
    # 20B-class PLE table ~2.1 GB, streaming residency 10%.
    t = make_table()
    kv = make_kv()
    host = pmb.HostProfile(name="m-max-64", total_gb=64)
    rep = pmb.estimate_budget([t], kv, host, context_tokens=4096, touch_fraction=0.10)
    assert rep.fits
    assert rep.over_by_bytes == 0


def test_over_budget_on_16gb_host_full_random():
    # Enough KV context to push even the 16 GB host over its commit budget.
    t = make_table(rows=128256, cols=8192, dt=2)  # ~2.1 GB, fully touched
    kv = make_kv(layers=80, kv_heads=8, head_dim=128, dt=2)
    host = pmb.HostProfile(name="m-base-16", total_gb=16)
    rep = pmb.estimate_budget([t], kv, host, context_tokens=65536, touch_fraction=1.0)
    assert not rep.fits
    assert rep.over_by_bytes > 0


def test_streaming_rescues_16gb_host():
    t = make_table()
    kv = make_kv()
    host = pmb.HostProfile(name="m-base-16", total_gb=16)
    full = pmb.estimate_budget([t], kv, host, 8192, touch_fraction=1.0)
    stream = pmb.estimate_budget([t], kv, host, 8192, touch_fraction=0.10)
    assert stream.projected_rss_bytes < full.projected_rss_bytes


def test_report_shape():
    t = make_table()
    kv = make_kv()
    host = pmb.HostProfile(name="h", total_gb=32)
    rep = pmb.estimate_budget([t], kv, host, 1024)
    assert rep.projected_rss_bytes == rep.mmap_resident_bytes + rep.kv_bytes + rep.fixed_bytes
    assert rep.host == "h"


# ---- largest safe context --------------------------------------------------

def test_largest_safe_context_fits_exactly():
    t = make_table(rows=1000, cols=100, dt=2)  # 200 KB table
    kv = pmb.KVPlan(1, 1, 1, 1)  # 2 B/token
    host = pmb.HostProfile(name="h", total_gb=16, fixed_rss_gb=0, mmap_cache_gb=0, commit_fraction=1.0)
    safe = pmb.largest_safe_context([t], kv, host, touch_fraction=0.0)
    assert safe == host.budget_bytes // kv.bytes_per_token()


def test_largest_safe_context_zero_when_table_exceeds_budget():
    t = make_table(rows=10**9, cols=1000, dt=2)  # 2e12 bytes
    kv = make_kv()
    host = pmb.HostProfile(name="h", total_gb=16)
    assert pmb.largest_safe_context([t], kv, host, touch_fraction=1.0) == 0


def test_largest_safe_context_rejects_zero_kv_rate():
    kv = pmb.KVPlan(1, 0, 1, 1)  # zero bytes per token
    host = pmb.HostProfile(name="h", total_gb=16)
    with pytest.raises(ValueError):
        pmb.largest_safe_context([make_table()], kv, host)


def test_largest_safe_context_rejects_negative_kv_rate():
    # a negative dim makes bytes_per_token negative: slack // per_tok then
    # reports a context count derived from a cost that pays the budget back
    kv = pmb.KVPlan(-1, 1, 1, 1)
    host = pmb.HostProfile(name="h", total_gb=16)
    with pytest.raises(ValueError):
        pmb.largest_safe_context([make_table()], kv, host)


# ---- negative inputs must not report FITS ---------------------------------

def test_estimate_budget_rejects_negative_kv_rate():
    # before the guard, kv_bytes went negative, projected RSS under-reported
    # and a too-tight run could come back fits=True
    kv = pmb.KVPlan(80, -8, 128, 2)
    host = pmb.HostProfile(name="h", total_gb=16)
    with pytest.raises(ValueError):
        pmb.estimate_budget([make_table()], kv, host, 8192)


def test_estimate_budget_rejects_negative_context():
    kv = make_kv()
    host = pmb.HostProfile(name="h", total_gb=16)
    with pytest.raises(ValueError):
        pmb.estimate_budget([make_table()], kv, host, -8192)


def test_cli_rejects_negative_dims():
    for flag in ("--layers", "--kv-heads", "--head-dim", "--kv-dtype-bytes"):
        args = ["--layers", "2", "--kv-heads", "2", "--head-dim", "4",
                "--kv-dtype-bytes", "2", "--context-tokens", "256", "--host-gb", "64"]
        args[args.index(flag) + 1] = "-1"
        with pytest.raises(SystemExit):
            pmb.main(args)
    with pytest.raises(SystemExit):
        pmb.main(["--layers", "2", "--kv-heads", "2", "--head-dim", "4",
                  "--context-tokens", "-256", "--host-gb", "64"])


# ---- spec parsing ----------------------------------------------------------

def test_parse_table_spec_roundtrip():
    t = pmb.parse_table_spec("ple20b:128256:4096:2")
    assert (t.name, t.n_rows, t.n_cols, t.dtype_bytes) == ("ple20b", 128256, 4096, 2)


@pytest.mark.parametrize("bad", ["x:1:2", "a:0:2:2", "a:2:-1:2", "a:2:2:0"])
def test_parse_table_spec_rejects_bad(bad):
    with pytest.raises(ValueError):
        pmb.parse_table_spec(bad)


def test_parse_table_spec_rejects_overflow():
    # 10**400 int x 1 x 1 overflows float conversion in math.isfinite.
    with pytest.raises((ValueError, OverflowError)):
        pmb.parse_table_spec(f"a:{10**400}:1:1")


# ---- CLI -------------------------------------------------------------------

def test_cli_json_report_fits(capsys):
    rc = pmb.main([
        "--table", "ple:1000:100:2",
        "--layers", "2", "--kv-heads", "2", "--head-dim", "4",
        "--kv-dtype-bytes", "2",
        "--context-tokens", "256",
        "--host-gb", "64", "--host-name", "test-host",
        "--json",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["report"]["fits"] is True
    assert out["largest_safe_context_tokens"] > 256


def test_cli_exit_one_when_over_budget():
    rc = pmb.main([
        "--table", "ple:100000000:4096:2",  # ~820 GB table, full touch
        "--layers", "80", "--kv-heads", "8", "--head-dim", "128",
        "--context-tokens", "8192",
        "--host-gb", "16",
        "--touch-fraction", "1.0",
    ])
    assert rc == 1


# ---- 20B-class sanity: the number the row asks to never surprise -----------

def test_20b_ple_never_surprises_16gb_when_streaming():
    """20B model embedding block (vocab 128k x 4096 fp16 ≈ 1.05 GB/layer-table)."""
    tables = [make_table(name=f"ple_{i}") for i in range(4)]
    kv = make_kv()
    host16 = pmb.HostProfile(name="16gb", total_gb=16)
    host64 = pmb.HostProfile(name="64gb", total_gb=64)
    r16 = pmb.estimate_budget(tables, kv, host16, 8192, touch_fraction=0.10)
    r64 = pmb.estimate_budget(tables, kv, host64, 8192, touch_fraction=0.10)
    assert r16.fits or r16.notes, "16 GB must get an actionable note when tight"
    assert r64.fits
    assert math.isfinite(r16.projected_rss_bytes)
