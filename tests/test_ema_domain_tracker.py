"""Tests for scripts/ema_domain_tracker.py — EMA vs raw mix-overfit detector.

Run: python3 -m pytest tests/test_ema_domain_tracker.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import ema_domain_tracker as tr  # noqa: E402

DOMAINS = ("code", "stem", "news", "wiki")


def _table(raw_by_domain, ema_by_domain, steps=(10, 20, 30), domains=DOMAINS):
    out = {}
    for step in steps:
        out[step] = {d: {"raw": raw_by_domain[d], "ema": ema_by_domain[d]} for d in domains}
    return out


def _row(domain, step, variant, bpb):
    return {"domain": domain, "checkpoint": step, "variant": variant, "bpb": bpb}


def _rows(table, domains=DOMAINS):
    return [_row(d, s, v, t[d][v]) for s, t in table.items() for d in domains for v in ("ema", "raw")]


def test_equal_gaps_are_invisible():
    # Raw beats EMA by the same margin on every domain: no mix signal.
    table = _table({d: 2.0 for d in DOMAINS}, {d: 2.1 for d in DOMAINS})
    report = tr.track(table, list(DOMAINS))
    assert report["flagged"] == {}
    assert all(z == 0.0 for step in report["z"].values() for z in step.values())


def test_one_domain_improving_fast_is_flagged():
    ema = {d: 3.0 for d in DOMAINS}
    raw = {d: 2.9 for d in DOMAINS} | {"code": 2.4}
    table = _table(raw, ema)
    report = tr.track(table, list(DOMAINS), consecutive=2)
    assert set(report["flagged"]) == {"code"}
    assert report["flagged"]["code"]["first_flagged"] == 30
    # The gap is constant, so the run needs two watched checkpoints.
    assert report["z"]["20"]["code"] == report["z"]["30"]["code"] < 0


def test_a_single_checkpoint_spike_does_not_flag():
    ema = {d: 3.0 for d in DOMAINS}
    raw = {d: 2.9 for d in DOMAINS} | {"code": 2.4}
    table = _table(raw, ema)
    table[30]["code"]["raw"] = 2.9  # the gap returns to the pack before two in a row
    assert tr.track(table, list(DOMAINS), consecutive=2)["flagged"] == {}


def test_a_tiny_deviation_that_only_the_z_score_sees_does_not_flag():
    # Near-tied peers make the z-score large; the absolute margin says no.
    ema = {d: 3.0 for d in DOMAINS}
    raw = {d: 2.9 for d in DOMAINS} | {"code": 2.87}
    table = _table(raw, ema)
    assert tr.track(table, list(DOMAINS), consecutive=2)["flagged"] == {}


def test_outlier_with_identical_peers_still_flags():
    # Three identical gaps and one outlier: MAD is 0, so the mean fallback runs.
    ema = {d: 3.0 for d in DOMAINS}
    raw = {d: 2.9 for d in DOMAINS} | {"stem": 2.4}
    table = _table(raw, ema)
    report = tr.track(table, list(DOMAINS), consecutive=2)
    assert set(report["flagged"]) == {"stem"}
    assert report["z"]["30"]["stem"] < -tr.DEFAULT_MIN_Z
    assert all(math.isfinite(z) for step in report["z"].values() for z in step.values())


def test_identical_gaps_give_zero_z():
    table = _table({d: 2.1 for d in DOMAINS}, {d: 2.0 for d in DOMAINS})
    assert all(z == 0.0 for z in tr.standardized_gaps(table)[10].values())


def test_flat_raw_while_everyone_else_rises_is_a_drop():
    # All BPBs rise, but code's raw does not: its gap falls below its peers'.
    raw = ema = {d: 3.0 for d in DOMAINS}
    table = _table(raw, ema, steps=(10, 20))
    table[20] = {d: {"raw": 3.4, "ema": 3.4} for d in DOMAINS} | {"code": {"raw": 3.0, "ema": 3.4}}
    report = tr.track(table, list(DOMAINS), consecutive=1, warmup=0)
    assert set(report["flagged"]) == {"code"}


def test_warmup_skips_the_first_checkpoint():
    table = _table({d: 2.9 for d in DOMAINS}, {d: 3.5 for d in DOMAINS}, steps=(10, 20))
    report = tr.track(table, list(DOMAINS), warmup=1, consecutive=1)
    # Every z is reported; the warmup only keeps step 10 out of the run rule.
    assert list(report["z"]) == ["10", "20"]
    assert report["checkpoints"][report["settings"]["warmup"]:] == [20]


def test_flag_records_only_the_first_completed_run():
    ema = {d: 3.0 for d in DOMAINS}
    raw = {d: 2.9 for d in DOMAINS} | {"code": 2.4}
    table = _table(raw, ema)
    report = tr.track(table, list(DOMAINS), consecutive=1)
    assert report["flagged"] == {"code": {"first_flagged": 20, "z": report["z"]["20"]["code"],
                                          "gap_margin": report["flagged"]["code"]["gap_margin"]}}
    # code's gap is -0.6 against a median peer gap of -0.1.
    assert report["flagged"]["code"]["gap_margin"] == pytest.approx(0.5)


def _write(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def test_cli_flags_the_domain(tmp_path):
    ema = {d: 3.0 for d in DOMAINS}
    raw = {d: 2.9 for d in DOMAINS} | {"stem": 2.4}
    out = tmp_path / "out"
    rc = tr.main(["--bpb", _write(tmp_path / "b.jsonl", _rows(_table(raw, ema))),
                  "--out-dir", str(out)])
    assert rc == 1
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert set(report["flagged"]) == {"stem"}
    assert report["schema"] == tr.SCHEMA


def test_cli_clean_run_exits_0(tmp_path):
    table = _table({d: 2.9 for d in DOMAINS}, {d: 3.0 for d in DOMAINS})
    assert tr.main(["--bpb", _write(tmp_path / "b.jsonl", _rows(table)),
                    "--out-dir", str(tmp_path / "out")]) == 0


@pytest.mark.parametrize("mutate,pattern", [
    (lambda rows: [], r"no BPB rows"),
    (lambda rows: [r for r in rows if r["domain"] in DOMAINS[:3]], r"peer baseline"),
    (lambda rows: rows + [_row("code", 10, "raw", 2.5)], r"two raw rows"),
    (lambda rows: rows[:-1], r"checkpoint 10: missing"),
    (lambda rows: [dict(r, bpb=0.0) if r["domain"] == "code" and r["variant"] == "raw" else r for r in rows], r"finite and > 0"),
    (lambda rows: [dict(r, bpb=float("nan")) if r["domain"] == "stem" and r["variant"] == "raw" else r for r in rows], r"finite and > 0"),
    (lambda rows: [dict(r, bpb=True) if r["domain"] == "news" and r["variant"] == "raw" else r for r in rows], r"finite and > 0"),
    (lambda rows: [dict(r, checkpoint="10") if r["domain"] == "wiki" else r for r in rows], r"integer step"),
    (lambda rows: [dict(r, variant="ema_v2") if r["domain"] == "wiki" else r for r in rows], r"variant must be"),
    (lambda rows: [dict(r, domain="") if r["domain"] == "wiki" else r for r in rows], r"non-empty string"),
])
def test_load_rejects_each_bad_shape(mutate, pattern):
    good = _rows(_table({d: 2.0 for d in DOMAINS}, {d: 2.1 for d in DOMAINS}, steps=(10,)))
    with pytest.raises(ValueError, match=pattern):
        tr.load_bpb(mutate(good))


@pytest.mark.parametrize("kw,match", [
    ({"min_z": 0.0}, "min_z"), ({"min_gap": -1.0}, "min_gap"),
    ({"consecutive": 0}, "consecutive"), ({"warmup": -1}, "warmup"),
])
def test_bad_settings_are_refused(kw, match):
    table = _table({d: 2.0 for d in DOMAINS}, {d: 2.1 for d in DOMAINS})
    with pytest.raises(ValueError, match=match):
        tr.track(table, list(DOMAINS), **kw)


def test_too_few_checkpoints_is_refused():
    table = _table({d: 2.0 for d in DOMAINS}, {d: 2.1 for d in DOMAINS}, steps=(10,))
    with pytest.raises(ValueError, match="checkpoints"):
        tr.track(table, list(DOMAINS))


def test_too_few_checkpoints_for_a_run_is_refused():
    # warmup 1 + a run of 2 needs three checkpoints.
    table = _table({d: 2.0 for d in DOMAINS}, {d: 2.1 for d in DOMAINS}, steps=(10, 20))
    with pytest.raises(ValueError, match="need at least 3"):
        tr.track(table, list(DOMAINS), consecutive=2, warmup=1)


def test_cli_bad_input_exits_2(tmp_path):
    with pytest.raises(SystemExit) as e:
        tr.main(["--bpb", _write(tmp_path / "b.jsonl", [{"checkpoint": "x"}]),
                 "--out-dir", str(tmp_path / "out")])
    assert e.value.code == 2
    assert not (tmp_path / "out").exists()
