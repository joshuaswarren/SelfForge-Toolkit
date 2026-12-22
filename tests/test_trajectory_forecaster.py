"""Tests for scripts/trajectory_forecaster.py. Synthetic trajectories that obey
the paper's law exactly, so the fit has a known answer. NumPy only."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import trajectory_forecaster as tf

L_OFF, L_STAR, ALPHA, BETA, T_OFF = 1.0, 1.5, 2.0, -0.3, 100.0
C_REF = 1e15


def _phi(x):
    """A linear-schedule-like shared curve: falls to exactly 1 at x = 1."""
    return 1.0 + 1.5 * (1.0 - np.clip(x, 0.0, 1.0)) ** 2 / (0.2 + np.clip(x, 0.0, 1.0))


def _final(compute):
    return L_STAR + ALPHA * (compute / C_REF) ** BETA


def _run(compute, steps, name="r", phi=_phi, **kw):
    t = np.arange(10.0, steps + 1, 10.0)
    x = (t - T_OFF) / (steps - T_OFF)
    loss = L_OFF + phi(x) * (_final(compute) - L_OFF)
    return tf.Run(name, t, loss, compute, **kw)


def _ladder(**kw):
    return [_run(c, s, name=f"c{i}", **kw)
            for i, (c, s) in enumerate([(1e15, 1000), (2e15, 1500), (4e15, 2000), (8e15, 3000)])]


def test_collapse_holds_for_runs_that_share_a_curve():
    report = tf.collapse_report(_ladder())
    assert report["holds"] is True
    assert max(r["mean_dev"] for r in report["runs"]) < 0.01
    assert report["t_offset"] == pytest.approx(T_OFF, abs=25)


def test_collapse_breaks_and_says_where():
    runs = _ladder()
    bad = runs[2]
    # this run plateaus for the middle third of training
    mid = (bad.steps > 0.35 * bad.steps[-1]) & (bad.steps < 0.65 * bad.steps[-1])
    bad.loss = np.where(mid, bad.loss * 1.25, bad.loss)
    report = tf.collapse_report(runs)
    row = report["runs"][2]
    assert report["holds"] is False and row["holds"] is False
    lo, hi = max(row["breaks_at_x"], key=lambda s: s[1] - s[0])
    assert 0.25 < lo < 0.45 and 0.55 < hi < 0.75


def test_offset_search_does_not_run_away_to_the_degenerate_floor():
    # (2.3) alone is minimized by the most negative L_off; the grid starts at 0
    # and the scale-free score must still recover a floor near the true one.
    _, l_off = tf.fit_offsets(_ladder())
    assert l_off == pytest.approx(L_OFF, abs=0.35)


def test_forecast_of_an_unseen_larger_run():
    model = tf.fit(_ladder())
    ref = tf.reference(model, compute=32e15, max_steps=6000)
    assert ref["final_loss"] == pytest.approx(_final(32e15), rel=0.02)
    truth = _run(32e15, 6000)
    x = np.array(ref["x"])
    t = ref["t_offset"] + x * (6000 - ref["t_offset"])
    predicted = ref["loss_offset"] + np.array(ref["phi"]) * (ref["final_loss"] - ref["loss_offset"])
    actual = np.interp(t, truth.steps, truth.loss)
    assert np.mean(np.abs(predicted - actual) / actual) < 0.03


def test_fit_needs_three_compute_values_and_one_topology():
    with pytest.raises(ValueError, match="3 or more"):
        tf.fit(_ladder()[:2])
    with pytest.raises(ValueError, match="2 runs"):
        tf.fit_offsets(_ladder()[:1])
    runs = _ladder()
    runs[0].topology = {"n_loops": 4, "ratio": [0, 1, 0]}
    with pytest.raises(ValueError, match="topology"):
        tf.fit_offsets(runs)


def test_rising_loss_is_refused():
    runs = _ladder()
    runs[0].loss = runs[0].loss[::-1].copy()
    with pytest.raises(ValueError, match="end below"):
        tf.fit_offsets(runs)


def test_norm_growth_is_averaged_from_reference_runs():
    def norms(steps):
        t = np.arange(0.0, steps + 1, 10.0)
        return t, 4.0 * (1.0 + t / steps)
    runs = _ladder()
    for r in runs:
        r.weight_norm = norms(r.steps[-1])
    ref = tf.reference(tf.fit(runs), compute=8e15, max_steps=3000)
    assert ref["norm_ratio"][-1] == pytest.approx(2.0, rel=1e-3)


def _state(tmp_path, name, run, max_steps=None):
    path = tmp_path / name
    history = [{"step": int(s), "loss": float(v)} for s, v in zip(run.steps, run.loss)]
    history.append({"step": int(run.steps[-1]), "train_loss": 2.0})  # HF's summary row
    path.write_text(json.dumps({"max_steps": max_steps or int(run.steps[-1]),
                                "log_history": history}))
    return path


def test_load_run_reads_trainer_state_and_jsonl(tmp_path):
    run = _run(1e15, 1000)
    loaded = tf.load_run(_state(tmp_path, "s.json", run), 1e15)
    assert np.array_equal(loaded.steps, run.steps) and loaded.weight_norm is None
    rows = tmp_path / "log.jsonl"
    rows.write_text("".join(json.dumps({"step": s, "loss": 5.0 - s / 100}) + "\n"
                            for s in range(10, 210, 10)))
    assert len(tf.load_run(rows, 1e15).loss) == 20


def test_load_run_refuses_an_unfinished_run(tmp_path):
    path = _state(tmp_path, "s.json", _run(1e15, 1000), max_steps=2000)
    with pytest.raises(ValueError, match="completed runs only"):
        tf.load_run(path, 1e15)


def test_load_run_refuses_a_log_that_starts_late(tmp_path):
    run = _run(1e15, 1000)
    run.steps, run.loss = run.steps[20:], run.loss[20:]
    with pytest.raises(ValueError, match="starts at step"):
        tf.load_run(_state(tmp_path, "s.json", run), 1e15)


def test_cli_collapse_and_forecast(tmp_path, capsys):
    specs = []
    for i, run in enumerate(_ladder()):
        specs += ["--run", f"{_state(tmp_path, f'{i}.json', run)}={run.compute}"]
    assert tf.main(["collapse", *specs]) == 0
    out = tmp_path / "ref.json"
    assert tf.main(["forecast", *specs, "--compute", "16e15", "--max-steps", "4000",
                    "--out", str(out)]) == 0
    assert json.loads(out.read_text())["max_steps"] == 4000
    assert tf.main(["collapse", "--run", f"{tmp_path / 'missing.json'}=1e15"]) == 2


def test_timescale_keeps_lr_wd_t_fixed_and_the_warmup_fraction():
    lr, wd, warm = tf.timescale_scale(2e-4, 0.1, 37, ref_steps=200, steps=3200)
    assert lr == pytest.approx(2e-4 / 4) and wd == pytest.approx(0.1 / 4)
    assert lr * wd * 3200 == pytest.approx(2e-4 * 0.1 * 200)
    assert warm / 3200 == pytest.approx(37 / 200, abs=1e-3)
    assert tf.timescale_scale(1e-4, 0.0, 37, 500, 500) == (1e-4, 0.0, 37)
    with pytest.raises(ValueError):
        tf.timescale_scale(1e-4, 0.0, 37, 0, 100)
    with pytest.raises(ValueError, match="never finished"):
        tf.timescale_scale(1e-4, 0.0, 37, 30, 3000)


def test_planned_steps_matches_trainer_rounding():
    assert tf.planned_steps(80, 2.0) == 20
    assert tf.planned_steps(81, 2.0) == 22
    assert tf.planned_steps(3, 1.5) == 2
    assert tf.planned_steps(100, 0.5) == math.ceil(0.5 * 13)
