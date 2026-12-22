"""Tests for the trajectory early-kill in scripts/sft_overfit_guard.py. No
torch: parameters are NumPy arrays and the trainer base class is a stub."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import sft_overfit_guard as og

XS = [0.05 + 0.95 * i / 19 for i in range(20)]
REF = {"max_steps": 1000, "t_offset": 0.0, "loss_offset": 1.0, "final_loss": 2.0,
       "x": XS, "phi": [1.0 + (1.0 - x) * 2.0 for x in XS],
       "norm_ratio": [1.0 + 0.5 * x for x in XS]}


def _expected(step):
    return 1.0 + 1.0 * (1.0 + (1.0 - step / 1000) * 2.0)


def _history(steps, loss_factor=1.0, norm_factor=1.0):
    rows = [{"step": 0, "weight_norm": 10.0}]
    rows += [{"step": s, "loss": _expected(s) * loss_factor,
              "weight_norm": 10.0 * (1.0 + 0.5 * s / 1000) * norm_factor} for s in steps]
    return rows


BAND = range(100, 260, 10)


def test_on_forecast_run_survives():
    v = og.early_kill(_history(BAND), REF)
    assert v["kill"] is False and v["loss_points"] == 16 and v["norm_points"] == 16


def test_loss_above_forecast_kills_but_below_does_not():
    v = og.early_kill(_history(BAND, loss_factor=1.2), REF)
    assert v["kill"] and "above forecast" in v["reason"]
    assert og.early_kill(_history(BAND, loss_factor=0.7), REF)["kill"] is False


def test_norm_drift_kills_in_both_directions():
    for factor in (1.3, 0.7):
        v = og.early_kill(_history(BAND, norm_factor=factor), REF)
        assert v["kill"] and "weight norm" in v["reason"], factor


def test_only_the_10_to_25_percent_band_counts():
    early, late = range(10, 100, 10), range(260, 600, 10)
    for steps in (early, late):
        v = og.early_kill(_history(steps, loss_factor=3.0, norm_factor=3.0), REF)
        assert v == {"kill": False, "reason": None, "loss_points": 0, "norm_points": 0}


def test_one_spike_is_not_a_kill_and_nan_is():
    rows = _history(BAND)
    rows[5]["loss"] *= 2
    assert og.early_kill(rows, REF)["kill"] is False
    for row in rows[5:8]:
        row["loss"] = float("nan")
    assert og.early_kill(rows, REF)["kill"] is True


def test_reference_for_another_run_length_is_refused():
    with pytest.raises(ValueError, match="rebuild the reference"):
        og.early_kill(_history(BAND), REF, max_steps=2000)


def test_router_is_left_out_of_the_weight_norm():
    def params(extra):
        return [("model.layers.0.mlp.gate_proj.weight", np.array([3.0])),
                ("model.layers.0.mlp.experts.0.up_proj.weight", np.array([4.0])), *extra]

    routers = ["model.layers.0.mlp.gate.weight", "model.layers.0.mlp.gate_weight",
               "base_model.model.model.layers.0.mlp.gate.lora_A.default.weight",
               "model.layers.0.block_sparse_moe.gate.weight", "model.layers.0.router.weight"]
    for name in routers:
        assert og.frobenius_norm(params([(name, np.array([100.0]))])) == pytest.approx(5.0), name
    lora_gate_proj = ("x.layers.0.mlp.gate_proj.lora_B.default.weight", np.array([12.0]))
    assert og.frobenius_norm(params([lora_gate_proj])) == pytest.approx(13.0)


def test_frozen_parameters_are_left_out():
    frozen = SimpleNamespace(requires_grad=False)
    assert og.frobenius_norm([("w", np.array([2.0])), ("base", frozen)]) == pytest.approx(2.0)


def test_watch_reference_writes_stop_file(tmp_path, capsys):
    state = tmp_path / "trainer_state.json"
    state.write_text(json.dumps({"max_steps": 1000,
                                 "log_history": _history(BAND, loss_factor=1.5)}))
    ref, stop = tmp_path / "ref.json", tmp_path / "STOP"
    ref.write_text(json.dumps(REF))
    argv = ["watch", str(state), "--once", "--reference", str(ref), "--stop-file", str(stop)]
    assert og.main(argv) == 0
    assert "above forecast" in stop.read_text() and "EARLY-KILL" in capsys.readouterr().out
    assert og.main(["watch", str(state), "--once"]) == 2  # without the reference


class _Model:
    def __init__(self):
        self.weight = np.array([10.0])

    def named_parameters(self):
        return [("lora", self.weight)]


def _train(callback, loss_factor):
    state = SimpleNamespace(max_steps=1000, global_step=0, log_history=[])
    control = SimpleNamespace(should_training_stop=False)
    model = _Model()
    callback.on_train_begin(None, state, control, model=model)
    for step in range(10, 1001, 10):
        state.global_step = step
        model.weight = np.array([10.0 * (1.0 + 0.5 * step / 1000)])
        state.log_history.append({"step": step, "loss": _expected(step) * loss_factor})
        callback.on_log(None, state, control, model=model)
        if control.should_training_stop:
            break
    return state


def test_callback_stops_a_bad_run_inside_the_band():
    guard = og.make_guard_callback(object, REF, log=lambda _m: None)
    state = _train(guard, loss_factor=1.5)
    assert guard.killed and state.global_step == 120


def test_callback_lets_a_good_run_finish_and_logs_norms_from_step_zero():
    for ref in (REF, None):  # None: a reference run, which only records norms
        guard = og.make_guard_callback(object, ref, log=lambda _m: None)
        state = _train(guard, loss_factor=1.0)
        assert guard.killed is None and state.global_step == 1000
        assert state.log_history[0] == {"step": 0, "weight_norm": 10.0}
        assert state.log_history[-1]["weight_norm"] == pytest.approx(15.0)


def test_callback_refuses_a_reference_for_another_run_length():
    guard = og.make_guard_callback(object, {**REF, "max_steps": 50}, log=lambda _m: None)
    with pytest.raises(ValueError, match="this run has 1000"):
        _train(guard, loss_factor=1.0)
