"""Offline unit tests for WB #361 async RL and Dory 2.0."""
import json

import pytest

from selfforge.async_rl import (
    DEFAULT_COLLAPSE_FLOOR,
    GROUP_LEVEL,
    SAMPLE_LEVEL,
    CollapseWatchdog,
    ReplayBuffer,
    StepBalanceProfiler,
    select_granularity,
)
from selfforge.dory2 import (
    GATE_QUALITY_FLOOR,
    LoopKVCache,
    enforce_gate_dtypes,
    last_loop_kv_banned,
    validate_gate_dtype,
)


# --- WB #361: train-vs-rollout step balance profiler -------------------


def test_profiler_counts_and_ratio():
    p = StepBalanceProfiler()
    assert p.ratio is None  # no rollout evidence yet
    for _ in range(4):
        p.record("train")
    for _ in range(2):
        p.record("rollout")
    assert p.train_steps == 4 and p.rollout_steps == 2
    assert p.ratio == pytest.approx(2.0)


def test_profiler_rejects_unknown_event():
    p = StepBalanceProfiler()
    with pytest.raises(ValueError, match="unknown event"):
        p.record("eval")


def test_granularity_defaults_sample_level_when_trainer_bottleneck():
    # C/B > 1: more train steps than rollout batches -> sample-level.
    assert select_granularity(1.0 + 1e-9) == SAMPLE_LEVEL
    assert select_granularity(3.0) == SAMPLE_LEVEL
    assert StepBalanceProfiler().granularity() == GROUP_LEVEL  # no data yet


def test_granularity_stays_group_level_when_balanced():
    assert select_granularity(1.0) == GROUP_LEVEL
    assert select_granularity(0.5) == GROUP_LEVEL
    p = StepBalanceProfiler()
    p.record("train")
    p.record("rollout")
    assert p.granularity() == GROUP_LEVEL


# --- WB #361: 3-step steps-11-30 collapse watchdog ---------------------


def test_watchdog_ignores_steps_before_window():
    w = CollapseWatchdog()
    for step in (8, 9, 10):
        assert w.observe(step, 1e-9, 1.0) is None
    assert w.streak == []  # outside steps-11-30 nothing accumulates


def test_watchdog_fires_after_three_collapsed_steps():
    w = CollapseWatchdog()
    assert w.observe(11, 0.001, 1.0) is None
    assert w.observe(12, 0.002, 1.0) is None
    alert = w.observe(13, 0.001, 1.0)
    assert alert is not None
    assert alert["steps"] == [11, 12, 13]
    assert alert["floor"] == DEFAULT_COLLAPSE_FLOOR
    assert all(v < DEFAULT_COLLAPSE_FLOOR for v in alert["values"])


def test_watchdog_window_ends_at_step_30():
    w = CollapseWatchdog()
    for step in (28, 29):
        w.observe(step, 0.0, 1.0)
    assert w.observe(30, 0.0, 1.0) is not None  # 30 is inside
    w2 = CollapseWatchdog()
    w2.observe(29, 0.0, 1.0)
    assert w2.observe(31, 0.0, 1.0) is None
    assert w2.streak == []  # 31 clears: window closed


def test_watchdog_streak_breaks_on_healthy_step():
    w = CollapseWatchdog()
    w.observe(11, 0.0, 1.0)
    w.observe(12, 0.0, 1.0)
    assert w.observe(13, 0.5, 1.0) is None  # healthy mismatch resets
    assert w.observe(14, 0.0, 1.0) is None
    assert w.streak == [(14, 0.0)]


def test_watchdog_latches_after_firing():
    w = CollapseWatchdog()
    for step in (11, 12, 13, 14, 15):
        w.observe(step, 0.0, 1.0)
    assert w.alert is not None and len(w.alert["steps"]) == 3
    assert w.observe(16, 0.0, 1.0) is None  # fired once, stays latched


def test_watchdog_baseline_normalization_and_guard():
    w = CollapseWatchdog()
    assert w.normalized(0.02, 4.0) == pytest.approx(0.005)
    with pytest.raises(ValueError, match="baseline must be positive"):
        w.observe(11, 0.0, 0.0)


def test_watchdog_repeated_step_cannot_build_a_streak():
    w = CollapseWatchdog()
    for _ in range(3):
        assert w.observe(11, 0.0, 1.0) is None
    assert w.streak == [(11, 0.0)]  # one re-emitted step is one observation
    w.observe(12, 0.0, 1.0)
    assert w.observe(13, 0.0, 1.0) is not None


def test_watchdog_out_of_order_step_does_not_extend_the_streak():
    w = CollapseWatchdog()
    w.observe(11, 0.0, 1.0)
    w.observe(12, 0.0, 1.0)
    assert w.observe(11, 0.0, 1.0) is None  # late replay of 11, not a third step
    assert w.streak == [(11, 0.0), (12, 0.0)]
    assert w.observe(13, 0.0, 1.0) is not None


def test_watchdog_nonfinite_mismatch_is_refused_not_healthy():
    w = CollapseWatchdog()
    w.observe(11, 0.0, 1.0)
    with pytest.raises(ValueError, match="must be finite"):
        w.observe(12, float("nan"), 1.0)
    assert w.streak == [(11, 0.0)]  # NaN neither clears nor extends the streak
    with pytest.raises(ValueError, match="must be finite"):
        w.observe(12, 0.0, float("inf"))


# --- WB #361: replay-buffer queue persistence --------------------------


def test_replay_buffer_fifo_and_capacity(tmp_path):
    b = ReplayBuffer(capacity=2)
    b.push({"step": 1})
    b.push({"step": 2})
    b.push({"step": 3})  # evicts step 1
    assert len(b) == 2
    assert [e["step"] for e in b.entries] == [2, 3]
    with pytest.raises(ValueError, match="capacity"):
        ReplayBuffer(capacity=0)


def test_replay_buffer_save_load_roundtrip(tmp_path):
    b = ReplayBuffer(capacity=8)
    for step in (1, 2, 3):
        b.push({"step": step, "tokens": [step, step + 1]})
    path = tmp_path / "replay.json"
    b.save(path)
    restored = ReplayBuffer.load(path)
    assert [e["step"] for e in restored.entries] == [1, 2, 3]
    assert restored.entries[1]["tokens"] == [2, 3]
    on_disk = json.loads(path.read_text())
    assert on_disk["version"] == ReplayBuffer.VERSION


def test_replay_buffer_load_smaller_capacity_truncates_oldest(tmp_path):
    b = ReplayBuffer(capacity=4)
    for step in range(4):
        b.push({"step": step})
    path = tmp_path / "replay.json"
    b.save(path)
    tight = ReplayBuffer.load(path, capacity=2)
    assert [e["step"] for e in tight.entries] == [2, 3]


def test_replay_buffer_load_rejects_foreign_version(tmp_path):
    path = tmp_path / "replay.json"
    path.write_text(json.dumps({"version": 99, "entries": []}))
    with pytest.raises(ValueError, match="version"):
        ReplayBuffer.load(path)


# --- Dory 2.0: last-loop KV ban during RLVR/OPD logprobs ---------------


def test_last_loop_kv_banned_for_rlvr_and_opd():
    for mode in ("rlvr", "opd"):
        assert last_loop_kv_banned(mode, 3, 4)  # loop 3 of 4 is last
        assert not last_loop_kv_banned(mode, 0, 4)
        assert not last_loop_kv_banned(mode, 2, 4)


def test_last_loop_kv_allowed_outside_banned_modes():
    assert not last_loop_kv_banned("sft", 3, 4)
    assert not last_loop_kv_banned("eval", 3, 4)


def test_loop_kv_cache_refuses_banned_reuse():
    cache = LoopKVCache(total_loops=4)
    cache.store(3, object())
    with pytest.raises(KeyError, match="banned for 'rlvr'"):
        cache.fetch(3, "rlvr")
    with pytest.raises(KeyError, match="banned for 'opd'"):
        cache.fetch(3, "opd")
    assert cache.fetch(3, "sft") is not None  # non-RLVR/OPD passes reuse freely


def test_loop_kv_cache_serves_mid_loops_for_rlvr():
    cache = LoopKVCache(total_loops=4)
    cache.store(1, "kv1")
    assert cache.fetch(1, "rlvr") == "kv1"


# --- Dory 2.0: Q8_0/F16 floor on loop/Householder gates ----------------


def test_gate_floor_accepts_q8_0_f16_f32():
    assert validate_gate_dtype("loop", "Q8_0") == "Q8_0"
    assert validate_gate_dtype("loop", "F16") == "F16"
    assert validate_gate_dtype("householder", "F32") == "F32"


def test_gate_floor_refuses_below_q8_0_naming_gate():
    for kind in ("loop", "householder"):
        with pytest.raises(ValueError, match=f"{kind} gate dtype Q4_0 is below"):
            validate_gate_dtype(kind, "Q4_0")


def test_gate_floor_rejects_unknown_kind_and_dtype():
    with pytest.raises(ValueError, match="unknown gate kind"):
        validate_gate_dtype("router", "F16")
    with pytest.raises(ValueError, match="unknown gate dtype"):
        validate_gate_dtype("loop", "IQ2")


def test_enforce_gate_dtypes_checks_both_gate_kinds():
    ok = enforce_gate_dtypes({"loop": "F16", "householder": "Q8_0"})
    assert ok == {"loop": "F16", "householder": "Q8_0"}
    assert GATE_QUALITY_FLOOR == "Q8_0"
    with pytest.raises(ValueError, match="householder gate dtype Q2_K"):
        enforce_gate_dtypes({"loop": "F16", "householder": "Q2_K"})
