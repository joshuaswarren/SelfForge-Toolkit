"""Gated ERL (#87, arXiv:2602.13949)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gated_erl as erl  # noqa: E402  # pyright: ignore[reportMissingImports]


def test_gate_strict_below_one_only():
    assert not erl.should_trigger_reflection(1.0)
    assert not erl.should_trigger_reflection(1.5)
    assert erl.should_trigger_reflection(0.999)
    assert erl.should_trigger_reflection(0.0)


def test_passing_first_attempt_never_reflects():
    calls = []

    def reflect(x, y1, stderr):
        calls.append((x, y1, stderr))
        return ("delta", "y2")

    exp, meta = erl.run_gated_experience(
        "x", "y1", 1.0, stderr="", reward_y2=lambda _: 1.0, reflect=reflect,
    )
    assert exp is None
    assert meta["gated"] == "passing_first_attempt"
    assert calls == []


def test_failed_attempt_collects_xy1_stderr_delta_y2():
    def reflect(x, y1, stderr):
        assert stderr == "boom"
        return ("think harder", "fixed")

    exp, meta = erl.run_gated_experience(
        "task", "bad", 0.0,
        stderr="boom",
        reward_y2=lambda y2: 1.0 if y2 == "fixed" else 0.0,
        reflect=reflect,
    )
    assert meta["reflection_triggered"]
    assert exp is not None
    assert exp.y1 == "bad"
    assert exp.delta == "think harder"
    assert exp.y2 == "fixed"
    assert exp.r2 == 1.0


def test_distill_ignores_prompt_positions():
    logits = torch.zeros(5, 4)
    logits[3, 2] = 10.0
    logits[4, 3] = 10.0
    labels = torch.tensor([-100, -100, -100, 2, 3])
    loss = erl.distill_internalization_loss(logits, labels)
    assert loss.item() == pytest.approx(0.0, abs=1e-3)