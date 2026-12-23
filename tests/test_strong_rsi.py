"""Generation-level evidence, independent of the per-rollout reward."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import gen7_recipe
from scripts.strong_rsi import scorecard


@pytest.fixture
def history():
    return [
        {"generation": 5, "train_seconds": 120, "train_flops": 3e15, "eval_suite": "frozen/v1",
         "heldout_accuracy": {"coding": 0.5, "math": 0.3}},
        {"generation": 6, "train_seconds": 60, "train_flops": 2e15, "eval_suite": "frozen/v1",
         "heldout_accuracy": {"coding": 0.6, "math": 0.4}, "improved_by": 5, "loop_artifact": "run/5/patch"},
        {"generation": 7, "train_seconds": 30, "train_flops": 1e15, "eval_suite": "frozen/v1",
         "heldout_accuracy": {"coding": 0.7, "math": 0.5}, "improved_by": 6, "loop_artifact": "run/6/patch"},
    ]


def test_generation_receipt_includes_evidence_and_four_factors(history, tmp_path, capsys):
    path = tmp_path / "history.json"
    path.write_text(json.dumps(history))
    assert gen7_recipe.main(["--generation-history", str(path)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["generation"] == 7
    assert receipt["history"] == history
    card = receipt["strong_rsi"]
    assert card["ok"] and card["score"] == 4
    assert card["factors"] == {"faster_training": True, "fewer_resources": True,
                               "broad_accuracy": True, "repeatable_loop": True}


@pytest.mark.parametrize(("changes", "failed"), [
    ({"train_seconds": 40}, "faster_training"),  # inverse time grows linearly
    ({"train_seconds": 65}, "faster_training"),
    ({"train_flops": 2e15}, "fewer_resources"),
    ({"heldout_accuracy": {"coding": 0.95, "math": 0.39}}, "broad_accuracy"),
    ({"heldout_accuracy": {"coding": 0.95, "math": 0.45}}, "broad_accuracy"),
    ({"improved_by": 5}, "repeatable_loop"),
    ({"loop_artifact": " "}, "repeatable_loop"),
    ({"loop_artifact": "run/5/patch"}, "repeatable_loop"),
])
def test_cannot_compensate_for_failed_factor(history, changes, failed):
    history[-1].update(changes)
    card = scorecard(history)
    assert not card["ok"] and card["score"] < 4
    assert card["factors"][failed] is False
    assert card["factors"]["repeatable_loop"] is False


def test_loop_checks_each_transition(history, tmp_path, capsys):
    history[1].pop("loop_artifact")
    path = tmp_path / "history.json"
    path.write_text(json.dumps(history))
    assert gen7_recipe.main(["--generation-history", str(path)]) == 44
    assert json.loads(capsys.readouterr().out)["strong_rsi"]["score"] == 3


def test_short_history_never_claims_a_loop(history):
    assert not scorecard([])["ok"]
    assert all(value is None for value in scorecard([])["factors"].values())
    card = scorecard(history[:2])
    assert not card["ok"] and card["factors"]["repeatable_loop"] is None
    assert card["factors"]["fewer_resources"] is True


@pytest.mark.parametrize("changes", [
    {"generation": 9}, {"generation": True}, {"train_seconds": 0}, {"train_flops": False},
    {"train_seconds": float("inf")}, {"eval_suite": "changed"}, {"ok": False},
    {"heldout_accuracy": {"coding": 1.0}}, {"heldout_accuracy": {"coding": 0.9, "other": 0.8}},
    {"heldout_accuracy": {"coding": 0.9, "math": float("nan")}},
    {"heldout_accuracy": {"coding": 1.01, "math": 0.8}},
])
def test_refuse_bad_or_incomparable_evidence(history, changes):
    history[-1].update(changes)
    with pytest.raises(ValueError):
        scorecard(history)
