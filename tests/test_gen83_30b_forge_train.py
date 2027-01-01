"""The Gen-8.3 30B-Dense Forge trainer's GPU-only paths keep the properties CI cannot run.

``scripts/gen83_30b_dense_forge_train.py`` runs on a Colab L4 that CI never
touches, so the two hazards that only show up there are pinned here on CPU:

- the CE parity probe scores one row per forward. The probe rows tokenize to
  different lengths and are never padded, so stacking them into one batch makes
  ``torch.tensor`` raise before training has started;
- every closure reaches the model through the ``live`` dict, and the acceptance
  reload clears it first. A closure that captures a module directly outlives
  ``del model`` and would hold the trained text stack on the GPU next to the
  fresh base, which does not fit an L4.
"""
from __future__ import annotations

import re
import sys
import weakref
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The trainer imports torch at module level, so skip before importing it.
torch = pytest.importorskip("torch")
from scripts import gen83_30b_dense_forge_train as trainer  # noqa: E402

SOURCE = (ROOT / "scripts" / "gen83_30b_dense_forge_train.py").read_text(encoding="utf-8")


def _probe_rows(lengths=(549, 615, 614)):
    return [{"input_ids": list(range(n)), "labels": [1] * n, "n_train_tokens": n - 3} for n in lengths]


def test_stacking_the_probe_rows_is_exactly_the_hazard():
    rows = _probe_rows()
    with pytest.raises(ValueError):
        torch.tensor([row["input_ids"] for row in rows])


def test_parity_probe_scores_each_row_on_its_own():
    rows = _probe_rows()
    seen: list[dict] = []

    def hf_loss_of(row):
        seen.append(row)
        return torch.tensor(2.0 + 0.1 * len(row["input_ids"]) / 100)

    def target_only_of(row, cap_first):
        return torch.tensor(2.0 + 0.1 * len(row["input_ids"]) / 100 - (0.0 if cap_first else 0.25))

    scored = trainer.probe_ce_losses(rows, hf_loss_of, target_only_of, ["a", "b", "c"])
    assert [row["id"] for row in scored] == ["a", "b", "c"]
    # Every row went through both losses by itself: three calls each, never a stacked batch.
    assert seen == rows and len(seen) == 3
    assert [row["target_tokens"] for row in scored] == [546, 612, 611]
    assert [row["hf_ce"] for row in scored] == [2.549, 2.615, 2.614]
    assert all(row["target_only_cap_then_mult"] == row["hf_ce"] for row in scored)
    assert all(abs(row["target_only_mult_then_cap"] - row["hf_ce"] + 0.25) < 1e-6 for row in scored)


def test_parity_decision_gates_on_the_worst_row_and_picks_the_closest_order():
    rows = [
        {"hf_ce": 2.0, "target_only_mult_then_cap": 2.001, "target_only_cap_then_mult": 2.5},
        {"hf_ce": 3.0, "target_only_mult_then_cap": 3.002, "target_only_cap_then_mult": 3.501},
        {"hf_ce": 4.0, "target_only_mult_then_cap": 4.009, "target_only_cap_then_mult": 4.5},
    ]
    cap_first, gate, mean_hf, mean_target = trainer.parity_decision(rows)
    assert (cap_first, mean_hf) == (False, 3.0)
    # 0.009 from the third row, not the 0.004 mean that would hide it.
    assert abs(gate - 0.009) < 1e-9 and abs(mean_target - 3.004) < 1e-9

    flipped = [{**row, "target_only_mult_then_cap": row["target_only_cap_then_mult"],
                "target_only_cap_then_mult": row["target_only_mult_then_cap"]} for row in rows]
    assert trainer.parity_decision(flipped)[0] is True


def test_a_captured_module_outlives_del_model_but_a_cleared_dict_does_not():
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Linear(2, 2)

    model = Toy()
    live = {"backbone": model.backbone}
    parameter = weakref.ref(model.backbone.weight)

    def closure_reaching_through_the_dict():
        return live["backbone"]

    del model
    assert closure_reaching_through_the_dict() is not None and parameter() is not None
    live.clear()
    assert parameter() is None


def test_the_acceptance_reload_releases_the_trained_model_first():
    # The release has to precede the fresh base load, and the pre-PEFT handle goes with it.
    release = SOURCE.index("live.clear()")
    reload_ = SOURCE.index("base_fresh = AutoModelClass.from_pretrained(")
    assert release < reload_
    assert re.search(r"^\s*del pmodel, model, optim, trainable$", SOURCE, re.M)
    # From ``live`` on, nothing calls a model handle directly: the handles are
    # reached only as attribute owners (pmodel.eval(), pmodel.save_pretrained())
    # or through ``live``. A bare call such as ``pmodel(`` inside any closure
    # would capture the handle and survive the release above.
    body = SOURCE[SOURCE.index("live = {"):]
    for handle in ("pmodel", "model", "backbone", "lm_head"):
        assert not re.search(rf"(?<![\w\"']){handle}\(", body), handle
