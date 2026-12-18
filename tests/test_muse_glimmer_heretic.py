"""Tests for Muse-Glimmer Heretic layer plan (#14216)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import muse_glimmer_heretic_abliterate as mg


FIXTURE = {
    "text_config": {
        "num_hidden_layers": 4,
        "layer_types": [
            "sliding_attention", "sliding_attention", "sliding_attention",
            "full_attention",
        ],
    }
}


def test_layer_plan_counts():
    plan = mg.layer_plan_from_config(FIXTURE)
    assert plan["swa_layers"] == 3
    assert plan["full_attention_layers"] == 1
    assert plan["full_attention_indices"] == [3]


def test_fetch_live_config_geometry():
    plan = mg.layer_plan_from_config(mg.fetch_config())
    assert plan["num_hidden_layers"] == 52
    assert plan["swa_layers"] == 39
    assert plan["full_attention_layers"] == 13


def test_inventory_file_present():
    inv = Path(__file__).parent.parent / "data/muse_glimmer_hf_abliteration_inventory.json"
    data = json.loads(inv.read_text())
    assert data["target"].startswith("Muse-Glimmer")
    assert "heretic_verified_1_5" in data


def test_heretic_argv_dry_run(capsys):
    assert mg.run_heretic("meta-models/Muse-Glimmer-1.5-30B", Path("/tmp/out"), dry_run=True) == 0
