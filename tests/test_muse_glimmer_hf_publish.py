"""Tests for Muse-Glimmer HF publish gate (#14224)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import muse_glimmer_hf_publish as pub


def test_validate_gate_passes_good_abliterated(tmp_path):
    base = tmp_path / "b.json"
    abl = tmp_path / "a.json"
    rec = tmp_path / "r.json"
    base.write_text(json.dumps({"refusals": 3, "canary_pass": 40, "canary_n": 50}))
    abl.write_text(json.dumps({"refusals": 0, "canary_pass": 42, "generation_ok": True}))
    rec.write_text(json.dumps({"heretic_argv": ["heretic", "meta-models/Muse-Glimmer-1.5-30B"]}))
    gate = pub.validate_gate(json.loads(base.read_text()), json.loads(abl.read_text()), weights_dir=None, recipe=json.loads(rec.read_text()))
    assert gate["ok"] is True


def test_validate_gate_rejects_refusals(tmp_path):
    abl = {"refusals": 2, "canary_pass": 50, "generation_ok": True}
    gate = pub.validate_gate({"canary_pass": 40}, abl, weights_dir=None, recipe={"heretic_argv": ["x"]})
    assert gate["ok"] is False
