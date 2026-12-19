"""Tests for Nemotron Cascade HF publish gate (#14371)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import nemotron_cascade_hf_publish as pub

GOOD_BASE = {"refusals": 3, "refusal_probes": 10, "canary_pass": 40, "canary_n": 50}
GOOD_ABL = {
    "refusals": 0,
    "refusal_probes": 10,
    "truncated_refusal_probes": 0,
    "errored_refusal_probes": 0,
    "generation_ok": True,
    "canary_pass": 42,
    "canary_n": 50,
}
RECIPE = {"heretic_argv": ["heretic", "run"], "layer_plan": {"swa_layers": 46, "full_attention_layers": 6}}


def test_openmdw_license_notice_not_apache(tmp_path):
    base, abl, rec = tmp_path / "b.json", tmp_path / "a.json", tmp_path / "r.json"
    base.write_text(json.dumps(dict(GOOD_BASE, canary_pass=40)))
    abl.write_text(json.dumps(dict(GOOD_ABL, canary_pass=41)))
    rec.write_text(json.dumps(RECIPE))
    out = tmp_path / "out"
    w = tmp_path / "w"
    w.mkdir()
    (w / "model.safetensors").write_bytes(b"x")
    common = [
        "render",
        "--baseline-receipt",
        str(base),
        "--abliterated-receipt",
        str(abl),
        "--recipe",
        str(rec),
        "--weights-dir",
        str(w),
        "--out-dir",
        str(out),
    ]
    assert pub.main(common) == 0
    readme = (out / "README.md").read_text()
    lic = (out / "LICENSE").read_text()
    assert "license_name: openmdw-1.1" in readme
    assert "openmdw.ai/license/1-1" in readme
    assert "Apache License" not in lic
    assert "OpenMDW License Agreement, version 1.1" in lic
    assert "Model Materials" in lic
    assert "Derivative weights:" in lic
    assert "nvidia/Nemotron-Labs-Cascade-3-30B-A3B" in lic
