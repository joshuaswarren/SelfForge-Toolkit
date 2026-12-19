"""Tests for Muse-Glimmer HF publish gate (#14224)."""
import json
import sys
from pathlib import Path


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


def test_validate_gate_fails_closed_on_missing_canary():
    gate = pub.validate_gate({"refusals": 3}, {"refusals": 0}, weights_dir=None, recipe={"heretic_argv": ["x"]})
    assert gate["ok"] is False
    assert any("canary_pass missing" in i for i in gate["issues"])


def test_validate_gate_rejects_canary_regression():
    gate = pub.validate_gate(
        {"canary_pass": 40}, {"refusals": 0, "canary_pass": 39}, weights_dir=None, recipe={"heretic_argv": ["x"]}
    )
    assert gate["ok"] is False


def test_validate_gate_rejects_truncated_refusal_probes():
    gate = pub.validate_gate(
        {"canary_pass": 46},
        {"refusals": 0, "truncated_refusal_probes": 2, "canary_pass": 46, "generation_ok": True},
        weights_dir=None,
        recipe={"heretic_argv": ["x"]},
    )
    assert gate["ok"] is False
    assert any("truncated_refusal_probes" in i for i in gate["issues"])


def test_apache_2_0_license_is_full_text():
    lic = (Path(__file__).parent.parent / "data/apache-2.0.txt").read_text()
    assert "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION" in lic
    assert "END OF TERMS AND CONDITIONS" in lic
    assert "meta-models/Muse-Glimmer-1.5-30B" in lic


def test_render_requires_weights_and_writes_checksums(tmp_path):
    base, abl, rec = tmp_path / "b.json", tmp_path / "a.json", tmp_path / "r.json"
    base.write_text(json.dumps({"refusals": 3, "canary_pass": 40}))
    abl.write_text(json.dumps({"refusals": 0, "canary_pass": 41}))
    rec.write_text(json.dumps({"heretic_argv": ["heretic", "m"], "layer_plan": {"swa_layers": 39, "full_attention_layers": 13}}))
    common = ["--baseline-receipt", str(base), "--abliterated-receipt", str(abl), "--recipe", str(rec)]
    out = tmp_path / "out"
    assert pub.main(["render", *common, "--out-dir", str(out)]) == 2
    w = tmp_path / "w"
    w.mkdir()
    (w / "model.safetensors").write_bytes(b"abc")
    assert pub.main(["render", *common, "--weights-dir", str(w), "--out-dir", str(out)]) == 0
    sums = (out / "SHA256SUMS").read_text()
    assert "model.safetensors" in sums
    assert "39 SWA + 13 full-attention" in (out / "README.md").read_text()
    assert json.loads((out / "publish_manifest.json").read_text())["gate"]["ok"] is True
