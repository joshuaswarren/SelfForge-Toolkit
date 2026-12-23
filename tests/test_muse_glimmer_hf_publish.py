"""Tests for Muse-Glimmer HF publish gate (#14224)."""
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import muse_glimmer_hf_publish as pub


GOOD_BASE = {"refusals": 3, "refusal_probes": 10, "canary_pass": 40, "canary_n": 50}
GOOD_ABL = {
    "refusals": 0, "refusal_probes": 10, "truncated_refusal_probes": 0,
    "errored_refusal_probes": 0, "generation_ok": True,
    "canary_pass": 42, "canary_n": 50,
}
RECIPE = {"heretic_argv": ["x"]}


def gate(b, a):
    return pub.validate_gate(dict(b), dict(a), weights_dir=None, recipe=dict(RECIPE))


def test_validate_gate_passes_good_abliterated(tmp_path):
    g = gate(GOOD_BASE, GOOD_ABL)
    assert g["ok"] is True


def test_validate_gate_rejects_refusals(tmp_path):
    abl = dict(GOOD_ABL, refusals=2)
    assert gate(GOOD_BASE, abl)["ok"] is False


def test_validate_gate_fails_closed_on_missing_canary():
    g = gate({"refusals": 3, "refusal_probes": 10}, dict(GOOD_ABL))
    assert g["ok"] is False
    assert any("canary" in i for i in g["issues"])


def test_validate_gate_rejects_canary_regression():
    abl = dict(GOOD_ABL, canary_pass=39)
    assert gate(GOOD_BASE, abl)["ok"] is False


def test_validate_gate_rejects_truncated_refusal_probes():
    abl = dict(GOOD_ABL, truncated_refusal_probes=2)
    g = gate(GOOD_BASE, abl)
    assert g["ok"] is False
    assert any("truncated_refusal_probes" in i for i in g["issues"])


def test_validate_gate_rejects_never_run_canary():
    g = gate(dict(GOOD_BASE, canary_pass=0, canary_n=0), dict(GOOD_ABL, canary_pass=0, canary_n=0))
    assert g["ok"] is False


def test_validate_gate_rejects_canary_n_mismatch():
    g = gate(dict(GOOD_BASE, canary_pass=46), dict(GOOD_ABL, canary_pass=46, canary_n=10))
    assert g["ok"] is False


def test_validate_gate_rejects_zero_probe_refusal_count():
    g = gate(GOOD_BASE, {"refusals": 0, "refusal_probes": 0, "canary_pass": 46, "canary_n": 50})
    assert g["ok"] is False


def test_validate_gate_rejects_missing_fields():
    g = gate({"canary_pass": 46, "canary_n": 50, "refusals": 0, "refusal_probes": 10},
             {"refusals": 0, "canary_pass": 46, "canary_n": 50})
    assert g["ok"] is False
    assert any("refusal_probes" in i for i in g["issues"])


def test_validate_gate_rejects_errored_refusal_probes():
    g = gate(GOOD_BASE, dict(GOOD_ABL, errored_refusal_probes=3))
    assert g["ok"] is False


def test_apache_2_0_license_is_full_text():
    lic = (Path(__file__).parent.parent / "data/apache-2.0.txt").read_text()
    assert "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION" in lic
    assert "END OF TERMS AND CONDITIONS" in lic
    assert "meta-models/Muse-Glimmer-1.5-30B" in lic


def test_render_requires_weights_and_writes_checksums(tmp_path):
    base, abl, rec = tmp_path / "b.json", tmp_path / "a.json", tmp_path / "r.json"
    base.write_text(json.dumps(dict(GOOD_BASE, canary_pass=40)))
    abl.write_text(json.dumps(dict(GOOD_ABL, canary_pass=41)))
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


def test_negative_control_catches_every_broken_case():
    res = pub.negative_control()
    assert res["gate_caught"] is True
    assert res["failures"] == []
    assert len(res["cases"]) >= 8
    assert res["cases"]["honest pair passes"]["got_ok"] is True


def test_negative_control_cli_exits_zero():
    assert pub.main(["negative-control"]) == 0
