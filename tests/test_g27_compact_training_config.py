"""Tests for the G27 compact 12B-30B domain-specialized training config and 16 GB budget gate."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import g27_compact_training_config as mod  # noqa: E402
from selfforge.memory_guard import GIB, PROFILE_16GB  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "g27-compact-12b-30b-training.json"
QUANT_RECEIPT_PATH = ROOT / "data" / "receipts" / "g27_12b_quant_profile_16gb.json"
FORGE_30B_RECEIPT_PATH = ROOT / "data" / "receipts" / "gen83_30b_dense_forge_receipt.json"
CORPUS_PATH = ROOT / "data" / "gen83_12b_dense_corpus.jsonl"


def _load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def test_committed_config_passes_validation_and_fits_16gb_budget():
    report = mod.validate_config_file(CONFIG_PATH)
    assert report["schema"] == mod.REPORT_SCHEMA
    assert report["goal"] == "G27"
    assert report["verdict"] == "PASS"
    assert report["errors"] == []

    mem = report["memory"]
    assert mem["swap_bytes"] == 0
    assert mem["peak_bytes"] <= 16 * GIB
    assert mem["fits_all_profiles"] is True

    # Must fit both the stricter 12 GiB 16 GB unified ceiling and 14.5 GiB 16 GB VRAM ceiling.
    for profile_name in ("16gb-unified", "16gb-vram"):
        profile = mem["profiles"][profile_name]
        assert profile["fits"] is True, f"must fit {profile_name}"
        assert profile["headroom_bytes"] > 0
        assert profile["peak_bytes"] == mem["peak_bytes"]
        assert profile["headroom_bytes"] == profile["budget_bytes"] - profile["peak_bytes"]


def test_config_is_bound_to_committed_g27_artifacts_and_corpus():
    cfg = _load_config()
    quant_receipt = json.loads(QUANT_RECEIPT_PATH.read_text(encoding="utf-8"))
    forge_30b = json.loads(FORGE_30B_RECEIPT_PATH.read_text(encoding="utf-8"))

    # Aligns with G27 memory_guard PROFILE_16GB and G27 12B quant profile receipt.
    assert cfg["memory_budget"]["memory_guard_profile"] == PROFILE_16GB.name
    assert cfg["memory_budget"]["hard_budget_bytes"] == PROFILE_16GB.total_ram_bytes
    assert cfg["memory_budget"]["profiles"]["16gb-unified"]["budget_bytes"] == (
        quant_receipt["profiles"]["16gb-unified"]["machine"]["budget_bytes"]
    )

    # Pinned 12B base model and measured 4-bit weight bytes match the committed G27 receipt.
    base = cfg["base_model"]
    src_base = quant_receipt["source_receipt"]["base_model"]
    assert base["repo"] == src_base["repo"]
    assert base["revision"] == src_base["revision"]
    assert base["config_sha256"] == src_base["config_sha256"]
    assert base["architecture"]["quant_4bit_weight_bytes"] == (
        quant_receipt["quant_artifacts"]["mlx-4bit-g64"]["weights_bytes"]
    )

    # Domain corpus SHA-256 matches the committed file on disk and uses zero heldout suites.
    ds = cfg["domain_specialization"]["dataset"]
    assert ds["sha256"] == mod.sha256_file(CORPUS_PATH)
    assert ds["heldout_suites_used"] == []

    # Upper-band 30B reference matches the measured Forge receipt.
    assert cfg["upper_band_reference"]["measured_l4_peak_gib"] == forge_30b["training"]["peak_vram_gib"]


def test_upper_band_30b_reference_exceeds_16gb_and_matches_measured_window():
    report = mod.validate_config_file(CONFIG_PATH)
    upper = report["upper_band_reference"]
    assert upper["family"] == "30B-Dense"
    assert upper["fits_16gb"] is False
    # Empirical calibration against the committed Gen-8.3 L4 run (21.05 GiB) and Gen-7 r16 (20.33 GiB).
    peak_gib = upper["peak_bytes"] / GIB
    assert 19.0 <= peak_gib <= 23.0, f"unexpected 30B estimate: {peak_gib:.2f} GiB"
    assert upper["peak_bytes"] > 16 * GIB


def test_negative_control_selecting_30b_for_16gb_is_refused():
    cfg = _load_config()
    upper = cfg["upper_band_reference"]
    cfg["selected_family"] = upper["family"]
    cfg["base_model"]["repo"] = upper["repo"]
    cfg["base_model"]["revision"] = upper["revision"]
    cfg["base_model"]["model_type"] = upper["model_type"]
    cfg["base_model"]["params_billions"] = upper["params_billions"]
    cfg["base_model"]["architecture"] = copy.deepcopy(upper["architecture"])

    report = mod.validate_config(cfg)
    assert report["verdict"] == "FAIL"
    assert report["memory"]["fits_all_profiles"] is False
    assert any("exceeds" in err for err in report["errors"])


def test_negative_control_bf16_unquantized_12b_exceeds_16gb():
    cfg = _load_config()
    cfg["training"]["quant"] = "bf16"
    report = mod.validate_config(cfg)
    assert report["verdict"] == "FAIL"
    assert report["memory"]["fits_all_profiles"] is False
    assert any("exceeds" in err for err in report["errors"])


def test_negative_control_disabling_gradient_checkpointing_fails_16gb_unified():
    cfg = _load_config()
    cfg["training"]["gradient_checkpointing"] = False
    report = mod.validate_config(cfg)
    assert report["verdict"] == "FAIL"
    assert report["memory"]["profiles"]["16gb-unified"]["fits"] is False
    assert any("16gb-unified" in err for err in report["errors"])


def test_negative_control_oversized_batch_and_seq_len_fails_16gb():
    cfg = _load_config()
    cfg["training"]["batch"] = 4
    cfg["training"]["seq_len"] = 8192
    report = mod.validate_config(cfg)
    assert report["verdict"] == "FAIL"
    assert report["memory"]["fits_all_profiles"] is False


def test_negative_controls_for_swap_heldout_leak_corpus_hash_and_overfit_guard():
    # Non-zero swap must be refused.
    cfg = _load_config()
    cfg["memory_budget"]["swap_bytes"] = 4096
    report = mod.validate_config(cfg)
    assert report["verdict"] == "FAIL"
    assert any("swap_bytes" in err for err in report["errors"])

    # Non-empty heldout_suites_used must be refused.
    cfg = _load_config()
    cfg["domain_specialization"]["dataset"]["heldout_suites_used"] = ["optbench-v5h"]
    report = mod.validate_config(cfg)
    assert report["verdict"] == "FAIL"
    assert any("heldout_suites_used" in err for err in report["errors"])

    # Tampered corpus SHA-256 must be refused.
    cfg = _load_config()
    cfg["domain_specialization"]["dataset"]["sha256"] = "0" * 64
    report = mod.validate_config(cfg)
    assert report["verdict"] == "FAIL"
    assert any("sha256" in err for err in report["errors"])

    # Overfit guard cap above 0.95 must be refused.
    cfg = _load_config()
    cfg["training"]["overfit_guard"]["token_acc_cap"] = 0.99
    report = mod.validate_config(cfg)
    assert report["verdict"] == "FAIL"
    assert any("token_acc_cap" in err for err in report["errors"])

    # Tampered weight_bytes below measured G27 receipt floor must be refused.
    cfg = _load_config()
    cfg["base_model"]["architecture"]["quant_4bit_weight_bytes"] = 1024
    report = mod.validate_config(cfg)
    assert report["verdict"] == "FAIL"
    assert any("quant_4bit_weight_bytes" in err for err in report["errors"])

    # Out-of-band model size (<12B or >30B) must be refused.
    cfg = _load_config()
    cfg["base_model"]["params_billions"] = 7
    report = mod.validate_config(cfg)
    assert report["verdict"] == "FAIL"
    assert any("parameter_band" in err or "params_billions" in err for err in report["errors"])


def test_bool_and_non_finite_values_are_refused():
    cfg = _load_config()
    cfg["training"]["lora_r"] = True
    report = mod.validate_config(cfg)
    assert report["verdict"] == "FAIL"

    cfg = _load_config()
    cfg["training"]["lr"] = float("nan")
    report = mod.validate_config(cfg)
    assert report["verdict"] == "FAIL"


def test_cli_validate_exit_codes(tmp_path):
    # Exit 0 for committed valid config.
    ok = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "g27_compact_training_config.py"),
         "validate", "--config", str(CONFIG_PATH)],
        capture_output=True, text=True, check=False,
    )
    assert ok.returncode == 0, ok.stderr
    parsed = json.loads(ok.stdout)
    assert parsed["verdict"] == "PASS"

    # Exit 1 for over-budget config.
    bad_cfg = _load_config()
    bad_cfg["training"]["quant"] = "bf16"
    bad_path = tmp_path / "over_budget.json"
    bad_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
    fail = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "g27_compact_training_config.py"),
         "validate", "--config", str(bad_path)],
        capture_output=True, text=True, check=False,
    )
    assert fail.returncode == 1
    assert json.loads(fail.stdout)["verdict"] == "FAIL"

    # Exit 2 for malformed JSON.
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    err = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "g27_compact_training_config.py"),
         "validate", "--config", str(broken)],
        capture_output=True, text=True, check=False,
    )
    assert err.returncode == 2


def test_ci_workflow_runs_g27_compact_training_config_gate():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "scripts/g27_compact_training_config.py validate" in ci
    assert "configs/g27-compact-12b-30b-training.json" in ci
