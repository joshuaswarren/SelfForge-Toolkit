"""Tests for the G27 compact 12B quant profile receipt for 16 GB machines."""

from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import g27_12b_quant_profile_16gb as mod

RECEIPT_PATH = ROOT / "data" / "receipts" / "g27_12b_quant_profile_16gb.json"
SOURCE_RECEIPT = ROOT / "data" / "receipts" / "gen83_12b_dense_quant_smoke.json"


def test_kv_bytes_matches_pinned_gemma4_12b_architecture():
    # Below sliding window (512 < 1024): 40 sliding * 8 kv * 256 dim * 2(K+V) * 2B = 327,680 B/tok
    # plus 8 full * 1 global kv * 512 dim * 2(K+V) * 2B = 16,384 B/tok -> 344,064 B/tok.
    assert mod.kv_bytes(512, "bf16") == 512 * (327_680 + 16_384)
    # At sliding window (1024): sliding caps at 320 MiB; full adds 16 MiB.
    assert mod.kv_bytes(1024, "bf16") == 335_544_320 + 16_777_216
    # At 16,384 ctx: 320 MiB sliding cap + 256 MiB full = 576 MiB.
    assert mod.kv_bytes(16_384, "bf16") == 603_979_776
    # At 32,768 ctx: 320 MiB sliding cap + 512 MiB full = 832 MiB.
    assert mod.kv_bytes(32_768, "bf16") == 872_415_232
    # Q8_0 (34 bytes per 32 values): 170 MiB sliding cap + 136 MiB full @ 16K = 306 MiB.
    assert mod.kv_bytes(16_384, "q8_0") == 320_864_256
    assert mod.kv_bytes(32_768, "q8_0") == 463_470_592


@pytest.mark.parametrize("bad_ctx", [0, -256, 100, True, False, 262_144 + 256])
def test_kv_bytes_refuses_invalid_context_lengths(bad_ctx):
    with pytest.raises(ValueError):
        mod.kv_bytes(bad_ctx, "bf16")


def test_kv_bytes_refuses_unknown_dtype():
    with pytest.raises(ValueError, match="unsupported kv_dtype"):
        mod.kv_bytes(16_384, "fp4")


def test_committed_receipt_reproduces_byte_identically_and_verifies():
    assert RECEIPT_PATH.is_file(), f"missing committed receipt {RECEIPT_PATH}"
    expected = mod.build_receipt(SOURCE_RECEIPT)
    committed = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert committed == expected
    assert RECEIPT_PATH.read_text(encoding="utf-8") == json.dumps(expected, indent=2) + "\n"
    assert mod.verify_receipt(RECEIPT_PATH, SOURCE_RECEIPT) == []


def test_measured_12b_quants_fit_16gb_machines_with_zero_swap():
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert receipt["schema"] == mod.RECEIPT_SCHEMA
    assert receipt["goal"] == "G27"
    assert receipt["family"] == "12B-Dense"
    assert receipt["verdict"] == "PASS"

    # Provenance binds directly to the committed Gen-8.3 12B smoke receipt.
    assert receipt["source_receipt"]["sha256"] == mod.sha256_file(SOURCE_RECEIPT)
    assert receipt["source_receipt"]["base_model"]["repo"] == "google/gemma-4-12B-it"
    assert receipt["source_receipt"]["base_model"]["config_sha256"] == (
        "478c46e8d2c52d5c2d85bf67e3b3e8c90e7c9d91086cee27e3c267907e936bd9"
    )

    # Measured byte totals from data/receipts/gen83_12b_dense_quant_smoke.json.
    mlx = receipt["quant_artifacts"]["mlx-4bit-g64"]
    gguf = receipt["quant_artifacts"]["gguf-q4-k-m"]
    assert mlx["weights_bytes"] == 6_803_923_520
    assert mlx["bundle_bytes"] == 6_836_245_257
    assert gguf["weights_bytes"] == 7_381_391_200
    assert mlx["smoke_crashes"] == 0 and gguf["smoke_crashes"] == 0

    # 16 GB unified memory (12 GiB wired budget): both measured quants fit cleanly with zero swap.
    u16 = receipt["profiles"]["16gb-unified"]
    assert u16["machine"]["memory_bytes"] == 16 * mod.GIB
    assert u16["machine"]["budget_bytes"] == 12 * mod.GIB
    for quant_id in ("mlx-4bit-g64", "gguf-q4-k-m"):
        entry = u16["quants"][quant_id]
        assert entry["fits"] is True
        assert entry["swap_bytes"] == 0
        assert entry["required_bytes"] <= u16["machine"]["budget_bytes"]
        assert entry["headroom_bytes"] == u16["machine"]["budget_bytes"] - entry["required_bytes"]
        assert entry["headroom_bytes"] > 0

    # 16 GB host RAM CPU-only (10 GiB swap-free RSS budget): Q4_K_M fits with zero swap.
    cpu16 = receipt["profiles"]["16gb-ram-cpu"]
    assert cpu16["machine"]["memory_bytes"] == 16 * mod.GIB
    assert cpu16["machine"]["budget_bytes"] == 10 * mod.GIB
    cpu_q4 = cpu16["quants"]["gguf-q4-k-m"]
    assert cpu_q4["fits"] is True
    assert cpu_q4["swap_bytes"] == 0
    assert cpu_q4["required_bytes"] <= cpu16["machine"]["budget_bytes"]
    assert cpu_q4["headroom_bytes"] > 0

    # 16 GB RAM + 6 GiB discrete VRAM: Q4_K_M exceeds full-VRAM fit (needs hybrid split)
    # while fitting within the 10 GiB host RSS ceiling.
    vram6 = receipt["profiles"]["16gb-ram-6gb-vram"]
    q4_vram6 = vram6["quants"]["gguf-q4-k-m"]
    assert q4_vram6["fits_full_vram"] is False
    assert q4_vram6["requires_hybrid_split"] is True
    assert q4_vram6["fits_host_rss"] is True
    assert q4_vram6["swap_bytes"] == 0


def test_negative_controls_are_rejected_on_every_16gb_profile():
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    controls = receipt["negative_controls"]
    assert set(controls) == {"bf16-unquantized", "q8_0-planning-bound"}
    for name, control in controls.items():
        assert control["expected_fits"] is False, name
        for profile_name in ("16gb-unified", "16gb-ram-cpu"):
            result = control["profiles"][profile_name]
            assert result["fits"] is False, f"{name} must not fit on {profile_name}"
            assert result["headroom_bytes"] < 0
            assert result["required_bytes"] > result["budget_bytes"]


def _write_tampered(tmp_path: Path, mutate) -> Path:
    data = copy.deepcopy(json.loads(RECEIPT_PATH.read_text(encoding="utf-8")))
    mutate(data)
    out = tmp_path / "tampered.json"
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return out


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.__setitem__("verdict", "FAIL"),
        lambda d: d["source_receipt"].__setitem__("sha256", "0" * 64),
        lambda d: d["profiles"]["16gb-unified"]["quants"]["mlx-4bit-g64"].__setitem__("swap_bytes", 4096),
        lambda d: d["profiles"]["16gb-ram-cpu"]["quants"]["gguf-q4-k-m"].__setitem__("headroom_bytes", 1),
        lambda d: d["negative_controls"]["q8_0-planning-bound"]["profiles"]["16gb-unified"].__setitem__("fits", True),
        lambda d: d["negative_controls"].pop("bf16-unquantized"),
        lambda d: d.__setitem__("unexpected_field", 1),
    ],
)
def test_verify_fails_closed_on_tampered_receipt(tmp_path: Path, mutator):
    tampered = _write_tampered(tmp_path, mutator)
    problems = mod.verify_receipt(tampered, SOURCE_RECEIPT)
    assert problems, "expected tamper to be rejected"


def test_committed_receipt_has_no_private_paths_or_lan_ips():
    raw = RECEIPT_PATH.read_text(encoding="utf-8")
    for pattern in (r"/Users/", r"/home/", r"\b192\.168\.", r"\b10\.\d+\.\d+\.\d+", r"\b100\.\d+\.\d+\.\d+"):
        assert not re.search(pattern, raw), f"private leak pattern matched: {pattern}"


def test_cli_verify_and_build_roundtrip(tmp_path: Path):
    built = tmp_path / "rebuilt.json"
    proc_build = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "g27_12b_quant_profile_16gb.py"),
         "build", "--out", str(built)],
        capture_output=True, text=True, check=False,
    )
    assert proc_build.returncode == 0, proc_build.stderr
    assert built.read_text(encoding="utf-8") == RECEIPT_PATH.read_text(encoding="utf-8")

    proc_verify = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "g27_12b_quant_profile_16gb.py"),
         "verify", "--receipt", str(RECEIPT_PATH)],
        capture_output=True, text=True, check=False,
    )
    assert proc_verify.returncode == 0, proc_verify.stderr

    tampered = _write_tampered(tmp_path, lambda d: d.__setitem__("verdict", "FAIL"))
    proc_bad = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "g27_12b_quant_profile_16gb.py"),
         "verify", "--receipt", str(tampered)],
        capture_output=True, text=True, check=False,
    )
    assert proc_bad.returncode == 1


@pytest.mark.parametrize(
    "mutator",
    [
        lambda s: s["quants"]["mlx"]["inference"].__setitem__("crashes", 1),
        lambda s: s["quants"]["gguf"].__setitem__("build_exit_code", 1),
        lambda s: s["quants"]["gguf"]["files"][0].__setitem__("bytes", True),
        lambda s: s["base_model"].__setitem__("revision", "0" * 40),
    ],
)
def test_build_refuses_invalid_source_smoke_receipt(tmp_path: Path, mutator):
    src = copy.deepcopy(json.loads(SOURCE_RECEIPT.read_text(encoding="utf-8")))
    mutator(src)
    bad_src = tmp_path / "bad_source.json"
    bad_src.write_text(json.dumps(src), encoding="utf-8")
    with pytest.raises(ValueError):
        mod.build_receipt(bad_src)


def test_ci_workflow_runs_g27_12b_quant_profile_gate():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "scripts/g27_12b_quant_profile_16gb.py verify" in ci
