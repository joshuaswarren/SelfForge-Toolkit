"""Tests for Goal G44: 1-ULP bilateral baked 12B GGUF build, checksum, and 16 GB Mac regression gate."""

from __future__ import annotations

import copy
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import gguf
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bench_frozen_lora as frozen_lora
import g27_12b_quant_profile_16gb as g27
import g44_bilateral_gguf_gate as gate
import gen83_compare_and_promote as promote

SCRIPT = ROOT / "scripts" / "g44_bilateral_gguf_gate.py"
RECEIPT_PATH = ROOT / "data" / "receipts" / "g44_12b_bilateral_gguf_gate.json"
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "g44-12b-bilateral-gguf-gate.yml"


def _write_synthetic_pair(
    tmp_path: Path,
    *,
    include_k_proj: bool = False,
    layers: tuple[int, ...] = (5, 11),
    rows: int = 16,
    rank: int = 6,
    alpha: float = 12.0,
) -> tuple[Path, Path]:
    """Create a small valid Gemma-4 Q4_K/Q3_K base GGUF and matching LoRA adapter GGUF."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    base_path = tmp_path / "base_12b_fixture.gguf"
    adapter_path = tmp_path / "adapter_r6_fixture.gguf"

    q4_block = struct.pack("<ee", 2**-9, 0.25) + bytes([1] * 12) + b"\x77" * 128
    q3_block = (
        b"\xff" * 32
        + bytes(64)
        + bytes([0x11] * 8 + [0xAA] * 4)
        + struct.pack("<e", 2**-9)
    )
    raw_q4 = np.frombuffer(q4_block * rows, dtype=np.uint8).reshape(-1, 144)
    raw_q3 = np.frombuffer(q3_block * rows, dtype=np.uint8).reshape(-1, 110)

    rng = np.random.default_rng(10815)
    base_tensors = []
    adapter_tensors = []

    for idx, layer in enumerate(layers):
        q_name = f"blk.{layer}.attn_q.weight"
        k_name = f"blk.{layer}.attn_k.weight"
        o_name = f"blk.{layer}.attn_output.weight"
        mlp_name = f"blk.{layer}.ffn_gate.weight"

        # Alternate Q4_K and Q3_K across attention tensors to exercise both codecs.
        q_raw, q_type = (raw_q4, gguf.GGMLQuantizationType.Q4_K)
        o_raw, o_type = (
            (raw_q3, gguf.GGMLQuantizationType.Q3_K)
            if idx % 2 == 1
            else (raw_q4, gguf.GGMLQuantizationType.Q4_K)
        )
        base_tensors.extend([
            (q_name, q_raw, q_type),
            (k_name, raw_q4, gguf.GGMLQuantizationType.Q4_K),
            (o_name, o_raw, o_type),
            (mlp_name, raw_q4, gguf.GGMLQuantizationType.Q4_K),
        ])

        targets = [q_name, o_name] + ([k_name] if include_k_proj else [])
        for name in targets:
            # Small sub-ULP rank-6 LoRA update that exercises bilateral coordinate flips.
            a = (rng.standard_normal((rank, 256)) / np.sqrt(256 * rank)).astype(np.float32)
            b = (rng.standard_normal((rows, rank)) * (0.015 / np.sqrt(rows))).astype(np.float32)
            adapter_tensors.append((f"{name}.lora_a", a, None))
            adapter_tensors.append((f"{name}.lora_b", b, None))

    base_writer = gguf.GGUFWriter(base_path, "gemma4")
    for name, data, qtype in base_tensors:
        base_writer.add_tensor(name, data, raw_dtype=qtype)
    base_writer.write_header_to_file()
    base_writer.write_kv_data_to_file()
    base_writer.write_tensors_to_file()
    base_writer.close()

    adapter_writer = gguf.GGUFWriter(adapter_path, "gemma4")
    adapter_writer.add_type("adapter")
    adapter_writer.add_string("adapter.type", "lora")
    adapter_writer.add_float32("adapter.lora.alpha", alpha)
    for name, data, qtype in adapter_tensors:
        adapter_writer.add_tensor(name, data, raw_dtype=qtype)
    adapter_writer.write_header_to_file()
    adapter_writer.write_kv_data_to_file()
    adapter_writer.write_tensors_to_file()
    adapter_writer.close()

    return base_path, adapter_path


def _make_eval_bundle(
    *,
    artifact_sha256: str,
    general_fail: set[str] | None = None,
    canary_fail: set[str] | None = None,
    v4_fail: set[str] | None = None,
    v5h_fail: set[str] | None = None,
    include_optbench: bool = True,
) -> dict:
    general_fail = general_fail or set()
    canary_fail = canary_fail or set()
    v4_fail = v4_fail or set()
    v5h_fail = v5h_fail or set()

    suites = {
        promote.GENERAL: [
            {"id": tid, "passed": tid not in general_fail}
            for tid in sorted(promote.EXPECTED[promote.GENERAL])
        ],
        promote.CANARY: [
            {"id": tid, "passed": tid not in canary_fail}
            for tid in sorted(promote.EXPECTED[promote.CANARY])
        ],
    }
    if include_optbench:
        suites[promote.V4] = [
            {
                "task_id": tid,
                "passed": tid not in v4_fail,
                "verdict": "fail" if tid in v4_fail else "pass",
            }
            for tid in sorted(promote.EXPECTED[promote.V4])
        ]
        suites[promote.V5H] = [
            {
                "task_id": tid,
                "passed": tid not in v5h_fail,
                "verdict": "fail" if tid in v5h_fail else "pass",
            }
            for tid in sorted(promote.EXPECTED[promote.V5H])
        ]
    return {"artifact_sha256": artifact_sha256, "suites": suites}


def _clean_mac_telemetry(artifact_sha256: str, overrides: dict | None = None) -> dict:
    data = {
        "artifact_sha256": artifact_sha256,
        "platform": "Darwin",
        "arch": "arm64",
        "hw_model": "Mac15,12",
        "total_ram_bytes": 16 * g27.GIB,
        "context_tokens": 16384,
        "peak_rss_bytes": 8_900_000_000,
        "swap_growth_bytes": 0,
        "oom_events": 0,
        "crashes": 0,
        "decode_tok_s": 18.4,
    }
    if overrides:
        data.update(overrides)
    return data


def test_bake_and_verify_1ulp_bilateral_checksum_passes_and_preserves_base(tmp_path):
    base, adapter = _write_synthetic_pair(tmp_path)
    base_before = base.read_bytes()
    baked = tmp_path / "baked_12b.gguf"

    receipt = gate.bake_bilateral_gguf(base, adapter, baked, seed=42)
    assert base.read_bytes() == base_before
    assert baked.is_file()
    assert baked.stat().st_size == base.stat().st_size
    assert baked.read_bytes() != base_before

    assert receipt["schema"] == gate.RECEIPT_SCHEMA
    assert receipt["verdict"] == "PASS"
    assert receipt["failures"] == []
    assert receipt["checksum"]["max_abs_ulp"] == 1
    assert receipt["checksum"]["frozen_headers_exact"] is True
    assert receipt["checksum"]["non_target_bytes_exact"] is True
    assert receipt["checksum"]["decode_overhead_pct"] == 0
    assert receipt["checksum"]["k_proj_excluded"] is True
    assert receipt["checksum"]["deterministic_rebuild_exact"] is True
    assert receipt["checksum"]["directional_sign_exact"] is True
    assert receipt["checksum"]["n_tensors_baked"] == 4
    assert re.fullmatch(r"[0-9a-f]{64}", receipt["checksum"]["bilateral_checksum_sha256"])

    # Re-baking with the same seed reproduces the exact same bytes and checksum.
    baked2 = tmp_path / "baked_12b_repeat.gguf"
    receipt2 = gate.bake_bilateral_gguf(base, adapter, baked2, seed=42)
    assert baked2.read_bytes() == baked.read_bytes()
    assert receipt2["checksum"]["bilateral_checksum_sha256"] == receipt["checksum"]["bilateral_checksum_sha256"]

    # Standalone verification succeeds with zero failures.
    verified = gate.verify_bilateral_1ulp(
        base, baked, adapter=adapter, seed=42, allow_k_proj=False,
    )
    assert verified["verdict"] == "PASS"
    assert verified["failures"] == []
    assert verified["bilateral_checksum_sha256"] == receipt["checksum"]["bilateral_checksum_sha256"]


def test_bake_refuses_k_proj_by_default_and_refuses_in_place_overwrite(tmp_path):
    base, adapter_k = _write_synthetic_pair(tmp_path, include_k_proj=True)
    baked = tmp_path / "baked_k.gguf"
    with pytest.raises(gate.GateError, match="k_proj"):
        gate.bake_bilateral_gguf(base, adapter_k, baked, seed=42)
    assert not baked.exists()

    base_qo, adapter_qo = _write_synthetic_pair(tmp_path / "qo", include_k_proj=False)
    with pytest.raises(gate.GateError, match="distinct"):
        gate.bake_bilateral_gguf(base_qo, adapter_qo, base_qo, seed=42)


def _find_tensor(path: Path, name: str):
    reader = gguf.GGUFReader(path)
    for t in reader.tensors:
        if t.name == name:
            return t
    raise KeyError(name)


def test_verify_rejects_two_ulp_jump(tmp_path):
    base, adapter = _write_synthetic_pair(tmp_path)
    baked = tmp_path / "baked.gguf"
    gate.bake_bilateral_gguf(base, adapter, baked, seed=42)

    tensor = _find_tensor(baked, "blk.5.attn_q.weight")
    raw = bytearray(baked.read_bytes())
    # Q4_K code byte starts at offset + 16; base nibble is 0x7, force it to 0x9 (+2 ULP).
    code_pos = tensor.data_offset + 16
    raw[code_pos] = (raw[code_pos] & 0xF0) | 0x09
    baked.write_bytes(bytes(raw))

    result = gate.verify_bilateral_1ulp(base, baked, adapter=adapter, seed=42)
    assert result["verdict"] == "FAIL"
    assert any("1-ULP" in msg or "ULP" in msg for msg in result["failures"])


def test_verify_rejects_frozen_header_flip_q4k_and_q3k(tmp_path):
    base, adapter = _write_synthetic_pair(tmp_path)
    baked = tmp_path / "baked.gguf"
    gate.bake_bilateral_gguf(base, adapter, baked, seed=42)

    # Flip 1 bit in Q4_K header (bytes [0:16]).
    t_q4 = _find_tensor(baked, "blk.5.attn_q.weight")
    tampered_q4 = tmp_path / "tampered_q4_hdr.gguf"
    buf = bytearray(baked.read_bytes())
    buf[t_q4.data_offset + 4] ^= 0x01
    tampered_q4.write_bytes(bytes(buf))
    res_q4 = gate.verify_bilateral_1ulp(base, tampered_q4, adapter=adapter, seed=42)
    assert res_q4["verdict"] == "FAIL"
    assert any("header" in msg.lower() for msg in res_q4["failures"])

    # Flip 1 bit in Q3_K scale header (bytes [96:110]).
    t_q3 = _find_tensor(baked, "blk.11.attn_output.weight")
    tampered_q3 = tmp_path / "tampered_q3_hdr.gguf"
    buf = bytearray(baked.read_bytes())
    buf[t_q3.data_offset + 96] ^= 0x01
    tampered_q3.write_bytes(bytes(buf))
    res_q3 = gate.verify_bilateral_1ulp(base, tampered_q3, adapter=adapter, seed=42)
    assert res_q3["verdict"] == "FAIL"
    assert any("header" in msg.lower() for msg in res_q3["failures"])


def test_verify_rejects_non_target_tensor_or_kproj_drift(tmp_path):
    base, adapter = _write_synthetic_pair(tmp_path)
    baked = tmp_path / "baked.gguf"
    gate.bake_bilateral_gguf(base, adapter, baked, seed=42)

    for forbidden_name in ("blk.5.attn_k.weight", "blk.5.ffn_gate.weight"):
        t = _find_tensor(baked, forbidden_name)
        tampered = tmp_path / f"tampered_{forbidden_name}.gguf"
        buf = bytearray(baked.read_bytes())
        buf[t.data_offset + 16] ^= 0x01
        tampered.write_bytes(bytes(buf))
        res = gate.verify_bilateral_1ulp(base, tampered, adapter=adapter, seed=42)
        assert res["verdict"] == "FAIL"
        assert res["non_target_bytes_exact"] is False


def test_verify_rejects_wrong_sign_1ulp_flip_and_seed_mismatch(tmp_path):
    base, adapter = _write_synthetic_pair(tmp_path)
    baked = tmp_path / "baked.gguf"
    gate.bake_bilateral_gguf(base, adapter, baked, seed=42)

    # Seed mismatch fails deterministic rebuild check.
    res_seed = gate.verify_bilateral_1ulp(base, baked, adapter=adapter, seed=43)
    assert res_seed["verdict"] == "FAIL"
    assert any("deterministic" in msg.lower() for msg in res_seed["failures"])

    # Flip one moved code in blk.5.attn_q.weight to the opposite sign (-1 instead of +1 or vice versa).
    t = _find_tensor(baked, "blk.5.attn_q.weight")
    base_bytes = base.read_bytes()
    baked_bytes = bytearray(baked.read_bytes())
    _, base_codes, _, _ = frozen_lora.CODECS["Q4_K"][0](
        base_bytes[t.data_offset : t.data_offset + t.n_bytes]
    )
    headers, baked_codes, _, _ = frozen_lora.CODECS["Q4_K"][0](
        bytes(baked_bytes[t.data_offset : t.data_offset + t.n_bytes])
    )
    diff = baked_codes.astype(np.int16) - base_codes.astype(np.int16)
    moved_idx = tuple(int(x[0]) for x in np.where(diff != 0))
    wrong_codes = baked_codes.copy()
    # Invert the 1-ULP move across the base value: still 1-ULP away from base, but wrong sign!
    wrong_codes[moved_idx] = np.uint8(int(base_codes[moved_idx]) - int(diff[moved_idx]))
    repacked = frozen_lora.CODECS["Q4_K"][1](headers, wrong_codes)
    baked_bytes[t.data_offset : t.data_offset + t.n_bytes] = repacked
    wrong_path = tmp_path / "wrong_sign.gguf"
    wrong_path.write_bytes(bytes(baked_bytes))

    res_sign = gate.verify_bilateral_1ulp(base, wrong_path, adapter=adapter, seed=None)
    assert res_sign["verdict"] == "FAIL"
    assert any("sign" in msg.lower() for msg in res_sign["failures"])

    # No-op copy (baked == base) must fail closed even when seed is omitted.
    noop = tmp_path / "noop_copy.gguf"
    noop.write_bytes(base.read_bytes())
    res_noop = gate.verify_bilateral_1ulp(base, noop, adapter=adapter, seed=None)
    assert res_noop["verdict"] == "FAIL"
    assert any("byte-identical" in msg.lower() for msg in res_noop["failures"])


def test_16gb_mac_regression_gate_passes_clean_run_and_rejects_faults():
    digest = "a" * 64
    base_eval = _make_eval_bundle(
        artifact_sha256="b" * 64,
        v4_fail={"opt-001", "opt-002"},
        v5h_fail={"v5-hld-001"},
    )
    baked_eval = _make_eval_bundle(
        artifact_sha256=digest,
        v4_fail={"opt-001"},
        v5h_fail=set(),
    )
    mac_tel = _clean_mac_telemetry(digest)

    ok = gate.verify_16gb_mac_regression(
        weights_bytes=7_381_391_200,
        baked_gguf_sha256=digest,
        context_tokens=16384,
        baseline_eval=base_eval,
        baked_eval=baked_eval,
        mac_telemetry=mac_tel,
    )
    assert ok["verdict"] == "PASS"
    assert ok["failures"] == []
    assert ok["memory"]["unified_16gb"]["fits"] is True
    assert ok["memory"]["rss_16gb_zero_swap"]["fits"] is True
    assert ok["eval"]["general_5"]["passed"] == 5
    assert ok["eval"]["coding_canary_50"]["passed"] == 50
    assert ok["eval"]["optbench_v4"]["delta"] == 1
    assert ok["eval"]["optbench_v5h"]["delta"] == 1

    # Over-budget weights (Q8_0 ~12.7 GB) fail 16 GB fit.
    over = gate.verify_16gb_mac_regression(
        weights_bytes=12_707_260_623,
        baked_gguf_sha256=digest,
        context_tokens=16384,
    )
    assert over["verdict"] == "FAIL"
    assert over["memory"]["unified_16gb"]["fits"] is False

    # Telemetry faults: swap growth, OOM, crash, wrong RAM tier (64 GB), peak RSS > 12 GiB.
    for bad_fields in (
        {"swap_growth_bytes": 4096},
        {"oom_events": 1},
        {"crashes": 1},
        {"total_ram_bytes": 64 * g27.GIB},
        {"peak_rss_bytes": 13 * g27.GIB},
        {"context_tokens": 4096},
        {"artifact_sha256": "c" * 64},
    ):
        bad = gate.verify_16gb_mac_regression(
            weights_bytes=7_381_391_200,
            baked_gguf_sha256=digest,
            context_tokens=16384,
            mac_telemetry=_clean_mac_telemetry(digest, bad_fields),
        )
        assert bad["verdict"] == "FAIL", f"expected failure for {bad_fields}"

    # Self-comparison (baseline_eval.artifact_sha256 == baked_gguf_sha256) fails closed.
    same_sha = gate.verify_16gb_mac_regression(
        weights_bytes=7_381_391_200,
        baked_gguf_sha256=digest,
        context_tokens=16384,
        baseline_eval=_make_eval_bundle(artifact_sha256=digest),
        baked_eval=_make_eval_bundle(artifact_sha256=digest),
    )
    assert same_sha["verdict"] == "FAIL"

    # Eval regressions: Canary 49/50, General 4/5, OptBench regression, digest mismatch.
    for bad_eval in (
        _make_eval_bundle(artifact_sha256=digest, canary_fail={"canary-50"}),
        _make_eval_bundle(artifact_sha256=digest, general_fail={"arithmetic"}),
        _make_eval_bundle(
            artifact_sha256=digest,
            v4_fail={"opt-001", "opt-002", "opt-003"},
            v5h_fail={"v5-hld-001"},
        ),
        _make_eval_bundle(artifact_sha256="f" * 64),
    ):
        bad = gate.verify_16gb_mac_regression(
            weights_bytes=7_381_391_200,
            baked_gguf_sha256=digest,
            context_tokens=16384,
            baseline_eval=base_eval,
            baked_eval=bad_eval,
        )
        assert bad["verdict"] == "FAIL"


def test_committed_receipt_reproduces_and_rejects_tamper(tmp_path):
    assert RECEIPT_PATH.is_file(), f"missing committed receipt {RECEIPT_PATH}"
    expected = gate.build_committed_receipt()
    committed_text = RECEIPT_PATH.read_text(encoding="utf-8")
    committed = json.loads(committed_text)
    assert committed == expected
    assert committed_text == json.dumps(expected, indent=2) + "\n"
    assert gate.verify_committed_receipt(RECEIPT_PATH) == []

    # Privacy check: no local home dirs or LAN IPs.
    for pattern in (r"/Users/", r"/home/", r"\b192\.168\.", r"\b10\.\d+\.\d+\.\d+", r"\b100\.\d+\.\d+\.\d+"):
        assert not re.search(pattern, committed_text), f"private leak pattern matched: {pattern}"

    # Tampering fails closed.
    tampered = copy.deepcopy(committed)
    tampered["checksum"]["bilateral_checksum_sha256"] = "0" * 64
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")
    assert gate.verify_committed_receipt(tampered_path)


def test_cli_negative_control_and_self_check(tmp_path):
    proc_neg = subprocess.run(
        [sys.executable, str(SCRIPT), "negative-control"],
        capture_output=True, text=True, check=False,
    )
    assert proc_neg.returncode == 0, proc_neg.stderr + proc_neg.stdout
    neg_out = json.loads(proc_neg.stdout)
    assert neg_out["verdict"] == "PASS"
    assert neg_out["controls_passed"] == neg_out["controls_total"] >= 10

    out_receipt = tmp_path / "self_check.json"
    proc_self = subprocess.run(
        [sys.executable, str(SCRIPT), "self-check", "--out", str(out_receipt)],
        capture_output=True, text=True, check=False,
    )
    assert proc_self.returncode == 0, proc_self.stderr + proc_self.stdout
    assert out_receipt.read_text(encoding="utf-8") == RECEIPT_PATH.read_text(encoding="utf-8")

    proc_verify = subprocess.run(
        [sys.executable, str(SCRIPT), "verify-receipt", "--receipt", str(RECEIPT_PATH)],
        capture_output=True, text=True, check=False,
    )
    assert proc_verify.returncode == 0, proc_verify.stderr + proc_verify.stdout

    # Full CLI roundtrip: bake -> verify-checksum -> check-16gb-regression.
    base, adapter = _write_synthetic_pair(tmp_path / "cli")
    baked = tmp_path / "cli" / "baked.gguf"
    bake_receipt_path = tmp_path / "cli" / "bake_receipt.json"
    p_bake = subprocess.run(
        [
            sys.executable, str(SCRIPT), "bake", str(base), str(adapter),
            "--out", str(baked), "--seed", "42", "--receipt-out", str(bake_receipt_path),
        ],
        capture_output=True, text=True, check=False,
    )
    assert p_bake.returncode == 0, p_bake.stderr + p_bake.stdout
    bake_rec = json.loads(bake_receipt_path.read_text(encoding="utf-8"))
    csum = bake_rec["checksum"]["bilateral_checksum_sha256"]
    baked_sha = bake_rec["checksum"]["baked_gguf_sha256"]

    p_vc = subprocess.run(
        [
            sys.executable, str(SCRIPT), "verify-checksum", str(base), str(baked),
            "--adapter", str(adapter), "--seed", "42", "--expected-checksum", csum,
        ],
        capture_output=True, text=True, check=False,
    )
    assert p_vc.returncode == 0, p_vc.stderr + p_vc.stdout

    tel_path = tmp_path / "cli" / "mac_tel.json"
    tel_path.write_text(json.dumps(_clean_mac_telemetry(baked_sha)), encoding="utf-8")
    eval_path = tmp_path / "cli" / "baked_eval.json"
    eval_path.write_text(json.dumps(_make_eval_bundle(artifact_sha256=baked_sha)), encoding="utf-8")
    p_reg = subprocess.run(
        [
            sys.executable, str(SCRIPT), "check-16gb-regression",
            "--weights-bytes", "7381391200",
            "--baked-sha256", baked_sha,
            "--baked-eval", str(eval_path),
            "--mac-telemetry", str(tel_path),
        ],
        capture_output=True, text=True, check=False,
    )
    assert p_reg.returncode == 0, p_reg.stderr + p_reg.stdout


def test_ci_workflow_enforces_g44_bilateral_gguf_gate():
    assert WORKFLOW_PATH.is_file(), f"missing workflow {WORKFLOW_PATH}"
    wf = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "scripts/g44_bilateral_gguf_gate.py negative-control" in wf
    assert "scripts/g44_bilateral_gguf_gate.py verify-receipt" in wf
    assert "scripts/g44_bilateral_gguf_gate.py self-check" in wf
    assert "tests/test_g44_bilateral_gguf_gate.py" in wf
    assert "skipped == 0" in wf
