#!/usr/bin/env python3
"""Goal G44: fail-closed reducer and blocker receipt for the 12B baked GGUF 16 GB Mac benchmark.

Enforces every Goal G44 completion criterion on top of the merged PR #696 builder and gate
(``scripts/g44_bilateral_gguf_gate.py``):

1. Real 12B Gemma-4 base and 1-ULP bilateral baked GGUF artifacts:
   - Exact pinned base Q4_K_M size (7,381,391,200 bytes) and SHA-256 bound to
     ``data/receipts/gen83_12b_dense_quant_smoke.json`` and
     ``data/receipts/g27_12b_quant_profile_16gb.json``.
   - Distinct baked GGUF SHA-256, exact byte-size parity (``decode_overhead_pct == 0``).
   - All 16 Gemma-4 12B full-attention ``q/o`` target tensors present with real 12B dimensions
     (``attn_q``: ``[3840, 8192]``, ``attn_output``: ``[8192, 3840]``), zero ``k_proj``,
     frozen superblock headers exact, non-target bytes bit-for-bit exact, stock
     ``gguf.dequantize`` parity exact, directional sign monotonicity exact, deterministic
     rebuild exact, and **at most 1 ULP in both directions** (``0 <= max_ulp_input <= 1``,
     ``0 <= max_ulp_output <= 1``, ``max_abs_ulp <= 1``).
2. Real 16 GB Mac hardware execution and zero-regression matched benchmark:
   - Live Apple Silicon macOS telemetry (``Darwin/arm64``, ``Mac*``, 15-16 GiB RAM,
     context >= 8192, peak RSS <= 12 GiB wired budget, zero swap growth, zero OOMs,
     zero crashes, positive decode throughput).
   - Matched same-harness baseline and baked evaluations sharing ``base_model``,
     ``revision``, ``harness_bundle_sha256``, ``tokenizer_sha256``, and
     ``settings_sha256``, covering ``general_5`` (5/5), ``coding_canary_50`` (50/50),
     ``optbench_v4`` (60/60), and ``optbench_v5h`` (42/42) with **zero regressions**
     (enforced via ``scripts/g44_bilateral_gguf_gate.py check-16gb-regression`` with
     ``strict_zero_task_regression=True``).

Commands:
    python3 scripts/g44_16gb_mac_benchmark.py --bilateral-json ... --mac-telemetry ... \\
        --baseline-eval ... --baked-eval ... --out data/receipts/g44_16gb_mac_bake_benchmark.json
    python3 scripts/g44_16gb_mac_benchmark.py --verify-receipt \\
        data/receipts/g44_16gb_mac_bake_benchmark.json

Exit codes: 0 on PASS or valid honest blocked receipt, 1 on FAIL / gate rejection,
2 on CLI/input error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

if __package__:
    from . import g27_12b_quant_profile_16gb as g27
    from . import g44_bilateral_gguf_gate as bilateral_gate
    from . import gen83_compare_and_promote as promote
else:
    import g27_12b_quant_profile_16gb as g27
    import g44_bilateral_gguf_gate as bilateral_gate
    import gen83_compare_and_promote as promote

SCHEMA = "selfforge-g44-16gb-mac-bake-benchmark/1"
REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SMOKE_RECEIPT = bilateral_gate.DEFAULT_SMOKE_RECEIPT
DEFAULT_G27_RECEIPT = bilateral_gate.DEFAULT_G27_RECEIPT
DEFAULT_BILATERAL_RECEIPT = bilateral_gate.DEFAULT_RECEIPT_PATH
DEFAULT_BASELINE_RECEIPT = (
    REPO_ROOT / "data" / "receipts" / "gen83-12b-dense-evidence" / "gen82-12b-dense" / "receipt.json"
)
DEFAULT_BASELINE_SUMMARY = (
    REPO_ROOT / "data" / "receipts" / "gen83-12b-dense-evidence" / "gen82-12b-dense" / "eval" / "summary.json"
)
DEFAULT_RECEIPT_PATH = REPO_ROOT / "data" / "receipts" / "g44_16gb_mac_bake_benchmark.json"

PINNED_BASE_REPO = g27.PINNED_BASE_REPO
PINNED_BASE_REVISION = g27.PINNED_BASE_REVISION
PINNED_BASE_CONFIG_SHA256 = g27.PINNED_BASE_CONFIG_SHA256
PINNED_BASE_Q4_K_M_BYTES = 7_381_391_200
PINNED_BASE_Q4_K_M_SHA256 = "1331228a37c8a121157a4071c712712feb6d7b54a541642944f28660a6ebec4d"

EXPECTED_12B_TARGETS: dict[str, tuple[str, list[int]]] = {
    f"blk.{layer}.{proj}.weight": ("Q4_K", dims)
    for layer in bilateral_gate.GEMMA4_12B_FULL_ATTN_LAYERS
    for proj, dims in (("attn_q", [3840, 8192]), ("attn_output", [8192, 3840]))
}
EXPECTED_12B_TARGET_TENSOR_COUNT = len(EXPECTED_12B_TARGETS)  # 16
REQUIRED_12B_TOTAL_TENSORS = 667
MAX_ALLOWED_ULP = 1
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class BenchmarkError(ValueError):
    """Fail-closed error raised on malformed or inconsistent benchmark evidence."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(bilateral_gate.STREAM_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _strict_json(raw: str, label: str) -> dict[str, Any]:
    try:
        obj = promote._object(raw)
    except ValueError as exc:
        raise BenchmarkError(f"{label}: {exc}") from exc
    if not isinstance(obj, dict):
        raise BenchmarkError(f"{label}: expected a JSON object")
    return obj


def _require_hex64(value: Any, label: str) -> str:
    if not isinstance(value, str) or HEX64_RE.fullmatch(value) is None:
        raise BenchmarkError(f"{label}: expected 64-hex SHA-256, got {value!r}")
    return value


def _require_int(value: Any, label: str, *, min_value: int | None = None) -> int:
    if type(value) is not int:
        raise BenchmarkError(f"{label}: expected int, got {value!r}")
    if min_value is not None and value < min_value:
        raise BenchmarkError(f"{label}: expected >= {min_value}, got {value}")
    return value


def _require_bool(value: Any, label: str) -> bool:
    if type(value) is not bool:
        raise BenchmarkError(f"{label}: expected bool, got {value!r}")
    return value


def _require_finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BenchmarkError(f"{label}: expected finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise BenchmarkError(f"{label}: non-finite float {value!r}")
    return out


def _load_pinned_provenance(
    smoke_receipt: Path,
    g27_receipt: Path,
    bilateral_receipt: Path,
) -> dict[str, Any]:
    for path, label in (
        (smoke_receipt, "smoke_receipt"),
        (g27_receipt, "g27_receipt"),
        (bilateral_receipt, "bilateral_receipt"),
    ):
        if not path.is_file():
            raise BenchmarkError(f"missing pinned {label}: {path}")
    smoke = _strict_json(smoke_receipt.read_text(encoding="utf-8"), str(smoke_receipt))
    g27_data = _strict_json(g27_receipt.read_text(encoding="utf-8"), str(g27_receipt))
    b_data = _strict_json(bilateral_receipt.read_text(encoding="utf-8"), str(bilateral_receipt))

    gguf_file = smoke["quants"]["gguf"]["files"][0]
    base_bytes = _require_int(gguf_file["bytes"], "smoke.quants.gguf.files[0].bytes", min_value=1)
    base_sha = _require_hex64(gguf_file["sha256"], "smoke.quants.gguf.files[0].sha256")
    if base_bytes != PINNED_BASE_Q4_K_M_BYTES or base_sha != PINNED_BASE_Q4_K_M_SHA256:
        raise BenchmarkError("smoke receipt base 12B Q4_K_M artifact disagrees with pinned G44 artifact")
    if g27_data.get("verdict") != "PASS":
        raise BenchmarkError("upstream G27 16 GB quant profile receipt is not PASS")
    if b_data.get("verdict") != "PASS":
        raise BenchmarkError("upstream #696 bilateral GGUF gate receipt is not PASS")

    return {
        "smoke_receipt_path": smoke_receipt.relative_to(REPO_ROOT).as_posix()
        if smoke_receipt.is_relative_to(REPO_ROOT)
        else smoke_receipt.name,
        "smoke_receipt_sha256": _sha256_file(smoke_receipt),
        "g27_profile_receipt_path": g27_receipt.relative_to(REPO_ROOT).as_posix()
        if g27_receipt.is_relative_to(REPO_ROOT)
        else g27_receipt.name,
        "g27_profile_receipt_sha256": _sha256_file(g27_receipt),
        "bilateral_gate_receipt_path": bilateral_receipt.relative_to(REPO_ROOT).as_posix()
        if bilateral_receipt.is_relative_to(REPO_ROOT)
        else bilateral_receipt.name,
        "bilateral_gate_receipt_sha256": _sha256_file(bilateral_receipt),
        "base_model": smoke["base_model"],
        "forge_job_id": smoke["forge_job_id"],
        "base_gguf_path": gguf_file["path"],
        "base_gguf_bytes": base_bytes,
        "base_gguf_sha256": base_sha,
    }


def _extract_directional_ulp(
    tensor_name: str,
    entry: dict[str, Any],
    failures: list[str],
) -> dict[str, Any]:
    """Validate one real-12B target tensor and require <= 1 ULP in both input & output spaces."""
    qtype = entry.get("qtype")
    expected_qtype, expected_dims = EXPECTED_12B_TARGETS[tensor_name]
    if qtype != expected_qtype:
        failures.append(f"{tensor_name}: expected qtype {expected_qtype}, got {qtype!r}")

    shape = entry.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) not in (2, 4)
        or any(type(dim) is not int or dim <= 0 for dim in shape)
        or shape[:2] != expected_dims
        or (len(shape) == 4 and shape[2:] != [1, 1])
    ):
        failures.append(
            f"{tensor_name}: expected real 12B shape {expected_dims} (or trailing 1s), got {shape!r}"
        )

    for field in ("base_sha256", "baked_sha256", "headers_sha256"):
        try:
            _require_hex64(entry.get(field), f"{tensor_name}.{field}")
        except BenchmarkError as exc:
            failures.append(str(exc))

    if entry.get("base_sha256") == entry.get("baked_sha256"):
        failures.append(f"{tensor_name}: baked tensor bytes are identical to base tensor bytes")

    for flag in ("headers_exact", "directional_sign_exact", "deterministic_rebuild_exact"):
        try:
            flag_val = _require_bool(entry.get(flag), f"{tensor_name}.{flag}")
        except BenchmarkError as exc:
            failures.append(str(exc))
            flag_val = False
        if not flag_val:
            failures.append(f"{tensor_name}: {flag} must be true")

    max_abs_ulp = _require_int(entry.get("max_abs_ulp"), f"{tensor_name}.max_abs_ulp", min_value=0)
    n_codes_total = _require_int(entry.get("n_codes_total"), f"{tensor_name}.n_codes_total", min_value=1)
    n_codes_moved = _require_int(entry.get("n_codes_moved"), f"{tensor_name}.n_codes_moved", min_value=1)
    n_codes_pos1 = _require_int(entry.get("n_codes_pos1"), f"{tensor_name}.n_codes_pos1", min_value=0)
    n_codes_neg1 = _require_int(entry.get("n_codes_neg1"), f"{tensor_name}.n_codes_neg1", min_value=0)
    if n_codes_pos1 + n_codes_neg1 != n_codes_moved:
        failures.append(
            f"{tensor_name}: n_codes_pos1 ({n_codes_pos1}) + n_codes_neg1 ({n_codes_neg1}) "
            f"!= n_codes_moved ({n_codes_moved}) — non-1-ULP code moves detected"
        )
    if n_codes_moved > n_codes_total:
        failures.append(f"{tensor_name}: n_codes_moved ({n_codes_moved}) > n_codes_total ({n_codes_total})")
    if max_abs_ulp > MAX_ALLOWED_ULP:
        failures.append(f"{tensor_name}: max_abs_ulp ({max_abs_ulp}) exceeds {MAX_ALLOWED_ULP}")

    bilateral = entry.get("bilateral")
    if not isinstance(bilateral, dict):
        failures.append(f"{tensor_name}: missing bilateral ULP metrics object")
        return {
            "qtype": qtype,
            "shape": shape,
            "max_abs_ulp": max_abs_ulp,
            "max_ulp_input": None,
            "max_ulp_output": None,
        }

    out_metrics: dict[str, Any] = {
        "qtype": qtype,
        "shape": shape,
        "base_sha256": entry.get("base_sha256"),
        "baked_sha256": entry.get("baked_sha256"),
        "headers_sha256": entry.get("headers_sha256"),
        "headers_exact": entry.get("headers_exact"),
        "max_abs_ulp": max_abs_ulp,
        "n_codes_total": n_codes_total,
        "n_codes_moved": n_codes_moved,
        "n_codes_pos1": n_codes_pos1,
        "n_codes_neg1": n_codes_neg1,
        "directional_sign_exact": entry.get("directional_sign_exact"),
        "deterministic_rebuild_exact": entry.get("deterministic_rebuild_exact"),
    }

    for space in ("input", "output"):
        sub = bilateral.get(space)
        if not isinstance(sub, dict):
            failures.append(f"{tensor_name}: missing bilateral.{space} metrics")
            out_metrics[f"max_ulp_{space}"] = None
            continue
        try:
            m_ulp = _require_finite(sub.get("max_ulp"), f"{tensor_name}.bilateral.{space}.max_ulp")
            rms_ulp = _require_finite(sub.get("rms_ulp"), f"{tensor_name}.bilateral.{space}.rms_ulp")
            cos = _require_finite(sub.get("cosine"), f"{tensor_name}.bilateral.{space}.cosine")
            l2_ratio = _require_finite(sub.get("l2_ratio"), f"{tensor_name}.bilateral.{space}.l2_ratio")
        except BenchmarkError as exc:
            failures.append(str(exc))
            out_metrics[f"max_ulp_{space}"] = None
            continue

        if m_ulp < 0.0 or m_ulp > float(MAX_ALLOWED_ULP):
            failures.append(
                f"{tensor_name}: bilateral.{space}.max_ulp ({m_ulp}) exceeds {MAX_ALLOWED_ULP} ULP bound"
            )
        if rms_ulp < 0.0:
            failures.append(f"{tensor_name}: bilateral.{space}.rms_ulp ({rms_ulp}) must be >= 0")
        if cos <= 0.0 or cos > 1.0 + 1e-6:
            failures.append(f"{tensor_name}: bilateral.{space}.cosine ({cos}) out of valid range")
        if l2_ratio <= 0.0:
            failures.append(f"{tensor_name}: bilateral.{space}.l2_ratio ({l2_ratio}) must be > 0")
        if m_ulp > float(max_abs_ulp) + 1e-6:
            failures.append(
                f"{tensor_name}: bilateral.{space}.max_ulp ({m_ulp}) exceeds discrete max_abs_ulp ({max_abs_ulp})"
            )

        out_metrics[f"max_ulp_{space}"] = m_ulp
        out_metrics[f"rms_ulp_{space}"] = rms_ulp
        out_metrics[f"cosine_{space}"] = cos
        out_metrics[f"l2_ratio_{space}"] = l2_ratio

    joint = bilateral.get("joint")
    if not isinstance(joint, dict):
        failures.append(f"{tensor_name}: missing bilateral.joint metrics")
    else:
        try:
            j_cos = _require_finite(joint.get("cosine"), f"{tensor_name}.bilateral.joint.cosine")
            j_l2 = _require_finite(joint.get("l2_ratio"), f"{tensor_name}.bilateral.joint.l2_ratio")
            if not math.isfinite(j_cos) or j_cos <= 0.0 or j_cos > 1.0 + 1e-6:
                failures.append(f"{tensor_name}: bilateral.joint.cosine ({j_cos}) out of valid range")
            if not math.isfinite(j_l2) or j_l2 <= 0.0:
                failures.append(f"{tensor_name}: bilateral.joint.l2_ratio ({j_l2}) must be > 0")
            out_metrics["joint_cosine"] = j_cos
            out_metrics["joint_l2_ratio"] = j_l2
        except BenchmarkError as exc:
            failures.append(str(exc))

    return out_metrics


def _validate_matched_eval_envelope(
    bundle: dict[str, Any],
    label: str,
    expected_artifact_sha256: str,
) -> dict[str, Any]:
    """Validate matched harness/base/tokenizer/settings provenance on an eval bundle."""
    if not isinstance(bundle, dict):
        raise BenchmarkError(f"{label}: expected a JSON object")
    artifact_sha = _require_hex64(bundle.get("artifact_sha256"), f"{label}.artifact_sha256")
    if artifact_sha != expected_artifact_sha256:
        raise BenchmarkError(
            f"{label}.artifact_sha256 ({artifact_sha}) does not match expected {expected_artifact_sha256}"
        )
    matched = {
        "base_model": bundle.get("base_model"),
        "revision": bundle.get("revision"),
        "harness_bundle_sha256": _require_hex64(
            bundle.get("harness_bundle_sha256"), f"{label}.harness_bundle_sha256"
        ),
        "tokenizer_sha256": _require_hex64(
            bundle.get("tokenizer_sha256"), f"{label}.tokenizer_sha256"
        ),
        "settings_sha256": _require_hex64(
            bundle.get("settings_sha256"), f"{label}.settings_sha256"
        ),
    }
    if matched["base_model"] != PINNED_BASE_REPO:
        raise BenchmarkError(f"{label}.base_model must be {PINNED_BASE_REPO!r}, got {matched['base_model']!r}")
    if matched["revision"] != PINNED_BASE_REVISION:
        raise BenchmarkError(
            f"{label}.revision must be {PINNED_BASE_REVISION!r}, got {matched['revision']!r}"
        )
    return matched


def _load_baseline_reference(baseline_receipt: Path, baseline_summary: Path) -> dict[str, Any]:
    for path, label in ((baseline_receipt, "baseline_receipt"), (baseline_summary, "baseline_summary")):
        if not path.is_file():
            raise BenchmarkError(f"missing pinned {label}: {path}")
    rec = _strict_json(baseline_receipt.read_text(encoding="utf-8"), str(baseline_receipt))
    summ = _strict_json(baseline_summary.read_text(encoding="utf-8"), str(baseline_summary))
    combined = summ.get("combined_157", {})
    return {
        "receipt_path": baseline_receipt.relative_to(REPO_ROOT).as_posix()
        if baseline_receipt.is_relative_to(REPO_ROOT)
        else baseline_receipt.name,
        "receipt_sha256": _sha256_file(baseline_receipt),
        "summary_sha256": _sha256_file(baseline_summary),
        "generation": rec.get("generation"),
        "artifact_sha256": _require_hex64(rec.get("artifact_sha256"), "baseline.artifact_sha256"),
        "scores": {
            promote.GENERAL: int(summ[promote.GENERAL]["passed"]),
            promote.CANARY: int(summ[promote.CANARY]["passed"]),
            promote.V4: int(summ[promote.V4]["passed"]),
            promote.V5H: int(summ[promote.V5H]["passed"]),
            "combined_157": int(combined["passed"]),
            "combined_157_total": int(combined["total"]),
        },
    }


def build_benchmark_receipt(
    *,
    bilateral_report: dict[str, Any],
    mac_telemetry: dict[str, Any],
    baseline_eval: dict[str, Any],
    baked_eval: dict[str, Any],
    smoke_receipt: Path = DEFAULT_SMOKE_RECEIPT,
    g27_receipt: Path = DEFAULT_G27_RECEIPT,
    bilateral_receipt: Path = DEFAULT_BILATERAL_RECEIPT,
    baseline_receipt: Path = DEFAULT_BASELINE_RECEIPT,
    baseline_summary: Path = DEFAULT_BASELINE_SUMMARY,
    seed: int = 42,
    context_tokens: int = g27.TARGET_CONTEXT_16GB,
    kv_dtype: str = "bf16",
) -> dict[str, Any]:
    """Validate real-12B bilateral ULP + 16 GB Mac zero-regression evidence into a receipt."""
    provenance = _load_pinned_provenance(smoke_receipt, g27_receipt, bilateral_receipt)
    gen82_ref = _load_baseline_reference(baseline_receipt, baseline_summary)

    failures: list[str] = []
    if not isinstance(bilateral_report, dict):
        raise BenchmarkError("bilateral_report must be a JSON object")
    checksum = bilateral_report.get("checksum") if "checksum" in bilateral_report else bilateral_report
    if not isinstance(checksum, dict):
        raise BenchmarkError("bilateral_report.checksum must be a JSON object")

    seed_val = _require_int(seed, "seed", min_value=0)
    if checksum.get("verdict") != "PASS":
        failures.append(f"bilateral checksum verdict is {checksum.get('verdict')!r}, expected 'PASS'")
    if checksum.get("failures"):
        failures.append(f"bilateral checksum reported failures: {checksum.get('failures')}")

    base_sha = _require_hex64(checksum.get("base_gguf_sha256"), "checksum.base_gguf_sha256")
    if base_sha != provenance["base_gguf_sha256"]:
        failures.append(
            f"checksum.base_gguf_sha256 ({base_sha}) does not match pinned 12B Q4_K_M base "
            f"({provenance['base_gguf_sha256']})"
        )
    baked_sha = _require_hex64(checksum.get("baked_gguf_sha256"), "checksum.baked_gguf_sha256")
    if baked_sha == base_sha:
        failures.append("checksum.baked_gguf_sha256 must differ from base_gguf_sha256")
    adapter_sha = _require_hex64(checksum.get("adapter_gguf_sha256"), "checksum.adapter_gguf_sha256")
    bilateral_csum = _require_hex64(
        checksum.get("bilateral_checksum_sha256"), "checksum.bilateral_checksum_sha256"
    )

    byte_size = _require_int(checksum.get("byte_size"), "checksum.byte_size", min_value=1)
    if byte_size != provenance["base_gguf_bytes"]:
        failures.append(
            f"checksum.byte_size ({byte_size}) != pinned 12B Q4_K_M bytes ({provenance['base_gguf_bytes']})"
        )
    if checksum.get("decode_overhead_pct") != 0:
        failures.append(f"checksum.decode_overhead_pct must be 0, got {checksum.get('decode_overhead_pct')!r}")
    if checksum.get("seed") != seed_val:
        failures.append(f"checksum.seed ({checksum.get('seed')!r}) != expected seed ({seed_val})")
    if checksum.get("k_proj_excluded") is not True:
        failures.append("checksum.k_proj_excluded must be true (Gen-8.3 MRI scope drops k_proj)")

    n_total = _require_int(checksum.get("n_tensors_total"), "checksum.n_tensors_total", min_value=1)
    if n_total < REQUIRED_12B_TOTAL_TENSORS:
        failures.append(
            f"checksum.n_tensors_total ({n_total}) < real 12B GGUF tensor count ({REQUIRED_12B_TOTAL_TENSORS})"
        )
    n_baked = _require_int(
        checksum.get("n_tensors_baked"), "checksum.n_tensors_baked", min_value=1
    )
    if n_baked != EXPECTED_12B_TARGET_TENSOR_COUNT:
        failures.append(
            f"checksum.n_tensors_baked ({n_baked}) != expected 16 full-attention q/o targets"
        )

    for flag in (
        "frozen_headers_exact",
        "non_target_bytes_exact",
        "directional_sign_exact",
        "deterministic_rebuild_exact",
    ):
        if checksum.get(flag) is not True:
            failures.append(f"checksum.{flag} must be true")

    overall_max_ulp = _require_int(checksum.get("max_abs_ulp"), "checksum.max_abs_ulp", min_value=0)
    if overall_max_ulp > MAX_ALLOWED_ULP:
        failures.append(f"checksum.max_abs_ulp ({overall_max_ulp}) > {MAX_ALLOWED_ULP}")

    tensors = checksum.get("tensors")
    if not isinstance(tensors, dict):
        failures.append("checksum.tensors must be a JSON object")
        tensors = {}
    if set(tensors.keys()) != set(EXPECTED_12B_TARGETS.keys()):
        missing = sorted(set(EXPECTED_12B_TARGETS.keys()) - set(tensors.keys()))
        extra = sorted(set(tensors.keys()) - set(EXPECTED_12B_TARGETS.keys()))
        failures.append(
            f"checksum.tensors must match exact 16 G44 12B full-attention q/o targets "
            f"(missing={missing}, extra={extra})"
        )

    per_tensor_summary: dict[str, Any] = {}
    max_ulp_input_all = 0.0
    max_ulp_output_all = 0.0
    total_codes_all = 0
    total_moved_all = 0
    total_pos1_all = 0
    total_neg1_all = 0

    for name in sorted(EXPECTED_12B_TARGETS.keys()):
        entry = tensors.get(name)
        if not isinstance(entry, dict):
            continue
        try:
            t_summary = _extract_directional_ulp(name, entry, failures)
        except BenchmarkError as exc:
            failures.append(str(exc))
            continue
        per_tensor_summary[name] = t_summary
        if t_summary.get("max_ulp_input") is not None:
            max_ulp_input_all = max(max_ulp_input_all, float(t_summary["max_ulp_input"]))
        if t_summary.get("max_ulp_output") is not None:
            max_ulp_output_all = max(max_ulp_output_all, float(t_summary["max_ulp_output"]))
        total_codes_all += int(t_summary.get("n_codes_total", 0))
        total_moved_all += int(t_summary.get("n_codes_moved", 0))
        total_pos1_all += int(t_summary.get("n_codes_pos1", 0))
        total_neg1_all += int(t_summary.get("n_codes_neg1", 0))

    bilateral_summary = {
        "verdict": "PASS" if not failures else "FAIL",
        "seed": seed_val,
        "base_gguf_sha256": base_sha,
        "baked_gguf_sha256": baked_sha,
        "adapter_gguf_sha256": adapter_sha,
        "bilateral_checksum_sha256": bilateral_csum,
        "byte_size": byte_size,
        "decode_overhead_pct": checksum.get("decode_overhead_pct"),
        "k_proj_excluded": checksum.get("k_proj_excluded"),
        "n_tensors_total": n_total,
        "n_tensors_baked": len(per_tensor_summary),
        "max_abs_ulp": overall_max_ulp,
        "max_ulp_input": max_ulp_input_all,
        "max_ulp_output": max_ulp_output_all,
        "max_allowed_ulp": MAX_ALLOWED_ULP,
        "total_codes": total_codes_all,
        "total_codes_moved": total_moved_all,
        "total_codes_pos1": total_pos1_all,
        "total_codes_neg1": total_neg1_all,
        "frozen_headers_exact": checksum.get("frozen_headers_exact"),
        "non_target_bytes_exact": checksum.get("non_target_bytes_exact"),
        "directional_sign_exact": checksum.get("directional_sign_exact"),
        "deterministic_rebuild_exact": checksum.get("deterministic_rebuild_exact"),
        "tensors": per_tensor_summary,
    }

    # Validate matched eval provenance between baseline and baked arms.
    reg_failures: list[str] = []
    try:
        base_env = _validate_matched_eval_envelope(baseline_eval, "baseline_eval", base_sha)
        baked_env = _validate_matched_eval_envelope(baked_eval, "baked_eval", baked_sha)
        if base_env != baked_env:
            reg_failures.append(
                "baseline_eval and baked_eval do not share matched base_model/revision/harness/tokenizer/settings"
            )
    except BenchmarkError as exc:
        reg_failures.append(str(exc))

    # Run PR #696 fail-closed 16 GB Mac telemetry + strict zero-task-regression gate.
    try:
        reg_result = bilateral_gate.verify_16gb_mac_regression(
            weights_bytes=byte_size,
            baked_gguf_sha256=baked_sha,
            context_tokens=context_tokens,
            kv_dtype=kv_dtype,
            baseline_eval=baseline_eval,
            baked_eval=baked_eval,
            mac_telemetry=mac_telemetry,
            strict_zero_task_regression=True,
        )
    except bilateral_gate.GateError as exc:
        raise BenchmarkError(str(exc)) from exc

    if reg_result["verdict"] != "PASS":
        reg_failures.extend(reg_result["failures"])

    # Require paired OptBench suites in addition to mandatory General-5 and Canary-50.
    eval_out = reg_result.get("eval") or {}
    for req_suite in promote.EXPECTED:
        if req_suite not in eval_out:
            reg_failures.append(f"missing required suite {req_suite} in matched evaluation")
        elif "baseline_passed" not in eval_out[req_suite]:
            reg_failures.append(f"missing matched baseline outcomes for suite {req_suite}")

    if reg_result.get("mac_telemetry") is None:
        reg_failures.append("missing live 16 GB Mac telemetry")

    all_failures = failures + reg_failures
    verdict = "PASS" if not all_failures else "FAIL"

    return {
        "schema": SCHEMA,
        "goal": "G44",
        "family": "12B-Dense",
        "generation": "8.3",
        "status": "measured",
        "verdict": verdict,
        "failures": all_failures,
        "provenance": {
            **provenance,
            "gen82_baseline_reference": gen82_ref,
        },
        "bilateral_ulp": bilateral_summary,
        "benchmark_16gb_mac": {
            "verdict": "PASS" if not reg_failures else "FAIL",
            "failures": reg_failures,
            "memory": reg_result["memory"],
            "mac_telemetry": reg_result["mac_telemetry"],
            "matched_provenance": {
                "base_model": PINNED_BASE_REPO,
                "revision": PINNED_BASE_REVISION,
                "harness_bundle_sha256": baked_eval.get("harness_bundle_sha256")
                if isinstance(baked_eval, dict)
                else None,
                "tokenizer_sha256": baked_eval.get("tokenizer_sha256")
                if isinstance(baked_eval, dict)
                else None,
                "settings_sha256": baked_eval.get("settings_sha256")
                if isinstance(baked_eval, dict)
                else None,
            },
            "matched_eval": eval_out,
        },
        "scope": {
            "builder_and_gate_pr": 696,
            "physical_16gb_mac_measured": True,
            "real_12b_artifact_measured": True,
            "strict_zero_task_regression_enforced": True,
            "max_ulp_allowed": MAX_ALLOWED_ULP,
        },
    }


def build_blocker_receipt(
    *,
    smoke_receipt: Path = DEFAULT_SMOKE_RECEIPT,
    g27_receipt: Path = DEFAULT_G27_RECEIPT,
    bilateral_receipt: Path = DEFAULT_BILATERAL_RECEIPT,
    baseline_receipt: Path = DEFAULT_BASELINE_RECEIPT,
    baseline_summary: Path = DEFAULT_BASELINE_SUMMARY,
) -> dict[str, Any]:
    """Emit an honest, pinned blocked receipt without fabricating hardware or ULP numbers."""
    provenance = _load_pinned_provenance(smoke_receipt, g27_receipt, bilateral_receipt)
    gen82_ref = _load_baseline_reference(baseline_receipt, baseline_summary)

    memory_bound = bilateral_gate.verify_16gb_mac_regression(
        weights_bytes=provenance["base_gguf_bytes"],
        baked_gguf_sha256=provenance["base_gguf_sha256"],
        context_tokens=g27.TARGET_CONTEXT_16GB,
        kv_dtype="bf16",
    )
    if memory_bound["verdict"] != "PASS":
        raise BenchmarkError(f"pinned 12B Q4_K_M memory bound failed: {memory_bound['failures']}")

    return {
        "schema": SCHEMA,
        "goal": "G44",
        "family": "12B-Dense",
        "generation": "8.3",
        "status": "blocked",
        "verdict": "BLOCKED",
        "failures": [],
        "provenance": {
            **provenance,
            "gen82_baseline_reference": gen82_ref,
        },
        "bilateral_ulp": None,
        "benchmark_16gb_mac": None,
        "offline_memory_bound": memory_bound["memory"],
        "blockers": [
            {
                "id": "no_physical_16gb_mac_online",
                "summary": "No physical 16 GB Apple Silicon Mac is online/reachable to run live hardware telemetry and eval.",
                "evidence": (
                    "Verified against the lab fleet: all 16 GB Mac laptops are offline on Tailscale and "
                    "unreachable over SSH (16 GB M1 macOS laptop offline 17d on Tailscale and SSH banner "
                    "timed out on LAN; 16 GB macOS laptop port 2222 closed and offline 29d; 32 GB M2 macOS "
                    "host offline 94d). Reachable Apple Silicon macOS hardware is a 128 GiB M1 Ultra Mac "
                    "Studio (137,438,953,472 bytes), which #696 check-16gb-regression correctly rejects as "
                    "a non-16 GB RAM tier."
                ),
                "unblock_action": (
                    "Bring a physical 16 GB Apple Silicon Mac online (15-16 GiB hw.memsize), run the baked "
                    "12B GGUF with llama-server --device MTL0 --gpu-layers all --ctx-size >= 8192 to capture "
                    "peak_rss_bytes, swap_growth_bytes, oom_events, crashes, and decode_tok_s."
                ),
            },
            {
                "id": "no_real_12b_qo_r6_adapter",
                "summary": "No trained Gen-8.3 12B full-attention q/o r=6 alpha=12 LoRA adapter exists yet.",
                "evidence": (
                    "configs/gen83-12b-dense-run.json (PR #689) specifies lora_r=6, lora_alpha=12 on "
                    "q_proj and o_proj only (16 full-attention target tensors across layers 5, 11, 17, 23, "
                    "29, 35, 41, 47), but data/receipts/gen83_12b_dense_forge_receipt.json (job "
                    "dh-3de9aac8acc644fb844ba32e0d0ad1f8, adapter 63df10ab...) was trained with superseded "
                    "all-linear r=64 alpha=128 weights including k_proj, v_proj, and MLP projections. "
                    "The published Gen-8.2 LoRA GGUF on Hugging Face (606bbe2e...) is r=16 alpha=32 and "
                    "includes k_proj on all 8 full-attention layers, which #696 refuses by default."
                ),
                "unblock_action": (
                    "Train the Gen-8.3 12B q/o r=6 alpha=12 adapter under configs/gen83-12b-dense-run.json "
                    "(full-attention layers 5, 11, 17, 23, 29, 35, 41, 47; zero k_proj), export to Gemma-4 "
                    "LoRA GGUF via convert_lora_to_gguf.py, bake onto pinned base model-Q4_K_M.gguf "
                    "(1331228a..., 7,381,391,200 bytes) with scripts/g44_bilateral_gguf_gate.py bake --seed 42, "
                    "and verify with verify-checksum."
                ),
            },
            {
                "id": "no_matched_base_and_baked_regression_harness",
                "summary": "Matched same-harness baseline and baked 157-task regression bundles are unavailable.",
                "evidence": (
                    "The archived Gen-8.2 133/157 baseline (data/receipts/gen83-12b-dense-evidence/"
                    "gen82-12b-dense/) is BF16 CUDA-only (RTX PRO 6000, harness bundle e5775db3...) and "
                    "the coding_canary_50 task prompts (canary-01..50) are not committed in the repo. "
                    "scripts/g44_bilateral_gguf_gate.py check-16gb-regression requires a distinct base GGUF "
                    "artifact_sha256 from the baked GGUF and matched General-5 (5/5), Coding Canary-50 "
                    "(50/50), OptBench-v4 (60), and OptBench-v5h (42) outcomes with zero task regressions."
                ),
                "unblock_action": (
                    "Run the matched full-157 evaluation harness (general_5, coding_canary_50, optbench_v4, "
                    "optbench_v5h) against both the pinned base 12B Q4_K_M GGUF (1331228a...) and the "
                    "1-ULP bilateral baked 12B GGUF with identical prompts, tokenizer, and decode settings, "
                    "then reduce via scripts/g44_16gb_mac_benchmark.py."
                ),
            },
        ],
        "scope": {
            "builder_and_gate_pr": 696,
            "offline_builder_and_gate_verified": True,
            "physical_16gb_mac_measured": False,
            "real_12b_artifact_measured": False,
            "max_ulp_allowed": MAX_ALLOWED_ULP,
            "note": (
                "Goal G44 live 16 GB Mac bake-and-benchmark gate is NOT complete. No physical 16 GB Mac, "
                "trained Gen-8.3 12B q/o r=6 adapter, or matched base-vs-baked GGUF regression runs exist yet. "
                "Nothing is fabricated, promoted, or published."
            ),
        },
        "next_step": (
            "1) Train the Gen-8.3 12B full-attention q/o r=6 alpha=12 adapter (configs/gen83-12b-dense-run.json). "
            "2) Bake onto pinned base model-Q4_K_M.gguf (1331228a..., 7,381,391,200 B) with "
            "scripts/g44_bilateral_gguf_gate.py bake --seed 42 and export the bilateral ULP report. "
            "3) Run live telemetry (>=8192 ctx, 0 swap growth, peak RSS <= 12 GiB) and matched base-vs-baked "
            "General-5 / Canary-50 / OptBench-v4 / OptBench-v5h evaluations on a real 16 GB Apple Silicon Mac. "
            "4) Reduce with scripts/g44_16gb_mac_benchmark.py and replace data/receipts/g44_16gb_mac_bake_benchmark.json."
        ),
    }


def _check_privacy(raw: str) -> list[str]:
    problems: list[str] = []
    for pat in g27._PRIVACY_PATTERNS:
        if pat.search(raw):
            problems.append(f"private path or LAN IP matched pattern {pat.pattern}")
    return problems


def verify_committed_receipt(
    receipt_path: Path = DEFAULT_RECEIPT_PATH,
    *,
    smoke_receipt: Path = DEFAULT_SMOKE_RECEIPT,
    g27_receipt: Path = DEFAULT_G27_RECEIPT,
    bilateral_receipt: Path = DEFAULT_BILATERAL_RECEIPT,
    baseline_receipt: Path = DEFAULT_BASELINE_RECEIPT,
    baseline_summary: Path = DEFAULT_BASELINE_SUMMARY,
) -> list[str]:
    """Verify a committed G44 16 GB Mac benchmark receipt (either measured PASS or honest BLOCKED)."""
    problems: list[str] = []
    if not receipt_path.is_file():
        return [f"missing receipt: {receipt_path}"]
    raw = receipt_path.read_text(encoding="utf-8")
    problems.extend(_check_privacy(raw))
    try:
        receipt = _strict_json(raw, str(receipt_path))
    except BenchmarkError as exc:
        return [str(exc)]

    if receipt.get("schema") != SCHEMA:
        problems.append(f"unexpected schema {receipt.get('schema')!r}, expected {SCHEMA!r}")
        return problems

    expected_prov = _load_pinned_provenance(smoke_receipt, g27_receipt, bilateral_receipt)
    expected_gen82 = _load_baseline_reference(baseline_receipt, baseline_summary)
    if receipt.get("provenance") != {**expected_prov, "gen82_baseline_reference": expected_gen82}:
        problems.append("provenance section drifted from pinned repository receipts")

    status = receipt.get("status")
    if status == "blocked":
        expected = build_blocker_receipt(
            smoke_receipt=smoke_receipt,
            g27_receipt=g27_receipt,
            bilateral_receipt=bilateral_receipt,
            baseline_receipt=baseline_receipt,
            baseline_summary=baseline_summary,
        )
        if receipt != expected:
            problems.append("blocked receipt does not match deterministic recomputation")
        if receipt.get("verdict") != "BLOCKED":
            problems.append(f"blocked receipt must have verdict='BLOCKED', got {receipt.get('verdict')!r}")
        if receipt.get("bilateral_ulp") is not None or receipt.get("benchmark_16gb_mac") is not None:
            problems.append("blocked receipt must leave bilateral_ulp and benchmark_16gb_mac null")
        return problems

    if status == "measured":
        if receipt.get("verdict") != "PASS":
            problems.append(f"measured receipt verdict is {receipt.get('verdict')!r}, expected 'PASS'")
        if receipt.get("failures"):
            problems.append(f"measured receipt has failures: {receipt['failures']}")
        b_ulp = receipt.get("bilateral_ulp")
        bench = receipt.get("benchmark_16gb_mac")
        if not isinstance(b_ulp, dict) or b_ulp.get("verdict") != "PASS":
            problems.append("measured receipt missing PASS bilateral_ulp section")
        else:
            if b_ulp.get("base_gguf_sha256") != expected_prov["base_gguf_sha256"]:
                problems.append("measured receipt base_gguf_sha256 does not match pinned 12B Q4_K_M base")
            if b_ulp.get("byte_size") != expected_prov["base_gguf_bytes"]:
                problems.append("measured receipt byte_size does not match pinned 12B Q4_K_M bytes")
            if b_ulp.get("max_abs_ulp", 99) > MAX_ALLOWED_ULP:
                problems.append("measured receipt max_abs_ulp exceeds 1")
            if b_ulp.get("max_ulp_input", 99.0) > float(MAX_ALLOWED_ULP):
                problems.append("measured receipt max_ulp_input exceeds 1.0")
            if b_ulp.get("max_ulp_output", 99.0) > float(MAX_ALLOWED_ULP):
                problems.append("measured receipt max_ulp_output exceeds 1.0")
            tensors = b_ulp.get("tensors")
            if not isinstance(tensors, dict) or set(tensors.keys()) != set(EXPECTED_12B_TARGETS.keys()):
                problems.append("measured receipt bilateral_ulp.tensors does not match exact 16 12B q/o targets")
            else:
                for tname in sorted(EXPECTED_12B_TARGETS):
                    tentry = tensors.get(tname)
                    if not isinstance(tentry, dict):
                        problems.append(f"measured receipt missing tensor {tname}")
                        continue
                    exp_qtype, exp_dims = EXPECTED_12B_TARGETS[tname]
                    tshape = tentry.get("shape")
                    if (
                        tentry.get("qtype") != exp_qtype
                        or not isinstance(tshape, list)
                        or len(tshape) not in (2, 4)
                        or any(type(dim) is not int or dim <= 0 for dim in tshape)
                        or tshape[:2] != exp_dims
                        or (len(tshape) == 4 and tshape[2:] != [1, 1])
                    ):
                        problems.append(f"measured receipt tensor {tname} shape/qtype invalid")
                    if tentry.get("max_abs_ulp", 99) > MAX_ALLOWED_ULP:
                        problems.append(f"measured receipt tensor {tname} max_abs_ulp exceeds 1")
                    if (
                        not isinstance(tentry.get("max_ulp_input"), (int, float))
                        or tentry["max_ulp_input"] > float(MAX_ALLOWED_ULP)
                        or tentry["max_ulp_input"] < 0.0
                    ):
                        problems.append(f"measured receipt tensor {tname} max_ulp_input out of [0, 1]")
                    if (
                        not isinstance(tentry.get("max_ulp_output"), (int, float))
                        or tentry["max_ulp_output"] > float(MAX_ALLOWED_ULP)
                        or tentry["max_ulp_output"] < 0.0
                    ):
                        problems.append(f"measured receipt tensor {tname} max_ulp_output out of [0, 1]")
                    if (
                        tentry.get("headers_exact") is not True
                        or tentry.get("directional_sign_exact") is not True
                        or tentry.get("deterministic_rebuild_exact") is not True
                    ):
                        problems.append(f"measured receipt tensor {tname} exactness flags must be true")
                    if tentry.get("base_sha256") == tentry.get("baked_sha256"):
                        problems.append(f"measured receipt tensor {tname} baked bytes equal base bytes")
                if b_ulp.get("total_codes_pos1", -1) + b_ulp.get("total_codes_neg1", -1) != b_ulp.get("total_codes_moved", 0):
                    problems.append("measured receipt total pos1 + neg1 != total_codes_moved")
        if not isinstance(bench, dict) or bench.get("verdict") != "PASS":
            problems.append("measured receipt missing PASS benchmark_16gb_mac section")
        else:
            tel = bench.get("mac_telemetry")
            if not isinstance(tel, dict):
                problems.append("measured receipt missing mac_telemetry")
            else:
                if tel.get("artifact_sha256") != b_ulp.get("baked_gguf_sha256"):
                    problems.append("measured receipt mac_telemetry.artifact_sha256 != baked_gguf_sha256")
                ram = tel.get("total_ram_bytes", 0)
                if type(ram) is not int or not (
                    bilateral_gate.MAC_16GB_MIN_RAM_BYTES <= ram <= bilateral_gate.MAC_16GB_MAX_RAM_BYTES
                ):
                    problems.append(f"measured receipt total_ram_bytes ({ram}) outside 16 GB Mac tier")
                if tel.get("swap_growth_bytes", 1) != 0 or tel.get("oom_events", 1) != 0 or tel.get("crashes", 1) != 0:
                    problems.append("measured receipt has non-zero swap/OOM/crash counts")
                if tel.get("context_tokens", 0) < g27.MIN_CONTEXT_16GB:
                    problems.append("measured receipt context_tokens below 8192 floor")
                if tel.get("peak_rss_bytes", bilateral_gate.MAC_16GB_WIRED_BUDGET_BYTES + 1) > bilateral_gate.MAC_16GB_WIRED_BUDGET_BYTES:
                    problems.append("measured receipt peak_rss_bytes exceeds 12 GiB wired budget")
                tok_s = tel.get("decode_tok_s")
                if isinstance(tok_s, bool) or not isinstance(tok_s, (int, float)) or not math.isfinite(tok_s) or tok_s <= 0:
                    problems.append("measured receipt decode_tok_s must be positive finite")
            mev = bench.get("matched_eval")
            if not isinstance(mev, dict) or set(mev.keys()) != set(promote.EXPECTED.keys()):
                problems.append("measured receipt matched_eval missing required suites")
            else:
                if mev[promote.GENERAL].get("passed") != bilateral_gate.GENERAL_REQUIRED_PASSES:
                    problems.append("measured receipt general_5 below 5/5")
                if mev[promote.CANARY].get("passed") != bilateral_gate.CANARY_REQUIRED_PASSES:
                    problems.append("measured receipt coding_canary_50 below 50/50")
                for suite in promote.EXPECTED:
                    s_entry = mev.get(suite) or {}
                    if s_entry.get("delta", -1) < 0:
                        problems.append(f"measured receipt {suite} has negative delta vs baseline")
                    if suite in (promote.GENERAL, promote.CANARY) and s_entry.get("c", 1) != 0:
                        problems.append(f"measured receipt {suite} has task regressions")
            if bench.get("failures"):
                problems.append(f"benchmark_16gb_mac has failures: {bench['failures']}")
        return problems

    problems.append(f"unsupported status {status!r}; expected 'measured' or 'blocked'")
    return problems


def _load_json_arg(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise BenchmarkError(f"missing {label}: {path}")
    return _strict_json(path.read_text(encoding="utf-8"), str(path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--bilateral-json",
        type=Path,
        help="JSON output from scripts/g44_bilateral_gguf_gate.py bake or verify-checksum on real 12B GGUF",
    )
    mode.add_argument(
        "--write-blocker-receipt",
        action="store_true",
        help="Write the honest pinned blocker receipt when physical 16 GB Mac or artifacts are unavailable",
    )
    mode.add_argument(
        "--verify-receipt",
        type=Path,
        help="Verify a committed G44 16 GB Mac benchmark receipt",
    )
    parser.add_argument("--mac-telemetry", type=Path, default=None)
    parser.add_argument("--baseline-eval", type=Path, default=None)
    parser.add_argument("--baked-eval", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context-tokens", type=int, default=g27.TARGET_CONTEXT_16GB)
    parser.add_argument("--kv-dtype", choices=("bf16", "q8_0"), default="bf16")
    parser.add_argument("--smoke-receipt", type=Path, default=DEFAULT_SMOKE_RECEIPT)
    parser.add_argument("--g27-receipt", type=Path, default=DEFAULT_G27_RECEIPT)
    parser.add_argument("--bilateral-receipt", type=Path, default=DEFAULT_BILATERAL_RECEIPT)
    parser.add_argument("--baseline-receipt", type=Path, default=DEFAULT_BASELINE_RECEIPT)
    parser.add_argument("--baseline-summary", type=Path, default=DEFAULT_BASELINE_SUMMARY)
    parser.add_argument("--out", type=Path, default=DEFAULT_RECEIPT_PATH)
    args = parser.parse_args(argv)

    try:
        if args.verify_receipt is not None:
            problems = verify_committed_receipt(
                args.verify_receipt,
                smoke_receipt=args.smoke_receipt,
                g27_receipt=args.g27_receipt,
                bilateral_receipt=args.bilateral_receipt,
                baseline_receipt=args.baseline_receipt,
                baseline_summary=args.baseline_summary,
            )
            if problems:
                for item in problems:
                    print(f"FAIL: {item}", file=sys.stderr)
                return 1
            print(f"PASS: {args.verify_receipt} verified")
            return 0

        if args.write_blocker_receipt:
            receipt = build_blocker_receipt(
                smoke_receipt=args.smoke_receipt,
                g27_receipt=args.g27_receipt,
                bilateral_receipt=args.bilateral_receipt,
                baseline_receipt=args.baseline_receipt,
                baseline_summary=args.baseline_summary,
            )
        else:
            for flag_name, val in (
                ("--mac-telemetry", args.mac_telemetry),
                ("--baseline-eval", args.baseline_eval),
                ("--baked-eval", args.baked_eval),
            ):
                if val is None:
                    raise BenchmarkError(f"{flag_name} is required with --bilateral-json")
            receipt = build_benchmark_receipt(
                bilateral_report=_load_json_arg(args.bilateral_json, "--bilateral-json"),
                mac_telemetry=_load_json_arg(args.mac_telemetry, "--mac-telemetry"),
                baseline_eval=_load_json_arg(args.baseline_eval, "--baseline-eval"),
                baked_eval=_load_json_arg(args.baked_eval, "--baked-eval"),
                smoke_receipt=args.smoke_receipt,
                g27_receipt=args.g27_receipt,
                bilateral_receipt=args.bilateral_receipt,
                baseline_receipt=args.baseline_receipt,
                baseline_summary=args.baseline_summary,
                seed=args.seed,
                context_tokens=args.context_tokens,
                kv_dtype=args.kv_dtype,
            )

        text = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
        privacy_problems = _check_privacy(text)
        if privacy_problems:
            for item in privacy_problems:
                print(f"FAIL: {item}", file=sys.stderr)
            return 1

        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=args.out.parent, delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(text)
        try:
            tmp_path.replace(args.out)
        finally:
            tmp_path.unlink(missing_ok=True)

        if receipt["verdict"] == "PASS":
            print(
                f"Wrote {args.out} (verdict=PASS, "
                f"checksum={receipt['bilateral_ulp']['bilateral_checksum_sha256'][:16]}...)"
            )
            return 0
        if receipt["verdict"] == "BLOCKED":
            print(f"Wrote {args.out} (status=blocked, verdict=BLOCKED)")
            return 0
        print(f"FAIL: wrote {args.out} with verdict=FAIL ({len(receipt['failures'])} failures)", file=sys.stderr)
        return 1
    except (BenchmarkError, bilateral_gate.GateError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
