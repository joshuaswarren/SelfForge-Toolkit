#!/usr/bin/env python3
"""Goal G44: 1-ULP bilateral baked 12B GGUF build, checksum, and 16 GB Mac regression gate.

Builds a 1-ULP bilateral baked Gemma-4 12B GGUF without mutating the base file,
verifies its strict 1-ULP bilateral checksum (exact byte-size/header/non-target
preservation, frozen Q3_K/Q4_K lattice headers, |delta_code| <= 1, directional
sign agreement, stock gguf.dequantize parity, and deterministic rebuild match),
and enforces the 16 GB Mac zero-regression gate (unified wired + zero-swap RSS
fit, live 16 GB Mac telemetry bounds, General-5 = 5/5, Canary-50 = 50/50, and
paired OptBench non-regression).

Commands:
    python3 scripts/g44_bilateral_gguf_gate.py bake BASE.gguf ADAPTER.gguf --out BAKED.gguf --seed 42
    python3 scripts/g44_bilateral_gguf_gate.py verify-checksum BASE.gguf BAKED.gguf [--adapter ADAPTER.gguf --seed 42]
    python3 scripts/g44_bilateral_gguf_gate.py check-16gb-regression --weights-bytes 7381391200 --baked-sha256 <hex> [...]
    python3 scripts/g44_bilateral_gguf_gate.py build-receipt --out data/receipts/g44_12b_bilateral_gguf_gate.json
    python3 scripts/g44_bilateral_gguf_gate.py verify-receipt --receipt data/receipts/g44_12b_bilateral_gguf_gate.json
    python3 scripts/g44_bilateral_gguf_gate.py self-check [--out RECEIPT.json]
    python3 scripts/g44_bilateral_gguf_gate.py negative-control

Exit codes: 0 on PASS, 1 on FAIL / gate rejection, 2 on CLI/input error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

import gguf
import numpy as np

if __package__:
    from . import bench_frozen_lora as frozen_lora
    from . import g27_12b_quant_profile_16gb as g27
    from . import gen83_compare_and_promote as promote
    from . import gguf_delta_graft as graft
    from . import quant_bilateral_codecs as qc
    from . import winners_curse
else:
    import bench_frozen_lora as frozen_lora
    import g27_12b_quant_profile_16gb as g27
    import gen83_compare_and_promote as promote
    import gguf_delta_graft as graft
    import quant_bilateral_codecs as qc
    import winners_curse

REPO_ROOT = Path(__file__).resolve().parents[1]
try:
    from selfforge import memory_guard
except ImportError:
    sys.path.insert(0, str(REPO_ROOT))
    from selfforge import memory_guard

RECEIPT_SCHEMA = "selfforge-g44-1ulp-bilateral-gguf/1"
CHECKSUM_SCHEMA = "selfforge-g44-1ulp-bilateral-checksum/1"

DEFAULT_RECEIPT_PATH = REPO_ROOT / "data" / "receipts" / "g44_12b_bilateral_gguf_gate.json"
DEFAULT_SMOKE_RECEIPT = g27.DEFAULT_SOURCE_RECEIPT
DEFAULT_G27_RECEIPT = g27.DEFAULT_OUTPUT_RECEIPT

# Gemma-4 12B-Dense full-attention layer indices (8 of 48 layers; q_proj + o_proj = 16 targets).
GEMMA4_12B_FULL_ATTN_LAYERS = (5, 11, 17, 23, 29, 35, 41, 47)
ATTENTION_QO_ONLY = re.compile(r"blk\.\d+\.attn_(q|output)\.weight")
ATTENTION_WITH_K = frozen_lora.ATTENTION
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

GIB = g27.GIB
MIB = g27.MIB
MAC_16GB_MIN_RAM_BYTES = 15 * GIB
MAC_16GB_MAX_RAM_BYTES = 16 * GIB + 64 * MIB
MAC_16GB_WIRED_BUDGET_BYTES = g27.UNIFIED_16GB_BUDGET_BYTES  # 12 GiB (0.75 * 16 GiB)
CANARY_REQUIRED_PASSES = 50
GENERAL_REQUIRED_PASSES = 5
STREAM_CHUNK = 1 << 20

_CODEC_META: dict[str, tuple[int, gguf.GGMLQuantizationType]] = {
    "Q4_K": (qc.Q4K_BYTES, gguf.GGMLQuantizationType.Q4_K),
    "Q3_K": (110, gguf.GGMLQuantizationType.Q3_K),
}


class GateError(ValueError):
    """Fail-closed error raised on invalid inputs or refused bilateral GGUF operations."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(STREAM_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return _sha256_bytes(encoded)


def _require_hex64(value: Any, label: str) -> str:
    if not isinstance(value, str) or HEX64_RE.fullmatch(value) is None:
        raise GateError(f"invalid {label} SHA-256: {value!r}")
    return value


def _require_finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GateError(f"{label} must be a finite number; got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise GateError(f"{label} must be finite; got {value!r}")
    return val


def _require_int(value: Any, label: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise GateError(f"{label} must be an integer; got {value!r}")
    if min_value is not None and value < min_value:
        raise GateError(f"{label} must be >= {min_value}; got {value}")
    return value


def _load_adapter_plan(adapter: Path, *, allow_k_proj: bool = False) -> tuple[float, dict[str, tuple[Any, Any]]]:
    try:
        alpha, plan = frozen_lora._adapter_plan(adapter)
    except (graft.BadInput, graft.Refused, qc.CodecError, OSError, ValueError) as exc:
        raise GateError(str(exc)) from exc
    if not allow_k_proj:
        k_targets = [name for name in plan if not ATTENTION_QO_ONLY.fullmatch(name)]
        if k_targets:
            raise GateError(
                f"G44 Gen-8.3 drops k_proj; refused adapter targets: {', '.join(k_targets)}"
            )
    return float(alpha), plan


def _compare_ranges_equal(
    path_a: Path,
    path_b: Path,
    excluded: list[tuple[int, int]],
    total_size: int,
) -> tuple[bool, list[str]]:
    """Verify every byte outside excluded [start, end) tensor intervals matches bit-for-bit."""
    failures: list[str] = []
    intervals = sorted(excluded)
    cursor = 0
    keep_ranges: list[tuple[int, int]] = []
    for start, end in intervals:
        if start < cursor or end < start or end > total_size:
            failures.append(f"invalid or overlapping tensor byte interval [{start}, {end})")
            return False, failures
        if start > cursor:
            keep_ranges.append((cursor, start))
        cursor = end
    if cursor < total_size:
        keep_ranges.append((cursor, total_size))

    with path_a.open("rb") as fa, path_b.open("rb") as fb:
        for start, end in keep_ranges:
            fa.seek(start)
            fb.seek(start)
            remaining = end - start
            offset = start
            while remaining > 0:
                step = min(STREAM_CHUNK, remaining)
                ca = fa.read(step)
                cb = fb.read(step)
                if len(ca) != step or len(cb) != step:
                    failures.append(f"unexpected EOF comparing non-target range at offset {offset}")
                    return False, failures
                if ca != cb:
                    failures.append(
                        f"non-target byte drift detected in range [{offset}, {offset + step})"
                    )
                    return False, failures
                remaining -= step
                offset += step
    return True, failures


def _target_pattern(allow_k_proj: bool) -> re.Pattern[str]:
    return ATTENTION_WITH_K if allow_k_proj else ATTENTION_QO_ONLY


def _verify_single_tensor(
    name: str,
    qtype: str,
    shape: list[int],
    base_payload: bytes,
    baked_payload: bytes,
    *,
    adapter_factors: tuple[Any, Any] | None,
    alpha: float | None,
    child_seed: Any | None,
) -> tuple[dict[str, Any], list[str]]:
    """Check frozen headers, 1-ULP code bound, stock decode, sign monotonicity, and determinism."""
    failures: list[str] = []
    if qtype not in frozen_lora.CODECS:
        return {"name": name, "qtype": qtype}, [f"{name}: unsupported quant type {qtype}"]

    unpack, _, limit = frozen_lora.CODECS[qtype]
    block_bytes, ggml_qtype = _CODEC_META[qtype]
    try:
        base_headers, base_codes, base_step, base_bias = unpack(base_payload)
        baked_headers, baked_codes, baked_step, baked_bias = unpack(baked_payload)
    except qc.CodecError as exc:
        return {"name": name, "qtype": qtype}, [f"{name}: codec unpack failed: {exc}"]

    headers_exact = bool(np.array_equal(base_headers, baked_headers))
    if not headers_exact:
        failures.append(f"{name}: frozen superblock scale/min header bytes drifted")

    if int(np.max(baked_codes)) > limit or int(np.min(baked_codes)) < 0:
        failures.append(f"{name}: baked codes out of range [0, {limit}]")

    code_diff = baked_codes.astype(np.int16) - base_codes.astype(np.int16)
    max_abs_ulp = int(np.max(np.abs(code_diff))) if code_diff.size else 0
    if max_abs_ulp > 1:
        failures.append(f"{name}: violates 1-ULP bound (max_abs_ulp={max_abs_ulp} > 1)")

    n_codes_total = int(code_diff.size)
    n_codes_pos1 = int(np.count_nonzero(code_diff == 1))
    n_codes_neg1 = int(np.count_nonzero(code_diff == -1))
    n_codes_moved = int(np.count_nonzero(code_diff != 0))

    # Verify stock gguf.dequantize matches our unpacked affine representation with finite weights.
    stock_base = gguf.dequantize(
        np.frombuffer(base_payload, dtype=np.uint8).reshape(-1, block_bytes), ggml_qtype
    )
    stock_baked = gguf.dequantize(
        np.frombuffer(baked_payload, dtype=np.uint8).reshape(-1, block_bytes), ggml_qtype
    )
    if not (np.isfinite(stock_base).all() and np.isfinite(stock_baked).all()):
        failures.append(f"{name}: non-finite decoded weights")
    else:
        grid_delta = (
            (baked_step * baked_codes + baked_bias) - (base_step * base_codes + base_bias)
        ).reshape(stock_baked.shape)
        if not np.allclose(stock_baked - stock_base, grid_delta, atol=1e-5, rtol=1e-4):
            failures.append(f"{name}: stock gguf.dequantize disagrees with unpacked affine grid")

    directional_ok: bool | None = None
    deterministic_ok: bool | None = None
    bilateral_metrics: dict[str, Any] | None = None

    if adapter_factors is not None:
        if not all(
            f.data.ndim == 2 and f.tensor_type.name in {"F32", "F16", "BF16"}
            for f in adapter_factors
        ):
            failures.append(f"{name}: adapter factors must be 2D F32/F16/BF16")
        else:
            a, b = (gguf.dequantize(f.data, f.tensor_type) for f in adapter_factors)
            if shape != [a.shape[1], b.shape[0]] or not a.shape[0]:
                failures.append(f"{name}: adapter and base shapes do not match")
            else:
                scale = (float(alpha) / a.shape[0]) if alpha else 1.0
                a64, b64 = a.astype(np.float64), b.astype(np.float64)
                delta = scale * (b64 @ a64)
                if not np.isfinite(delta).all():
                    failures.append(f"{name}: non-finite LoRA delta")
                else:
                    applied = (base_step * code_diff).reshape(delta.shape)
                    wrong_sign = int(np.count_nonzero((applied * delta) < 0.0))
                    directional_ok = wrong_sign == 0
                    if not directional_ok:
                        failures.append(
                            f"{name}: directional sign violation ({wrong_sign} codes moved opposite to delta)"
                        )
                    u, v = frozen_lora._basis(b64), frozen_lora._basis(a64.T)
                    bilateral_metrics = frozen_lora._receipt(delta, applied, u, v)
                    for space_metrics in bilateral_metrics.values():
                        for val in space_metrics.values():
                            if val is not None and not math.isfinite(val):
                                failures.append(f"{name}: non-finite bilateral metric")
                    if child_seed is not None:
                        rebuilt, _ = frozen_lora.merge_tensor(
                            base_payload, qtype, a, b, scale=scale, seed=child_seed
                        )
                        deterministic_ok = rebuilt == baked_payload
                        if not deterministic_ok:
                            failures.append(
                                f"{name}: deterministic bilateral rebuild does not match baked bytes"
                            )

    summary = {
        "name": name,
        "qtype": qtype,
        "shape": shape,
        "base_sha256": _sha256_bytes(base_payload),
        "baked_sha256": _sha256_bytes(baked_payload),
        "headers_sha256": _sha256_bytes(base_headers.tobytes()),
        "headers_exact": headers_exact,
        "max_abs_ulp": max_abs_ulp,
        "n_codes_total": n_codes_total,
        "n_codes_moved": n_codes_moved,
        "n_codes_pos1": n_codes_pos1,
        "n_codes_neg1": n_codes_neg1,
        "directional_sign_exact": directional_ok,
        "deterministic_rebuild_exact": deterministic_ok,
        "bilateral": bilateral_metrics,
    }
    return summary, failures


def verify_bilateral_1ulp(
    base: Path,
    baked: Path,
    *,
    adapter: Path | None = None,
    seed: int | None = None,
    allow_k_proj: bool = False,
    expected_checksum_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail-closed 1-ULP bilateral checksum verification of a baked Gemma-4 GGUF."""
    failures: list[str] = []
    if not base.is_file() or not baked.is_file():
        raise GateError("base and baked must be existing regular files")
    if seed is not None:
        _require_int(seed, "seed", min_value=0)

    base_size = base.stat().st_size
    baked_size = baked.stat().st_size
    base_sha = _sha256_file(base)
    baked_sha = _sha256_file(baked)
    adapter_sha = _sha256_file(adapter) if adapter is not None else None

    if base_size != baked_size:
        failures.append(f"file size drift: base={base_size} bytes, baked={baked_size} bytes")
    if base_sha == baked_sha:
        failures.append("baked GGUF is byte-identical to base GGUF (no 1-ULP bilateral update applied)")

    try:
        base_meta = graft.read_gguf(base)
        baked_meta = graft.read_gguf(baked)
    except (graft.BadInput, graft.Refused, OSError, ValueError) as exc:
        raise GateError(f"invalid GGUF file: {exc}") from exc

    with base.open("rb") as fb, baked.open("rb") as fk:
        h_base, h_baked = fb.read(8), fk.read(8)
    valid_v = (b"\x02\x00\x00\x00", b"\x03\x00\x00\x00")
    if base_meta.arch != "gemma4" or baked_meta.arch != "gemma4" or h_base[4:8] not in valid_v or h_baked[4:8] not in valid_v:
        failures.append("expected little-endian Gemma-4 GGUF v2/v3 files")

    if len(base_meta.tensors) != len(baked_meta.tensors):
        failures.append("tensor count changed between base and baked GGUF")

    base_by_name = {t["name"]: t for t in base_meta.tensors}
    baked_by_name = {t["name"]: t for t in baked_meta.tensors}
    if base_by_name.keys() != baked_by_name.keys():
        failures.append("tensor inventory changed between base and baked GGUF")
    else:
        for name, bt in base_by_name.items():
            kt = baked_by_name[name]
            for field in ("type", "shape", "offset", "n_bytes"):
                if bt[field] != kt[field]:
                    failures.append(f"{name}: layout field {field} changed ({bt[field]} -> {kt[field]})")

    alpha: float | None = None
    plan: dict[str, tuple[Any, Any]] | None = None
    if adapter is not None:
        try:
            alpha, plan = _load_adapter_plan(adapter, allow_k_proj=allow_k_proj)
        except GateError as exc:
            failures.append(str(exc))

    target_pat = _target_pattern(allow_k_proj)
    tensor_results: dict[str, dict[str, Any]] = {}
    target_intervals: list[tuple[int, int]] = []
    non_target_exact = False
    max_abs_ulp = 0
    frozen_headers_exact = True
    directional_exact = True
    deterministic_exact = True

    if not failures:
        if plan is not None:
            missing = [name for name in plan if name not in base_by_name]
            if missing:
                failures.append(f"base is missing adapter tensors: {', '.join(missing)}")
            target_names = [name for name in sorted(plan) if name in base_by_name]
        else:
            # Without an adapter, discover every tensor whose bytes differ from base.
            target_names = []
            with base.open("rb") as fb, baked.open("rb") as fk:
                for name in sorted(base_by_name):
                    t = base_by_name[name]
                    fb.seek(t["offset"])
                    fk.seek(t["offset"])
                    if fb.read(t["n_bytes"]) != fk.read(t["n_bytes"]):
                        target_names.append(name)

        if not target_names:
            failures.append("no target tensors were baked (baked GGUF has zero target updates)")

        for name in target_names:
            if not target_pat.fullmatch(name):
                failures.append(f"{name}: modified tensor is outside allowed G44 q/o attention scope")

        child_seeds = (
            list(np.random.SeedSequence(seed).spawn(len(target_names)))
            if (plan is not None and seed is not None)
            else [None] * len(target_names)
        )

        with base.open("rb") as fb, baked.open("rb") as fk:
            for name, cseed in zip(target_names, child_seeds):
                t = base_by_name[name]
                target_intervals.append((t["offset"], t["offset"] + t["n_bytes"]))
                fb.seek(t["offset"])
                fk.seek(t["offset"])
                b_payload = fb.read(t["n_bytes"])
                k_payload = fk.read(t["n_bytes"])
                summary, t_failures = _verify_single_tensor(
                    name,
                    t["type"],
                    t["shape"],
                    b_payload,
                    k_payload,
                    adapter_factors=plan[name] if plan is not None else None,
                    alpha=alpha,
                    child_seed=cseed,
                )
                tensor_results[name] = summary
                failures.extend(t_failures)
                max_abs_ulp = max(max_abs_ulp, summary.get("max_abs_ulp", 0))
                if not summary.get("headers_exact", False):
                    frozen_headers_exact = False
                if summary.get("directional_sign_exact") is False:
                    directional_exact = False
                if summary.get("deterministic_rebuild_exact") is False:
                    deterministic_exact = False

        non_target_exact, range_failures = _compare_ranges_equal(base, baked, target_intervals, base_size)
        failures.extend(range_failures)

    checksum_payload = {
        "schema": CHECKSUM_SCHEMA,
        "base_gguf_sha256": base_sha,
        "baked_gguf_sha256": baked_sha,
        "adapter_gguf_sha256": adapter_sha,
        "seed": seed,
        "k_proj_excluded": not allow_k_proj,
        "byte_size": baked_size,
        "n_tensors_total": len(base_meta.tensors),
        "n_tensors_baked": len(tensor_results),
        "max_abs_ulp": max_abs_ulp,
        "frozen_headers_exact": frozen_headers_exact,
        "non_target_bytes_exact": non_target_exact,
        "tensors": [
            {
                "name": name,
                "qtype": info.get("qtype"),
                "shape": info.get("shape"),
                "base_sha256": info.get("base_sha256"),
                "baked_sha256": info.get("baked_sha256"),
                "headers_sha256": info.get("headers_sha256"),
                "max_abs_ulp": info.get("max_abs_ulp"),
                "n_codes_moved": info.get("n_codes_moved"),
                "n_codes_total": info.get("n_codes_total"),
            }
            for name, info in sorted(tensor_results.items())
        ],
    }
    bilateral_checksum = _canonical_sha256(checksum_payload)

    if expected_checksum_sha256 is not None:
        _require_hex64(expected_checksum_sha256, "expected_checksum_sha256")
        if bilateral_checksum != expected_checksum_sha256:
            failures.append(
                f"bilateral_checksum_sha256 mismatch: expected {expected_checksum_sha256}, got {bilateral_checksum}"
            )

    return {
        "schema": CHECKSUM_SCHEMA,
        "verdict": "PASS" if not failures else "FAIL",
        "failures": failures,
        "base_gguf_sha256": base_sha,
        "baked_gguf_sha256": baked_sha,
        "adapter_gguf_sha256": adapter_sha,
        "bilateral_checksum_sha256": bilateral_checksum,
        "seed": seed,
        "byte_size": baked_size,
        "decode_overhead_pct": 0 if base_size == baked_size else None,
        "k_proj_excluded": not allow_k_proj,
        "n_tensors_total": len(base_meta.tensors),
        "n_tensors_baked": len(tensor_results),
        "max_abs_ulp": max_abs_ulp,
        "frozen_headers_exact": frozen_headers_exact,
        "non_target_bytes_exact": non_target_exact,
        "directional_sign_exact": directional_exact if plan is not None else None,
        "deterministic_rebuild_exact": deterministic_exact if (plan is not None and seed is not None) else None,
        "tensors": tensor_results,
    }


def bake_bilateral_gguf(
    base: Path,
    adapter: Path,
    out: Path,
    *,
    seed: int = 42,
    allow_k_proj: bool = False,
) -> dict[str, Any]:
    """Bake a 1-ULP bilateral Gemma-4 GGUF atomically without mutating base, then verify."""
    _require_int(seed, "seed", min_value=0)
    if base.is_symlink() or not base.is_file():
        raise GateError("base must be an existing regular local GGUF file")
    if adapter.is_symlink() or not adapter.is_file():
        raise GateError("adapter must be an existing regular local GGUF file")
    if base.resolve() == out.resolve() or adapter.resolve() == out.resolve():
        raise GateError("output GGUF path must be distinct from base and adapter")

    alpha, plan = _load_adapter_plan(adapter, allow_k_proj=allow_k_proj)
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        with graft._locked(out.parent), graft._stage_output(out) as staged:
            shutil.copyfile(base, staged)
            base_meta = graft.read_gguf(staged)
            with staged.open("r+b") as handle:
                frozen_lora._merge_file(handle, base_meta, plan, alpha, seed)
                handle.flush()
                shutil.copymode(base, staged)
                graft._fsync(handle.fileno())
            os.replace(staged, out)
            graft._fsync_dir(out.parent)
    except (graft.BadInput, graft.Refused, qc.CodecError, OSError, ValueError) as exc:
        raise GateError(str(exc)) from exc

    checksum = verify_bilateral_1ulp(
        base, out, adapter=adapter, seed=seed, allow_k_proj=allow_k_proj,
    )
    if checksum["verdict"] != "PASS":
        raise GateError(f"post-bake 1-ULP bilateral verification failed: {checksum['failures']}")

    return {
        "schema": RECEIPT_SCHEMA,
        "goal": "G44",
        "family": "12B-Dense",
        "verdict": checksum["verdict"],
        "failures": list(checksum["failures"]),
        "checksum": checksum,
    }


def _validate_eval_suite(
    rows: Any,
    suite: str,
) -> tuple[dict[str, bool], list[str]]:
    """Validate a per-task suite row list against gen83_compare_and_promote.EXPECTED."""
    failures: list[str] = []
    expected = promote.EXPECTED[suite]
    id_key = "task_id" if suite in promote.PAIRED else "id"
    if not isinstance(rows, list):
        return {}, [f"{suite}: expected a list of task rows"]
    outcomes: dict[str, bool] = {}
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            failures.append(f"{suite}[{idx}]: row must be a JSON object")
            continue
        tid = row.get(id_key)
        passed = row.get("passed")
        if not isinstance(tid, str) or tid not in expected:
            failures.append(f"{suite}[{idx}]: unexpected or missing {id_key}={tid!r}")
            continue
        if tid in outcomes:
            failures.append(f"{suite}: duplicate task id {tid}")
            continue
        if type(passed) is not bool:
            failures.append(f"{suite}/{tid}: passed must be a boolean")
            continue
        if suite in promote.PAIRED:
            expected_verdict = "pass" if passed else "fail"
            if row.get("verdict") != expected_verdict:
                failures.append(f"{suite}/{tid}: verdict disagrees with passed={passed}")
                continue
        outcomes[tid] = passed
    missing = sorted(expected - outcomes.keys())
    if missing:
        failures.append(f"{suite}: missing {len(missing)} tasks (first: {missing[0]})")
    return outcomes, failures


def verify_16gb_mac_regression(
    *,
    weights_bytes: int,
    baked_gguf_sha256: str,
    context_tokens: int = g27.TARGET_CONTEXT_16GB,
    kv_dtype: str = "bf16",
    baseline_eval: dict[str, Any] | None = None,
    baked_eval: dict[str, Any] | None = None,
    mac_telemetry: dict[str, Any] | None = None,
    strict_zero_task_regression: bool = False,
) -> dict[str, Any]:
    """Fail-closed 16 GB Mac memory, telemetry, and zero-regression evaluation suite gate."""
    failures: list[str] = []
    w_bytes = _require_int(weights_bytes, "weights_bytes", min_value=1)
    _require_hex64(baked_gguf_sha256, "baked_gguf_sha256")
    ctx = _require_int(context_tokens, "context_tokens", min_value=g27.KV_BLOCK_TOKENS)

    if ctx < g27.MIN_CONTEXT_16GB:
        failures.append(f"context_tokens ({ctx}) below 16 GB minimum floor ({g27.MIN_CONTEXT_16GB})")

    kv_cache_bytes = g27.kv_bytes(ctx, kv_dtype)
    req_bytes = g27.required_bytes(w_bytes, kv_cache_bytes)
    unified_headroom = MAC_16GB_WIRED_BUDGET_BYTES - req_bytes
    unified_fits = unified_headroom >= 0
    if not unified_fits:
        failures.append(
            f"weights ({w_bytes} B) + KV ({kv_cache_bytes} B) require {req_bytes} B > 16 GB Mac wired budget {MAC_16GB_WIRED_BUDGET_BYTES} B"
        )

    # Cross-check against selfforge.memory_guard.PROFILE_16GB (10 GiB zero-swap RSS ceiling).
    kv_per_token = math.ceil(kv_cache_bytes / ctx)
    rss_fp = memory_guard.size_kv_rss(
        memory_guard.PROFILE_16GB,
        weights_bytes=w_bytes,
        kv_bytes_per_token=kv_per_token,
        requested_context=ctx,
    )
    if not rss_fp.fits:
        failures.append(f"16 GB zero-swap RSS guard refused model: {rss_fp.reason}")

    memory_report = {
        "weights_bytes": w_bytes,
        "kv_dtype": kv_dtype,
        "context_tokens": ctx,
        "kv_bytes": kv_cache_bytes,
        "workspace_bytes": g27.WORKSPACE_BYTES,
        "required_bytes": req_bytes,
        "unified_16gb": {
            "budget_bytes": MAC_16GB_WIRED_BUDGET_BYTES,
            "headroom_bytes": unified_headroom,
            "swap_bytes": 0,
            "fits": unified_fits,
            "max_context": g27.max_context_tokens(w_bytes, MAC_16GB_WIRED_BUDGET_BYTES, kv_dtype),
        },
        "rss_16gb_zero_swap": {
            "budget_bytes": rss_fp.budget_bytes,
            "required_bytes": rss_fp.required_bytes,
            "headroom_bytes": rss_fp.budget_bytes - rss_fp.required_bytes,
            "swap_bytes": 0,
            "fits": rss_fp.fits,
            "reason": rss_fp.reason,
        },
    }

    telemetry_report: dict[str, Any] | None = None
    if mac_telemetry is not None:
        if not isinstance(mac_telemetry, dict):
            failures.append("mac_telemetry must be a JSON object")
        else:
            t_sha = mac_telemetry.get("artifact_sha256")
            if t_sha != baked_gguf_sha256:
                failures.append(
                    f"mac_telemetry.artifact_sha256 ({t_sha}) does not match baked GGUF ({baked_gguf_sha256})"
                )
            if mac_telemetry.get("platform") != "Darwin" or mac_telemetry.get("arch") != "arm64":
                failures.append("mac_telemetry requires native Apple Silicon macOS (Darwin/arm64)")
            hw_model = mac_telemetry.get("hw_model")
            if not isinstance(hw_model, str) or not hw_model.startswith("Mac"):
                failures.append(f"mac_telemetry.hw_model must identify a Mac; got {hw_model!r}")
            try:
                ram = _require_int(mac_telemetry.get("total_ram_bytes"), "total_ram_bytes", min_value=1)
                if not (MAC_16GB_MIN_RAM_BYTES <= ram <= MAC_16GB_MAX_RAM_BYTES):
                    failures.append(
                        f"mac_telemetry.total_ram_bytes ({ram}) is not a 16 GB Mac tier host"
                    )
                t_ctx = _require_int(mac_telemetry.get("context_tokens"), "mac_telemetry.context_tokens", min_value=1)
                if t_ctx < g27.MIN_CONTEXT_16GB:
                    failures.append(f"mac_telemetry.context_tokens ({t_ctx}) below {g27.MIN_CONTEXT_16GB}")
                peak = _require_int(mac_telemetry.get("peak_rss_bytes"), "peak_rss_bytes", min_value=1)
                if peak > MAC_16GB_WIRED_BUDGET_BYTES:
                    failures.append(
                        f"mac_telemetry.peak_rss_bytes ({peak}) exceeds 16 GB wired budget ({MAC_16GB_WIRED_BUDGET_BYTES})"
                    )
                swap = _require_int(mac_telemetry.get("swap_growth_bytes"), "swap_growth_bytes", min_value=0)
                if swap > 0:
                    failures.append(f"mac_telemetry.swap_growth_bytes ({swap}) must be 0")
                oom = _require_int(mac_telemetry.get("oom_events"), "oom_events", min_value=0)
                if oom > 0:
                    failures.append(f"mac_telemetry.oom_events ({oom}) must be 0")
                crashes = _require_int(mac_telemetry.get("crashes"), "crashes", min_value=0)
                if crashes > 0:
                    failures.append(f"mac_telemetry.crashes ({crashes}) must be 0")
                tok_s = _require_finite(mac_telemetry.get("decode_tok_s"), "decode_tok_s")
                if tok_s <= 0.0:
                    failures.append(f"mac_telemetry.decode_tok_s ({tok_s}) must be positive")
                telemetry_report = {
                    "hw_model": hw_model,
                    "total_ram_bytes": ram,
                    "context_tokens": t_ctx,
                    "peak_rss_bytes": peak,
                    "swap_growth_bytes": swap,
                    "oom_events": oom,
                    "crashes": crashes,
                    "decode_tok_s": tok_s,
                }
            except GateError as exc:
                failures.append(str(exc))

    eval_report: dict[str, Any] | None = None
    if baked_eval is not None:
        eval_report = {}
        if not isinstance(baked_eval, dict):
            failures.append("baked_eval must be a JSON object")
        else:
            if baked_eval.get("artifact_sha256") != baked_gguf_sha256:
                failures.append(
                    f"baked_eval.artifact_sha256 ({baked_eval.get('artifact_sha256')}) does not match baked GGUF ({baked_gguf_sha256})"
                )
            if isinstance(baseline_eval, dict) and baseline_eval.get("artifact_sha256") == baked_gguf_sha256:
                failures.append("baseline_eval.artifact_sha256 must differ from baked_gguf_sha256")
            baked_suites = baked_eval.get("suites")
            base_suites = baseline_eval.get("suites") if isinstance(baseline_eval, dict) else {}
            if not isinstance(baked_suites, dict):
                failures.append("baked_eval.suites must be an object")
            else:
                # Mandatory zero-failure floors: General-5 = 5/5 and Coding Canary-50 = 50/50.
                for suite, floor in (
                    (promote.GENERAL, GENERAL_REQUIRED_PASSES),
                    (promote.CANARY, CANARY_REQUIRED_PASSES),
                ):
                    outcomes, s_fail = _validate_eval_suite(baked_suites.get(suite), suite)
                    failures.extend(s_fail)
                    passed = sum(outcomes.values())
                    total = len(promote.EXPECTED[suite])
                    if not s_fail and passed < floor:
                        failures.append(f"{suite}: {passed}/{total} below zero-regression floor {floor}/{total}")
                    entry: dict[str, Any] = {"passed": passed, "total": total, "failures": total - passed}
                    if isinstance(base_suites, dict) and suite in base_suites:
                        b_out, b_fail = _validate_eval_suite(base_suites[suite], suite)
                        failures.extend(b_fail)
                        if not b_fail and not s_fail:
                            b_win = sum(1 for t in outcomes if outcomes[t] and not b_out[t])
                            c_reg = sum(1 for t in outcomes if not outcomes[t] and b_out[t])
                            entry.update({"baseline_passed": sum(b_out.values()), "delta": passed - sum(b_out.values()), "b": b_win, "c": c_reg})
                            if c_reg > 0:
                                failures.append(f"{suite}: {c_reg} task regressions vs baseline")
                    eval_report[suite] = entry

                # Optional paired OptBench suites: zero net regression (and McNemar reporting).
                for suite in promote.PAIRED:
                    if suite not in baked_suites:
                        continue
                    outcomes, s_fail = _validate_eval_suite(baked_suites[suite], suite)
                    failures.extend(s_fail)
                    passed = sum(outcomes.values())
                    total = len(promote.EXPECTED[suite])
                    entry = {"passed": passed, "total": total}
                    if isinstance(base_suites, dict) and suite in base_suites:
                        b_out, b_fail = _validate_eval_suite(base_suites[suite], suite)
                        failures.extend(b_fail)
                        if not b_fail and not s_fail:
                            b_passed = sum(b_out.values())
                            b_win = sum(1 for t in outcomes if outcomes[t] and not b_out[t])
                            c_reg = sum(1 for t in outcomes if not outcomes[t] and b_out[t])
                            p_val = winners_curse.mcnemar_exact_two_sided(b_win, c_reg)
                            entry.update({
                                "baseline_passed": b_passed,
                                "delta": passed - b_passed,
                                "b": b_win,
                                "c": c_reg,
                                "mcnemar_p": p_val,
                            })
                            if passed < b_passed:
                                failures.append(
                                    f"{suite}: net regression ({passed}/{total} < baseline {b_passed}/{total})"
                                )
                            if strict_zero_task_regression and c_reg > 0:
                                failures.append(f"{suite}: {c_reg} strict task regressions vs baseline")
                    eval_report[suite] = entry

    return {
        "verdict": "PASS" if not failures else "FAIL",
        "failures": failures,
        "baked_gguf_sha256": baked_gguf_sha256,
        "memory": memory_report,
        "mac_telemetry": telemetry_report,
        "eval": eval_report,
    }


def _write_gemma4_12b_fixture(
    work_dir: Path,
    *,
    layers: tuple[int, ...] = GEMMA4_12B_FULL_ATTN_LAYERS,
    rows: int = 16,
    rank: int = 6,
    alpha: float = 12.0,
    include_k_proj: bool = False,
) -> tuple[Path, Path]:
    """Build a deterministic Gemma-4 12B full-attention-layer Q4_K/Q3_K + r=6 LoRA GGUF pair."""
    base_path = work_dir / "gemma4_12b_base.gguf"
    adapter_path = work_dir / "gemma4_12b_qo_r6_lora.gguf"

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
    base_tensors: list[tuple[str, np.ndarray, gguf.GGMLQuantizationType | None]] = []
    adapter_tensors: list[tuple[str, np.ndarray, gguf.GGMLQuantizationType | None]] = []

    for idx, layer in enumerate(layers):
        q_name = f"blk.{layer}.attn_q.weight"
        k_name = f"blk.{layer}.attn_k.weight"
        o_name = f"blk.{layer}.attn_output.weight"
        mlp_name = f"blk.{layer}.ffn_gate.weight"
        o_raw, o_type = (
            (raw_q3, gguf.GGMLQuantizationType.Q3_K)
            if idx % 2 == 1
            else (raw_q4, gguf.GGMLQuantizationType.Q4_K)
        )
        base_tensors.extend([
            (q_name, raw_q4, gguf.GGMLQuantizationType.Q4_K),
            (k_name, raw_q4, gguf.GGMLQuantizationType.Q4_K),
            (o_name, o_raw, o_type),
            (mlp_name, raw_q4, gguf.GGMLQuantizationType.Q4_K),
        ])
        targets = [q_name, o_name] + ([k_name] if include_k_proj else [])
        for name in targets:
            a = (rng.standard_normal((rank, 256)) / np.sqrt(256 * rank)).astype(np.float32)
            b = (rng.standard_normal((rows, rank)) * (0.015 / np.sqrt(rows))).astype(np.float32)
            adapter_tensors.append((f"{name}.lora_a", a, None))
            adapter_tensors.append((f"{name}.lora_b", b, None))

    bw = gguf.GGUFWriter(base_path, "gemma4")
    for name, data, qtype in base_tensors:
        bw.add_tensor(name, data, raw_dtype=qtype)
    bw.write_header_to_file()
    bw.write_kv_data_to_file()
    bw.write_tensors_to_file()
    bw.close()

    aw = gguf.GGUFWriter(adapter_path, "gemma4")
    aw.add_type("adapter")
    aw.add_string("adapter.type", "lora")
    aw.add_float32("adapter.lora.alpha", alpha)
    for name, data, qtype in adapter_tensors:
        aw.add_tensor(name, data, raw_dtype=qtype)
    aw.write_header_to_file()
    aw.write_kv_data_to_file()
    aw.write_tensors_to_file()
    aw.close()

    return base_path, adapter_path


def build_committed_receipt(
    smoke_receipt: Path = DEFAULT_SMOKE_RECEIPT,
    g27_receipt: Path = DEFAULT_G27_RECEIPT,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Build the deterministic G44 1-ULP bilateral GGUF + 16 GB Mac regression gate receipt."""
    smoke = json.loads(smoke_receipt.read_text(encoding="utf-8"))
    g27_data = json.loads(g27_receipt.read_text(encoding="utf-8"))
    if g27.verify_receipt(g27_receipt, smoke_receipt):
        raise GateError("upstream G27 16 GB quant profile receipt failed verification")

    gguf_file = smoke["quants"]["gguf"]["files"][0]
    measured_12b_bytes = _require_int(gguf_file["bytes"], "measured_12b_bytes", min_value=1)
    measured_12b_sha256 = _require_hex64(gguf_file["sha256"], "measured_12b_sha256")

    with tempfile.TemporaryDirectory(prefix="g44-bilateral-") as tmp:
        work = Path(tmp)
        base, adapter = _write_gemma4_12b_fixture(work)
        baked = work / "gemma4_12b_baked_1ulp.gguf"
        bake_result = bake_bilateral_gguf(base, adapter, baked, seed=seed, allow_k_proj=False)
        checksum = bake_result["checksum"]

        # Compact per-tensor summary (preserve full cryptographic provenance without bloated floats).
        compact_tensors = {}
        for name, info in sorted(checksum["tensors"].items()):
            joint = (info.get("bilateral") or {}).get("joint") or {}
            compact_tensors[name] = {
                "qtype": info["qtype"],
                "shape": info["shape"],
                "base_sha256": info["base_sha256"],
                "baked_sha256": info["baked_sha256"],
                "headers_sha256": info["headers_sha256"],
                "headers_exact": info["headers_exact"],
                "max_abs_ulp": info["max_abs_ulp"],
                "n_codes_total": info["n_codes_total"],
                "n_codes_moved": info["n_codes_moved"],
                "n_codes_pos1": info["n_codes_pos1"],
                "n_codes_neg1": info["n_codes_neg1"],
                "directional_sign_exact": info["directional_sign_exact"],
                "deterministic_rebuild_exact": info["deterministic_rebuild_exact"],
                "joint_cosine": round(float(joint["cosine"]), 6) if joint.get("cosine") is not None else None,
                "joint_l2_ratio": round(float(joint["l2_ratio"]), 6) if joint.get("l2_ratio") is not None else None,
            }

        reg = verify_16gb_mac_regression(
            weights_bytes=measured_12b_bytes,
            baked_gguf_sha256=checksum["baked_gguf_sha256"],
            context_tokens=g27.TARGET_CONTEXT_16GB,
        )

    failures = list(checksum["failures"]) + list(reg["failures"])
    return {
        "schema": RECEIPT_SCHEMA,
        "goal": "G44",
        "family": "12B-Dense",
        "generation": "8.3",
        "verdict": "PASS" if not failures else "FAIL",
        "failures": failures,
        "provenance": {
            "smoke_receipt_path": "data/receipts/gen83_12b_dense_quant_smoke.json",
            "smoke_receipt_sha256": _sha256_file(smoke_receipt),
            "g27_profile_receipt_path": "data/receipts/g27_12b_quant_profile_16gb.json",
            "g27_profile_receipt_sha256": _sha256_file(g27_receipt),
            "base_model": smoke["base_model"],
            "measured_12b_q4_k_m_bytes": measured_12b_bytes,
            "measured_12b_q4_k_m_sha256": measured_12b_sha256,
            "g27_verdict": g27_data["verdict"],
        },
        "mri_scope": {
            "lora_rank": 6,
            "lora_alpha": 12.0,
            "full_attention_layers": list(GEMMA4_12B_FULL_ATTN_LAYERS),
            "target_projections": ["attn_q", "attn_output"],
            "k_proj_dropped": True,
            "n_target_tensors": len(GEMMA4_12B_FULL_ATTN_LAYERS) * 2,
        },
        "checksum": {
            "schema": checksum["schema"],
            "verdict": checksum["verdict"],
            "seed": checksum["seed"],
            "base_gguf_sha256": checksum["base_gguf_sha256"],
            "baked_gguf_sha256": checksum["baked_gguf_sha256"],
            "adapter_gguf_sha256": checksum["adapter_gguf_sha256"],
            "bilateral_checksum_sha256": checksum["bilateral_checksum_sha256"],
            "byte_size": checksum["byte_size"],
            "decode_overhead_pct": checksum["decode_overhead_pct"],
            "k_proj_excluded": checksum["k_proj_excluded"],
            "n_tensors_total": checksum["n_tensors_total"],
            "n_tensors_baked": checksum["n_tensors_baked"],
            "max_abs_ulp": checksum["max_abs_ulp"],
            "frozen_headers_exact": checksum["frozen_headers_exact"],
            "non_target_bytes_exact": checksum["non_target_bytes_exact"],
            "directional_sign_exact": checksum["directional_sign_exact"],
            "deterministic_rebuild_exact": checksum["deterministic_rebuild_exact"],
            "tensors": compact_tensors,
        },
        "regression_16gb_mac": {
            "verdict": reg["verdict"],
            "memory": reg["memory"],
            "required_eval_floors": {
                "general_5": GENERAL_REQUIRED_PASSES,
                "coding_canary_50": CANARY_REQUIRED_PASSES,
                "optbench_net_regression_allowed": 0,
                "swap_growth_bytes_allowed": 0,
                "oom_events_allowed": 0,
                "crashes_allowed": 0,
            },
        },
        "scope": {
            "deterministic_gemma4_fixture_1ulp_verified": True,
            "measured_12b_q4_k_m_size_bound": True,
            "physical_16gb_mac_live_eval_recorded": False,
            "note": (
                "Verifies the 16-target Gemma-4 12B full-attention q/o r=6 1-ULP bilateral GGUF "
                "codec, checksum, and 16 GB Mac zero-swap memory bounds deterministically offline; "
                "attach --mac-telemetry and --baked-eval on a physical 16 GB Mac to record live hardware eval."
            ),
        },
    }


def verify_committed_receipt(
    receipt_path: Path = DEFAULT_RECEIPT_PATH,
    smoke_receipt: Path = DEFAULT_SMOKE_RECEIPT,
    g27_receipt: Path = DEFAULT_G27_RECEIPT,
) -> list[str]:
    """Recompute the committed G44 receipt and fail closed on any drift or privacy leak."""
    problems: list[str] = []
    if not receipt_path.is_file():
        return [f"missing receipt: {receipt_path}"]
    raw = receipt_path.read_text(encoding="utf-8")
    for pat in g27._PRIVACY_PATTERNS:
        if pat.search(raw):
            problems.append(f"private path or LAN IP matched pattern {pat.pattern}")
    try:
        committed = promote._object(raw)
    except ValueError as exc:
        return [f"malformed JSON receipt: {exc}"]
    expected = build_committed_receipt(smoke_receipt, g27_receipt)
    if committed != expected:
        problems.append("committed G44 receipt does not match deterministic recomputation")
    if committed.get("verdict") != "PASS":
        problems.append(f"committed G44 receipt verdict is {committed.get('verdict')!r}, expected 'PASS'")
    if committed.get("failures"):
        problems.append(f"committed G44 receipt contains failures: {committed['failures']}")
    return problems


def run_negative_controls() -> dict[str, Any]:
    """Verify every planted 1-ULP, header, k_proj, memory, telemetry, and eval fault fails closed."""
    results: list[dict[str, Any]] = []

    def record(name: str, caught: bool, detail: str) -> None:
        results.append({"control": name, "caught": bool(caught), "detail": detail})

    with tempfile.TemporaryDirectory(prefix="g44-negctl-") as tmp:
        work = Path(tmp)
        base, adapter = _write_gemma4_12b_fixture(work, layers=(5, 11))
        baked = work / "baked.gguf"
        baked_res = bake_bilateral_gguf(base, adapter, baked, seed=42)
        digest = baked_res["checksum"]["baked_gguf_sha256"]
        reader = gguf.GGUFReader(baked)
        tensors = {t.name: t for t in reader.tensors}

        # 1. 2-ULP code jump
        p1 = work / "two_ulp.gguf"
        buf = bytearray(baked.read_bytes())
        t_q = tensors["blk.5.attn_q.weight"]
        buf[t_q.data_offset + 16] = (buf[t_q.data_offset + 16] & 0xF0) | 0x09
        p1.write_bytes(bytes(buf))
        r1 = verify_bilateral_1ulp(base, p1, adapter=adapter, seed=42)
        record("two_ulp_code_jump", r1["verdict"] == "FAIL" and r1["max_abs_ulp"] >= 2, str(r1["failures"]))

        # 2. Q4_K frozen header bit flip
        p2 = work / "q4_hdr_flip.gguf"
        buf = bytearray(baked.read_bytes())
        buf[t_q.data_offset + 4] ^= 0x01
        p2.write_bytes(bytes(buf))
        r2 = verify_bilateral_1ulp(base, p2, adapter=adapter, seed=42)
        record("q4k_frozen_header_flip", r2["verdict"] == "FAIL" and not r2["frozen_headers_exact"], str(r2["failures"]))

        # 3. Q3_K frozen scale header bit flip
        p3 = work / "q3_hdr_flip.gguf"
        buf = bytearray(baked.read_bytes())
        t_o3 = tensors["blk.11.attn_output.weight"]
        buf[t_o3.data_offset + 96] ^= 0x01
        p3.write_bytes(bytes(buf))
        r3 = verify_bilateral_1ulp(base, p3, adapter=adapter, seed=42)
        record("q3k_frozen_header_flip", r3["verdict"] == "FAIL" and not r3["frozen_headers_exact"], str(r3["failures"]))

        # 4. Untouched k_proj byte drift
        p4 = work / "kproj_drift.gguf"
        buf = bytearray(baked.read_bytes())
        t_k = tensors["blk.5.attn_k.weight"]
        buf[t_k.data_offset + 16] ^= 0x01
        p4.write_bytes(bytes(buf))
        r4 = verify_bilateral_1ulp(base, p4, adapter=adapter, seed=42)
        record("non_target_kproj_drift", r4["verdict"] == "FAIL" and not r4["non_target_bytes_exact"], str(r4["failures"]))

        # 5. Adapter containing k_proj refused by default
        ksub = work / "ksub"
        ksub.mkdir()
        base_k, adapter_k = _write_gemma4_12b_fixture(ksub, layers=(5,), include_k_proj=True)
        k_caught = False
        k_detail = ""
        try:
            bake_bilateral_gguf(base_k, adapter_k, work / "k_out.gguf", seed=42)
        except GateError as exc:
            k_caught = "k_proj" in str(exc)
            k_detail = str(exc)
        record("adapter_contains_kproj", k_caught, k_detail)

        # 6. Wrong-sign 1-ULP code flip
        base_bytes = base.read_bytes()
        b_slice = base_bytes[t_q.data_offset : t_q.data_offset + t_q.n_bytes]
        k_slice = baked.read_bytes()[t_q.data_offset : t_q.data_offset + t_q.n_bytes]
        _, bc, _, _ = frozen_lora.CODECS["Q4_K"][0](b_slice)
        kh, kc, _, _ = frozen_lora.CODECS["Q4_K"][0](k_slice)
        diff = kc.astype(np.int16) - bc.astype(np.int16)
        idx = tuple(int(x[0]) for x in np.where(diff != 0))
        bad_kc = kc.copy()
        bad_kc[idx] = np.uint8(int(bc[idx]) - int(diff[idx]))
        buf = bytearray(baked.read_bytes())
        buf[t_q.data_offset : t_q.data_offset + t_q.n_bytes] = frozen_lora.CODECS["Q4_K"][1](kh, bad_kc)
        p6 = work / "wrong_sign.gguf"
        p6.write_bytes(bytes(buf))
        r6 = verify_bilateral_1ulp(base, p6, adapter=adapter, seed=None)
        record("wrong_sign_1ulp_flip", r6["verdict"] == "FAIL" and r6["directional_sign_exact"] is False, str(r6["failures"]))

        # 7. Seed / checksum mismatch
        r7 = verify_bilateral_1ulp(base, baked, adapter=adapter, seed=43)
        record("seed_rebuild_mismatch", r7["verdict"] == "FAIL" and r7["deterministic_rebuild_exact"] is False, str(r7["failures"]))

        # 8. 16 GB Mac over-budget quant (Q8_0 ~12.7 GB)
        r8 = verify_16gb_mac_regression(weights_bytes=12_707_260_623, baked_gguf_sha256=digest)
        record("over_budget_16gb_weights", r8["verdict"] == "FAIL", str(r8["failures"]))

        # 9. 16 GB Mac non-zero swap growth
        clean_tel = {
            "artifact_sha256": digest,
            "platform": "Darwin",
            "arch": "arm64",
            "hw_model": "Mac15,12",
            "total_ram_bytes": 16 * GIB,
            "context_tokens": 16384,
            "peak_rss_bytes": 8_900_000_000,
            "swap_growth_bytes": 4096,
            "oom_events": 0,
            "crashes": 0,
            "decode_tok_s": 18.0,
        }
        r9 = verify_16gb_mac_regression(
            weights_bytes=7_381_391_200, baked_gguf_sha256=digest, mac_telemetry=clean_tel,
        )
        record("mac_16gb_swap_growth", r9["verdict"] == "FAIL", str(r9["failures"]))

        # 10. 64 GB Mac spoofing 16 GB Mac tier
        spoof_tel = dict(clean_tel, swap_growth_bytes=0, total_ram_bytes=64 * GIB)
        r10 = verify_16gb_mac_regression(
            weights_bytes=7_381_391_200, baked_gguf_sha256=digest, mac_telemetry=spoof_tel,
        )
        record("mac_64gb_tier_spoof", r10["verdict"] == "FAIL", str(r10["failures"]))

        # 11. Canary-50 regression (49/50)
        good_gen = [{"id": tid, "passed": True} for tid in sorted(promote.EXPECTED[promote.GENERAL])]
        bad_can = [
            {"id": tid, "passed": tid != "canary-50"}
            for tid in sorted(promote.EXPECTED[promote.CANARY])
        ]
        r11 = verify_16gb_mac_regression(
            weights_bytes=7_381_391_200,
            baked_gguf_sha256=digest,
            baked_eval={"artifact_sha256": digest, "suites": {promote.GENERAL: good_gen, promote.CANARY: bad_can}},
        )
        record("canary_49_of_50_regression", r11["verdict"] == "FAIL", str(r11["failures"]))

        # 12. Paired OptBench regression
        base_v4 = [{"task_id": t, "passed": True, "verdict": "pass"} for t in sorted(promote.EXPECTED[promote.V4])]
        reg_v4 = [
            {"task_id": t, "passed": t != "opt-001", "verdict": "fail" if t == "opt-001" else "pass"}
            for t in sorted(promote.EXPECTED[promote.V4])
        ]
        good_can = [{"id": tid, "passed": True} for tid in sorted(promote.EXPECTED[promote.CANARY])]
        r12 = verify_16gb_mac_regression(
            weights_bytes=7_381_391_200,
            baked_gguf_sha256=digest,
            baseline_eval={"artifact_sha256": "b" * 64, "suites": {promote.GENERAL: good_gen, promote.CANARY: good_can, promote.V4: base_v4}},
            baked_eval={"artifact_sha256": digest, "suites": {promote.GENERAL: good_gen, promote.CANARY: good_can, promote.V4: reg_v4}},
        )
        record("optbench_paired_regression", r12["verdict"] == "FAIL", str(r12["failures"]))

    passed = sum(1 for r in results if r["caught"])
    return {
        "verdict": "PASS" if passed == len(results) else "FAIL",
        "controls_passed": passed,
        "controls_total": len(results),
        "controls": results,
    }


def _load_optional_json(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    return promote._object(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_bake = sub.add_parser("bake", help="build and verify a 1-ULP bilateral baked GGUF")
    p_bake.add_argument("base", type=Path)
    p_bake.add_argument("adapter", type=Path)
    p_bake.add_argument("--out", required=True, type=Path)
    p_bake.add_argument("--seed", type=int, default=42)
    p_bake.add_argument("--allow-k-proj", action="store_true")
    p_bake.add_argument("--receipt-out", type=Path, default=None)

    p_ver = sub.add_parser("verify-checksum", help="verify 1-ULP bilateral checksum of a baked GGUF")
    p_ver.add_argument("base", type=Path)
    p_ver.add_argument("baked", type=Path)
    p_ver.add_argument("--adapter", type=Path, default=None)
    p_ver.add_argument("--seed", type=int, default=None)
    p_ver.add_argument("--allow-k-proj", action="store_true")
    p_ver.add_argument("--expected-checksum", default=None)

    p_reg = sub.add_parser("check-16gb-regression", help="run the 16 GB Mac zero-regression gate")
    p_reg.add_argument("--weights-bytes", required=True, type=int)
    p_reg.add_argument("--baked-sha256", required=True)
    p_reg.add_argument("--context-tokens", type=int, default=g27.TARGET_CONTEXT_16GB)
    p_reg.add_argument("--kv-dtype", choices=("bf16", "q8_0"), default="bf16")
    p_reg.add_argument("--baseline-eval", type=Path, default=None)
    p_reg.add_argument("--baked-eval", type=Path, default=None)
    p_reg.add_argument("--mac-telemetry", type=Path, default=None)
    p_reg.add_argument("--strict-zero-task-regression", action="store_true")

    p_build = sub.add_parser("build-receipt", help="build the deterministic committed G44 receipt")
    p_build.add_argument("--out", type=Path, default=DEFAULT_RECEIPT_PATH)

    p_vrec = sub.add_parser("verify-receipt", help="verify the committed G44 receipt against fresh recomputation")
    p_vrec.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT_PATH)

    p_self = sub.add_parser("self-check", help="run end-to-end deterministic G44 1-ULP + 16 GB gate check")
    p_self.add_argument("--out", type=Path, default=None)

    sub.add_parser("negative-control", help="prove all 12 planted fault classes fail closed")

    args = parser.parse_args(argv)
    try:
        if args.command == "bake":
            res = bake_bilateral_gguf(
                args.base, args.adapter, args.out, seed=args.seed, allow_k_proj=args.allow_k_proj,
            )
            text = json.dumps(res, indent=2, allow_nan=False) + "\n"
            if args.receipt_out is not None:
                args.receipt_out.parent.mkdir(parents=True, exist_ok=True)
                args.receipt_out.write_text(text, encoding="utf-8")
            print(text, end="")
            return 0 if res["verdict"] == "PASS" else 1

        if args.command == "verify-checksum":
            res = verify_bilateral_1ulp(
                args.base,
                args.baked,
                adapter=args.adapter,
                seed=args.seed,
                allow_k_proj=args.allow_k_proj,
                expected_checksum_sha256=args.expected_checksum,
            )
            print(json.dumps(res, indent=2, allow_nan=False))
            return 0 if res["verdict"] == "PASS" else 1

        if args.command == "check-16gb-regression":
            res = verify_16gb_mac_regression(
                weights_bytes=args.weights_bytes,
                baked_gguf_sha256=args.baked_sha256,
                context_tokens=args.context_tokens,
                kv_dtype=args.kv_dtype,
                baseline_eval=_load_optional_json(args.baseline_eval),
                baked_eval=_load_optional_json(args.baked_eval),
                mac_telemetry=_load_optional_json(args.mac_telemetry),
                strict_zero_task_regression=args.strict_zero_task_regression,
            )
            print(json.dumps(res, indent=2, allow_nan=False))
            return 0 if res["verdict"] == "PASS" else 1

        if args.command == "build-receipt":
            res = build_committed_receipt()
            text = json.dumps(res, indent=2, allow_nan=False) + "\n"
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
            print(f"Wrote {args.out} (verdict={res['verdict']}, checksum={res['checksum']['bilateral_checksum_sha256'][:16]}...)")
            return 0 if res["verdict"] == "PASS" else 1

        if args.command == "verify-receipt":
            problems = verify_committed_receipt(args.receipt)
            if problems:
                for p in problems:
                    print(f"FAIL: {p}", file=sys.stderr)
                return 1
            print(f"PASS: {args.receipt} verified")
            return 0

        if args.command == "self-check":
            res = build_committed_receipt()
            text = json.dumps(res, indent=2, allow_nan=False) + "\n"
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(text, encoding="utf-8")
            print(text, end="")
            return 0 if res["verdict"] == "PASS" else 1

        if args.command == "negative-control":
            res = run_negative_controls()
            print(json.dumps(res, indent=2, allow_nan=False))
            return 0 if res["verdict"] == "PASS" else 1
    except (GateError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
