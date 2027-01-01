#!/usr/bin/env python3
"""G27 compact 12B quant profile receipt for 16 GB machines.

Builds and verifies ``data/receipts/g27_12b_quant_profile_16gb.json`` from the
committed Mac Studio Gen-8.3 12B-Dense quant smoke receipt
(``data/receipts/gen83_12b_dense_quant_smoke.json``) and the pinned
``google/gemma-4-12B-it`` text architecture constants.

    python3 scripts/g27_12b_quant_profile_16gb.py build \
        --out data/receipts/g27_12b_quant_profile_16gb.json
    python3 scripts/g27_12b_quant_profile_16gb.py verify \
        --receipt data/receipts/g27_12b_quant_profile_16gb.json

Zero network, zero model downloads, stdlib only. Exit 0 on pass, 1 on a receipt
mismatch or failed invariant, 2 on invalid arguments or malformed input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_RECEIPT = REPO_ROOT / "data" / "receipts" / "gen83_12b_dense_quant_smoke.json"
DEFAULT_OUTPUT_RECEIPT = REPO_ROOT / "data" / "receipts" / "g27_12b_quant_profile_16gb.json"

RECEIPT_SCHEMA = "selfforge-g27-12b-quant-profile-16gb/1"
SOURCE_SCHEMA = "selfforge-gen83-12b-dense-quant-smoke/1"

PINNED_BASE_REPO = "google/gemma-4-12B-it"
PINNED_BASE_REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"
PINNED_BASE_CONFIG_SHA256 = "478c46e8d2c52d5c2d85bf67e3b3e8c90e7c9d91086cee27e3c267907e936bd9"
# Exact model.safetensors byte count at the pinned HF revision (BF16, 2 bytes/param).
PINNED_BF16_WEIGHT_BYTES = 23_919_549_408

# Pinned google/gemma-4-12B-it text_config geometry (config_sha256 478c46e8...).
SLIDING_LAYERS = 40
SLIDING_KV_HEADS = 8
SLIDING_HEAD_DIM = 256
SLIDING_WINDOW = 1024
FULL_LAYERS = 8
FULL_KV_HEADS = 1
FULL_HEAD_DIM = 512
TOTAL_LAYERS = SLIDING_LAYERS + FULL_LAYERS
MAX_POSITION_EMBEDDINGS = 262_144
KV_BLOCK_TOKENS = 256

MIB = 1024**2
GIB = 1024**3
WORKSPACE_BYTES = 256 * MIB
TOTAL_16GB_BYTES = 16 * GIB
UNIFIED_16GB_BUDGET_BYTES = 12 * GIB  # 0.75 * 16 GiB (macOS wired/GPU ceiling)
RAM_16GB_AVAILABLE_BYTES = 12 * GIB
DESKTOP_RESERVE_BYTES = 2 * GIB
RAM_16GB_RSS_BUDGET_BYTES = min(
    TOTAL_16GB_BYTES * 3 // 4,
    RAM_16GB_AVAILABLE_BYTES - DESKTOP_RESERVE_BYTES,
)  # 10 GiB swap-free host RSS budget (matches G27 PROFILE_16GB)
DISCRETE_6GB_VRAM_BYTES = 6 * GIB
DISCRETE_6GB_USABLE_VRAM_BYTES = DISCRETE_6GB_VRAM_BYTES * 9 // 10  # 10% display/driver reserve

TARGET_CONTEXT_16GB = 16_384
MIN_CONTEXT_16GB = 8_192

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_PRIVACY_PATTERNS = (
    re.compile(r"/Users/"),
    re.compile(r"/home/"),
    re.compile(r"\b192\.168\."),
    re.compile(r"\b10\.\d+\.\d+\.\d+"),
    re.compile(r"\b100\.\d+\.\d+\.\d+"),
)


def _require_pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer; got {value!r}")
    return value


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kv_bytes(context_tokens: int, kv_dtype: str = "bf16") -> int:
    """Conservative K+V cache bytes for google/gemma-4-12B-it text_config.

    Counts K and V as two separate tensors even though attention_k_eq_v=true,
    so the receipt never relies on unmeasured backend K=V deduplication.
    """
    ctx = _require_pos_int(context_tokens, "context_tokens")
    if ctx > MAX_POSITION_EMBEDDINGS:
        raise ValueError(f"context_tokens {ctx} exceeds max_position_embeddings {MAX_POSITION_EMBEDDINGS}")
    if ctx % KV_BLOCK_TOKENS != 0:
        raise ValueError(f"context_tokens {ctx} must be a multiple of {KV_BLOCK_TOKENS}")
    sliding_tokens = min(ctx, SLIDING_WINDOW)
    if kv_dtype == "bf16":
        sliding_per_tok = SLIDING_LAYERS * SLIDING_KV_HEADS * SLIDING_HEAD_DIM * 2 * 2
        full_per_tok = FULL_LAYERS * FULL_KV_HEADS * FULL_HEAD_DIM * 2 * 2
    elif kv_dtype == "q8_0":
        # Q8_0 stores 34 bytes (32 int8 values + 2-byte fp16 scale) per 32-element block.
        sliding_per_tok = SLIDING_LAYERS * SLIDING_KV_HEADS * (SLIDING_HEAD_DIM // 32) * 34 * 2
        full_per_tok = FULL_LAYERS * FULL_KV_HEADS * (FULL_HEAD_DIM // 32) * 34 * 2
    else:
        raise ValueError(f"unsupported kv_dtype: {kv_dtype!r}")
    return sliding_tokens * sliding_per_tok + ctx * full_per_tok


def required_bytes(weights_bytes: int, kv: int) -> int:
    """Retain the 20% headroom floor, including KV cache and runtime workspace."""
    w = _require_pos_int(weights_bytes, "weights_bytes")
    if isinstance(kv, bool) or not isinstance(kv, int) or kv < 0:
        raise ValueError(f"kv must be a non-negative integer; got {kv!r}")
    return max((w * 6 + 4) // 5, w + WORKSPACE_BYTES + kv)


def max_context_tokens(weights_bytes: int, budget_bytes: int, kv_dtype: str = "bf16") -> int:
    """Largest 256-token-aligned context that fits inside budget_bytes."""
    w = _require_pos_int(weights_bytes, "weights_bytes")
    b = _require_pos_int(budget_bytes, "budget_bytes")
    if required_bytes(w, kv_bytes(KV_BLOCK_TOKENS, kv_dtype)) > b:
        return 0
    lo = 1
    hi = MAX_POSITION_EMBEDDINGS // KV_BLOCK_TOKENS
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if required_bytes(w, kv_bytes(mid * KV_BLOCK_TOKENS, kv_dtype)) <= b:
            lo = mid
        else:
            hi = mid - 1
    return lo * KV_BLOCK_TOKENS


def _fit_record(weights_bytes: int, budget_bytes: int, context_tokens: int) -> dict[str, Any]:
    kv_bf16 = kv_bytes(context_tokens, "bf16")
    kv_q8 = kv_bytes(context_tokens, "q8_0")
    req = required_bytes(weights_bytes, kv_bf16)
    headroom = budget_bytes - req
    return {
        "weights_bytes": weights_bytes,
        "kv_dtype": "bf16",
        "context_tokens": context_tokens,
        "kv_bytes": kv_bf16,
        "kv_q8_0_bytes": kv_q8,
        "workspace_bytes": WORKSPACE_BYTES,
        "required_bytes": req,
        "budget_bytes": budget_bytes,
        "headroom_bytes": headroom,
        "swap_bytes": 0,
        "fits": headroom >= 0,
        "max_context_bf16": max_context_tokens(weights_bytes, budget_bytes, "bf16"),
        "max_context_q8_0": max_context_tokens(weights_bytes, budget_bytes, "q8_0"),
    }


def _validate_source_quant(backend: str, raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"source receipt quants.{backend} must be an object")
    if raw.get("build_exit_code") != 0 or isinstance(raw.get("build_exit_code"), bool):
        raise ValueError(f"source receipt quants.{backend}.build_exit_code must be 0")
    inf = raw.get("inference")
    if not isinstance(inf, dict):
        raise ValueError(f"source receipt quants.{backend}.inference must be an object")
    crashes = inf.get("crashes")
    if isinstance(crashes, bool) or crashes != 0:
        raise ValueError(f"source receipt quants.{backend}.inference.crashes must be 0")
    tokens = _require_pos_int(inf.get("completion_tokens"), f"quants.{backend}.inference.completion_tokens")
    files = raw.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError(f"source receipt quants.{backend}.files must be a non-empty list")
    weights_total = 0
    bundle_total = 0
    manifest_lines = []
    for entry in files:
        if not isinstance(entry, dict):
            raise ValueError(f"source receipt quants.{backend}.files item must be an object")
        rel = entry.get("path")
        digest = entry.get("sha256")
        nbytes = _require_pos_int(entry.get("bytes"), f"quants.{backend}.files[].bytes")
        if not isinstance(rel, str) or not rel or rel.startswith("/") or ".." in Path(rel).parts:
            raise ValueError(f"invalid relative artifact path: {rel!r}")
        if not isinstance(digest, str) or not _HEX64_RE.match(digest):
            raise ValueError(f"invalid sha256 for {rel!r}: {digest!r}")
        bundle_total += nbytes
        if rel.endswith((".safetensors", ".gguf")):
            weights_total += nbytes
        manifest_lines.append(f"{digest}  {nbytes}  {rel}")
    if weights_total <= 0:
        raise ValueError(f"source receipt quants.{backend} has no weight files")
    manifest_sha256 = hashlib.sha256(("\n".join(sorted(manifest_lines)) + "\n").encode("utf-8")).hexdigest()
    return {
        "backend": backend,
        "recipe": str(raw.get("recipe") or ""),
        "weights_bytes": weights_total,
        "bundle_bytes": bundle_total,
        "file_count": len(files),
        "manifest_sha256": manifest_sha256,
        "smoke_crashes": 0,
        "smoke_completion_tokens": tokens,
        "smoke_machine": str(inf.get("machine") or ""),
        "smoke_device": str(inf.get("device") or ""),
    }


def _relative_repo_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def build_receipt(source_receipt: Path = DEFAULT_SOURCE_RECEIPT) -> dict[str, Any]:
    """Deterministically derive the G27 16 GB quant profile receipt from the committed smoke receipt."""
    src_data = json.loads(source_receipt.read_text(encoding="utf-8"))
    if not isinstance(src_data, dict):
        raise ValueError("source receipt must be a JSON object")
    if src_data.get("schema") != SOURCE_SCHEMA:
        raise ValueError(f"expected source schema {SOURCE_SCHEMA!r}, got {src_data.get('schema')!r}")
    base = src_data.get("base_model")
    if not isinstance(base, dict):
        raise ValueError("source receipt missing base_model")
    if (
        base.get("repo") != PINNED_BASE_REPO
        or base.get("revision") != PINNED_BASE_REVISION
        or base.get("config_sha256") != PINNED_BASE_CONFIG_SHA256
    ):
        raise ValueError("source receipt base_model does not match pinned google/gemma-4-12B-it revision")

    quants_raw = src_data.get("quants")
    if not isinstance(quants_raw, dict):
        raise ValueError("source receipt missing quants")
    mlx = _validate_source_quant("mlx", quants_raw.get("mlx"))
    gguf = _validate_source_quant("gguf", quants_raw.get("gguf"))

    unified_mlx = _fit_record(mlx["weights_bytes"], UNIFIED_16GB_BUDGET_BYTES, TARGET_CONTEXT_16GB)
    unified_gguf = _fit_record(gguf["weights_bytes"], UNIFIED_16GB_BUDGET_BYTES, TARGET_CONTEXT_16GB)
    cpu_gguf = _fit_record(gguf["weights_bytes"], RAM_16GB_RSS_BUDGET_BYTES, TARGET_CONTEXT_16GB)

    vram6_kv = kv_bytes(MIN_CONTEXT_16GB, "bf16")
    vram6_req = required_bytes(gguf["weights_bytes"], vram6_kv)
    vram6_headroom = DISCRETE_6GB_USABLE_VRAM_BYTES - vram6_req
    vram6_host_headroom = RAM_16GB_RSS_BUDGET_BYTES - vram6_req
    vram6_gguf = {
        "weights_bytes": gguf["weights_bytes"],
        "kv_dtype": "bf16",
        "context_tokens": MIN_CONTEXT_16GB,
        "kv_bytes": vram6_kv,
        "workspace_bytes": WORKSPACE_BYTES,
        "required_bytes": vram6_req,
        "vram_budget_bytes": DISCRETE_6GB_USABLE_VRAM_BYTES,
        "vram_headroom_bytes": vram6_headroom,
        "host_budget_bytes": RAM_16GB_RSS_BUDGET_BYTES,
        "host_headroom_bytes": vram6_host_headroom,
        "swap_bytes": 0,
        "fits_full_vram": vram6_headroom >= 0,
        "requires_hybrid_split": vram6_headroom < 0 and vram6_host_headroom >= 0,
        "fits_host_rss": vram6_host_headroom >= 0,
    }

    q8_lower_bound_bytes = (PINNED_BF16_WEIGHT_BYTES // 2) * 34 // 32
    negative_controls = {
        "bf16-unquantized": {
            "source": f"pinned HF {PINNED_BASE_REPO}@{PINNED_BASE_REVISION[:12]} model.safetensors",
            "weights_bytes": PINNED_BF16_WEIGHT_BYTES,
            "expected_fits": False,
            "profiles": {
                "16gb-unified": _fit_record(PINNED_BF16_WEIGHT_BYTES, UNIFIED_16GB_BUDGET_BYTES, TARGET_CONTEXT_16GB),
                "16gb-ram-cpu": _fit_record(PINNED_BF16_WEIGHT_BYTES, RAM_16GB_RSS_BUDGET_BYTES, TARGET_CONTEXT_16GB),
            },
        },
        "q8_0-planning-bound": {
            "source": "lower-bound Q8_0 bytes = (pinned BF16 bytes / 2) * 34 / 32",
            "weights_bytes": q8_lower_bound_bytes,
            "expected_fits": False,
            "profiles": {
                "16gb-unified": _fit_record(q8_lower_bound_bytes, UNIFIED_16GB_BUDGET_BYTES, TARGET_CONTEXT_16GB),
                "16gb-ram-cpu": _fit_record(q8_lower_bound_bytes, RAM_16GB_RSS_BUDGET_BYTES, TARGET_CONTEXT_16GB),
            },
        },
    }

    primary_ok = all(
        row["fits"] and row["swap_bytes"] == 0
        for row in (unified_mlx, unified_gguf, cpu_gguf)
    )
    hybrid_ok = (
        vram6_gguf["fits_full_vram"] is False
        and vram6_gguf["requires_hybrid_split"] is True
        and vram6_gguf["fits_host_rss"] is True
        and vram6_gguf["swap_bytes"] == 0
    )
    controls_ok = all(
        row["fits"] is False
        for ctrl in negative_controls.values()
        for row in ctrl["profiles"].values()
    )
    verdict = "PASS" if (primary_ok and hybrid_ok and controls_ok) else "FAIL"

    return {
        "schema": RECEIPT_SCHEMA,
        "goal": "G27",
        "family": "12B-Dense",
        "verdict": verdict,
        "source_receipt": {
            "path": _relative_repo_path(source_receipt),
            "sha256": sha256_file(source_receipt),
            "schema": SOURCE_SCHEMA,
            "forge_job_id": str(src_data.get("forge_job_id") or ""),
            "adapter_sha256": str(src_data.get("adapter_sha256") or ""),
            "forge_receipt_sha256": str(src_data.get("forge_receipt_sha256") or ""),
            "actions_run": str(src_data.get("actions_run") or ""),
            "base_model": {
                "repo": PINNED_BASE_REPO,
                "revision": PINNED_BASE_REVISION,
                "config_sha256": PINNED_BASE_CONFIG_SHA256,
                "model_type": str(base.get("model_type") or ""),
            },
        },
        "architecture": {
            "model_type": "gemma4_unified_text",
            "config_sha256": PINNED_BASE_CONFIG_SHA256,
            "total_layers": TOTAL_LAYERS,
            "sliding_layers": SLIDING_LAYERS,
            "sliding_kv_heads": SLIDING_KV_HEADS,
            "sliding_head_dim": SLIDING_HEAD_DIM,
            "sliding_window": SLIDING_WINDOW,
            "full_layers": FULL_LAYERS,
            "full_kv_heads": FULL_KV_HEADS,
            "full_head_dim": FULL_HEAD_DIM,
            "attention_k_eq_v": True,
            "kv_tensors_counted_per_layer": 2,
            "max_position_embeddings": MAX_POSITION_EMBEDDINGS,
            "kv_block_tokens": KV_BLOCK_TOKENS,
        },
        "quant_artifacts": {
            "mlx-4bit-g64": mlx,
            "gguf-q4-k-m": gguf,
        },
        "profiles": {
            "16gb-unified": {
                "machine": {
                    "pool": "unified",
                    "memory_bytes": TOTAL_16GB_BYTES,
                    "budget_bytes": UNIFIED_16GB_BUDGET_BYTES,
                    "budget_rule": "0.75 * 16 GiB unified wired ceiling",
                    "target_context_tokens": TARGET_CONTEXT_16GB,
                    "min_context_tokens": MIN_CONTEXT_16GB,
                },
                "recommended_quant": "mlx-4bit-g64",
                "quants": {
                    "mlx-4bit-g64": unified_mlx,
                    "gguf-q4-k-m": unified_gguf,
                },
            },
            "16gb-ram-cpu": {
                "machine": {
                    "pool": "ram",
                    "memory_bytes": TOTAL_16GB_BYTES,
                    "available_bytes": RAM_16GB_AVAILABLE_BYTES,
                    "desktop_reserve_bytes": DESKTOP_RESERVE_BYTES,
                    "budget_bytes": RAM_16GB_RSS_BUDGET_BYTES,
                    "budget_rule": "min(0.75 * 16 GiB, 12 GiB available - 2 GiB reserve), MemorySwapMax=0",
                    "target_context_tokens": TARGET_CONTEXT_16GB,
                    "min_context_tokens": MIN_CONTEXT_16GB,
                },
                "recommended_quant": "gguf-q4-k-m",
                "quants": {
                    "gguf-q4-k-m": cpu_gguf,
                },
            },
            "16gb-ram-6gb-vram": {
                "machine": {
                    "pool": "hybrid",
                    "memory_bytes": TOTAL_16GB_BYTES,
                    "host_budget_bytes": RAM_16GB_RSS_BUDGET_BYTES,
                    "vram_bytes": DISCRETE_6GB_VRAM_BYTES,
                    "vram_budget_bytes": DISCRETE_6GB_USABLE_VRAM_BYTES,
                    "budget_rule": "0.90 * 6 GiB VRAM full-offload ceiling; 10 GiB host RSS ceiling, MemorySwapMax=0",
                    "target_context_tokens": MIN_CONTEXT_16GB,
                    "min_context_tokens": MIN_CONTEXT_16GB,
                },
                "recommended_quant": "gguf-q4-k-m",
                "quants": {
                    "gguf-q4-k-m": vram6_gguf,
                },
            },
        },
        "negative_controls": negative_controls,
        "scope": {
            "artifact_measurement_host": "Mac13,2 (from data/receipts/gen83_12b_dense_quant_smoke.json)",
            "physical_16gb_host_measured": False,
            "sizing_basis": "deterministic zero-swap memory bounds over measured quant byte totals and pinned config.json KV geometry",
            "kv_conservatism": "counts K and V separately (2x) despite attention_k_eq_v=true",
            "promotion_or_quality_claim": False,
        },
    }


def _exact_equal(a: Any, b: Any) -> bool:
    """Strict equality where bool never equals int (True != 1, False != 0)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_exact_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_exact_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def verify_receipt(
    receipt_path: Path = DEFAULT_OUTPUT_RECEIPT,
    source_receipt: Path = DEFAULT_SOURCE_RECEIPT,
) -> list[str]:
    """Fail-closed audit of a committed G27 16 GB 12B quant profile receipt."""
    problems: list[str] = []
    raw_text = receipt_path.read_text(encoding="utf-8")
    for pat in _PRIVACY_PATTERNS:
        if pat.search(raw_text):
            problems.append(f"privacy scan matched forbidden pattern {pat.pattern!r}")
    loaded = json.loads(raw_text)
    if not isinstance(loaded, dict):
        return problems + ["receipt root must be a JSON object"]
    expected = build_receipt(source_receipt)
    if loaded.get("verdict") != "PASS":
        problems.append(f"receipt verdict is {loaded.get('verdict')!r}, expected 'PASS'")
    if expected["verdict"] != "PASS":
        problems.append("recomputed receipt verdict is not PASS")
    if not _exact_equal(loaded, expected):
        # Name the top-level keys that diverged for fast diagnosis.
        extra = sorted(set(loaded) - set(expected))
        missing = sorted(set(expected) - set(loaded))
        changed = sorted(k for k in (set(loaded) & set(expected)) if not _exact_equal(loaded[k], expected[k]))
        if extra:
            problems.append(f"unexpected top-level keys: {extra}")
        if missing:
            problems.append(f"missing top-level keys: {missing}")
        if changed:
            problems.append(f"mismatched sections vs recomputation: {changed}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="emit the 16 GB 12B quant profile receipt JSON")
    b.add_argument("--source", type=Path, default=DEFAULT_SOURCE_RECEIPT)
    b.add_argument("--out", type=Path, default=None)

    v = sub.add_parser("verify", help="verify a committed 16 GB 12B quant profile receipt JSON")
    v.add_argument("--receipt", type=Path, default=DEFAULT_OUTPUT_RECEIPT)
    v.add_argument("--source", type=Path, default=DEFAULT_SOURCE_RECEIPT)

    args = ap.parse_args(argv)
    try:
        if args.cmd == "build":
            receipt = build_receipt(args.source)
            payload = json.dumps(receipt, indent=2) + "\n"
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(payload, encoding="utf-8")
            else:
                sys.stdout.write(payload)
            return 0 if receipt["verdict"] == "PASS" else 1

        problems = verify_receipt(args.receipt, args.source)
        if problems:
            for problem in problems:
                print(f"FAIL: {problem}", file=sys.stderr)
            return 1
        print(f"PASS: {_relative_repo_path(args.receipt)} verified against {_relative_repo_path(args.source)}")
        return 0
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
