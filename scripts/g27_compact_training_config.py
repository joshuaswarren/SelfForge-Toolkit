#!/usr/bin/env python3
"""G27 compact 12B-30B domain-specialized training config validator (16 GB budget).

Validates ``configs/g27-compact-12b-30b-training.json`` (schema
``selfforge-g27-compact-training-config/1``) against:
1. Structural, type, and domain-specialization invariants (no bool-as-int,
   finite positive hyperparameters, overfit guard armed, assistant-only loss,
   zero heldout suites, and committed corpus SHA-256 verification).
2. Deterministic peak training memory estimation (quantized base weights +
   LoRA weights/gradients/optimizer states + checkpointed/recomputed
   activations + chunked cross-entropy logits + workspace + safety margin)
   against every declared 16 GB zero-swap profile (12 GiB unified wired
   ceiling and 14.5 GiB VRAM ceiling, bounded by G27 ``PROFILE_16GB``).
3. Upper-band negative control confirming the 30B-Dense reference honestly
   exceeds the 16 GB budget.

Usage:
    python3 scripts/g27_compact_training_config.py validate \
        --config configs/g27-compact-12b-30b-training.json

Exit codes:
    0   PASS — config is structurally valid and fits within the 16 GB budget.
    1   FAIL — validation invariant or 16 GB memory budget failed.
    2   CLI argument error or unreadable/malformed JSON input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from selfforge.lora_scope import LORA_MODES  # noqa: E402
from selfforge.memory_guard import GIB, MIB, PROFILES, WORKSPACE_BYTES  # noqa: E402

CONFIG_SCHEMA = "selfforge-g27-compact-training-config/1"
REPORT_SCHEMA = "selfforge-g27-compact-training-validation/1"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "g27-compact-12b-30b-training.json"

MAX_TOKEN_ACC_CAP = 0.95
MAX_ACC_CAP_WINDOW = 3
ALLOWED_QUANTS = frozenset({"nf4-double", "mlx-4bit-g64", "4bit", "q8_0", "bf16"})
ALLOWED_DTYPES = {"bf16": 2, "fp16": 2, "fp32": 4}
OPTIMIZER_BYTES_PER_PARAM = {
    "paged_adamw_8bit": 3,
    "adamw_8bit": 3,
    "adamw_fused": 8,
    "adamw_torch": 8,
}
ALLOWED_PROJECTIONS = frozenset({
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
})
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _pos_int(value: Any, name: str) -> int:
    if not _is_int(value) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _nonneg_int(value: Any, name: str) -> int:
    if not _is_int(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _finite_float(value: Any, name: str, *, lo: float = 0.0, hi: float | None = None, strict_lo: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if (strict_lo and val <= lo) or (not strict_lo and val < lo):
        op = ">" if strict_lo else ">="
        raise ValueError(f"{name} must be {op} {lo}, got {val}")
    if hi is not None and val > hi:
        raise ValueError(f"{name} must be <= {hi}, got {val}")
    return val


def _nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _safe_rel_path(value: Any, name: str) -> Path:
    text = _nonempty_str(value, name)
    rel = Path(text)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"{name} must be a relative path inside the repository, got {text!r}")
    return rel


def _layer_projection_params(
    arch: Mapping[str, Any],
    projections: list[str],
    lora_r: int,
    *,
    full_layer: bool,
) -> int:
    hidden = _pos_int(arch.get("hidden_size"), "architecture.hidden_size")
    inter = _pos_int(arch.get("intermediate_size"), "architecture.intermediate_size")
    n_heads = _pos_int(arch.get("num_attention_heads"), "architecture.num_attention_heads")
    kv_heads = _pos_int(
        arch.get("full_kv_heads" if full_layer else "sliding_kv_heads"),
        "architecture.full_kv_heads" if full_layer else "architecture.sliding_kv_heads",
    )
    head_dim = _pos_int(
        arch.get("full_head_dim" if full_layer else "sliding_head_dim"),
        "architecture.full_head_dim" if full_layer else "architecture.sliding_head_dim",
    )
    q_dim = n_heads * head_dim
    kv_dim = kv_heads * head_dim
    dims = {
        "q_proj": (hidden, q_dim),
        "k_proj": (hidden, kv_dim),
        "v_proj": (hidden, kv_dim),
        "o_proj": (q_dim, hidden),
        "gate_proj": (hidden, inter),
        "up_proj": (hidden, inter),
        "down_proj": (inter, hidden),
    }
    return sum(lora_r * (dims[p][0] + dims[p][1]) for p in projections)


def _weights_bytes_for_quant(arch: Mapping[str, Any], quant: str) -> int:
    bf16 = _pos_int(arch.get("bf16_weight_bytes"), "architecture.bf16_weight_bytes")
    q4 = _pos_int(arch.get("quant_4bit_weight_bytes"), "architecture.quant_4bit_weight_bytes")
    if quant in ("nf4-double", "mlx-4bit-g64", "4bit"):
        return q4
    if quant == "q8_0":
        return (bf16 * 17 + 31) // 32
    if quant == "bf16":
        return bf16
    raise ValueError(f"unsupported training.quant: {quant!r}")


def estimate_training_memory(
    arch: Mapping[str, Any],
    training: Mapping[str, Any],
    *,
    workspace_bytes: int,
    safety_margin_pct: int,
) -> dict[str, int]:
    """Deterministically estimate peak single-device QLoRA training memory in bytes."""
    total_layers = _pos_int(arch.get("total_layers"), "architecture.total_layers")
    sliding_layers = _nonneg_int(arch.get("sliding_layers"), "architecture.sliding_layers")
    full_layers = _pos_int(arch.get("full_layers"), "architecture.full_layers")
    if sliding_layers + full_layers != total_layers:
        raise ValueError(
            f"architecture sliding_layers ({sliding_layers}) + full_layers ({full_layers}) "
            f"!= total_layers ({total_layers})"
        )
    hidden = _pos_int(arch.get("hidden_size"), "architecture.hidden_size")
    inter = _pos_int(arch.get("intermediate_size"), "architecture.intermediate_size")
    vocab = _pos_int(arch.get("vocab_size"), "architecture.vocab_size")

    quant = _nonempty_str(training.get("quant"), "training.quant")
    if quant not in ALLOWED_QUANTS:
        raise ValueError(f"unsupported training.quant: {quant!r}")
    compute_dtype = _nonempty_str(training.get("compute_dtype"), "training.compute_dtype")
    if compute_dtype not in ALLOWED_DTYPES:
        raise ValueError(f"unsupported training.compute_dtype: {compute_dtype!r}")
    elem_bytes = ALLOWED_DTYPES[compute_dtype]

    lora_mode = _nonempty_str(training.get("lora_mode"), "training.lora_mode")
    if lora_mode not in LORA_MODES:
        raise ValueError(f"unsupported training.lora_mode: {lora_mode!r}")
    projections = training.get("target_projections")
    if (
        not isinstance(projections, list)
        or not projections
        or not all(isinstance(p, str) and p in ALLOWED_PROJECTIONS for p in projections)
        or len(set(projections)) != len(projections)
    ):
        raise ValueError("training.target_projections must be a unique non-empty list of valid projections")
    if lora_mode == "attention" and any(p in {"gate_proj", "up_proj", "down_proj"} for p in projections):
        raise ValueError("lora_mode='attention' cannot include MLP projections")

    lora_r = _pos_int(training.get("lora_r"), "training.lora_r")
    seq_len = _pos_int(training.get("seq_len"), "training.seq_len")
    batch = _pos_int(training.get("batch"), "training.batch")
    optim = _nonempty_str(training.get("optim"), "training.optim")
    if optim not in OPTIMIZER_BYTES_PER_PARAM:
        raise ValueError(f"unsupported training.optim: {optim!r}")
    grad_ckpt = training.get("gradient_checkpointing")
    if not isinstance(grad_ckpt, bool):
        raise ValueError("training.gradient_checkpointing must be a boolean")

    ce_chunk_raw = training.get("ce_chunk")
    ce_chunk = seq_len if ce_chunk_raw is None else min(_pos_int(ce_chunk_raw, "training.ce_chunk"), seq_len)

    ws = _pos_int(workspace_bytes, "memory_budget.workspace_bytes")
    if ws < WORKSPACE_BYTES:
        raise ValueError(f"memory_budget.workspace_bytes must be >= {WORKSPACE_BYTES} ({WORKSPACE_BYTES // MIB} MiB)")
    margin_pct = _nonneg_int(safety_margin_pct, "memory_budget.safety_margin_pct")
    if margin_pct < 10:
        raise ValueError("memory_budget.safety_margin_pct must be >= 10")

    weights_bytes = _weights_bytes_for_quant(arch, quant)

    full_params = full_layers * _layer_projection_params(arch, projections, lora_r, full_layer=True)
    sliding_params = (
        0
        if lora_mode == "attention"
        else sliding_layers * _layer_projection_params(arch, projections, lora_r, full_layer=False)
    )
    lora_params = full_params + sliding_params
    lora_weights_bytes = lora_params * 4
    lora_grad_bytes = lora_params * 4
    optimizer_bytes = lora_params * OPTIMIZER_BYTES_PER_PARAM[optim]

    layer_work = batch * seq_len * (4 * hidden + 3 * inter) * elem_bytes
    if grad_ckpt:
        saved_ckpt = batch * seq_len * hidden * elem_bytes * total_layers
        activation_bytes = saved_ckpt + 2 * layer_work
    else:
        activation_bytes = total_layers * layer_work

    ce_logits_bytes = 2 * batch * ce_chunk * vocab * 4
    subtotal_bytes = (
        weights_bytes
        + lora_weights_bytes
        + lora_grad_bytes
        + optimizer_bytes
        + activation_bytes
        + ce_logits_bytes
        + ws
    )
    safety_margin_bytes = (subtotal_bytes * margin_pct + 99) // 100
    peak_bytes = subtotal_bytes + safety_margin_bytes

    return {
        "weights_bytes": weights_bytes,
        "lora_params": lora_params,
        "lora_weights_bytes": lora_weights_bytes,
        "lora_grad_bytes": lora_grad_bytes,
        "optimizer_bytes": optimizer_bytes,
        "activation_bytes": activation_bytes,
        "ce_logits_bytes": ce_logits_bytes,
        "workspace_bytes": ws,
        "subtotal_bytes": subtotal_bytes,
        "safety_margin_bytes": safety_margin_bytes,
        "peak_bytes": peak_bytes,
    }


def _validate_base_and_band(config: Mapping[str, Any], errors: list[str], repo_root: Path) -> None:
    band = config.get("parameter_band_billions")
    base = config.get("base_model")
    if not isinstance(band, Mapping):
        errors.append("parameter_band_billions must be an object")
        return
    if not isinstance(base, Mapping):
        errors.append("base_model must be an object")
        return
    try:
        band_min = _pos_int(band.get("min"), "parameter_band_billions.min")
        band_max = _pos_int(band.get("max"), "parameter_band_billions.max")
        params_b = _pos_int(base.get("params_billions"), "base_model.params_billions")
        if band_min > band_max:
            errors.append(f"parameter_band_billions.min ({band_min}) > max ({band_max})")
        if not (band_min <= params_b <= band_max):
            errors.append(
                f"base_model.params_billions ({params_b}) outside parameter_band_billions [{band_min}, {band_max}]"
            )
    except ValueError as exc:
        errors.append(str(exc))

    try:
        _nonempty_str(base.get("repo"), "base_model.repo")
        rev = _nonempty_str(base.get("revision"), "base_model.revision")
        if not _HEX40_RE.match(rev):
            errors.append(f"base_model.revision must be a 40-char git SHA, got {rev!r}")
        cfg_sha = _nonempty_str(base.get("config_sha256"), "base_model.config_sha256")
        if not _HEX64_RE.match(cfg_sha):
            errors.append(f"base_model.config_sha256 must be a 64-char sha256, got {cfg_sha!r}")
        _nonempty_str(base.get("model_type"), "base_model.model_type")
    except ValueError as exc:
        errors.append(str(exc))

    arch = base.get("architecture")
    if isinstance(arch, Mapping) and "weight_source_receipt" in arch:
        try:
            rel = _safe_rel_path(arch["weight_source_receipt"], "base_model.architecture.weight_source_receipt")
            receipt_path = repo_root / rel
            if not receipt_path.is_file():
                errors.append(f"weight_source_receipt not found: {rel}")
            else:
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                artifacts = receipt.get("quant_artifacts") if isinstance(receipt, Mapping) else None
                if isinstance(artifacts, Mapping) and artifacts:
                    measured = [
                        v["weights_bytes"]
                        for v in artifacts.values()
                        if isinstance(v, Mapping) and _is_int(v.get("weights_bytes")) and v["weights_bytes"] > 0
                    ]
                    q4 = arch.get("quant_4bit_weight_bytes")
                    if measured and _is_int(q4) and q4 < min(measured):
                        errors.append(
                            f"architecture.quant_4bit_weight_bytes ({q4}) is smaller than "
                            f"measured minimum in {rel} ({min(measured)})"
                        )
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            errors.append(str(exc))


def _validate_domain_and_dataset(config: Mapping[str, Any], errors: list[str], repo_root: Path) -> None:
    spec = config.get("domain_specialization")
    if not isinstance(spec, Mapping):
        errors.append("domain_specialization must be an object")
        return
    domains = spec.get("domains")
    if not isinstance(domains, list) or not domains or not all(isinstance(d, str) and d.strip() for d in domains):
        errors.append("domain_specialization.domains must be a non-empty list of strings")
    ds = spec.get("dataset")
    if not isinstance(ds, Mapping):
        errors.append("domain_specialization.dataset must be an object")
        return

    heldout = ds.get("heldout_suites_used")
    if not isinstance(heldout, list) or len(heldout) != 0:
        errors.append("domain_specialization.dataset.heldout_suites_used must be an empty list []")

    try:
        rows = _pos_int(ds.get("rows"), "dataset.rows")
        train_rows = _pos_int(ds.get("train_rows"), "dataset.train_rows")
        val_rows = _nonneg_int(ds.get("val_rows"), "dataset.val_rows")
        if train_rows + val_rows != rows:
            errors.append(f"dataset.train_rows ({train_rows}) + val_rows ({val_rows}) != rows ({rows})")
        rel_path = _safe_rel_path(ds.get("path"), "dataset.path")
        expected_sha = _nonempty_str(ds.get("sha256"), "dataset.sha256")
        if not _HEX64_RE.match(expected_sha):
            errors.append(f"dataset.sha256 must be a 64-char sha256, got {expected_sha!r}")
        else:
            full_path = repo_root / rel_path
            if not full_path.is_file():
                errors.append(f"dataset file not found: {rel_path}")
            else:
                actual_sha = sha256_file(full_path)
                if actual_sha != expected_sha:
                    errors.append(
                        f"dataset.sha256 mismatch for {rel_path}: expected {expected_sha}, got {actual_sha}"
                    )
    except ValueError as exc:
        errors.append(str(exc))


def _validate_training_knobs(config: Mapping[str, Any], errors: list[str]) -> None:
    tr = config.get("training")
    if not isinstance(tr, Mapping):
        errors.append("training must be an object")
        return
    try:
        lora_r = _pos_int(tr.get("lora_r"), "training.lora_r")
        lora_alpha = _pos_int(tr.get("lora_alpha"), "training.lora_alpha")
        if lora_alpha < lora_r:
            errors.append(f"training.lora_alpha ({lora_alpha}) should be >= training.lora_r ({lora_r})")
        _finite_float(tr.get("lora_dropout"), "training.lora_dropout", lo=0.0, hi=0.5)
        _pos_int(tr.get("grad_accum"), "training.grad_accum")
        _pos_int(tr.get("epochs"), "training.epochs")
        _finite_float(tr.get("lr"), "training.lr", lo=0.0, hi=1e-2, strict_lo=True)
        _nonneg_int(tr.get("seed"), "training.seed")
    except ValueError as exc:
        errors.append(str(exc))

    if tr.get("train_on") != "assistant_tokens_only":
        errors.append("training.train_on must be 'assistant_tokens_only'")

    og = tr.get("overfit_guard")
    if not isinstance(og, Mapping):
        errors.append("training.overfit_guard must be an object")
    else:
        try:
            _finite_float(og.get("token_acc_cap"), "overfit_guard.token_acc_cap", lo=0.0, hi=MAX_TOKEN_ACC_CAP, strict_lo=True)
            win = _pos_int(og.get("acc_cap_window"), "overfit_guard.acc_cap_window")
            if win > MAX_ACC_CAP_WINDOW:
                errors.append(f"overfit_guard.acc_cap_window ({win}) exceeds {MAX_ACC_CAP_WINDOW}")
        except ValueError as exc:
            errors.append(str(exc))


def _validate_memory_and_upper_band(
    config: Mapping[str, Any],
    errors: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    mb = config.get("memory_budget")
    base = config.get("base_model")
    tr = config.get("training")
    if not isinstance(mb, Mapping) or not isinstance(base, Mapping) or not isinstance(tr, Mapping):
        errors.append("memory_budget, base_model, and training must be objects")
        return {}, {}

    mem_report: dict[str, Any] = {}
    try:
        tier_gib = _pos_int(mb.get("tier_gib"), "memory_budget.tier_gib")
        hard_budget = _pos_int(mb.get("hard_budget_bytes"), "memory_budget.hard_budget_bytes")
        swap_bytes = _nonneg_int(mb.get("swap_bytes"), "memory_budget.swap_bytes")
        ws = _pos_int(mb.get("workspace_bytes"), "memory_budget.workspace_bytes")
        margin_pct = _nonneg_int(mb.get("safety_margin_pct"), "memory_budget.safety_margin_pct")
    except ValueError as exc:
        errors.append(str(exc))
        return {}, {}

    if tier_gib > 16 or hard_budget > 16 * GIB:
        errors.append(f"memory_budget must stay <= 16 GiB (got tier_gib={tier_gib}, hard_budget_bytes={hard_budget})")
    if swap_bytes != 0:
        errors.append(f"memory_budget.swap_bytes must be 0 (no swap thrash allowed), got {swap_bytes}")

    guard_name = mb.get("memory_guard_profile")
    if not isinstance(guard_name, str) or guard_name not in PROFILES:
        errors.append(f"memory_budget.memory_guard_profile must name a known G27 guard profile {sorted(PROFILES)}")
    elif hard_budget > PROFILES[guard_name].total_ram_bytes:
        errors.append(
            f"memory_budget.hard_budget_bytes ({hard_budget}) exceeds guard profile {guard_name} "
            f"total_ram_bytes ({PROFILES[guard_name].total_ram_bytes})"
        )

    arch = base.get("architecture")
    if not isinstance(arch, Mapping):
        errors.append("base_model.architecture must be an object")
        return {}, {}

    try:
        est = estimate_training_memory(arch, tr, workspace_bytes=ws, safety_margin_pct=margin_pct)
    except ValueError as exc:
        errors.append(str(exc))
        return {}, {}

    profiles_raw = mb.get("profiles")
    if not isinstance(profiles_raw, Mapping) or not profiles_raw:
        errors.append("memory_budget.profiles must be a non-empty object")
        return {}, {}

    profile_results: dict[str, dict[str, Any]] = {}
    all_fit = True
    for name, spec in profiles_raw.items():
        if not isinstance(spec, Mapping):
            errors.append(f"memory_budget.profiles.{name} must be an object")
            all_fit = False
            continue
        try:
            budget = _pos_int(spec.get("budget_bytes"), f"memory_budget.profiles.{name}.budget_bytes")
        except ValueError as exc:
            errors.append(str(exc))
            all_fit = False
            continue
        if budget > hard_budget:
            errors.append(f"profile {name} budget_bytes ({budget}) exceeds hard_budget_bytes ({hard_budget})")
            all_fit = False
        headroom = budget - est["peak_bytes"]
        fits = headroom >= 0
        if not fits:
            all_fit = False
            errors.append(
                f"estimated peak ({est['peak_bytes']} B / {est['peak_bytes'] / GIB:.2f} GiB) "
                f"exceeds {name} budget ({budget} B / {budget / GIB:.2f} GiB)"
            )
        profile_results[name] = {
            "pool": str(spec.get("pool") or ""),
            "budget_bytes": budget,
            "peak_bytes": est["peak_bytes"],
            "headroom_bytes": headroom,
            "swap_bytes": swap_bytes,
            "fits": fits,
        }

    if est["peak_bytes"] > hard_budget:
        all_fit = False
        errors.append(f"estimated peak ({est['peak_bytes']} B) exceeds hard_budget_bytes ({hard_budget} B)")

    mem_report = {
        **est,
        "swap_bytes": swap_bytes,
        "hard_budget_bytes": hard_budget,
        "fits_all_profiles": all_fit,
        "profiles": profile_results,
    }

    upper_report: dict[str, Any] = {}
    upper = config.get("upper_band_reference")
    if isinstance(upper, Mapping) and isinstance(upper.get("architecture"), Mapping):
        try:
            upper_est = estimate_training_memory(
                upper["architecture"], tr, workspace_bytes=ws, safety_margin_pct=margin_pct,
            )
            fits_16gb = upper_est["peak_bytes"] <= hard_budget
            expected_fits = upper.get("expected_fits_16gb")
            if isinstance(expected_fits, bool) and fits_16gb != expected_fits:
                errors.append(
                    f"upper_band_reference {upper.get('family')!r} expected_fits_16gb={expected_fits}, "
                    f"computed fits_16gb={fits_16gb}"
                )
            upper_report = {
                "family": str(upper.get("family") or ""),
                "peak_bytes": upper_est["peak_bytes"],
                "hard_budget_bytes": hard_budget,
                "fits_16gb": fits_16gb,
            }
        except ValueError as exc:
            errors.append(f"upper_band_reference: {exc}")

    return mem_report, upper_report


def validate_config(config: Any, *, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Fail-closed validation of a G27 compact 12B-30B training config mapping."""
    errors: list[str] = []
    if not isinstance(config, Mapping):
        return {
            "schema": REPORT_SCHEMA,
            "goal": "G27",
            "verdict": "FAIL",
            "errors": ["config root must be a JSON object"],
            "memory": {},
            "upper_band_reference": {},
        }

    if config.get("schema") != CONFIG_SCHEMA:
        errors.append(f"expected schema {CONFIG_SCHEMA!r}, got {config.get('schema')!r}")
    if config.get("goal") != "G27":
        errors.append(f"expected goal 'G27', got {config.get('goal')!r}")

    _validate_base_and_band(config, errors, repo_root)
    _validate_domain_and_dataset(config, errors, repo_root)
    _validate_training_knobs(config, errors)
    mem_report, upper_report = _validate_memory_and_upper_band(config, errors)

    return {
        "schema": REPORT_SCHEMA,
        "goal": "G27",
        "selected_family": str(config.get("selected_family") or ""),
        "verdict": "PASS" if not errors else "FAIL",
        "errors": errors,
        "memory": mem_report,
        "upper_band_reference": upper_report,
    }


def validate_config_file(path: Path, *, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    report = validate_config(data, repo_root=repo_root)
    report["config_path"] = str(path)
    report["config_sha256"] = sha256_file(path)
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate G27 compact 12B-30B 16 GB training config.")
    sub = parser.add_subparsers(dest="command", required=True)
    val = sub.add_parser("validate", help="Validate config schema, corpus pin, and 16 GB memory budget.")
    val.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to config JSON file.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "validate":
        try:
            report = validate_config_file(args.config)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"ERROR: could not load {args.config}: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(report, indent=2))
        return 0 if report["verdict"] == "PASS" else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
