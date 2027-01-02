#!/usr/bin/env python3
"""G27 compact 12B-30B domain-specialization config validator (16 GB, DS-Flash class).

Validates ``configs/g27-compact-12b-30b-domain-specialization.yaml`` (schema
``selfforge-g27-compact-training-config/1``) for the 16 GB zero-data-leak tier.
Six gates, each recorded in the receipt; every failure is listed, not just the first:

1. Schema. The document must satisfy
   ``specs/g27_compact_12b_30b_domain_specialization.schema.json`` (Draft
   2020-12): no unknown key, zero swap bytes, empty ``heldout_suites_used``,
   zero ``overlap_rows``, a cgroup v2 scope with ``MemorySwapMax=0`` verified
   before exec, the 16 GB tier, and the 30B upper band as a negative control.
2. Band, model and dataset. 12B-30B band, pinned base revision and config
   hash, measured weight floor against the committed quant receipt, corpus
   SHA-256, and train/val row counts.
3. Zero-data-leak audit (recomputed, never asserted). Every corpus row is
   screened by ``scripts/gen8_dataset_hygiene.py`` against the held-out oracle
   sets for shared 13-gram windows, task ids, short docs and code identity;
   two planted controls must trip the same gate; train and val share no row id
   and no messages payload.
4. Training knobs. Finite positive hyperparameters, overfit guard armed,
   assistant-only loss, attention-only LoRA scope.
5. Memory. Deterministic peak QLoRA training memory (quantized weights + LoRA
   weights/gradients/optimizer + checkpointed activations + chunked CE logits
   + workspace + safety margin) against every declared pool budget, and the
   upper-band 30B-Dense negative control honestly exceeding 16 GB.
6. Hard guards. Every number under ``guards`` must equal what
   ``selfforge.memory_guard`` computes for ``PROFILE_16GB``: the training peak
   and the DS-Flash serving plan (weights + DFlash-2 drafter + KV at the target
   context, sized by ``size_kv_rss``) must sit under the guard's RSS ceiling,
   and the launch scope ``scope_argv`` builds for each must carry
   ``MemorySwapMax=0`` and a ``MemoryMax`` no larger than the ceiling.

Usage:
    python3 scripts/g27_compact_training_config.py validate \\
        --config configs/g27-compact-12b-30b-domain-specialization.yaml \\
        [--receipt out.json]

Exit codes:
    0   PASS: every gate passed.
    1   FAIL: at least one gate refused the config (all reasons in ``errors``).
    2   CLI argument error, or the config/schema document could not be read.

Dependencies: stdlib + pyyaml + jsonschema; imports the stdlib-only scripts
``g27_12b_quant_profile_16gb``, ``kv_sizer_16gb``, ``gen8_dataset_hygiene`` and
``heldout_math`` from ``scripts/``. Offline.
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
for _p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jsonschema  # noqa: E402
import yaml  # noqa: E402
import gen8_dataset_hygiene as hygiene  # noqa: E402
import g27_12b_quant_profile_16gb as quant_profile  # noqa: E402
import heldout_math as hmath  # noqa: E402
import kv_sizer_16gb as kv_sizer  # noqa: E402
from selfforge.lora_scope import LORA_MODES  # noqa: E402
from selfforge.memory_guard import (  # noqa: E402
    GIB,
    KV_BLOCK_TOKENS,
    MIB,
    MIN_CONTEXT_TOKENS,
    PROFILES,
    WORKSPACE_BYTES,
    page_align_down,
    parse_scope_flags,
    rss_budget_bytes,
    scope_argv,
    size_kv_rss,
)

CONFIG_SCHEMA = "selfforge-g27-compact-training-config/1"
REPORT_SCHEMA = "selfforge-g27-compact-training-config-validation/1"
SCHEMA_REL = Path("specs/g27_compact_12b_30b_domain_specialization.schema.json")
DEFAULT_CONFIG = REPO_ROOT / "configs" / "g27-compact-12b-30b-domain-specialization.yaml"
DEFAULT_SCHEMA = REPO_ROOT / SCHEMA_REL
YAML_SUFFIXES = frozenset({".yaml", ".yml"})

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

# The hygiene gate's content signals: any one of these on a row is a leak. A hit
# that carries only the bare split-marker word (``split``) is not leaked content
# and is counted in the receipt instead of refused.
_CONTENT_SIGNALS = ("matched_grams", "task_id_hit", "short_doc_hit", "code_match")
_PLACEHOLDER_WORKER = ["python3", "-c", "pass"]


class DuplicateKeyError(ValueError):
    """A mapping key appears twice (directly or through a YAML merge key)."""


# ---- loading --------------------------------------------------------------------------


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that refuses a duplicated mapping key instead of keeping the last."""


def _construct_unique_mapping(loader: yaml.SafeLoader, node: yaml.Node, deep: bool = False) -> dict:
    loader.flatten_mapping(node)  # resolves merge keys so a merged duplicate is caught too
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise DuplicateKeyError(
                f"duplicate key {key!r} at line {key_node.start_mark.line + 1}; "
                "a config with hard guards never relies on last-key-wins"
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)


def _refuse_json_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON constant {token} is not allowed in a config")


def load_config_document(path: Path) -> dict[str, Any]:
    """Load a config document as a mapping. YAML (safe, duplicate-key refusing) or JSON."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in YAML_SUFFIXES:
        # SafeLoader subclass: no arbitrary object construction, and no duplicate keys.
        data = yaml.load(text, Loader=_UniqueKeyLoader)
    elif path.suffix.lower() == ".json":
        data = json.loads(text, parse_constant=_refuse_json_constant)
    else:
        raise ValueError(f"unsupported config format {path.suffix!r}; expected .yaml, .yml or .json")
    if not isinstance(data, dict):
        raise ValueError("config root must be a mapping")
    return data


def load_schema(path: Path) -> dict[str, Any]:
    schema = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(schema, dict):
        raise ValueError("schema root must be a mapping")
    jsonschema.Draft202012Validator.check_schema(schema)
    return schema


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- scalar guards (no bool-as-int, finite numbers) -----------------------------------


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


def _read_json_mapping(path: Path, name: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{name}: cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{name}: {path} root must be an object")
    return data


# ---- deterministic training memory ---------------------------------------------------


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


# ---- gate 1: schema ------------------------------------------------------------------


def schema_errors(config: Any, schema: Mapping[str, Any]) -> list[str]:
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(config), key=lambda e: list(map(str, e.path)))
    return [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors]


# ---- gate 2: band, model, dataset ------------------------------------------------------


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
        _nonempty_str(base.get("license"), "base_model.license")
    except ValueError as exc:
        errors.append(str(exc))

    arch = base.get("architecture")
    if not isinstance(arch, Mapping):
        errors.append("base_model.architecture must be an object")
        return
    if "weight_source_receipt" not in arch:
        errors.append("base_model.architecture.weight_source_receipt must name the measured-weight receipt")
        return
    try:
        rel = _safe_rel_path(arch["weight_source_receipt"], "base_model.architecture.weight_source_receipt")
        receipt_path = repo_root / rel
        if not receipt_path.is_file():
            errors.append(f"weight_source_receipt not found: {rel}")
        else:
            receipt = _read_json_mapping(receipt_path, "weight_source_receipt")
            artifacts = receipt.get("quant_artifacts")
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
    except (ValueError, OSError) as exc:
        errors.append(str(exc))


def _validate_domain_and_dataset(config: Mapping[str, Any], errors: list[str], repo_root: Path) -> bool:
    """Structural dataset checks. Returns True when the corpus pin verified (SHA-256
    and counts), which is the precondition for recomputing the leak audit."""
    spec = config.get("domain_specialization")
    if not isinstance(spec, Mapping):
        errors.append("domain_specialization must be an object")
        return False
    domains = spec.get("domains")
    if not isinstance(domains, list) or not domains or not all(isinstance(d, str) and d.strip() for d in domains):
        errors.append("domain_specialization.domains must be a non-empty list of strings")
    ds = spec.get("dataset")
    if not isinstance(ds, Mapping):
        errors.append("domain_specialization.dataset must be an object")
        return False

    heldout = ds.get("heldout_suites_used")
    if not isinstance(heldout, list) or len(heldout) != 0:
        errors.append("domain_specialization.dataset.heldout_suites_used must be an empty list []")

    verified = True
    try:
        _safe_rel_path(ds.get("builder"), "dataset.builder")
        rows = _pos_int(ds.get("rows"), "dataset.rows")
        train_rows = _pos_int(ds.get("train_rows"), "dataset.train_rows")
        val_rows = _nonneg_int(ds.get("val_rows"), "dataset.val_rows")
        if train_rows + val_rows != rows:
            errors.append(f"dataset.train_rows ({train_rows}) + val_rows ({val_rows}) != rows ({rows})")
            verified = False
        rel_path = _safe_rel_path(ds.get("path"), "dataset.path")
        expected_sha = _nonempty_str(ds.get("sha256"), "dataset.sha256")
        if not _HEX64_RE.match(expected_sha):
            errors.append(f"dataset.sha256 must be a 64-char sha256, got {expected_sha!r}")
            verified = False
        else:
            full_path = repo_root / rel_path
            if not full_path.is_file():
                errors.append(f"dataset file not found: {rel_path}")
                verified = False
            else:
                actual_sha = sha256_file(full_path)
                if actual_sha != expected_sha:
                    errors.append(
                        f"dataset.sha256 mismatch for {rel_path}: expected {expected_sha}, got {actual_sha}"
                    )
                    verified = False
    except ValueError as exc:
        errors.append(str(exc))
        verified = False
    return verified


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


# ---- gate 3: zero-data-leak audit (recomputed) -----------------------------------------


def _classify_hits(row: Mapping[str, Any], benches: Mapping[str, Any]) -> tuple[list[dict], list[dict]]:
    """(content hits, split-marker-only hits) for one corpus row."""
    content: list[dict] = []
    marker_only: list[dict] = []
    for hit in hygiene.contamination_hits(row, benches):
        if any(hit.get(signal) for signal in _CONTENT_SIGNALS):
            content.append({k: (bool(v) if k == "code_match" else v) for k, v in hit.items()})
        else:
            marker_only.append({"bench": hit["bench"], "split": hit.get("split")})
    return content, marker_only


def _planted_controls(benches: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Two rows that must trip the oracle gate: a restated held-out statement
    shares its 13-gram windows; a reused oracle task id shares its id."""
    suite = hmath.load_heldout_math()
    statement = next(task for task in suite if len(task.statement.split()) >= hygiene.DEFAULT_NGRAM)
    id_task = next(task for task in suite if task.task_id == "hm-001")
    cases = (
        ("restated held-out math statement",
         {"id": "g27-control", "messages": [{"role": "user", "content": statement.statement},
                                            {"role": "assistant", "content": statement.expected}]}),
        ("reused oracle task id",
         {"id": id_task.task_id, "messages": [{"role": "user", "content": "unrelated text"},
                                              {"role": "assistant", "content": "unrelated text"}]}),
    )
    controls = []
    for name, row in cases:
        hits, _markers = _classify_hits(row, benches)
        controls.append({"control": name, "tripped": bool(hits), "benches": sorted({h["bench"] for h in hits})})
    return controls


def _validate_contamination_audit(
    config: Mapping[str, Any],
    errors: list[str],
    repo_root: Path,
    *,
    dataset_verified: bool,
) -> dict[str, Any]:
    spec = config.get("domain_specialization")
    ds = spec.get("dataset") if isinstance(spec, Mapping) else None
    audit = spec.get("contamination_audit") if isinstance(spec, Mapping) else None
    if not isinstance(audit, Mapping) or not isinstance(ds, Mapping):
        errors.append("domain_specialization.contamination_audit and dataset must be objects")
        return {}
    if not dataset_verified:
        errors.append("contamination_audit not recomputed: the corpus pin (SHA-256/counts) did not verify")
        return {}

    ngram = audit.get("window_ngram")
    if ngram != hygiene.DEFAULT_NGRAM:
        errors.append(f"contamination_audit.window_ngram must be {hygiene.DEFAULT_NGRAM} (the hygiene gate's), got {ngram!r}")
        return {}
    declared = audit.get("oracle_sets")
    benches = hygiene.heldout_benches()
    if not isinstance(declared, list) or set(declared) != set(benches):
        errors.append(
            f"contamination_audit.oracle_sets {declared!r} must be exactly the held-out oracle sets "
            f"the hygiene gate holds out: {sorted(benches)}"
        )
        return {}

    rows: list[dict[str, Any]] = []
    corpus_path = repo_root / Path(str(ds.get("path")))
    with corpus_path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                errors.append(f"{ds.get('path')}:{line_no}: not JSON ({exc})")
                return {}
            if not isinstance(row, dict):
                errors.append(f"{ds.get('path')}:{line_no}: row must be an object")
                return {}
            rows.append(row)

    content: list[dict[str, Any]] = []
    marker_only: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        hits, markers = _classify_hits(row, benches)
        content += [{"row": idx, "id": row.get("id"), **hit} for hit in hits]
        marker_only += [{"row": idx, "id": row.get("id"), **m} for m in markers]
    if content:
        first = content[0]
        errors.append(
            f"{len(content)} corpus row(s) overlap a held-out oracle set (zero-data-leak tier refused); "
            f"first: row {first['row']} {first['id']!r} -> {first['bench']} "
            f"({first['matched_grams']} windows, ids {first['task_id_hit']})"
        )

    controls = _planted_controls(benches)
    for control in controls:
        if not control["tripped"]:
            errors.append(f"planted control did not trip the oracle gate: {control['control']}")

    by_split: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        split = row.get("split")
        by_split.setdefault(str(split), []).append(row)
    split_counts = {k: len(v) for k, v in sorted(by_split.items())}
    for key in ("train", "val"):
        if split_counts.get(key, 0) != ds.get(f"{key}_rows"):
            errors.append(
                f"corpus counts {split_counts.get(key, 0)} {key} rows; the config pins {ds.get(f'{key}_rows')}"
            )
    if set(by_split) - {"train", "val"}:
        errors.append(f"corpus carries splits other than train/val: {sorted(set(by_split) - {'train', 'val'})}")

    def payloads(group: list[dict[str, Any]]) -> set[str]:
        return {json.dumps(r.get("messages"), sort_keys=True) for r in group}

    train_ids = {str(r.get("id")) for r in by_split.get("train", [])}
    val_ids = {str(r.get("id")) for r in by_split.get("val", [])}
    id_overlap = len(train_ids & val_ids)
    payload_overlap = len(payloads(by_split.get("train", [])) & payloads(by_split.get("val", [])))
    all_ids = [str(r.get("id")) for r in rows]
    duplicate_ids = len(all_ids) - len(set(all_ids))
    all_payloads = [json.dumps(r.get("messages"), sort_keys=True) for r in rows]
    duplicate_payloads = len(all_payloads) - len(set(all_payloads))
    for label, count in (
        ("train/val shared row ids", id_overlap),
        ("train/val shared messages payloads", payload_overlap),
        ("duplicate row ids", duplicate_ids),
        ("duplicate messages payloads", duplicate_payloads),
    ):
        if count:
            errors.append(f"{count} {label} in the pinned corpus")

    return {
        "method": str(audit.get("method")),
        "window_ngram": ngram,
        "oracle_sets": {name: {"task_ids": len(b["ids"]), "docs": b["docs"]} for name, b in sorted(benches.items())},
        "screened_rows": len(rows),
        "overlap_rows": len(content),
        "split_marker_only_rows": len(marker_only),
        "split_marker_only": marker_only,
        "controls": controls,
        "split_counts": split_counts,
        "train_val_id_overlap": id_overlap,
        "train_val_payload_overlap": payload_overlap,
        "duplicate_ids": duplicate_ids,
        "duplicate_payloads": duplicate_payloads,
    }


# ---- gate 5: memory and the upper band -------------------------------------------------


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


# ---- gate 6: hard non-swapping KV/RSS guards -------------------------------------------


def _scope_proof(rss_limit_bytes: int, ceiling_bytes: int, label: str, errors: list[str]) -> dict[str, Any]:
    """Build the launch scope with the guard's own ``scope_argv`` and parse it back.

    The config cannot vouch for this: a guard that stopped emitting
    ``MemorySwapMax=0`` fails here, as does a ``MemoryMax`` above the ceiling."""
    argv = scope_argv(_PLACEHOLDER_WORKER, rss_limit_bytes)
    try:
        memory_max, swap_max = parse_scope_flags(argv)
    except ValueError as exc:
        errors.append(f"{label}: the guard built a scope it cannot parse back: {exc}")
        return {"launcher": argv[0], "memory_max_bytes": None, "memory_swap_max_bytes": None,
                "verify_before_exec": "--verify-scope" in argv}
    expected_max = page_align_down(rss_limit_bytes)
    if argv[0] != "systemd-run":
        errors.append(f"{label}: guard scope launcher is {argv[0]!r}, expected 'systemd-run'")
    if "--verify-scope" not in argv:
        errors.append(f"{label}: guard scope does not verify the cgroup before exec")
    if swap_max != 0:
        errors.append(f"{label}: guard scope MemorySwapMax={swap_max}, must be 0 (hard non-swapping guard)")
    if memory_max is None:
        errors.append(f"{label}: guard scope carries no MemoryMax")
    else:
        if memory_max != expected_max:
            errors.append(f"{label}: guard scope MemoryMax={memory_max}, expected page-aligned {expected_max}")
        if memory_max > ceiling_bytes:
            errors.append(f"{label}: guard scope MemoryMax={memory_max} exceeds the RSS ceiling {ceiling_bytes}")
    return {
        "launcher": argv[0],
        "memory_max_bytes": memory_max,
        "memory_swap_max_bytes": swap_max,
        "verify_before_exec": "--verify-scope" in argv,
    }


def _kv_rates(kv_dtype: str) -> tuple[int, int, int]:
    """(sliding tokens fixed by the window, sliding bytes/token, full bytes/token)
    under the committed quant profile's KV math for google/gemma-4-12B-it."""
    q = quant_profile
    if kv_dtype == "bf16":
        sliding = q.SLIDING_LAYERS * q.SLIDING_KV_HEADS * q.SLIDING_HEAD_DIM * 2 * 2
        full = q.FULL_LAYERS * q.FULL_KV_HEADS * q.FULL_HEAD_DIM * 2 * 2
    elif kv_dtype == "q8_0":
        sliding = q.SLIDING_LAYERS * q.SLIDING_KV_HEADS * (q.SLIDING_HEAD_DIM // 32) * 34 * 2
        full = q.FULL_LAYERS * q.FULL_KV_HEADS * (q.FULL_HEAD_DIM // 32) * 34 * 2
    else:
        raise ValueError(f"unsupported ds_flash_target.kv_dtype: {kv_dtype!r}")
    return q.SLIDING_WINDOW, sliding, full


def _validate_hard_guards(
    config: Mapping[str, Any],
    errors: list[str],
    repo_root: Path,
    *,
    peak_bytes: int | None,
) -> dict[str, Any]:
    g = config.get("guards")
    target = config.get("ds_flash_target")
    base = config.get("base_model")
    if not isinstance(g, Mapping) or not isinstance(target, Mapping) or not isinstance(base, Mapping):
        errors.append("guards, ds_flash_target, and base_model must be objects")
        return {}
    report: dict[str, Any] = {}

    profile_name = g.get("profile")
    profile = PROFILES.get(profile_name) if isinstance(profile_name, str) else None
    if profile is None:
        errors.append(f"guards.profile must name a known G27 guard profile {sorted(PROFILES)}")
        return {}
    mb = config.get("memory_budget")
    mb_name = mb.get("memory_guard_profile") if isinstance(mb, Mapping) else None
    if mb_name != profile_name:
        errors.append(f"guards.profile ({profile_name!r}) must equal memory_budget.memory_guard_profile ({mb_name!r})")

    # Every declared constant must equal what the guard module computes.
    ceiling = rss_budget_bytes(profile)
    if g.get("rss_ceiling_bytes") != ceiling:
        errors.append(f"guards.rss_ceiling_bytes ({g.get('rss_ceiling_bytes')}) must equal rss_budget_bytes({profile_name}) = {ceiling}")
    if g.get("desktop_reserve_bytes") != profile.desktop_reserve_bytes:
        errors.append(
            f"guards.desktop_reserve_bytes ({g.get('desktop_reserve_bytes')}) must equal the guard profile's "
            f"{profile.desktop_reserve_bytes}"
        )
    if g.get("kv_block_tokens") != KV_BLOCK_TOKENS:
        errors.append(f"guards.kv_block_tokens ({g.get('kv_block_tokens')}) must equal the guard's {KV_BLOCK_TOKENS}")
    if g.get("min_context_tokens") != MIN_CONTEXT_TOKENS:
        errors.append(f"guards.min_context_tokens ({g.get('min_context_tokens')}) must equal the guard's {MIN_CONTEXT_TOKENS}")
    if g.get("swap_max_bytes") != 0:
        errors.append(f"guards.swap_max_bytes must be 0, got {g.get('swap_max_bytes')!r}")
    if g.get("policy") != "fail-closed":
        errors.append("guards.policy must be 'fail-closed': a refused plan is never retried unguarded")
    scope_cfg = g.get("scope")
    if not isinstance(scope_cfg, Mapping):
        errors.append("guards.scope must be an object")
        scope_cfg = {}
    if scope_cfg.get("memory_swap_max_bytes") != 0:
        errors.append(f"guards.scope.memory_swap_max_bytes must be 0, got {scope_cfg.get('memory_swap_max_bytes')!r}")
    if scope_cfg.get("verify_before_exec") is not True:
        errors.append("guards.scope.verify_before_exec must be true")
    if scope_cfg.get("launcher") != "systemd-run" or scope_cfg.get("backend") != "cgroup-v2":
        errors.append("guards.scope must launch systemd-run over cgroup-v2 (the guard's only enforced backend)")

    report.update({
        "profile": profile_name,
        "policy": g.get("policy"),
        "rss_ceiling_bytes": ceiling,
        "desktop_reserve_bytes": profile.desktop_reserve_bytes,
        "kv_block_tokens": KV_BLOCK_TOKENS,
        "min_context_tokens": MIN_CONTEXT_TOKENS,
        "swap_max_bytes": 0,
    })

    # Training: the deterministic peak must sit under the guard's RSS ceiling,
    # and the scope built for it must be swap-free and no larger than the ceiling.
    if peak_bytes is None:
        errors.append("guards: training peak unavailable; the memory estimate did not complete")
    else:
        headroom = ceiling - peak_bytes
        if headroom < 0:
            errors.append(
                f"training peak ({peak_bytes} B / {peak_bytes / GIB:.2f} GiB) exceeds the guard's hard RSS ceiling "
                f"({ceiling} B / {ceiling / GIB:.2f} GiB); the pool budgets in memory_budget.profiles do not relax it"
            )
        report["training"] = {
            "peak_bytes": peak_bytes,
            "rss_headroom_bytes": headroom,
            "scope": _scope_proof(peak_bytes, ceiling, "training scope", errors),
        }

    # Serving: the DS-Flash plan through size_kv_rss.
    try:
        serving = _validate_ds_flash_plan(config, target, base, repo_root, profile=profile, ceiling=ceiling)
    except ValueError as exc:
        errors.append(f"ds_flash_target: {exc}")
        return report
    errors.extend(serving.pop("_errors"))
    if serving.get("fits") and target.get("fits_16gb") is not True:
        errors.append("ds_flash_target.fits_16gb must be true when the guard admits the plan")
    report["serving"] = serving
    return report


def _validate_ds_flash_plan(
    config: Mapping[str, Any],
    target: Mapping[str, Any],
    base: Mapping[str, Any],
    repo_root: Path,
    *,
    profile: Any,
    ceiling: int,
) -> dict[str, Any]:
    errors: list[str] = []
    kv_dtype = target.get("kv_dtype")
    if not isinstance(kv_dtype, str):
        raise ValueError("kv_dtype must be a string")
    window, sliding_rate, full_rate = _kv_rates(kv_dtype)
    context = target.get("context_tokens")
    if not _is_int(context) or context <= 0:
        raise ValueError(f"context_tokens must be a positive integer, got {context!r}")
    if context % KV_BLOCK_TOKENS != 0:
        errors.append(f"context_tokens ({context}) must be a multiple of the guard's KV block {KV_BLOCK_TOKENS}")

    # The drafter comes from the committed lightweight profile, never from this file.
    profile_rel = _safe_rel_path(target.get("speculator_profile"), "ds_flash_target.speculator_profile")
    light = kv_sizer.load_profile(repo_root / profile_rel)
    drafter_id = target.get("speculator_profile_id")
    drafter = next((m for m in light["models"] if m.get("id") == drafter_id), None)
    if drafter is None:
        raise ValueError(
            f"speculator_profile_id {drafter_id!r} is not in {profile_rel}: {[m.get('id') for m in light['models']]}"
        )
    drafter_weights = drafter["weights_bytes"]
    drafter_kv_per_token = kv_sizer.kv_per_token_bytes(drafter)
    drafter_kv_fixed = kv_sizer.swa_fixed_bytes(drafter, context)

    # The served weights come from the committed quant receipt the base model cites.
    arch = base.get("architecture")
    if not isinstance(arch, Mapping) or not isinstance(arch.get("weight_source_receipt"), str):
        raise ValueError("base_model.architecture.weight_source_receipt must name the quant receipt")
    receipt = _read_json_mapping(repo_root / _safe_rel_path(arch["weight_source_receipt"], "weight_source_receipt"), "weight_source_receipt")
    serving_quant = target.get("serving_quant")
    artifacts = receipt.get("quant_artifacts")
    artifact = artifacts.get(serving_quant) if isinstance(artifacts, Mapping) else None
    if not isinstance(artifact, Mapping) or not _is_int(artifact.get("weights_bytes")):
        raise ValueError(f"serving_quant {serving_quant!r} is not a measured artifact in {arch['weight_source_receipt']}")
    weights = artifact["weights_bytes"]
    if weights != arch.get("quant_4bit_weight_bytes"):
        errors.append(
            f"serving_quant {serving_quant} weighs {weights} B in the receipt; the config's "
            f"architecture.quant_4bit_weight_bytes is {arch.get('quant_4bit_weight_bytes')}"
        )

    # Decompose the hybrid KV exactly as the quant profile computes it: the
    # sliding layers are fixed at the window, the full layers grow per token.
    sliding_tokens = min(context, window)
    sliding_fixed = sliding_tokens * sliding_rate
    model_kv_bytes = sliding_fixed + context * full_rate
    if context % KV_BLOCK_TOKENS == 0 and context <= quant_profile.MAX_POSITION_EMBEDDINGS:
        reference = quant_profile.kv_bytes(context, kv_dtype)
        if reference != model_kv_bytes:
            errors.append(
                f"KV decomposition ({model_kv_bytes} B) disagrees with the quant profile's kv_bytes ({reference} B)"
            )

    per_token = full_rate + drafter_kv_per_token
    extra = sliding_fixed + drafter_weights + drafter_kv_fixed
    fp = size_kv_rss(
        profile,
        weights_bytes=weights,
        kv_bytes_per_token=per_token,
        requested_context=context,
        extra_bytes=extra,
    )
    if not fp.fits:
        errors.append(f"the 16 GB guard refuses the DS-Flash plan: {fp.reason}")
    elif fp.context_tokens != context:
        errors.append(
            f"the guard holds only {fp.context_tokens} of the {context} target context tokens "
            f"(profile cap {profile.max_context_tokens}); lower ds_flash_target.context_tokens to what it admits"
        )
    if fp.fits and fp.context_tokens < MIN_CONTEXT_TOKENS:
        errors.append(f"the DS-Flash plan holds {fp.context_tokens} tokens, under the guard's {MIN_CONTEXT_TOKENS} minimum")

    serving = {
        "serving_quant": serving_quant,
        "speculator": target.get("speculator"),
        "speculator_profile_id": drafter_id,
        "speculator_weights_bytes": drafter_weights,
        "speculator_kv_bytes_per_token": drafter_kv_per_token,
        "speculator_kv_fixed_bytes": drafter_kv_fixed,
        "kv_dtype": kv_dtype,
        "context_tokens": context,
        "model_kv_bytes": model_kv_bytes,
        "kv_bytes_per_token": per_token,
        "weights_bytes": fp.weights_bytes,
        "extra_bytes": fp.extra_bytes,
        "workspace_bytes": fp.workspace_bytes,
        "guard_context_tokens": fp.context_tokens,
        "guard_kv_bytes": fp.kv_bytes,
        "required_bytes": fp.required_bytes,
        "rss_limit_bytes": fp.rss_limit_bytes,
        "budget_bytes": fp.budget_bytes,
        "fits": fp.fits,
        "reason": fp.reason,
        "rss_headroom_bytes": ceiling - fp.required_bytes,
    }
    if fp.fits:
        serving["scope"] = _scope_proof(fp.rss_limit_bytes, ceiling, "serving scope", errors)
    serving["_errors"] = errors
    return serving


# ---- the report ------------------------------------------------------------------------


def validate_config(
    config: Any,
    *,
    repo_root: Path = REPO_ROOT,
    schema: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed validation of a G27 compact 12B-30B config mapping. Every gate
    runs; every failure is collected so an author sees all of them at once."""
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "goal": "G27",
        "verdict": "FAIL",
        "status": "fail",
        "checks": [],
        "errors": [],
        "tier": {},
        "guards": {},
        "contamination_audit": {},
        "memory": {},
        "upper_band_reference": {},
    }
    if not isinstance(config, Mapping):
        report["errors"] = ["config root must be a mapping"]
        report["checks"].append({"check": "schema", "pass": False, "detail": "config root must be a mapping"})
        return report
    report["selected_family"] = str(config.get("selected_family") or "")
    tier = config.get("tier")
    report["tier"] = dict(tier) if isinstance(tier, Mapping) else {}

    errors: list[str] = []

    def record(name: str, section: list[str]) -> None:
        errors.extend(section)
        report["checks"].append({"check": name, "pass": not section, "detail": "; ".join(section[:5]) or None})

    # 1. schema
    if schema is None:
        schema = load_schema(repo_root / SCHEMA_REL)
    section = []
    if config.get("schema") != CONFIG_SCHEMA:
        section.append(f"expected schema {CONFIG_SCHEMA!r}, got {config.get('schema')!r}")
    if config.get("goal") != "G27":
        section.append(f"expected goal 'G27', got {config.get('goal')!r}")
    section += schema_errors(config, schema)
    record("schema", section)

    # 2. band, model, dataset
    section = []
    _validate_base_and_band(config, section, repo_root)
    dataset_verified = _validate_domain_and_dataset(config, section, repo_root)
    record("band_model_dataset", section)

    # 3. zero-data-leak audit
    section = []
    audit = _validate_contamination_audit(config, section, repo_root, dataset_verified=dataset_verified)
    report["contamination_audit"] = audit
    record("contamination_audit", section)

    # 4. training knobs
    section = []
    _validate_training_knobs(config, section)
    record("training_knobs", section)

    # 5. memory and the upper band
    section = []
    mem_report, upper_report = _validate_memory_and_upper_band(config, section)
    report["memory"] = mem_report
    report["upper_band_reference"] = upper_report
    record("memory_budget", section)

    # 6. hard guards
    section = []
    peak = mem_report.get("peak_bytes") if isinstance(mem_report, Mapping) else None
    report["guards"] = _validate_hard_guards(config, section, repo_root, peak_bytes=peak)
    record("hard_guards", section)

    report["errors"] = errors
    report["verdict"] = "PASS" if not errors else "FAIL"
    report["status"] = "pass" if not errors else "fail"
    return report


def validate_config_file(
    path: Path,
    *,
    repo_root: Path = REPO_ROOT,
    schema_path: Path | None = None,
) -> dict[str, Any]:
    data = load_config_document(path)
    schema = load_schema(schema_path or DEFAULT_SCHEMA)
    report = validate_config(data, repo_root=repo_root, schema=schema)
    report["config_path"] = str(path)
    report["config_sha256"] = sha256_file(path)
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate the G27 compact 12B-30B 16 GB domain-specialization config.")
    sub = parser.add_subparsers(dest="command", required=True)
    val = sub.add_parser("validate", help="Validate schema, corpus pin, leak audit, 16 GB memory, and hard guards.")
    val.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to the config (.yaml, .yml or .json).")
    val.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA, help="JSON Schema (Draft 2020-12) to validate against.")
    val.add_argument("--receipt", type=Path, default=None, help="Write the full validation receipt to this path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "validate":
        try:
            report = validate_config_file(args.config, schema_path=args.schema)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            print(f"ERROR: could not load {args.config}: {exc}", file=sys.stderr)
            return 2
        text = json.dumps(report, indent=2) + "\n"
        if args.receipt:
            try:
                args.receipt.parent.mkdir(parents=True, exist_ok=True)
                args.receipt.write_text(text, encoding="utf-8")
            except OSError as exc:
                print(f"ERROR: cannot write receipt {args.receipt}: {exc}", file=sys.stderr)
                return 2
        print(text, end="")
        if report["verdict"] != "PASS":
            for err in report["errors"]:
                print(f"g27-compact-config: REFUSED: {err}", file=sys.stderr)
            return 1
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
