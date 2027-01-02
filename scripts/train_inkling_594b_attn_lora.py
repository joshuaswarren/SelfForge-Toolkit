#!/usr/bin/env python3
"""G21 Attention-Only QKV (rank 8) LoRA trainer for 594B Inkling 2 Small.

Gates every training run on the zero-contamination trace audit
(``scripts/clean_trace_loader.py``) across all four required trace manifests
(``kernel``, ``inference``, ``rsi``, ``remnic``) before allocating or updating
any model weights. If any trace fails the contamination or integrity probe, the
trainer refuses to start (exit 44) and writes a logged JSON receipt naming the
offending trace IDs.

When the audit passes, trains an Attention-Only LoRA adapter (rank 8, QKV
projections only) on a structurally faithful mock 594B Inkling 2 Small MoE stub
with every non-attention and non-QKV weight frozen, then writes a
PEFT-compatible adapter checkpoint (``adapter_config.json``,
``adapter_model.safetensors``), a deterministic ``train_receipt.json`` carrying
the passing contamination audit, and a GNU-compatible ``SHA256SUMS`` file.

Usage::

    python3 scripts/train_inkling_594b_attn_lora.py --audit-only
    python3 scripts/train_inkling_594b_attn_lora.py --mock-stub --out-dir out/ckpt
    python3 scripts/train_inkling_594b_attn_lora.py --verify out/ckpt
    (cd out/ckpt && sha256sum -c SHA256SUMS)

Exit 0 on success, 44 on refusal. A refused or failed run never leaves a
partial checkpoint directory behind.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT_PATH = _SCRIPTS_DIR.parent
for _path in (str(_REPO_ROOT_PATH), str(_SCRIPTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import clean_trace_loader  # noqa: E402
from selfforge import lora_scope, tensor_xray  # noqa: E402

SCHEMA = "selfforge-g21-inkling-594b-attn-lora/1"
CONTAMINATION_GATE_SCHEMA = "selfforge-g21-contamination-gate/1"
TRACE_MANIFEST_SCHEMA = "selfforge-g21-trace-manifests/1"
REQUIRED_TRACE_KINDS = ("kernel", "inference", "rsi", "remnic")
DEFAULT_TRACE_MANIFEST = _REPO_ROOT_PATH / "configs" / "g21-trace-manifests.json"
INKLING_2_SMALL_MODEL = "accounts/fireworks/models/inkling-2-small"
DECLARED_594B_PARAMETERS = 594_000_000_000
REQUIRED_LORA_RANK = 8
REFUSE = 44

QKV_PROJECTION_NAMES = frozenset({
    "q_proj",
    "k_proj",
    "v_proj",
    "qkv_proj",
    "qkv",
    "query_key_value",
    "Wqkv",
})
# Matches text-stack attention QKV projections only; deliberately excludes o_proj,
# out_proj, dense, MLP/MoE experts, routers, embeddings, norms, vision, and MTP.
QKV_PROJECTION_RE = re.compile(
    r"(?:(?:model\.)?(?:language_model|text_model)\.(?:model\.)?|model\.|transformer\.)?"
    r"layers\.(\d+)\.(?:self_attn|attention|attn)\."
    r"(q_proj|k_proj|v_proj|qkv_proj|qkv|query_key_value|Wqkv)$"
)
_SHA256_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")
ARTIFACT_FILES = ("adapter_config.json", "adapter_model.safetensors", "train_receipt.json")


class Refused(ValueError):
    """Input, configuration, freeze invariant, or checkpoint verification failed."""


class ContaminationGateFailed(Refused):
    """Zero-contamination trace audit failed; carries the logged failure receipt."""

    def __init__(self, message: str, receipt: dict[str, Any]) -> None:
        super().__init__(message)
        self.receipt = receipt


# ---- Zero-contamination trace audit gate -----------------------------------


def _resolve_manifest_path(raw: str, manifest_path: Path) -> str:
    candidate = Path(raw)
    if candidate.is_absolute():
        return str(candidate)
    repo_candidate = _REPO_ROOT_PATH / candidate
    if repo_candidate.exists():
        return str(repo_candidate)
    return str(manifest_path.parent / candidate)


def load_trace_manifest(path: Path) -> tuple[dict[str, list[str]], list[str]]:
    """Load kernel/inference/rsi/remnic trace manifest paths and optional default_train."""
    if not path.is_file():
        raise Refused(f"trace manifest not found: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise Refused(f"trace manifest {path} is not valid JSON: {exc}") from None
    if not isinstance(doc, dict) or doc.get("schema") != TRACE_MANIFEST_SCHEMA:
        raise Refused(f"trace manifest {path} must carry schema {TRACE_MANIFEST_SCHEMA!r}")
    manifests = doc.get("manifests")
    if not isinstance(manifests, dict):
        raise Refused(f"trace manifest {path} missing 'manifests' mapping")

    resolved: dict[str, list[str]] = {}
    for kind in REQUIRED_TRACE_KINDS:
        raw_list = manifests.get(kind, [])
        if not isinstance(raw_list, list) or not all(isinstance(p, str) and p.strip() for p in raw_list):
            raise Refused(f"trace manifest {path} field manifests.{kind} must be a list of paths")
        resolved[kind] = [_resolve_manifest_path(p, path) for p in raw_list]

    default_train_raw = doc.get("default_train", [])
    if not isinstance(default_train_raw, list) or not all(isinstance(p, str) and p.strip() for p in default_train_raw):
        raise Refused(f"trace manifest {path} field default_train must be a list of paths")
    default_train = [_resolve_manifest_path(p, path) for p in default_train_raw]
    return resolved, default_train


def _write_audit_receipt(path: Path, receipt: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _failure_receipt(
    *,
    reason: str,
    offending_trace_ids: Sequence[str] = (),
    offending_by_kind: Mapping[str, list[str]] | None = None,
    read: int = 0,
    overlapping: int = 0,
    train: Mapping[str, Any] | None = None,
    kinds: Mapping[str, Any] | None = None,
    manifest_path: str | None = None,
) -> dict[str, Any]:
    return {
        "schema": CONTAMINATION_GATE_SCHEMA,
        "probe_schema": clean_trace_loader.SCHEMA,
        "goal": "G21",
        "ok": False,
        "training_started": False,
        "reason": reason,
        "required_kinds": list(REQUIRED_TRACE_KINDS),
        "manifest_path": manifest_path,
        "read": read,
        "overlapping": overlapping,
        "offending_trace_ids": sorted(set(offending_trace_ids)),
        "offending_by_kind": dict(offending_by_kind or {}),
        "train": dict(train) if train is not None else None,
        "kinds": dict(kinds) if kinds is not None else {},
    }


def run_contamination_gate(
    inputs: Mapping[str, Sequence[str]],
    train_paths: Sequence[str],
    *,
    manifest_path: str | None = None,
) -> dict[str, Any]:
    """Run the four-manifest zero-contamination trace probe; raise ContaminationGateFailed on any failure."""
    missing = [kind for kind in REQUIRED_TRACE_KINDS if not inputs.get(kind)]
    if missing:
        reason = f"missing required trace manifest kind(s): {', '.join(missing)}"
        raise ContaminationGateFailed(reason, _failure_receipt(reason=reason, manifest_path=manifest_path))
    if not train_paths:
        reason = "contamination audit requires at least one training corpus path (--train or --dataset)"
        raise ContaminationGateFailed(reason, _failure_receipt(reason=reason, manifest_path=manifest_path))

    ordered_inputs = {kind: list(inputs[kind]) for kind in REQUIRED_TRACE_KINDS}
    try:
        report = clean_trace_loader.load(ordered_inputs, list(train_paths))
    except (OSError, ValueError) as exc:
        offending = list(exc.offending_trace_ids) if isinstance(exc, clean_trace_loader.Refused) else []
        suffix = f"; offending trace IDs: {', '.join(offending)}" if offending else ""
        reason = f"contamination probe refused input: {exc}{suffix}"
        raise ContaminationGateFailed(
            reason,
            _failure_receipt(reason=reason, offending_trace_ids=offending, manifest_path=manifest_path),
        ) from None

    kinds_out: dict[str, Any] = {}
    offending_by_kind: dict[str, list[str]] = {}
    for kind in REQUIRED_TRACE_KINDS:
        kdata = report["kinds"][kind]
        kind_ids = list(kdata.get("offending_trace_ids", ()))
        if kind_ids:
            offending_by_kind[kind] = kind_ids
        kinds_out[kind] = {
            "files": kdata["files"],
            "rows": kdata["rows"],
            "unscreened": kdata["unscreened"],
            "boilerplate_rows": kdata["boilerplate_rows"],
            "overlapping": len(kdata["overlaps"]),
            "offending_trace_ids": kind_ids,
        }
        if kdata["overlaps"]:
            kinds_out[kind]["overlaps"] = kdata["overlaps"]

    all_offending = list(report.get("offending_trace_ids", ()))
    if not report.get("ok") or report.get("overlapping", 0) > 0 or all_offending:
        failed_kinds = ", ".join(sorted(offending_by_kind)) or "unknown"
        id_preview = ", ".join(all_offending[:20])
        if len(all_offending) > 20:
            id_preview += f", ... (+{len(all_offending) - 20} more)"
        reason = (
            f"contamination probe failed: {report['overlapping']} trace(s) failed across {failed_kinds}; "
            f"offending trace IDs: {id_preview}"
        )
        raise ContaminationGateFailed(
            reason,
            _failure_receipt(
                reason=reason,
                offending_trace_ids=all_offending,
                offending_by_kind=offending_by_kind,
                read=report["read"],
                overlapping=report["overlapping"],
                train=report["train"],
                kinds=kinds_out,
                manifest_path=manifest_path,
            ),
        )

    return {
        "schema": CONTAMINATION_GATE_SCHEMA,
        "probe_schema": clean_trace_loader.SCHEMA,
        "goal": "G21",
        "ok": True,
        "required_kinds": list(REQUIRED_TRACE_KINDS),
        "manifest_path": manifest_path,
        "read": report["read"],
        "overlapping": 0,
        "offending_trace_ids": [],
        "offending_by_kind": {},
        "train": report["train"],
        "kinds": kinds_out,
    }


def resolve_audit_inputs(args: argparse.Namespace) -> tuple[dict[str, list[str]], list[str], str | None]:
    """Resolve the four trace manifest kinds and audited training corpus paths from CLI args."""
    explicit_kinds = {
        kind: list(getattr(args, kind))
        for kind in REQUIRED_TRACE_KINDS
        if getattr(args, kind, None)
    }
    manifest_used: str | None = None
    manifest_inputs: dict[str, list[str]] = {}
    default_train: list[str] = []

    if args.trace_manifest is not None:
        manifest_inputs, default_train = load_trace_manifest(args.trace_manifest)
        manifest_used = str(args.trace_manifest)
    elif not explicit_kinds:
        manifest_inputs, default_train = load_trace_manifest(DEFAULT_TRACE_MANIFEST)
        manifest_used = str(DEFAULT_TRACE_MANIFEST)

    inputs = {kind: explicit_kinds.get(kind, manifest_inputs.get(kind, [])) for kind in REQUIRED_TRACE_KINDS}

    train_paths: list[str] = list(args.train or ())
    if args.dataset is not None:
        ds_str = str(args.dataset)
        if ds_str not in train_paths:
            train_paths.append(ds_str)
    elif not train_paths:
        train_paths = list(default_train)

    return inputs, train_paths, manifest_used


# ---- Mock 594B Inkling 2 Small MoE stub ------------------------------------


@dataclass(frozen=True)
class Inkling594BStubConfig:
    """Scaled-down structural stub mirroring Inkling 2 Small (594B MoE) layout."""

    model_type: str = "inkling_2_small_moe"
    base_model_name_or_path: str = INKLING_2_SMALL_MODEL
    declared_total_parameters: int = DECLARED_594B_PARAMETERS
    is_mock_stub: bool = True
    num_hidden_layers: int = 2
    hidden_size: int = 32
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    intermediate_size: int = 64
    num_experts: int = 4
    num_experts_per_tok: int = 2
    vocab_size: int = 128
    layer_types: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        pos_ints = (
            ("num_hidden_layers", self.num_hidden_layers),
            ("hidden_size", self.hidden_size),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("intermediate_size", self.intermediate_size),
            ("num_experts", self.num_experts),
            ("num_experts_per_tok", self.num_experts_per_tok),
            ("vocab_size", self.vocab_size),
        )
        for name, value in pos_ints:
            if type(value) is not int or value <= 0:
                raise Refused(f"{name} must be a positive integer, got {value!r}")
        if self.hidden_size % self.num_attention_heads != 0:
            raise Refused("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise Refused("num_attention_heads must be divisible by num_key_value_heads")
        if self.num_experts_per_tok > self.num_experts:
            raise Refused("num_experts_per_tok cannot exceed num_experts")
        if self.layer_types is not None and len(self.layer_types) != self.num_hidden_layers:
            raise Refused("layer_types length must equal num_hidden_layers")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if data["layer_types"] is not None:
            data["layer_types"] = list(data["layer_types"])
        return data


class InklingGQA(nn.Module):
    """Grouped-query causal self-attention with unfused q/k/v/o projections."""

    def __init__(self, cfg: Inkling594BStubConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = hidden.shape
        q = self.q_proj(hidden).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        repeat = self.num_heads // self.num_kv_heads
        if repeat > 1:
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        mask = torch.triu(torch.ones((seq_len, seq_len), device=hidden.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class InklingExpertMLP(nn.Module):
    """SwiGLU FFN used for routed experts and the shared expert."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class InklingMoEBlock(nn.Module):
    """Top-k sparse MoE FFN with a shared expert (all frozen during attention-only LoRA)."""

    def __init__(self, cfg: Inkling594BStubConfig) -> None:
        super().__init__()
        self.top_k = cfg.num_experts_per_tok
        self.router = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [InklingExpertMLP(cfg.hidden_size, cfg.intermediate_size) for _ in range(cfg.num_experts)]
        )
        self.shared_expert = InklingExpertMLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.router(hidden)
        topk_vals, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)
        weights = torch.softmax(topk_vals, dim=-1)
        routed = torch.zeros_like(hidden)
        for expert_id, expert in enumerate(self.experts):
            expert_out = expert(hidden)
            gate = torch.where(topk_idx == expert_id, weights, torch.zeros_like(weights)).sum(dim=-1, keepdim=True)
            routed = routed + gate * expert_out
        return routed + self.shared_expert(hidden)


class InklingDecoderLayer(nn.Module):
    def __init__(self, cfg: Inkling594BStubConfig) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(cfg.hidden_size)
        self.self_attn = InklingGQA(cfg)
        self.post_attention_layernorm = nn.LayerNorm(cfg.hidden_size)
        self.mlp = InklingMoEBlock(cfg)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.self_attn(self.input_layernorm(hidden))
        hidden = hidden + self.mlp(self.post_attention_layernorm(hidden))
        return hidden


class InklingBackbone(nn.Module):
    def __init__(self, cfg: Inkling594BStubConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([InklingDecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = nn.LayerNorm(cfg.hidden_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        return self.norm(hidden)


class MockInkling594BModel(nn.Module):
    """Deterministic mock 594B Inkling 2 Small causal LM stub for local/CI verification."""

    def __init__(self, config: Inkling594BStubConfig | None = None, *, seed: int = 42) -> None:
        super().__init__()
        self.config = config or Inkling594BStubConfig()
        torch.manual_seed(seed)
        self.model = InklingBackbone(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden = self.model(input_ids)
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        return logits, loss


# ---- Attention-Only QKV LoRA attachment & freeze audit ---------------------


class LoRALinear(nn.Module):
    """PEFT-layout low-rank adapter wrapping a frozen ``nn.Linear`` base projection."""

    def __init__(
        self,
        base_layer: nn.Linear,
        *,
        rank: int,
        alpha: float,
        generator: torch.Generator,
    ) -> None:
        super().__init__()
        base_layer.requires_grad_(False)
        self.base_layer = base_layer
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = self.alpha / float(rank)
        self.lora_A = nn.Linear(base_layer.in_features, rank, bias=False, dtype=torch.float32)
        self.lora_B = nn.Linear(rank, base_layer.out_features, bias=False, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5), generator=generator)
        nn.init.zeros_(self.lora_B.weight)
        self.lora_A.weight.requires_grad_(True)
        self.lora_B.weight.requires_grad_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        delta = self.lora_B(self.lora_A(x.to(self.lora_A.weight.dtype))) * self.scale
        return base_out + delta.to(base_out.dtype)


def _set_submodule(root: nn.Module, path: str, module: nn.Module) -> None:
    parent_path, sep, attr = path.rpartition(".")
    parent = root.get_submodule(parent_path) if sep else root
    setattr(parent, attr, module)


def classify_qkv_module(name: str) -> tuple[bool, int | None, str | None]:
    """Return ``(is_qkv_attention_projection, layer_index, proj_name)``."""
    hit = QKV_PROJECTION_RE.fullmatch(lora_scope.normalize_peft_module(name))
    if hit is None:
        return False, None, None
    return True, int(hit[1]), hit[2]


def _allowed_full_attention_layers(model: nn.Module) -> set[int] | None:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    try:
        hybrid, layers = lora_scope.text_layer_schedule(cfg)
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    if hybrid and layers is None:
        raise Refused("hybrid model requires a declared full-attention layer schedule")
    return layers


def apply_attention_qkv_lora(
    model: nn.Module,
    *,
    rank: int = REQUIRED_LORA_RANK,
    alpha: float = 16.0,
    seed: int = 42,
) -> dict[str, LoRALinear]:
    """Freeze every model weight and attach rank-8 LoRA to QKV projections only."""
    if type(rank) is not int or rank != REQUIRED_LORA_RANK:
        raise Refused(f"G21 requires LoRA rank {REQUIRED_LORA_RANK}, got {rank!r}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha <= 0:
        raise Refused(f"lora_alpha must be positive and finite, got {alpha!r}")

    model.requires_grad_(False)
    allowed_layers = _allowed_full_attention_layers(model)
    generator = torch.Generator().manual_seed(seed)

    candidates: list[tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        is_qkv, layer_idx, _ = classify_qkv_module(name)
        if not is_qkv:
            continue
        if allowed_layers is not None and layer_idx not in allowed_layers:
            continue
        candidates.append((name, module))

    if not candidates:
        raise Refused("no eligible attention QKV nn.Linear projections found on model")

    attached: dict[str, LoRALinear] = {}
    for name, linear in candidates:
        wrapper = LoRALinear(linear, rank=rank, alpha=float(alpha), generator=generator)
        _set_submodule(model, name, wrapper)
        attached[name] = wrapper

    audit = audit_freeze_state(model, attached)
    if audit["non_attention_trainable_count"] != 0 or audit["non_qkv_trainable_count"] != 0:
        raise Refused(f"freeze audit failed after LoRA attachment: {audit}")
    return attached


def audit_freeze_state(model: nn.Module, attached: Mapping[str, LoRALinear]) -> dict[str, Any]:
    """Count frozen vs trainable parameters and verify only QKV LoRA factors train."""
    expected_trainable = {
        f"{path}.{side}.weight"
        for path in attached
        for side in ("lora_A", "lora_B")
    }
    total_params = 0
    trainable_params = 0
    frozen_params = 0
    observed_trainable_tensors = 0
    non_attention_trainable: list[str] = []
    non_qkv_trainable: list[str] = []

    for name, param in model.named_parameters():
        numel = int(param.numel())
        total_params += numel
        if not param.requires_grad:
            frozen_params += numel
            continue
        trainable_params += numel
        observed_trainable_tensors += 1
        if name not in expected_trainable:
            non_qkv_trainable.append(name)
        base_mod = name.removesuffix(".lora_A.weight").removesuffix(".lora_B.weight")
        is_attn, _ = lora_scope.classify_lora_module(base_mod)
        if not is_attn:
            non_attention_trainable.append(name)

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "frozen_parameters": frozen_params,
        "trainable_tensor_count": observed_trainable_tensors,
        "non_attention_trainable_count": len(non_attention_trainable),
        "non_qkv_trainable_count": len(non_qkv_trainable),
        "unexpected_trainable": sorted(set(non_attention_trainable) | set(non_qkv_trainable)),
    }


def frozen_weights_sha256(model: nn.Module) -> str:
    """Deterministic digest over all frozen parameter tensors in sorted name order."""
    digest = hashlib.sha256()
    for name, param in sorted(model.named_parameters()):
        if param.requires_grad:
            continue
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(param.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


# ---- Training data & loop --------------------------------------------------


def _row_text(row: Mapping[str, Any]) -> str:
    if isinstance(row.get("messages"), list):
        parts = [
            f"{m.get('role', '')}:{m.get('content', '')}"
            for m in row["messages"]
            if isinstance(m, Mapping)
        ]
        if parts:
            return "\n".join(parts)
    if isinstance(row.get("prompt"), str) and isinstance(row.get("response"), str):
        return f"{row['prompt']}\n{row['response']}"
    if isinstance(row.get("text"), str):
        return row["text"]
    raise Refused("dataset row must carry messages, prompt/response, or text")


def _encode_bytes_to_ids(text: str, *, vocab_size: int, seq_len: int) -> list[int]:
    raw = text.encode("utf-8")
    if not raw:
        raise Refused("dataset row text is empty")
    ids = [byte % vocab_size for byte in raw]
    if len(ids) < seq_len:
        reps = (seq_len + len(ids) - 1) // len(ids)
        ids = (ids * reps)[:seq_len]
    return ids[:seq_len]


def load_dataset_batches(
    path: Path,
    *,
    vocab_size: int,
    steps: int,
    batch_size: int,
    seq_len: int,
) -> tuple[list[torch.Tensor], int, str]:
    """Deterministically encode a JSONL file into token batches for stub training."""
    raw = path.read_bytes()
    dataset_sha = hashlib.sha256(raw).hexdigest()
    sequences: list[list[int]] = []
    for lineno, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise Refused(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise Refused(f"{path}:{lineno}: expected JSON object")
        sequences.append(_encode_bytes_to_ids(_row_text(row), vocab_size=vocab_size, seq_len=seq_len))
    if not sequences:
        raise Refused(f"{path}: no dataset rows found")

    batches: list[torch.Tensor] = []
    cursor = 0
    for _ in range(steps):
        chunk = []
        for _ in range(batch_size):
            chunk.append(sequences[cursor % len(sequences)])
            cursor += 1
        batches.append(torch.tensor(chunk, dtype=torch.long))
    return batches, len(sequences), dataset_sha


def build_synthetic_batches(
    *,
    vocab_size: int,
    steps: int,
    batch_size: int,
    seq_len: int,
    seed: int,
) -> list[torch.Tensor]:
    """Deterministic seeded token batches for offline mock-stub training."""
    gen = torch.Generator().manual_seed(seed + 1000)
    return [
        torch.randint(0, vocab_size, (batch_size, seq_len), generator=gen, dtype=torch.long)
        for _ in range(steps)
    ]


def train_loop(
    model: nn.Module,
    attached: Mapping[str, LoRALinear],
    batches: Sequence[torch.Tensor],
    *,
    lr: float = 1e-2,
) -> dict[str, Any]:
    """Run deterministic AdamW steps over QKV LoRA parameters only."""
    if not batches:
        raise Refused("training requires at least one batch")
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
        raise Refused(f"lr must be positive and finite, got {lr!r}")

    trainable = [param for param in model.parameters() if param.requires_grad]
    if not trainable:
        raise Refused("no trainable LoRA parameters found")

    optimizer = torch.optim.AdamW(trainable, lr=float(lr), betas=(0.9, 0.95), weight_decay=0.0)
    model.train()
    curve: list[dict[str, Any]] = []

    for step_idx, input_ids in enumerate(batches, 1):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(input_ids, labels=input_ids)
        if loss is None:
            raise Refused("model returned no loss")
        loss_val = float(loss.detach().item())
        if not math.isfinite(loss_val):
            raise Refused(f"non-finite loss at step {step_idx}: {loss_val}")
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).detach().item())
        if not math.isfinite(grad_norm):
            raise Refused(f"non-finite gradient norm at step {step_idx}: {grad_norm}")
        optimizer.step()
        curve.append({
            "step": step_idx,
            "loss": round(loss_val, 6),
            "grad_norm": round(grad_norm, 6),
            "finite": True,
        })

    # Verify every frozen parameter received zero gradients and every LoRA tensor stayed finite.
    for name, param in model.named_parameters():
        if not param.requires_grad and param.grad is not None:
            raise Refused(f"frozen parameter {name} unexpectedly received a gradient")
    for target, wrapper in attached.items():
        if not torch.isfinite(wrapper.lora_A.weight).all() or not torch.isfinite(wrapper.lora_B.weight).all():
            raise Refused(f"non-finite LoRA weights produced for {target}")

    return {
        "steps": len(curve),
        "lr": float(lr),
        "initial_loss": curve[0]["loss"],
        "final_loss": curve[-1]["loss"],
        "loss_curve": curve,
        "all_losses_finite": True,
        "all_lora_tensors_finite": True,
    }


# ---- Checkpoint serialization & verification -------------------------------


def adapter_state_dict(attached: Mapping[str, LoRALinear]) -> dict[str, torch.Tensor]:
    """Build PEFT-compatible ``adapter_model.safetensors`` tensor dict in sorted key order."""
    tensors: dict[str, torch.Tensor] = {}
    for path in sorted(attached):
        wrapper = attached[path]
        prefix = f"base_model.model.{path}"
        tensors[f"{prefix}.lora_A.weight"] = wrapper.lora_A.weight.detach().cpu().contiguous()
        tensors[f"{prefix}.lora_B.weight"] = wrapper.lora_B.weight.detach().cpu().contiguous()
    return tensors


def build_adapter_config(
    attached: Mapping[str, LoRALinear],
    *,
    base_model: str,
    rank: int,
    alpha: float,
) -> dict[str, Any]:
    """Build standard PEFT ``adapter_config.json`` targeting QKV projections only."""
    proj_names = sorted({classify_qkv_module(path)[2] for path in attached if classify_qkv_module(path)[2]})
    return {
        "auto_mapping": None,
        "base_model_name_or_path": base_model,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": int(alpha) if float(alpha).is_integer() else float(alpha),
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": rank,
        "target_modules": proj_names,
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": False,
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_sha256sums(directory: Path, filenames: Sequence[str]) -> dict[str, str]:
    """Write GNU ``sha256sum``-compatible ``SHA256SUMS`` for ``filenames`` sorted by name."""
    digests: dict[str, str] = {}
    lines: list[str] = []
    for name in sorted(filenames):
        digest = _sha256_file(directory / name)
        digests[name] = digest
        lines.append(f"{digest}  {name}\n")
    (directory / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
    return digests


def save_adapter_checkpoint(
    out_dir: Path,
    *,
    model: MockInkling594BModel,
    attached: Mapping[str, LoRALinear],
    rank: int,
    alpha: float,
    freeze_audit: Mapping[str, Any],
    training_metrics: Mapping[str, Any],
    contamination_audit: Mapping[str, Any],
) -> dict[str, Any]:
    """Atomically write adapter checkpoint, receipt, and ``SHA256SUMS`` into ``out_dir``."""
    if out_dir.exists():
        raise Refused(f"output directory already exists: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    tensors = adapter_state_dict(attached)
    adapter_cfg = build_adapter_config(
        attached,
        base_model=model.config.base_model_name_or_path,
        rank=rank,
        alpha=alpha,
    )

    with TemporaryDirectory(dir=out_dir.parent) as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        save_file(tensors, str(stage / "adapter_model.safetensors"), metadata={"format": "pt"})
        (stage / "adapter_config.json").write_text(
            json.dumps(adapter_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        checkpoint_files = {
            "adapter_config.json": _sha256_file(stage / "adapter_config.json"),
            "adapter_model.safetensors": _sha256_file(stage / "adapter_model.safetensors"),
        }
        receipt = {
            "schema": SCHEMA,
            "ok": True,
            "goal": "G21",
            "model": {
                "base_model": model.config.base_model_name_or_path,
                "declared_total_parameters": model.config.declared_total_parameters,
                "is_mock_stub": model.config.is_mock_stub,
                "stub_config": model.config.to_dict(),
            },
            "lora": {
                "rank": rank,
                "alpha": adapter_cfg["lora_alpha"],
                "target_projections": adapter_cfg["target_modules"],
                "target_modules": sorted(attached),
                "qkv_only": True,
                "attention_only": True,
            },
            "freeze_audit": dict(freeze_audit),
            "contamination_audit": dict(contamination_audit),
            "training": dict(training_metrics),
            "checkpoint": {
                "files": checkpoint_files,
                "tensor_count": len(tensors),
            },
        }
        (stage / "train_receipt.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        write_sha256sums(stage, ARTIFACT_FILES)
        verify_adapter_checkpoint(stage)
        stage.rename(out_dir)

    return receipt


def verify_adapter_checkpoint(ckpt_dir: Path) -> dict[str, Any]:
    """Verify ``SHA256SUMS``, rank-8 QKV-only safetensors, adapter config, and receipt."""
    if not ckpt_dir.is_dir():
        raise Refused(f"checkpoint directory not found: {ckpt_dir}")

    present = {p.name for p in ckpt_dir.iterdir() if p.is_file()}
    expected = set(ARTIFACT_FILES) | {"SHA256SUMS"}
    if present != expected:
        raise Refused(
            f"checkpoint files mismatch: missing={sorted(expected - present)} unexpected={sorted(present - expected)}"
        )

    # 1. Verify SHA256SUMS line-for-line against disk bytes.
    sums_lines = (ckpt_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    sums: dict[str, str] = {}
    for line in sums_lines:
        match = _SHA256_LINE_RE.fullmatch(line)
        if match is None:
            raise Refused(f"malformed SHA256SUMS line: {line!r}")
        digest, name = match.group(1), match.group(2)
        if name in sums:
            raise Refused(f"duplicate SHA256SUMS entry: {name}")
        sums[name] = digest
    if set(sums) != set(ARTIFACT_FILES):
        raise Refused(f"SHA256SUMS must list exactly {list(ARTIFACT_FILES)}, got {sorted(sums)}")
    for name, expected_digest in sums.items():
        actual_digest = _sha256_file(ckpt_dir / name)
        if actual_digest != expected_digest:
            raise Refused(f"SHA256SUMS mismatch for {name}: expected {expected_digest}, got {actual_digest}")

    # 2. Validate adapter_config.json.
    adapter_cfg = json.loads((ckpt_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if adapter_cfg.get("peft_type") != "LORA":
        raise Refused(f"adapter_config.json peft_type must be LORA, got {adapter_cfg.get('peft_type')!r}")
    if adapter_cfg.get("r") != REQUIRED_LORA_RANK:
        raise Refused(f"adapter_config.json r must be {REQUIRED_LORA_RANK}, got {adapter_cfg.get('r')!r}")
    targets = adapter_cfg.get("target_modules")
    if not isinstance(targets, list) or not targets or not set(targets).issubset(QKV_PROJECTION_NAMES):
        raise Refused(f"adapter_config.json target_modules must be QKV-only, got {targets!r}")

    # 3. Validate adapter_model.safetensors tensors, finiteness, rank == 8, and QKV-only scope.
    tensors = load_file(str(ckpt_dir / "adapter_model.safetensors"))
    if not tensors:
        raise Refused("adapter_model.safetensors contains no tensors")
    header_entries = []
    for name, tensor in sorted(tensors.items()):
        if not torch.isfinite(tensor).all():
            raise Refused(f"non-finite tensor in adapter checkpoint: {name}")
        header_entries.append({
            "name": name,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).removeprefix("torch."),
        })
    pairs = tensor_xray.lora_pairs(header_entries)
    if not pairs or len(pairs) * 2 != len(tensors):
        raise Refused("adapter_model.safetensors contains orphan or non-LoRA tensors")
    for module_name, info in pairs.items():
        is_qkv, _, _ = classify_qkv_module(module_name)
        if not is_qkv:
            raise Refused(f"non-QKV module present in adapter checkpoint: {module_name}")
        if not info["consistent"] or info["rank"] != REQUIRED_LORA_RANK:
            raise Refused(f"module {module_name} does not have consistent rank {REQUIRED_LORA_RANK}: {info}")

    # 4. Cross-check against train_receipt.json and tensor_xray.lora_check.
    receipt = json.loads((ckpt_dir / "train_receipt.json").read_text(encoding="utf-8"))
    if receipt.get("schema") != SCHEMA or receipt.get("ok") is not True:
        raise Refused("train_receipt.json missing required schema or ok=true")
    lora_meta = receipt.get("lora") or {}
    if (
        lora_meta.get("rank") != REQUIRED_LORA_RANK
        or lora_meta.get("qkv_only") is not True
        or lora_meta.get("attention_only") is not True
    ):
        raise Refused(f"train_receipt.json lora metadata invalid: {lora_meta}")
    freeze = receipt.get("freeze_audit") or {}
    if (
        freeze.get("non_attention_trainable_count") != 0
        or freeze.get("non_qkv_trainable_count") != 0
        or freeze.get("base_weights_unchanged") is not True
    ):
        raise Refused(f"train_receipt.json freeze audit did not pass: {freeze}")
    contam = receipt.get("contamination_audit")
    if (
        not isinstance(contam, dict)
        or contam.get("schema") != CONTAMINATION_GATE_SCHEMA
        or contam.get("ok") is not True
        or contam.get("overlapping") != 0
        or contam.get("offending_trace_ids") != []
    ):
        raise Refused(f"train_receipt.json contamination_audit did not pass: {contam}")
    contam_kinds = contam.get("kinds")
    if not isinstance(contam_kinds, dict):
        raise Refused("train_receipt.json contamination_audit missing kinds summary")
    for kind in REQUIRED_TRACE_KINDS:
        kmeta = contam_kinds.get(kind)
        if (
            not isinstance(kmeta, dict)
            or not isinstance(kmeta.get("rows"), int)
            or kmeta["rows"] <= 0
            or kmeta.get("overlapping") != 0
            or kmeta.get("offending_trace_ids") != []
        ):
            raise Refused(f"train_receipt.json contamination_audit missing clean {kind!r} manifest: {kmeta}")
    recorded_files = (receipt.get("checkpoint") or {}).get("files") or {}
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if recorded_files.get(name) != sums[name]:
            raise Refused(f"train_receipt.json digest mismatch for {name}")

    base_config = (receipt.get("model") or {}).get("stub_config")
    check = tensor_xray.lora_check(adapter_cfg, pairs, base_config=base_config)
    if check["rank_mismatches"] or check["unmatched_modules"] or check["unmatched_config_targets"]:
        raise Refused(f"tensor_xray lora_check failed: {check}")
    if not check["surgical_scope"]["attention_only"] or not check["surgical_scope"].get("surgical_compliant", False):
        raise Refused(f"surgical attention-only scope audit failed: {check['surgical_scope']}")

    return {
        "schema": SCHEMA,
        "ok": True,
        "verified_files": len(sums),
        "rank": REQUIRED_LORA_RANK,
        "qkv_modules": len(pairs),
        "sha256sums": sums,
    }


# ---- CLI -------------------------------------------------------------------


def _run_audit_only(args: argparse.Namespace) -> dict[str, Any]:
    try:
        inputs, train_paths, manifest_used = resolve_audit_inputs(args)
        receipt = run_contamination_gate(inputs, train_paths, manifest_path=manifest_used)
    except ContaminationGateFailed as exc:
        if args.audit_receipt is not None:
            _write_audit_receipt(args.audit_receipt, exc.receipt)
            raise ContaminationGateFailed(f"{exc}; receipt: {args.audit_receipt}", exc.receipt) from None
        raise
    if args.audit_receipt is not None:
        _write_audit_receipt(args.audit_receipt, receipt)
    return receipt


def _run_mock_training(args: argparse.Namespace) -> dict[str, Any]:
    if args.out_dir is None:
        raise Refused("--mock-stub requires --out-dir")
    if args.out_dir.exists():
        raise Refused(f"output directory already exists: {args.out_dir}")
    if args.steps <= 0 or args.batch_size <= 0 or args.seq_len < 2:
        raise Refused("steps and batch-size must be >= 1, seq-len must be >= 2")
    if type(args.lora_rank) is not int or args.lora_rank != REQUIRED_LORA_RANK:
        raise Refused(f"G21 requires LoRA rank {REQUIRED_LORA_RANK}, got {args.lora_rank!r}")
    if (
        isinstance(args.lora_alpha, bool)
        or not isinstance(args.lora_alpha, (int, float))
        or not math.isfinite(args.lora_alpha)
        or args.lora_alpha <= 0
    ):
        raise Refused(f"lora_alpha must be positive and finite, got {args.lora_alpha!r}")
    if isinstance(args.lr, bool) or not isinstance(args.lr, (int, float)) or not math.isfinite(args.lr) or args.lr <= 0:
        raise Refused(f"lr must be positive and finite, got {args.lr!r}")

    default_receipt = args.out_dir.resolve().with_name(args.out_dir.resolve().name + ".contamination_audit.json")
    receipt_path = args.audit_receipt if args.audit_receipt is not None else default_receipt
    try:
        inputs, train_paths, manifest_used = resolve_audit_inputs(args)
        contamination_audit = run_contamination_gate(inputs, train_paths, manifest_path=manifest_used)
    except ContaminationGateFailed as exc:
        _write_audit_receipt(receipt_path, exc.receipt)
        raise ContaminationGateFailed(f"{exc}; receipt: {receipt_path}", exc.receipt) from None
    except Refused as exc:
        failure = _failure_receipt(reason=str(exc))
        _write_audit_receipt(receipt_path, failure)
        raise ContaminationGateFailed(f"{exc}; receipt: {receipt_path}", failure) from None

    if args.audit_receipt is not None:
        _write_audit_receipt(args.audit_receipt, contamination_audit)
    else:
        default_receipt.unlink(missing_ok=True)

    stub_cfg = Inkling594BStubConfig(
        num_hidden_layers=args.num_layers,
        hidden_size=args.hidden_size,
        num_experts=args.num_experts,
    )
    model = MockInkling594BModel(stub_cfg, seed=args.seed)
    attached = apply_attention_qkv_lora(
        model,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        seed=args.seed,
    )
    frozen_before = frozen_weights_sha256(model)

    dataset_rows: int | None = None
    dataset_sha: str | None = None
    if args.dataset is not None:
        batches, dataset_rows, dataset_sha = load_dataset_batches(
            args.dataset,
            vocab_size=stub_cfg.vocab_size,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
        )
    else:
        batches = build_synthetic_batches(
            vocab_size=stub_cfg.vocab_size,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            seed=args.seed,
        )

    metrics = train_loop(model, attached, batches, lr=args.lr)
    frozen_after = frozen_weights_sha256(model)
    if frozen_before != frozen_after:
        raise Refused("frozen base weights changed during training")

    freeze_audit = audit_freeze_state(model, attached)
    freeze_audit.update({
        "base_weights_unchanged": True,
        "frozen_weight_sha256_before": frozen_before,
        "frozen_weight_sha256_after": frozen_after,
    })
    metrics.update({
        "seed": args.seed,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "dataset_rows": dataset_rows,
        "dataset_sha256": dataset_sha,
    })
    return save_adapter_checkpoint(
        args.out_dir,
        model=model,
        attached=attached,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        freeze_audit=freeze_audit,
        training_metrics=metrics,
        contamination_audit=contamination_audit,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock-stub", action="store_true", help="train on the mock 594B Inkling 2 Small stub")
    mode.add_argument("--verify", type=Path, metavar="DIR", help="verify an existing adapter checkpoint and SHA256SUMS")
    mode.add_argument(
        "--audit-only",
        action="store_true",
        help="run the four-manifest zero-contamination trace audit without starting training",
    )

    parser.add_argument("--out-dir", type=Path, help="destination checkpoint directory (must not exist)")
    parser.add_argument("--dataset", type=Path, help="optional JSONL training dataset (messages, prompt/response, or text)")
    parser.add_argument(
        "--trace-manifest",
        type=Path,
        help="JSON manifest naming kernel, inference, rsi, and remnic trace paths (default: configs/g21-trace-manifests.json)",
    )
    for kind in REQUIRED_TRACE_KINDS:
        parser.add_argument(f"--{kind}", nargs="+", metavar="PATH", help=clean_trace_loader.HELP[kind])
    parser.add_argument(
        "--train",
        nargs="+",
        metavar="PATH",
        help="training corpus JSONL files/directories audited against the four trace manifests",
    )
    parser.add_argument(
        "--audit-receipt",
        type=Path,
        metavar="PATH",
        help="write the zero-contamination audit receipt JSON to PATH (default on refusal: <out-dir>.contamination_audit.json)",
    )
    parser.add_argument("--lora-rank", type=int, default=REQUIRED_LORA_RANK, help="LoRA rank (G21 requires 8)")
    parser.add_argument("--lora-alpha", type=float, default=16.0, help="LoRA alpha scaling")
    parser.add_argument("--steps", type=int, default=4, help="number of optimizer steps")
    parser.add_argument("--batch-size", type=int, default=2, help="micro-batch size")
    parser.add_argument("--seq-len", type=int, default=16, help="sequence length")
    parser.add_argument("--lr", type=float, default=1e-2, help="AdamW learning rate")
    parser.add_argument("--seed", type=int, default=42, help="deterministic RNG seed")
    parser.add_argument("--num-layers", type=int, default=2, help="decoder layers in mock 594B stub")
    parser.add_argument("--hidden-size", type=int, default=32, help="hidden width in mock 594B stub")
    parser.add_argument("--num-experts", type=int, default=4, help="MoE experts per layer in mock 594B stub")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.verify is not None:
            result = verify_adapter_checkpoint(args.verify)
        elif args.audit_only:
            result = _run_audit_only(args)
        else:
            result = _run_mock_training(args)
    except (OSError, ValueError) as exc:
        print(f"train_inkling_594b_attn_lora: {exc}", file=sys.stderr)
        return REFUSE
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
