#!/usr/bin/env python3
"""RedHatAI-style 3-layer DFlash2 speculator training recipe (Workbook #76).

Portable recipe + loss/optimizer helpers distilled from the Apache-2.0
``vllm-project/speculators`` trainer defaults (DFlash2 + D-PACE + Muon).
No checkpoint downloads; intended to drive ``speculators train`` for tiny
~385M draft models on SelfForge-35B and Gen-6 verifiers.

Reference: https://github.com/vllm-project/speculators
  - ``src/speculators/losses/utils.py`` (``dpace_loss_decay``)
  - ``docs/cli/train.md`` (CLI knobs)

WB #374 (Baidu OmegaLoop, arXiv:2612.35519) adds the alternate drafter
path: a single-loop attention-only MTP head on uniform first-pass KV,
stop-gradient MTP loss (lambda*CE + (1-lambda)*L1, exp(-(j-1)/7)
position weights), and FLOPs-aligned stratified stochastic loop
training (28, 16, 12, 8 for B=64, k_fix=2).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fusespec_components as fusespec_lib  # noqa: E402
import omegaloop_components as omegaloop_lib  # noqa: E402
from omegaloop_components import (  # noqa: E402
    DEFAULT_ASD_ACCEPT_THRESHOLD as DEFAULT_ASD_ACCEPT_THRESHOLD,
    DEFAULT_ASD_MAX_BLOCKS as DEFAULT_ASD_MAX_BLOCKS,
    DEFAULT_ASD_SHALLOW_DEPTH as DEFAULT_ASD_SHALLOW_DEPTH,
    DEFAULT_DRAFTER_PARAM_FRACTION as DEFAULT_DRAFTER_PARAM_FRACTION,
    DEFAULT_LOOP_BATCH_SIZE as DEFAULT_LOOP_BATCH_SIZE,
    DEFAULT_LOOP_DEPTH_COUNTS as DEFAULT_LOOP_DEPTH_COUNTS,
    DEFAULT_LOOP_K_FIX as DEFAULT_LOOP_K_FIX,
    DEFAULT_MTP_BLOCK_SIZE as DEFAULT_MTP_BLOCK_SIZE,
    DEFAULT_MTP_LAMBDA as DEFAULT_MTP_LAMBDA,
    DEFAULT_MTP_WEIGHT_DECAY as DEFAULT_MTP_WEIGHT_DECAY,
    FIRST_PASS_KV_INDEX as FIRST_PASS_KV_INDEX,
    OMEGALOOP_DRAFTER_ATTN_MODULES as OMEGALOOP_DRAFTER_ATTN_MODULES,
    ASDDecodeResult as ASDDecodeResult,
    BackboneForwardOutput as BackboneForwardOutput,
    DecodeResult as DecodeResult,
    FirstPassKVCache as FirstPassKVCache,
    OmegaLoopBackbone as OmegaLoopBackbone,
    OmegaLoopConfig as OmegaLoopConfig,
    OmegaLoopMTPDrafter as OmegaLoopMTPDrafter,
    OmegaLoopOptions as OmegaLoopOptions,
    PerPassKVCache as PerPassKVCache,
    StratifiedStepResult as StratifiedStepResult,
    aggressive_speculative_decode as aggressive_speculative_decode,
    assert_first_pass_kv as assert_first_pass_kv,
    autoregressive_decode as autoregressive_decode,
    check_drafter_param_budget as check_drafter_param_budget,
    demo_omegaloop as demo_omegaloop,
    loop_depth_assignments as loop_depth_assignments,
    mtp_drafter_param_budget as mtp_drafter_param_budget,
    mtp_position_weights as mtp_position_weights,
    omegaloop_draft_attention_mask as omegaloop_draft_attention_mask,
    omegaloop_drafter_tensor_names as omegaloop_drafter_tensor_names,
    omegaloop_mtp_loss as omegaloop_mtp_loss,
    stratified_loop_step as stratified_loop_step,
    validate_loop_depth_counts as validate_loop_depth_counts,
)

SCHEMA = "dflash2-speculator-recipe/1"

DEFAULT_SPECULATOR_TYPE = "dflash2"
DEFAULT_DRAFT_NUM_LAYERS = 3
DEFAULT_BLOCK_SIZE = 8
DEFAULT_MUON_LR = 3e-3
DEFAULT_ADAMW_LR = 6e-4
DEFAULT_DPACE_ALPHA = 0.5
DEFAULT_DRAFT_PARAM_BUDGET = 385_000_000

FP8_BLOCK_BF16_IGNORE_PATTERNS: tuple[str, ...] = (
    r"(^|\.)(attention_conv|mlp_conv)\.kernel_projection(\.|$)",
    r"(^|\.)(selector|candidate_selector)(\.|$)",
    r"(^|\.)(predecessor_codebook|successor_codebook|hidden_projection)(\.|$)",
    r"(^|\.)(input_layernorm|post_attention_layernorm|hidden_norm|norm)(\.|$)",
    r"(^|\.)(embed_tokens|lm_head)(\.|$)",
)

# The bigram head trains in FP32, so FP8_BLOCK must leave it alone too.
FUSESPEC_HEAD_PATTERN = r"(^|\.)bigram_head(\.|$)"

_COMPILED_IGNORE = tuple(re.compile(p) for p in FP8_BLOCK_BF16_IGNORE_PATTERNS)


def dpace_position_weights(
    elementwise_ce: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    block_size: int,
    dpace_alpha: float = DEFAULT_DPACE_ALPHA,
) -> torch.Tensor:
    """D-PACE per-position loss multipliers (CE / NLL per token)."""
    if block_size < 1:
        raise ValueError("block_size must be positive")
    if elementwise_ce.ndim != 2:
        raise ValueError("elementwise_ce must be [batch, seq]")
    b, seq = elementwise_ce.shape
    if seq % block_size != 0:
        raise ValueError(
            f"seq_len ({seq}) must be divisible by block_size ({block_size})"
        )
    with torch.no_grad():
        q = torch.exp(-elementwise_ce.float())
        num_anchors = seq // block_size
        q = q.reshape(b, num_anchors, block_size)
        mask = loss_mask.reshape(b, num_anchors, block_size).to(q.dtype)
        smooth = (1.0 - dpace_alpha) * q + dpace_alpha
        smooth = torch.where(mask > 0, smooth, torch.ones_like(smooth))
        prefix = torch.cumprod(smooth, dim=-1)
        weight = torch.flip(
            torch.cumsum(torch.flip(prefix * mask, dims=[-1]), dim=-1),
            dims=[-1],
        )
        weight = weight * mask
    return weight.reshape(b, seq)


def ce_per_position(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Hard-label CE with shape ``[batch, seq]``."""
    if logits.ndim != 3:
        raise ValueError("logits must be [batch, seq, vocab]")
    b, seq, vocab = logits.shape
    return F.cross_entropy(
        logits.reshape(b * seq, vocab),
        target_ids.reshape(b * seq),
        reduction="none",
        ignore_index=ignore_index,
    ).reshape(b, seq)


def dflash2_dpace_ce_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    pos_idx: torch.Tensor,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    dpace_alpha: float = DEFAULT_DPACE_ALPHA,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Scalar DFlash2 unary CE with D-PACE position weights."""
    del pos_idx
    mask = loss_mask.to(logits.dtype)
    safe_targets = target_ids.masked_fill(loss_mask == 0, -100)
    ce = ce_per_position(logits, safe_targets)
    ce = ce * mask
    weights = dpace_position_weights(
        ce,
        loss_mask,
        block_size=block_size,
        dpace_alpha=dpace_alpha,
    )
    weighted = ce * weights.to(ce.dtype)
    denom = loss_mask.sum().clamp_min(1).to(weighted.dtype)
    loss = weighted.sum() / denom
    stats = {
        "token_count": float(loss_mask.sum()),
        "ce_mean": float((ce.sum() / denom).item()),
        "weight_sum": float((weights * mask).sum().item()),
    }
    return loss, stats


# KV bridge (Halo winner transfer #5): a rank-capped linear map lets a
# shallow draft read a deep verifier tap layer's KV without the raw
# layer-skip accuracy collapse. Distillation freezes both trunks and
# trains the bridge on forward KL + MSE over unit-normalized K/V rows.
DEFAULT_KV_BRIDGE_RANK = 64
DEFAULT_KV_BRIDGE_KL_WEIGHT = 1.0
DEFAULT_KV_BRIDGE_MSE_WEIGHT = 1.0


def normalized_kv_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """MSE over unit-normalized rows: direction must match, scale is free."""
    if pred.shape != target.shape:
        raise ValueError(f"normalized_kv_mse shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}")
    p = pred / pred.norm(dim=-1, keepdim=True).clamp_min(eps)
    t = target / target.norm(dim=-1, keepdim=True).clamp_min(eps)
    return F.mse_loss(p, t)


def forward_kl(
    teacher_probs: torch.Tensor,
    draft_logits: torch.Tensor,
    *,
    tau: float = 1.0,
    loss_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """KL(p_teacher || softmax(draft_logits/tau)) meaned over (masked) rows."""
    if teacher_probs.shape != draft_logits.shape:
        raise ValueError("teacher_probs and draft_logits must share shape")
    log_q = F.log_softmax(draft_logits / tau, dim=-1)
    p = teacher_probs.to(log_q.dtype)
    kl = (p * (torch.log(p.clamp_min(1e-12)) - log_q)).sum(dim=-1)
    if loss_mask is None:
        return kl.mean()
    m = loss_mask.to(kl.dtype)
    return (kl * m).sum() / m.sum().clamp_min(1)


def dflash2_kv_bridge_loss(
    teacher_probs: torch.Tensor,
    draft_logits: torch.Tensor,
    k_hat: torch.Tensor,
    k_target: torch.Tensor,
    v_hat: torch.Tensor,
    v_target: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
    *,
    kl_weight: float = DEFAULT_KV_BRIDGE_KL_WEIGHT,
    kv_mse_weight: float = DEFAULT_KV_BRIDGE_MSE_WEIGHT,
    tau: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined KV-bridge distillation loss: forward KL + normalized KV MSE."""
    kl = forward_kl(teacher_probs, draft_logits, tau=tau, loss_mask=loss_mask)
    kv_mse = normalized_kv_mse(k_hat, k_target) + normalized_kv_mse(v_hat, v_target)
    total = kl_weight * kl + kv_mse_weight * kv_mse
    stats = {
        "loss": float(total.detach()),
        "kl": float(kl.detach()),
        "kv_mse": float(kv_mse.detach()),
        "token_count": (
            float(loss_mask.sum())
            if loss_mask is not None
            else float(k_hat.numel() // k_hat.shape[-1])
        ),
    }
    return total, stats


# OmegaLoop MTP drafter + CLR backbone + stratified loop training live in
# ``scripts/omegaloop_components.py`` (WB #374, arXiv:2612.35519) and are
# re-exported above so callers of ``dflash2_speculator_recipe`` keep one
# entry point.


def resolve_tap_layer_ids(
    tap_layer_ids: Sequence[int] | None,
    verifier_num_layers: int,
    *,
    include_last_layer: bool = True,
) -> list[int]:
    """Resolve verifier hidden-state tap layers (``launch_vllm`` semantics)."""
    if verifier_num_layers < 1:
        raise ValueError("verifier_num_layers must be positive")
    if tap_layer_ids is None:
        ids = [2, verifier_num_layers // 2, verifier_num_layers - 3]
        if include_last_layer and verifier_num_layers not in ids:
            ids = sorted(set(ids) | {verifier_num_layers})
    else:
        # Explicit taps match speculators training CLI; launch_vllm adds the final
        # layer at serve time — do not append here (SelfForge-Toolkit#49 / w71).
        ids = sorted(tap_layer_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("tap_layer_ids must be non-empty and unique")
    lo, hi = min(ids), max(ids)
    if lo < 0 or hi > verifier_num_layers:
        raise ValueError(
            f"tap layers must lie in [0, {verifier_num_layers}], got {ids}"
        )
    return ids


def module_keeps_bf16(
    param_name: str, patterns: Sequence[re.Pattern] | None = None
) -> bool:
    """True when a parameter should stay BF16 under FP8_BLOCK draft training."""
    pats = patterns or _COMPILED_IGNORE
    return any(pat.search(param_name) for pat in pats)


def fp8_block_bf16_ignore_patterns() -> list[str]:
    """Regex patterns for compressed-tensors ignore lists."""
    return list(FP8_BLOCK_BF16_IGNORE_PATTERNS)


def muon_param_groups(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
    *,
    muon_lr: float = DEFAULT_MUON_LR,
    adamw_lr: float = DEFAULT_ADAMW_LR,
    muon_weight_decay: float = 0.1,
    adamw_weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Muon (2D) vs AdamW split matching speculators defaults."""
    muon_params: list[torch.nn.Parameter] = []
    adam_params: list[torch.nn.Parameter] = []
    for name, param in named_parameters:
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and "embed" not in name and "lm_head" not in name:
            muon_params.append(param)
        else:
            adam_params.append(param)
    groups: list[dict[str, Any]] = []
    if muon_params:
        groups.append(
            {
                "name": "muon",
                "params": muon_params,
                "lr": muon_lr,
                "weight_decay": muon_weight_decay,
                "algorithm": "muon",
            }
        )
    if adam_params:
        groups.append(
            {
                "name": "adamw",
                "params": adam_params,
                "lr": adamw_lr,
                "weight_decay": adamw_weight_decay,
                "algorithm": "adamw",
            }
        )
    return groups


@dataclass
class DFlash2TrainRecipe:
    """SelfForge-facing DFlash2 trainer recipe card."""

    verifier: str = "joshuaswarren/SelfForge-35B-Gen6-Stage1"
    verifier_num_hidden_layers: int = 40
    speculator_type: str = DEFAULT_SPECULATOR_TYPE
    draft_num_layers: int = DEFAULT_DRAFT_NUM_LAYERS
    draft_param_budget: int = DEFAULT_DRAFT_PARAM_BUDGET
    block_size: int = DEFAULT_BLOCK_SIZE
    max_anchors: int = 1024
    total_seq_len: int = 8192
    tap_layer_ids: list[int] | None = None
    include_last_layer: bool = True
    loss_fn: str = "ce"
    per_position_loss_weight: str = "dpace"
    dpace_alpha: float = DEFAULT_DPACE_ALPHA
    selector_miss_policy: str = "strict"
    selector_loss_alpha: float = 1.0
    optimizer: str = "muon"
    muon_lr: float = DEFAULT_MUON_LR
    lr: float = DEFAULT_ADAMW_LR
    # RC-Muon (Workbook #190, scripts/rc_muon.py): data-clocked polar updates.
    # "sqrt" adaptation vs "one" retention; m_ref anchors the token clock —
    # None defers the anchor to the first training batch.
    rc_muon_mu: str = "sqrt"
    rc_muon_m_ref: float | None = None
    draft_quantization: str = "FP8_BLOCK"
    fp8_bf16_ignore: list[str] = field(default_factory=fp8_block_bf16_ignore_patterns)
    hidden_states_dtype: str = "bfloat16"
    # KV bridge (Halo transfer #5): rank-capped K/V maps let the shallow
    # draft read verifier tap-layer KV without layer-skip collapse.
    kv_bridge: bool = False
    kv_bridge_rank: int = DEFAULT_KV_BRIDGE_RANK
    kv_bridge_kl_weight: float = DEFAULT_KV_BRIDGE_KL_WEIGHT
    kv_bridge_mse_weight: float = DEFAULT_KV_BRIDGE_MSE_WEIGHT
    # None: bridge every resolved hidden-state tap layer.
    kv_bridge_tap_layer_ids: list[int] | None = None
    # FuseSpec (Workbook #328): its two-round TV+CE loss replaces D-PACE CE.
    fusespec: fusespec_lib.FuseSpecOptions | None = None
    # OmegaLoop (WB #374): single-loop attention-only MTP drafter on uniform
    # first-pass KV + stop-gradient + stratified stochastic loop training.
    omegaloop: OmegaLoopOptions | None = None
    # Looped verifier (model_type glm_loop_text): taps are execution slots, not
    # physical layers. GLM-5.4 runs 26 + 2*28 = 82 slots before its coda, so its
    # post-loop taps run 82..106 (Inferact/GLM-5.4-DFlash2, vllm #77269).
    loop_prelude_layers: int | None = None
    loop_layers: int | None = None
    loop_cycles: int | None = None
    loop_coda_layers: int | None = None
    seed: int = 42
    schema: str = SCHEMA

    def resolved_tap_layers(self) -> list[int]:
        effective = self.effective_layers
        if effective is None:
            return resolve_tap_layer_ids(
                self.tap_layer_ids,
                self.verifier_num_hidden_layers,
                include_last_layer=self.include_last_layer,
            )
        if not self.tap_layer_ids:
            raise ValueError(
                "a looped verifier needs explicit tap_layer_ids as execution slots; "
                f"for GLM-5.4: {glm_loop_taps(effective, self.loop_coda_layers)}"
            )
        taps = sorted(set(self.tap_layer_ids))
        last = effective + self.loop_coda_layers
        if not (effective <= taps[0] and taps[-1] <= last):
            raise ValueError(
                f"looped taps must run from the coda's first slot {effective} to the "
                f"last pre-norm residual {last}, got {taps}"
            )
        return taps

    def resolved_kv_bridge_tap_layers(self) -> list[int]:
        if self.kv_bridge_tap_layer_ids is None:
            if self.effective_layers is not None:
                raise ValueError(
                    "kv_bridge on a looped verifier needs explicit kv_bridge_tap_layer_ids: a "
                    "bridge reads a stored layer, and the draft's taps are execution slots")
            return self.resolved_tap_layers()
        return resolve_tap_layer_ids(
            self.kv_bridge_tap_layer_ids,
            self.verifier_num_hidden_layers,
        )

    def block_layout(self) -> dict[str, int]:
        """Slot layout for ``fusespec_components``: each row block starts with its anchor."""
        return {"positions_per_block": self.block_size, "anchor_slots": 1}

    @property
    def effective_layers(self) -> int | None:
        """Execution slots before the coda, or None when the verifier is not looped."""
        regions = (self.loop_prelude_layers, self.loop_layers, self.loop_cycles, self.loop_coda_layers)
        if all(r is None for r in regions):
            return None
        if any(r is None for r in regions):
            raise ValueError("set all four loop_* regions, or none of them")
        for name, r in zip(("loop_prelude_layers", "loop_layers", "loop_cycles", "loop_coda_layers"), regions):
            if not 1 <= r:
                raise ValueError(f"{name} must be >= 1, got {r}")
        shared = self.loop_prelude_layers + self.loop_layers + self.loop_coda_layers
        if self.verifier_num_hidden_layers != shared:
            raise ValueError(
                f"loop regions (prelude {self.loop_prelude_layers} + loop "
                f"{self.loop_layers} + coda {self.loop_coda_layers}) add up to {shared}, "
                f"but verifier_num_hidden_layers is {self.verifier_num_hidden_layers}"
            )
        return self.loop_prelude_layers + self.loop_cycles * self.loop_layers

    def validate(self) -> None:
        if self.speculator_type != "dflash2":
            raise ValueError("recipe is only defined for speculator_type dflash2")
        if self.draft_num_layers < 1:
            raise ValueError("draft_num_layers must be >= 1")
        if self.per_position_loss_weight != "dpace":
            raise ValueError("recipe requires per_position_loss_weight dpace")
        if self.loss_fn != "ce":
            raise ValueError("D-PACE requires loss_fn ce")
        if self.optimizer not in ("muon", "rc_muon"):
            raise ValueError("recipe expects optimizer muon or rc_muon")
        if self.optimizer == "rc_muon":
            if self.rc_muon_mu not in ("sqrt", "one"):
                raise ValueError("rc_muon_mu must be 'sqrt' (adaptation) or 'one' (retention)")
            if self.rc_muon_m_ref is not None and self.rc_muon_m_ref <= 0:
                raise ValueError("rc_muon_m_ref must be positive")
        if not (self.muon_lr > 0 and self.lr > 0):
            raise ValueError("learning rates must be positive")
        if self.draft_quantization != "FP8_BLOCK":
            raise ValueError("draft_quantization must be FP8_BLOCK")
        if self.kv_bridge:
            if self.kv_bridge_rank < 1:
                raise ValueError("kv_bridge_rank must be >= 1")
            for w in (self.kv_bridge_kl_weight, self.kv_bridge_mse_weight):
                if not (math.isfinite(w) and w >= 0):
                    raise ValueError("kv-bridge loss weights must be finite and >= 0")
            if self.kv_bridge_kl_weight == 0 and self.kv_bridge_mse_weight == 0:
                raise ValueError("at least one kv-bridge loss weight must be > 0")
            self.resolved_kv_bridge_tap_layers()
        if self.fusespec is not None:
            self.fusespec.validate()
        if self.omegaloop is not None:
            self.omegaloop.validate()
        self.resolved_tap_layers()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["resolved_tap_layer_ids"] = self.resolved_tap_layers()
        if self.fusespec is None:
            del d["fusespec"]
        if self.omegaloop is None:
            del d["omegaloop"]
        if self.kv_bridge:
            d["resolved_kv_bridge_tap_layer_ids"] = self.resolved_kv_bridge_tap_layers()
        return d

    def to_speculators_yaml_dict(self) -> dict[str, Any]:
        self.validate()
        taps = [str(i) for i in self.resolved_tap_layers()]
        return {
            "speculator_type": self.speculator_type,
            "verifier": {"verifier_name_or_path": self.verifier},
            "draft": {"num_layers": self.draft_num_layers, "target_layer_ids": taps},
            "data": {
                "total_seq_len": self.total_seq_len,
                "max_anchors": self.max_anchors,
                "hidden_states_dtype": self.hidden_states_dtype,
            },
            "loss": (
                {
                    "loss_fn": self.loss_fn,
                    "per_position_loss_weight": self.per_position_loss_weight,
                    "dpace_alpha": self.dpace_alpha,
                }
                if self.fusespec is None
                else {"loss_fn": "fusespec"}
            ),
            "optimizer": {
                "optimizer": self.optimizer,
                "lr": self.lr,
                "muon_lr": self.muon_lr,
                **(
                    {"rc_muon": {"m_ref": self.rc_muon_m_ref, "mu": self.rc_muon_mu}}
                    if self.optimizer == "rc_muon"
                    else {}
                ),
            },
            "dflash": {"block_size": self.block_size, "sample_from_anchor": False},
            "dflash2": {
                "selector_miss_policy": self.selector_miss_policy,
                "selector_loss_alpha": self.selector_loss_alpha,
            },
            "selfforge_extensions": {
                "draft_quantization": self.draft_quantization,
                "fp8_block_bf16_ignore": [
                    *self.fp8_bf16_ignore,
                    *([FUSESPEC_HEAD_PATTERN] if self.fusespec is not None else []),
                ],
                "draft_param_budget": self.draft_param_budget,
                **(
                    {"fusespec": self.fusespec.to_yaml_dict()}
                    if self.fusespec is not None
                    else {}
                ),
                **(
                    {"omegaloop": self.omegaloop.to_yaml_dict()}
                    if self.omegaloop is not None
                    else {}
                ),
                **(
                    {
                        "kv_bridge": {
                            "rank": self.kv_bridge_rank,
                            "kl_weight": self.kv_bridge_kl_weight,
                            "mse_weight": self.kv_bridge_mse_weight,
                            "tap_layer_ids": [
                                str(i) for i in self.resolved_kv_bridge_tap_layers()
                            ],
                        }
                    }
                    if self.kv_bridge
                    else {}
                ),
            },
        }

    def speculators_cli_argv(self, *, data_path: str, save_path: str) -> list[str]:
        self.validate()
        taps = self.resolved_tap_layers()
        return [
            "--verifier-name-or-path", self.verifier,
            "--data-path", data_path,
            "--save-path", save_path,
            "--speculator-type", self.speculator_type,
            "--num-layers", str(self.draft_num_layers),
            "--block-size", str(self.block_size),
            "--max-anchors", str(self.max_anchors),
            "--total-seq-len", str(self.total_seq_len),
            *(
                [
                    "--loss-fn", self.loss_fn,
                    "--per-position-loss-weight", self.per_position_loss_weight,
                    "--dpace-alpha", str(self.dpace_alpha),
                ]
                if self.fusespec is None
                else ["--loss-fn", "fusespec", *self.fusespec.cli_argv()]
            ),
            "--optimizer", self.optimizer,
            "--lr", str(self.lr),
            "--muon-lr", str(self.muon_lr),
            *(["--rc-muon-mu", self.rc_muon_mu] if self.optimizer == "rc_muon" else []),
            *(
                ["--rc-muon-m-ref", str(self.rc_muon_m_ref)]
                if self.optimizer == "rc_muon" and self.rc_muon_m_ref is not None
                else []
            ),
            "--selector-miss-policy", self.selector_miss_policy,
            "--selector-loss-alpha", str(self.selector_loss_alpha),
            *(
                [
                    "--kv-bridge-rank", str(self.kv_bridge_rank),
                    "--kv-bridge-kl-weight", str(self.kv_bridge_kl_weight),
                    "--kv-bridge-mse-weight", str(self.kv_bridge_mse_weight),
                    "--kv-bridge-tap-layer-ids",
                    *[str(i) for i in self.resolved_kv_bridge_tap_layers()],
                ]
                if self.kv_bridge
                else []
            ),
            *(
                self.omegaloop.cli_argv()
                if self.omegaloop is not None
                else []
            ),
            "--target-layer-ids", *[str(i) for i in taps],
            "--seed", str(self.seed),
        ]


# GGUF-export module list for one draft block, plus the head-level modules.
# A 3-layer draft ships 3*9 + 4 = 31 tensors ("31-tensor MTP head"); the
# tensor-type recipe (configs/atomic-dynamic2-ad25-recipe.json -> "mtp")
# validates exactly this count when a draft-attached source is packed.
MTP_DRAFT_LAYER_MODULES: tuple[str, ...] = (
    "attn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "ffn_norm.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
)
MTP_DRAFT_HEAD_MODULES: tuple[str, ...] = (
    "hidden_norm.weight",
    "hidden_projection.weight",
    "token_embd.weight",
    "output.weight",
)
MTP_DRAFT_TENSOR_COUNT = (
    DEFAULT_DRAFT_NUM_LAYERS * len(MTP_DRAFT_LAYER_MODULES)
    + len(MTP_DRAFT_HEAD_MODULES)
)


def mtp_draft_tensor_names(
    draft_num_layers: int = DEFAULT_DRAFT_NUM_LAYERS,
    *,
    prefix: str = "mtp",
) -> list[str]:
    """GGUF names for the Muon-trained draft head, per layer then head."""
    names = [
        f"{prefix}.{i}.{mod}"
        for i in range(draft_num_layers)
        for mod in MTP_DRAFT_LAYER_MODULES
    ]
    names.extend(f"{prefix}.{mod}" for mod in MTP_DRAFT_HEAD_MODULES)
    return names


# One rank-capped bridge per (draft layer, verifier tap layer) pair: a
# down projection to the bottleneck rank and an up projection back, for
# K and V. Bridges ship beside the MTP head; MTP_DRAFT_TENSOR_COUNT is
# unchanged because bridges are auxiliary tensors, not draft layers.
KV_BRIDGE_MODULES: tuple[str, ...] = (
    "k_down.weight",
    "k_up.weight",
    "v_down.weight",
    "v_up.weight",
)


def kv_bridge_tensor_names(
    pairs: Iterable[tuple[int, int]],
    *,
    prefix: str = "mtp",
) -> list[str]:
    """GGUF names for KV bridges, one set per (draft, tap) layer pair."""
    return [
        f"{prefix}.kv_bridge.{draft_layer}.{tap_layer}.{mod}"
        for draft_layer, tap_layer in pairs
        for mod in KV_BRIDGE_MODULES
    ]


def glm_loop_taps(effective: int, coda_layers: int, count: int = 5) -> list[int]:
    """Post-coda tap slots for a looped verifier, first to last.

    Slot ``effective`` is the committed loop output entering the coda; slot
    ``effective + coda_layers`` is the residual stream before the final norm.
    DFlash-2 drafts from five aux streams, evenly spaced between the two.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"tap count must be an integer >= 1, got {count!r}")
    if coda_layers < count - 1:
        raise ValueError(f"{count} taps need at least {count - 1} coda layers, got {coda_layers}")
    if count == 1:
        return [effective]
    step = coda_layers / (count - 1)
    taps = sorted({effective + round(i * step) for i in range(count)})
    if len(taps) != count:
        raise ValueError(f"coda_layers {coda_layers} is too short for {count} distinct taps")
    return taps


def _recipe_for_target(name: str) -> DFlash2TrainRecipe:
    base = DFlash2TrainRecipe()
    if name in ("selfforge-35b", "35b", "sf35b"):
        base.verifier = "joshuaswarren/SelfForge-35B-Gen6-Stage1"
        base.verifier_num_hidden_layers = 40
        base.tap_layer_ids = [4, 20, 36]
    elif name in ("gen6", "gen-6"):
        base.verifier = "joshuaswarren/SelfForge-35B-Gen6-Stage1"
        base.verifier_num_hidden_layers = 40
        base.tap_layer_ids = [4, 20, 36]
    elif name in ("qwen3-8b", "8b"):
        base.verifier = "Qwen/Qwen3-8B"
        base.verifier_num_hidden_layers = 36
        base.tap_layer_ids = [2, 18, 33]
        base.draft_num_layers = 5
        base.draft_param_budget = 560_000_000
    else:
        raise ValueError(f"unknown preset {name!r}")
    return base


def _write_yaml(path: Path, payload: Mapping[str, Any]) -> None:
    try:
        import yaml  # noqa: PLC0415
    except ImportError as err:
        raise RuntimeError("PyYAML required to emit YAML") from err
    path.write_text(yaml.safe_dump(dict(payload), sort_keys=False))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", choices=("selfforge-35b", "gen6", "qwen3-8b"), default="selfforge-35b")
    ap.add_argument("--emit-json", type=Path)
    ap.add_argument("--emit-yaml", type=Path)
    ap.add_argument("--demo-loss", action="store_true")
    ap.add_argument("--fusespec", action="store_true", help="two-round FuseSpec training")
    ap.add_argument("--omegaloop", action="store_true",
                    help="OmegaLoop attention-only MTP drafter on first-pass KV + stratified loop training (WB #374)")
    args = ap.parse_args(argv)

    recipe = _recipe_for_target(args.preset)
    if args.fusespec:
        recipe.fusespec = fusespec_lib.FuseSpecOptions()
    if args.omegaloop:
        recipe.omegaloop = OmegaLoopOptions()
    recipe.validate()
    receipt = recipe.to_dict()
    print(json.dumps({k: receipt[k] for k in sorted(receipt) if k != "fp8_bf16_ignore"}, indent=2))

    if args.emit_json:
        args.emit_json.write_text(json.dumps(receipt, indent=2) + "\n")
    if args.emit_yaml:
        _write_yaml(args.emit_yaml, recipe.to_speculators_yaml_dict())

    if args.demo_loss and recipe.fusespec is not None:
        print("demo_loss", fusespec_lib.demo_two_rounds(recipe.fusespec, **recipe.block_layout()))
    elif args.demo_loss and recipe.omegaloop is not None:
        print("demo_loss", omegaloop_lib.demo_omegaloop(recipe.omegaloop))
    elif args.demo_loss:
        torch.manual_seed(0)
        b, seq, vocab = 1, 16, 32
        logits = torch.randn(b, seq, vocab)
        tgt = torch.randint(0, vocab, (b, seq))
        mask = torch.ones(b, seq)
        mask[:, 0] = 0
        loss, stats = dflash2_dpace_ce_loss(
            logits, tgt, mask, torch.arange(seq).expand(b, -1) % 8, block_size=8
        )
        assert math.isfinite(loss.item())
        print("demo_loss", float(loss), stats)

    return 0


if __name__ == "__main__":
    sys.exit(main())
