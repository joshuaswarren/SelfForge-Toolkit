#!/usr/bin/env python3
"""LiteTree speculator recipe for SelfForge Gen-7 (Workbook #97, P0 #15060).

Decoupled cached dual-context online T=1.0 speculator distillation with a
SWA/EMA finish and a LiteTree tree head — packaged for SelfForge Gen-7
verifiers on DGX Spark (128 GB unified) and M5 Macs, inside a 17 GiB/GPU
training budget.

Ported (all Apache-2.0 upstream; no checkpoint downloads):

  * Dual-context draft attention (NVIDIA Model-Optimizer DFlash/LiLiCorr,
    ``plugins/hf_dflash.py`` + arXiv:2608.20530): block queries attend to the
    frozen target's hidden states as context K/V *and* bidirectionally inside
    their own block. The prompt is never re-encoded.
  * Decoupled cached capture (Model-Optimizer streaming mode, PR #2589): the
    target's hidden states are captured once by the serving stack and cached;
    the trainer reads them, so no per-rank target replica exists — that is
    what makes 17 GiB/GPU feasible against a 35B-A3B verifier.
  * Online T=1.0 distillation (Model-Optimizer PR #3765): train on the
    target's own temperature-1.0 samples and score the T=1 acceptance
    objective ``sum_s prod_{j<=s} (1 - TV(p_j, q_j))`` — minus the expected
    number of accepted draft tokens along the ground-truth prefix.
  * SWA/EMA finish (speculators/SoloSpec pipeline): EMA shadow of the draft
    during training, uniform SWA tail-average of the last checkpoints.
  * LiteTree (vllm-project/vllm PRs #71962 + #73140): a tree head (or the
    LiLiCorr correlator as scorer) arranges the pending token plus K drafts
    as an N-node draft tree in the same N target rows a chain would use;
    best-first expansion over per-position top-K candidates; verification
    traverses the tree and commits the deepest path whose tokens match the
    verifier's samples — lossless, output stays exactly the target's.

Usage:

    python3 scripts/litetree_speculator_recipe.py --preset gen7-35b-spark \
        --emit-json /tmp/recipe.json --emit-yaml /tmp/run.yaml
    python3 scripts/litetree_speculator_recipe.py --demo-loss --demo-tree

Tests: ``pytest tests/test_litetree_speculator_recipe.py``
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fusespec_components as fusespec_lib  # noqa: E402

SCHEMA = "litetree-speculator-recipe/1"

DEFAULT_SPECULATOR_TYPE = "lilicorr"
DEFAULT_DRAFT_NUM_LAYERS = 3
DEFAULT_BLOCK_SIZE = 8  # 1 anchor + 7 draft slots (num_speculative_tokens = 7)
DEFAULT_TOP_K = 8
DEFAULT_TREE_NODES = 8  # pending token + 7 drafts: same rows as a 7-token chain
DEFAULT_TEMPERATURE = 1.0
DEFAULT_MUON_LR = 3e-3
DEFAULT_ADAMW_LR = 6e-4
DEFAULT_DPACE_ALPHA = 0.5
DEFAULT_DRAFT_PARAM_BUDGET = 450_000_000
DEFAULT_MEMORY_BUDGET_GIB = 17.0
DEFAULT_EMA_DECAY = 0.999
DEFAULT_SWA_TAIL_STEPS = 5
DEFAULT_LOSS_DECAY_BETA = 2.0

GIB = 1024**3


# ---------------------------------------------------------------------------
# Dual-context draft attention
# ---------------------------------------------------------------------------


def dual_context_block_mask(
    num_blocks: int, block_size: int, prefix_len: int = 0
) -> torch.Tensor:
    """DFlash dual-context attention mask, ``[num_blocks, block_size, ctx]``.

    The draft never re-encodes the prompt: block ``b``'s queries attend to
    (1) the cached prefix rows plus every context row strictly before block
    ``b``'s anchor — the frozen target hidden-state context written into the
    draft's K/V — and (2) every slot inside block ``b`` itself, which is
    bidirectional (anchor visible to all draft slots, SoloSpec Sec. 3.1).
    Rows of *later* blocks are never visible.
    """
    if num_blocks < 1 or block_size < 1:
        raise ValueError("num_blocks and block_size must be positive")
    if prefix_len < 0:
        raise ValueError("prefix_len must be non-negative")
    ctx = prefix_len + num_blocks * block_size
    mask = torch.zeros(num_blocks, block_size, ctx, dtype=torch.bool)
    for b in range(num_blocks):
        block_ctx_end = prefix_len + b * block_size
        mask[b, :, :block_ctx_end] = True  # cached prefix + earlier blocks
        mask[b, :, block_ctx_end : block_ctx_end + block_size] = True  # own block
    return mask


def cached_context_layout(
    total_seq_len: int, block_size: int
) -> dict[str, int]:
    """How a cached stream of target hidden states tiles into draft blocks.

    ``block_size`` rows of draft slots sit on each cached anchor; the last
    partial block pads to ``block_size`` (noise slots, masked out of loss).
    """
    if block_size < 2:
        raise ValueError("block_size must be >= 2 (anchor plus >=1 draft slot)")
    if total_seq_len < 1:
        raise ValueError("total_seq_len must be positive")
    draft_slots = block_size - 1
    num_blocks = math.ceil(total_seq_len / draft_slots)
    return {
        "num_blocks": num_blocks,
        "draft_slots_per_block": draft_slots,
        "anchors_cached": num_blocks,
        "padded_rows": num_blocks * draft_slots - total_seq_len,
    }


# ---------------------------------------------------------------------------
# Online T=1.0 acceptance distillation
# ---------------------------------------------------------------------------


def slot_acceptance_probs(
    draft_logits: torch.Tensor, target_logits: torch.Tensor
) -> torch.Tensor:
    """Per-slot T=1 acceptance ``a_s = sum_x min(p_s, q_s) = 1 - TV``.

    ``draft_logits``/``target_logits`` are ``[batch, slots, vocab]``;
    returns ``[batch, slots]``. This is the exact speculative-sampling
    acceptance probability at temperature 1 (Model-Optimizer #3765).
    """
    if draft_logits.shape != target_logits.shape:
        raise ValueError("draft and target logits must share shape")
    if draft_logits.ndim != 3:
        raise ValueError("logits must be [batch, slots, vocab]")
    p = F.softmax(target_logits.float(), dim=-1)
    q = F.softmax(draft_logits.float(), dim=-1)
    return torch.minimum(p, q).sum(dim=-1)


def t1_acceptance_loss(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    block_size: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Minus expected accepted draft tokens at T=1, normalized per block.

    Expected accepted length along the ground-truth prefix is
    ``sum_s prod_{j<=s} a_j`` — first rejection stops the walk. Summed over
    blocks and divided by the supervised-slot count like the sibling terms.
    """
    b, seq, _ = draft_logits.shape
    draft_slots = block_size - 1
    if seq % draft_slots != 0:
        raise ValueError(
            f"slots ({seq}) must be divisible by draft_slots ({draft_slots})"
        )
    a = slot_acceptance_probs(draft_logits, target_logits)
    mask = loss_mask.to(a.dtype)
    a = a.reshape(b, seq // draft_slots, draft_slots)
    mask_b = mask.reshape(b, seq // draft_slots, draft_slots)
    # Unsupervised slots contribute acceptance 1 so they leave the product neutral.
    a = torch.where(mask_b > 0, a, torch.ones_like(a))
    cumprod = torch.cumprod(a, dim=-1) * mask_b
    expected = cumprod.sum(dim=-1)  # [batch, blocks]
    denom = mask.sum().clamp_min(1).to(expected.dtype)
    loss = -expected.sum() / (denom / draft_slots)
    stats = {
        "expected_accept_per_block": float((expected.sum() / mask_b.gt(0).any(-1).sum().clamp_min(1)).item()),
        "supervised_slots": float(mask.sum().item()),
    }
    return loss, stats


def dflash_decay_weights(slots: int, *, beta: float = DEFAULT_LOSS_DECAY_BETA) -> torch.Tensor:
    """DFlash per-slot decay ``w_s = exp(-(s-1)/beta)``, earlier slots weighted more."""
    if slots < 1 or beta <= 0:
        raise ValueError("slots must be positive and beta > 0")
    s = torch.arange(1, slots + 1, dtype=torch.float32)
    return torch.exp(-(s - 1) / beta)


def combined_distill_loss(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    target_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    block_size: int,
    w_ce: float = 0.1,
    w_tv: float = 0.9,
    beta: float = DEFAULT_LOSS_DECAY_BETA,
) -> tuple[torch.Tensor, dict[str, float]]:
    """CE (decay-weighted) + T=1 TV acceptance — the online distill pair.

    CE teaches the next-token marginals; the TV term is the T=1 acceptance
    proxy both DSpark (``l1_loss_alpha``) and LiLiCorr (``w_tv``) lean on.
    """
    b, seq, vocab = draft_logits.shape
    safe_targets = target_ids.masked_fill(loss_mask == 0, -100)
    ce = F.cross_entropy(
        draft_logits.reshape(b * seq, vocab),
        safe_targets.reshape(b * seq),
        reduction="none",
        ignore_index=-100,
    ).reshape(b, seq)
    draft_slots = block_size - 1
    w = dflash_decay_weights(draft_slots, beta=beta).to(ce.dtype)
    ce = (ce.reshape(b, seq // draft_slots, draft_slots) * w).reshape(b, seq)
    mask = loss_mask.to(ce.dtype)
    denom = mask.sum().clamp_min(1)
    ce_term = (ce * mask).sum() / denom
    tv_term, tv_stats = t1_acceptance_loss(
        draft_logits, target_logits, loss_mask, block_size=block_size
    )
    loss = w_ce * ce_term + w_tv * tv_term
    stats = {
        "ce": float(ce_term.item()),
        "tv_neg_accept": float(tv_term.item()),
        **tv_stats,
    }
    return loss, stats


# ---------------------------------------------------------------------------
# SWA / EMA finish
# ---------------------------------------------------------------------------


def ema_update(
    ema_state: Mapping[str, torch.Tensor],
    named_params: Iterable[tuple[str, torch.Tensor]],
    decay: float = DEFAULT_EMA_DECAY,
) -> dict[str, torch.Tensor]:
    """One EMA step: ``ema = decay * ema + (1 - decay) * param`` (detached).

    Fail-closed like :func:`swa_average`: a NaN/Inf parameter would stay in
    the shadow for the rest of the run, and a changed shape would broadcast.
    Integer and bool state has no meaningful decay; the shadow copies it.
    """
    if not (0.0 <= decay < 1.0):
        raise ValueError("decay must lie in [0, 1)")
    out = dict(ema_state)
    for name, p in named_params:
        src = p.detach()
        if not src.is_floating_point():
            if src.is_complex():
                raise ValueError(f"complex EMA state at {name!r} is not supported")
            out[name] = src.clone()
            continue
        if not torch.isfinite(src).all():
            raise ValueError(f"non-finite parameter at {name!r}; EMA not updated")
        if name not in out:
            out[name] = src.clone()
            continue
        shadow = out[name]
        if shadow.shape != src.shape:
            raise ValueError(
                f"EMA shape changed at {name!r}: {tuple(shadow.shape)} -> {tuple(src.shape)}"
            )
        out[name] = shadow * decay + src.to(shadow.dtype) * (1.0 - decay)
    return out


def swa_average(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Uniform tail average (SWA) of N state dicts; NaN/Inf fail-closed.

    Pass the dicts oldest first. Float tensors are averaged in float32
    (float64 stays float64) and cast back; a key must keep its shape and
    dtype across the dicts. Integer and bool tensors (step counters, flags)
    are not averaged: the newest dict's value is copied. Keys come back in
    the first dict's order, so the saved file does not depend on set order.
    """
    if not state_dicts:
        raise ValueError("swa_average needs >= 1 state dict")
    keys = set(state_dicts[0])
    for sd in state_dicts[1:]:
        if set(sd) != keys:
            raise ValueError("state dicts must share identical keys")
    n = float(len(state_dicts))
    out: dict[str, torch.Tensor] = {}
    for k in state_dicts[0]:
        first = state_dicts[0][k]
        for sd in state_dicts[1:]:
            if sd[k].shape != first.shape:
                raise ValueError(
                    f"shape differs at {k!r}: {tuple(first.shape)} vs {tuple(sd[k].shape)}"
                )
            if sd[k].dtype != first.dtype:
                raise ValueError(f"dtype differs at {k!r}: {first.dtype} vs {sd[k].dtype}")
        if first.is_complex():
            raise ValueError(f"complex tensor at {k!r} is not supported")
        if not first.is_floating_point():
            out[k] = state_dicts[-1][k].detach().clone()
            continue
        acc_dtype = torch.float64 if first.dtype == torch.float64 else torch.float32
        acc = torch.zeros_like(first, dtype=acc_dtype)
        for sd in state_dicts:
            acc = acc + sd[k].detach().to(acc_dtype)
        mean = acc / n
        if not torch.isfinite(mean).all():
            raise ValueError(f"non-finite SWA mean at {k!r}")
        out[k] = mean.to(first.dtype)
    return out


# ---------------------------------------------------------------------------
# LiteTree: best-first tree build, ancestry mask, verification walk
# ---------------------------------------------------------------------------


def correlator_child_scores(transition_logits: torch.Tensor) -> torch.Tensor:
    """Score of each candidate under a parent: log-softmax of the correlator's
    transition score (vllm #73140 — the candidate's own log-prob is an input
    of the correlator already, so it is not added again)."""
    return F.log_softmax(transition_logits.float(), dim=-1)


def build_litetree(
    anchor_token: int,
    candidate_tokens: torch.Tensor,
    child_scores: torch.Tensor,
    num_nodes: int = DEFAULT_TREE_NODES,
) -> dict[str, torch.Tensor]:
    """Best-first draft tree from per-row candidates (vllm #71962).

    ``candidate_tokens``/``child_scores`` are ``[num_rows, K]``: row ``d``
    lists the top-K continuations scored under any parent that sits at depth
    ``d`` (row 0's scores are taken under the anchor). Expansion is greedy on
    cumulative path score. Returns ``{tokens, parents, scores, depth}`` for
    ``num_nodes`` nodes; node 0 is the pending (anchor) token.
    """
    if candidate_tokens.shape != child_scores.shape:
        raise ValueError("candidate_tokens and child_scores must share shape")
    if candidate_tokens.ndim != 2:
        raise ValueError("candidates must be [num_rows, K]")
    num_rows, k = candidate_tokens.shape
    if num_nodes < 2 or num_nodes - 1 > num_rows * k:
        raise ValueError("num_nodes needs 1 anchor plus <= num_rows*K children")

    tokens = [int(anchor_token)]
    parents = [-1]
    scores = [0.0]
    depth = [0]
    # Frontier entries: (cumulative_score, candidate_token, parent_index)
    frontier: list[tuple[float, int, int]] = [
        (float(child_scores[0, j]), int(candidate_tokens[0, j]), 0)
        for j in range(k)
    ]
    while len(tokens) < num_nodes and frontier:
        frontier.sort(key=lambda e: e[0], reverse=True)
        score, tok, parent = frontier.pop(0)
        d = depth[parent] + 1
        nodes_i = len(tokens)
        tokens.append(tok)
        parents.append(parent)
        scores.append(score)
        depth.append(d)
        if d < num_rows:
            for j in range(k):
                frontier.append(
                    (
                        score + float(child_scores[d, j]),
                        int(candidate_tokens[d, j]),
                        nodes_i,
                    )
                )
    if len(tokens) < num_nodes:
        raise ValueError("frontier exhausted before num_nodes reached")
    return {
        "tokens": torch.tensor(tokens, dtype=torch.long),
        "parents": torch.tensor(parents, dtype=torch.long),
        "scores": torch.tensor(scores, dtype=torch.float32),
        "depth": torch.tensor(depth, dtype=torch.long),
    }


def tree_ancestry_mask(parents: torch.Tensor) -> torch.Tensor:
    """``[N, N]`` bool: node ``i`` attends to committed prefix + ancestors of ``i``.

    LiteTree verification scores the whole tree in one forward pass; a node
    only sees its own ancestry chain (SoloSpec Sec. 3.2).
    """
    parents = parents.long().flatten()
    n = parents.numel()
    mask = torch.zeros(n, n, dtype=torch.bool)
    for i in range(n):
        j = i
        mask[i, i] = True
        while parents[j] >= 0:
            j = int(parents[j])
            mask[i, j] = True
    return mask


def litetree_accepted_tokens(
    tree_tokens: torch.Tensor,
    parents: torch.Tensor,
    verifier_samples: torch.Tensor,
) -> list[int]:
    """Tree verification walk: commit deepest path matching verifier samples.

    At each node the verifier's next sample is compared against the node's
    children: a matching child is committed and we descend; no match commits
    the sample itself as the bonus token and ends the iteration. Every
    committed token is verifier-sampled — lossless by construction.
    """
    tree_tokens = tree_tokens.long().flatten()
    parents = parents.long().flatten()
    samples = verifier_samples.long().flatten()
    children: dict[int, list[int]] = {}
    for i, p in enumerate(parents.tolist()):
        if p >= 0:
            children.setdefault(p, []).append(i)
    committed: list[int] = []
    node = 0
    for s in samples.tolist():
        nxt = [c for c in children.get(node, []) if int(tree_tokens[c]) == s]
        if not nxt:
            committed.append(s)  # bonus token
            return committed
        node = nxt[0]
        committed.append(s)
    return committed


# ---------------------------------------------------------------------------
# 17 GiB/GPU memory budget
# ---------------------------------------------------------------------------


def estimate_train_memory_gib(
    *,
    draft_params: int,
    vocab: int,
    batch_anchors: int,
    block_size: int,
    taps: int,
    hidden: int,
    capture_mode: str = "cached",
    target_weight_gib: float = 0.0,
    activations_scale: float = 4.0,
) -> dict[str, float]:
    """Per-GPU training-memory receipt (GiB). The decoupled cached contract:

    ``capture_mode="cached"`` means target hidden states arrive precomputed
    from the serving stack — the verifier's weights never occupy the training
    GPU, which is the only way a 35B-A3B verifier fits 17 GiB.
    ``capture_mode="resident"`` adds ``target_weight_gib`` honestly.
    """
    if capture_mode not in ("cached", "resident"):
        raise ValueError("capture_mode must be 'cached' or 'resident'")
    if min(draft_params, vocab, batch_anchors, block_size, taps, hidden) < 1:
        raise ValueError("all size fields must be positive")
    drafts = block_size - 1
    slots = batch_anchors * drafts
    bf16 = 2
    w_grad = draft_params * bf16 * 2 / GIB  # bf16 params + grads
    opt = draft_params * (4 + 4 + 4) / GIB  # muon momentum + adamw m,v in fp32
    cached_hidden = batch_anchors * taps * hidden * bf16 / GIB
    acts = slots * hidden * activations_scale * bf16 / GIB
    logits = slots * vocab * 4 * 3 / GIB  # fp32 draft+target probs + CE buffer
    resident = target_weight_gib if capture_mode == "resident" else 0.0
    total = w_grad + opt + cached_hidden + acts + logits + resident
    return {
        "draft_params_grads_gib": round(w_grad, 3),
        "optimizer_states_gib": round(opt, 3),
        "cached_hidden_states_gib": round(cached_hidden, 3),
        "activations_gib": round(acts, 3),
        "logits_buffers_gib": round(logits, 3),
        "resident_target_gib": round(resident, 3),
        "total_gib": round(total, 3),
    }


# ---------------------------------------------------------------------------
# Recipe card
# ---------------------------------------------------------------------------


@dataclass
class LiteTreeSpeculatorRecipe:
    """SelfForge-facing LiteTree/dual-context speculator recipe card."""

    verifier: str = "joshuaswarren/SelfForge-35B-Gen7"
    verifier_num_hidden_layers: int = 40
    verifier_hidden_size: int = 2048
    speculator_type: str = DEFAULT_SPECULATOR_TYPE
    draft_num_layers: int = DEFAULT_DRAFT_NUM_LAYERS
    draft_param_budget: int = DEFAULT_DRAFT_PARAM_BUDGET
    block_size: int = DEFAULT_BLOCK_SIZE
    tree_nodes: int = DEFAULT_TREE_NODES
    tree_top_k: int = DEFAULT_TOP_K
    litetree_scorer: str = "correlator"  # "correlator" | "tree_head" (vllm #73140)
    capture_mode: str = "cached"  # "cached" | "resident"
    temperature: float = DEFAULT_TEMPERATURE
    max_anchors: int = 1024
    total_seq_len: int = 8192
    vocab_size: int = 248320
    tap_layer_ids: list[int] | None = None
    include_last_layer: bool = True
    w_ce: float = 0.1
    w_tv: float = 0.9
    w_reranker: float = 1.0
    loss_decay_beta: float = DEFAULT_LOSS_DECAY_BETA
    optimizer: str = "muon"
    muon_lr: float = DEFAULT_MUON_LR
    lr: float = DEFAULT_ADAMW_LR
    ema_decay: float = DEFAULT_EMA_DECAY
    swa_tail_steps: int = DEFAULT_SWA_TAIL_STEPS
    memory_budget_gib: float = DEFAULT_MEMORY_BUDGET_GIB
    hidden_states_dtype: str = "bfloat16"
    batch_anchors: int = 64
    # Verifier weights on the training GPU; needed when capture_mode is "resident".
    resident_target_gib: float = 0.0
    # FuseSpec (Workbook #328): its two-round TV+CE loss replaces w_ce/w_tv/beta.
    fusespec: fusespec_lib.FuseSpecOptions | None = None
    seed: int = 42
    schema: str = SCHEMA

    def resolved_tap_layers(self) -> list[int]:
        taps = self.tap_layer_ids
        n = self.verifier_num_hidden_layers
        if taps is None:
            taps = [2, n // 2, n - 3]
            if self.include_last_layer and n not in taps:
                taps = sorted(set(taps) | {n})
        else:
            taps = sorted(taps)
        if not taps or len(set(taps)) != len(taps):
            raise ValueError("tap_layer_ids must be non-empty and unique")
        if min(taps) < 0 or max(taps) > n:
            raise ValueError(f"tap layers must lie in [0, {n}], got {taps}")
        return taps

    def block_layout(self) -> dict[str, int]:
        """Slot layout for ``fusespec_components``: rows hold draft slots, no anchors."""
        return {"positions_per_block": self.block_size - 1, "anchor_slots": 0}

    def memory_receipt(self) -> dict[str, float]:
        rounds = 1 if self.fusespec is None else fusespec_lib.ROUNDS
        receipt = estimate_train_memory_gib(
            draft_params=self.draft_param_budget,
            vocab=self.vocab_size,
            batch_anchors=self.batch_anchors * rounds,
            block_size=self.block_size,
            taps=len(self.resolved_tap_layers()),
            hidden=self.verifier_hidden_size,
            capture_mode=self.capture_mode,
            target_weight_gib=self.resident_target_gib,
        )
        if self.fusespec is not None:
            aux = self.fusespec.aux_memory_gib(
                hidden_size=self.verifier_hidden_size,
                slots_per_round=self.batch_anchors * (self.block_size - 1),
            )
            total = receipt.pop("total_gib") + aux
            receipt["fusespec_aux_gib"] = round(aux, 3)
            receipt["total_gib"] = round(total, 3)
        return receipt

    def validate(self) -> None:
        if self.speculator_type not in ("lilicorr", "dspark", "dflash2"):
            raise ValueError(f"unsupported speculator_type {self.speculator_type!r}")
        if abs(self.temperature - 1.0) > 1e-6:
            raise ValueError("recipe is defined for online T=1.0 distillation only")
        if self.block_size < 2:
            raise ValueError("block_size must be >= 2")
        if self.tree_nodes > self.block_size:
            raise ValueError("tree_nodes may not exceed block_size rows")
        if self.litetree_scorer not in ("correlator", "tree_head"):
            raise ValueError("litetree_scorer must be 'correlator' or 'tree_head'")
        if self.capture_mode == "cached" and self.max_anchors < 1:
            raise ValueError("cached capture needs max_anchors >= 1")
        if not (0 <= self.w_ce and 0 <= self.w_tv and 0 <= self.w_reranker):
            raise ValueError("loss weights must be non-negative")
        if not (self.muon_lr > 0 and self.lr > 0):
            raise ValueError("learning rates must be positive")
        if not (0.0 <= self.ema_decay < 1.0):
            raise ValueError("ema_decay must lie in [0, 1)")
        tail = self.swa_tail_steps
        if isinstance(tail, bool) or not isinstance(tail, int) or tail < 1:
            raise ValueError(f"swa_tail_steps must be an int >= 1, got {tail!r}")
        if self.capture_mode == "resident" and self.resident_target_gib <= 0:
            raise ValueError("resident capture needs resident_target_gib, the verifier's size")
        if self.fusespec is not None:
            self.fusespec.validate()
            if self.fusespec.draft_lora_rank is not None and self.capture_mode == "cached":
                raise ValueError(
                    "a draft LoRA trains through the verifier: set capture_mode "
                    "'resident', resident_target_gib and a matching memory_budget_gib"
                )
        receipt = self.memory_receipt()
        if receipt["total_gib"] > self.memory_budget_gib:
            raise ValueError(
                f"memory estimate {receipt['total_gib']} GiB exceeds "
                f"{self.memory_budget_gib} GiB/GPU budget: {receipt}"
            )
        self.resolved_tap_layers()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["resolved_tap_layer_ids"] = self.resolved_tap_layers()
        d["memory_receipt"] = self.memory_receipt()
        if self.fusespec is None:
            del d["fusespec"]
        d["context_layout"] = cached_context_layout(self.total_seq_len, self.block_size)
        return d

    def to_modelopt_yaml_dict(self) -> dict[str, Any]:
        """NVIDIA Model-Optimizer-style dflash+LiLiCorr config + vllm LiteTree keys."""
        self.validate()
        taps = [str(i) for i in self.resolved_tap_layers()]
        return {
            "dflash": {
                "speculator_type": self.speculator_type,
                "verifier_name_or_path": self.verifier,
                "block_size": self.block_size,
                "num_layers": self.draft_num_layers,
                "target_layer_ids": taps,
                "dflash_self_logit_distillation": True,
                **(
                    {
                        "dflash_ce_loss_alpha": self.w_ce,
                        "dflash_lilicorr_w_tv": self.w_tv,
                        "dflash_lilicorr_w_reranker": self.w_reranker,
                        "dflash_loss_decay_factor": self.loss_decay_beta,
                    }
                    if self.fusespec is None
                    else {"dflash_lilicorr_w_reranker": self.w_reranker}
                ),
                "temperature": self.temperature,
            },
            **({"fusespec": self.fusespec.to_yaml_dict()} if self.fusespec is not None else {}),
            "data": {
                "online": True,
                "sample_temperature": self.temperature,
                "total_seq_len": self.total_seq_len,
                "max_anchors": self.max_anchors,
                "capture_mode": self.capture_mode,
                "hidden_states_dtype": self.hidden_states_dtype,
            },
            "litetree": {
                "litetree_enabled": True,
                "litetree_num_drafts": self.block_size - 1,
                "litetree_nodes": self.tree_nodes,
                "litetree_top_k": self.tree_top_k,
                "litetree_scorer": self.litetree_scorer,
            },
            "averaging": {
                "ema_decay": self.ema_decay,
                "swa_tail_steps": self.swa_tail_steps,
                "swa_selection": "last_n_checkpoints",
            },
            "optimizer": {"optimizer": self.optimizer, "lr": self.lr, "muon_lr": self.muon_lr},
            "budget": {"memory_gib_per_gpu": self.memory_budget_gib, **self.memory_receipt()},
            "seed": self.seed,
        }

    def train_cli_argv(self, *, data_path: str, save_path: str) -> list[str]:
        self.validate()
        taps = self.resolved_tap_layers()
        return [
            "--verifier-name-or-path", self.verifier,
            "--data-path", data_path,
            "--save-path", save_path,
            "--speculator-type", self.speculator_type,
            "--num-layers", str(self.draft_num_layers),
            "--block-size", str(self.block_size),
            "--temperature", str(self.temperature),
            "--online",
            "--capture-mode", self.capture_mode,
            "--litetree-enabled",
            "--litetree-scorer", self.litetree_scorer,
            "--litetree-nodes", str(self.tree_nodes),
            "--litetree-top-k", str(self.tree_top_k),
            *(
                [
                    "--ce-loss-alpha", str(self.w_ce),
                    "--lilicorr-tv-alpha", str(self.w_tv),
                    "--loss-decay-beta", str(self.loss_decay_beta),
                ]
                if self.fusespec is None
                else self.fusespec.cli_argv()
            ),
            "--ema-decay", str(self.ema_decay),
            "--swa-tail-steps", str(self.swa_tail_steps),
            "--optimizer", self.optimizer,
            "--lr", str(self.lr),
            "--muon-lr", str(self.muon_lr),
            "--memory-budget-gib", str(self.memory_budget_gib),
            "--target-layer-ids", *[str(i) for i in taps],
            "--seed", str(self.seed),
        ]


def _recipe_for_target(name: str) -> LiteTreeSpeculatorRecipe:
    base = LiteTreeSpeculatorRecipe()
    if name in ("gen7-35b-spark", "spark", "gen7"):
        base.verifier = "joshuaswarren/SelfForge-35B-Gen7"
        base.verifier_num_hidden_layers = 40
        base.verifier_hidden_size = 2048
        base.tap_layer_ids = [4, 20, 36]
        base.batch_anchors = 64
    elif name in ("gen7-35b-m5", "m5"):
        # M5 unified memory: smaller anchor batch keeps 17 GiB honest.
        base.verifier = "joshuaswarren/SelfForge-35B-Gen7"
        base.verifier_num_hidden_layers = 40
        base.verifier_hidden_size = 2048
        base.tap_layer_ids = [4, 20, 36]
        base.batch_anchors = 48
    elif name in ("gen7-9b", "9b"):
        base.verifier = "joshuaswarren/SelfForge-9B-Gen7"
        base.verifier_num_hidden_layers = 32
        base.verifier_hidden_size = 4096
        base.tap_layer_ids = [2, 16, 29]
        base.draft_num_layers = 4
        base.draft_param_budget = 300_000_000
        base.batch_anchors = 96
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
    ap.add_argument(
        "--preset",
        choices=("gen7-35b-spark", "gen7-35b-m5", "gen7-9b"),
        default="gen7-35b-spark",
    )
    ap.add_argument("--emit-json", type=Path)
    ap.add_argument("--emit-yaml", type=Path)
    ap.add_argument("--demo-loss", action="store_true")
    ap.add_argument("--demo-tree", action="store_true")
    ap.add_argument("--fusespec", action="store_true", help="two-round FuseSpec training")
    args = ap.parse_args(argv)

    recipe = _recipe_for_target(args.preset)
    if args.fusespec:
        recipe.fusespec = fusespec_lib.FuseSpecOptions()
    recipe.validate()
    receipt = recipe.to_dict()
    print(json.dumps(receipt, indent=2))

    if args.emit_json:
        args.emit_json.write_text(json.dumps(receipt, indent=2) + "\n")
    if args.emit_yaml:
        _write_yaml(args.emit_yaml, recipe.to_modelopt_yaml_dict())

    if args.demo_loss and recipe.fusespec is not None:
        print("demo_loss", fusespec_lib.demo_two_rounds(recipe.fusespec, **recipe.block_layout()))
    elif args.demo_loss:
        torch.manual_seed(0)
        b, slots, vocab = 1, 14, 64
        dl = torch.randn(b, slots, vocab)
        tl = torch.randn(b, slots, vocab)
        tgt = torch.randint(0, vocab, (b, slots))
        mask = torch.ones(b, slots)
        mask[:, :2] = 0
        loss, stats = combined_distill_loss(dl, tl, tgt, mask, block_size=8)
        assert math.isfinite(loss.item())
        print("demo_loss", float(loss), stats)

    if args.demo_tree:
        torch.manual_seed(0)
        cands = torch.randint(0, 100, (7, 8))
        scores = correlator_child_scores(torch.randn(7, 8))
        tree = build_litetree(anchor_token=0, candidate_tokens=cands,
                            child_scores=scores, num_nodes=8)
        mask = tree_ancestry_mask(tree["parents"])
        accepted = litetree_accepted_tokens(
            tree["tokens"], tree["parents"], torch.tensor([0, 1, 2])
        )
        print("demo_tree", tree["tokens"].tolist(), tree["parents"].tolist(),
              "mask", int(mask.sum()), "accepted", accepted)

    return 0


if __name__ == "__main__":
    sys.exit(main())
