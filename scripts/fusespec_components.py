#!/usr/bin/env python3
"""FuseSpec training components for the speculator recipes (Workbook #328).

Three parts of FuseSpec (arXiv:2612.37709) that carry over to a separate draft
model, shared by ``dflash2_speculator_recipe`` and ``litetree_speculator_recipe``:

  * ``draft_tail_carry`` (Eq. 16): start the next block's overlapping slots from
    the previous draft's top-64 token mixture instead of ``[MASK]``. No parameters.
  * ``BigramCorrectionHead`` (Eq. 10): rescore the draft's top-256 tokens from
    the drafting state and the token chosen just before.
  * ``two_round_loss`` (Eq. 12-13, Suppl. B.1.3): 2.7 TV + 0.3 CE with
    ``exp(-j/7)`` position weights, pooled over a first and a self-conditioned
    second draft round.

Written from the paper: its code and checkpoints are not released. The row-gated
fused pass, the micro-verifier and its BCE loss are not here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import nn

DRAFT_TAIL_TOP_K = 64
BIGRAM_TOP_K = 256
BIGRAM_WIDTH = 256
BIGRAM_MLP_HIDDEN = 512
TV_WEIGHT = 2.7
CE_WEIGHT = 0.3
DECAY_TAU = 7.0
ROUNDS = 2

# The paper trains a rank-512 adapter (370M-990M parameters) through the whole
# frozen backbone. That does not fit our machines, so only low ranks are allowed.
DRAFT_LORA_MIN_RANK = 32
DRAFT_LORA_MAX_RANK = 64
DRAFT_LORA_ALPHA_PER_RANK = 2  # paper: alpha 1024 at rank 512
DRAFT_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")

GIB = 1024**3


# ---------------------------------------------------------------------------
# Eq. 16: soft draft-tail carry
# ---------------------------------------------------------------------------


def next_round_shift(
    draft_tokens: torch.Tensor, target_ids: torch.Tensor, loss_mask: torch.Tensor
) -> torch.Tensor:
    """Slots the next block moves forward: accepted drafts plus the bonus token.

    All inputs are ``[blocks, slots]`` without the anchor. The first draft that
    differs from the saved trajectory, or is unsupervised, ends the prefix.
    """
    match = (draft_tokens == target_ids) & (loss_mask > 0)
    return match.long().cumprod(dim=-1).sum(dim=-1) + 1


def draft_tail_carry(
    draft_logits: torch.Tensor,
    shift: torch.Tensor,
    embed_table: torch.Tensor,
    mask_embed: torch.Tensor,
    *,
    mask_token_id: int | None = None,
    top_k: int = DRAFT_TAIL_TOP_K,
) -> torch.Tensor:
    """Query embeddings ``[blocks, slots, hidden]`` for the next round's block.

    ``draft_logits`` is ``[blocks, slots, vocab]`` from the round before. New slot
    ``s`` covers old slot ``s + shift``. If that slot exists, it starts from the
    detached, renormalized top-k mixture of frozen token embeddings; otherwise it
    starts from ``mask_embed``.
    """
    if draft_logits.ndim != 3:
        raise ValueError("draft_logits must be [blocks, slots, vocab]")
    blocks, slots, vocab = draft_logits.shape
    if embed_table.shape[0] != vocab:
        raise ValueError("embed_table must have one row per vocab entry")
    if shift.shape != (blocks,) or (shift < 1).any():
        raise ValueError("shift must be [blocks] with every entry >= 1")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if mask_token_id is not None and not 0 <= mask_token_id < vocab:
        # -1 would index from the end and hide the last token of the vocab.
        raise ValueError(f"mask_token_id must be in [0, {vocab}), got {mask_token_id}")
    with torch.no_grad():
        logits = draft_logits.float()
        if mask_token_id is not None:
            logits = logits.index_fill(
                -1, torch.tensor([mask_token_id], device=logits.device), -math.inf
            )
        top = logits.topk(min(top_k, vocab), dim=-1)
        # Softmax over the kept logits is the full softmax renormalized on them.
        weights = top.values.softmax(dim=-1)
        mix = torch.einsum("bsk,bskh->bsh", weights, embed_table[top.indices].float())
        source = torch.arange(slots, device=shift.device) + shift[:, None]
        carried = mix.gather(
            1, source.clamp_max(slots - 1)[..., None].expand(-1, -1, mix.shape[-1])
        )
        return torch.where(
            (source < slots)[..., None], carried, mask_embed.float()
        ).to(embed_table.dtype)


# ---------------------------------------------------------------------------
# Eq. 10: top-K bigram correction head
# ---------------------------------------------------------------------------


def bigram_head_params(hidden_size: int) -> int:
    """Parameters of the head: 2.43M, 3.41M and 4.20M at H = 2816, 4096 and 5120."""
    projections = 3 * hidden_size * BIGRAM_WIDTH
    mlp = 2 * BIGRAM_WIDTH * BIGRAM_MLP_HIDDEN + BIGRAM_MLP_HIDDEN + BIGRAM_WIDTH
    return projections + mlp + 1


class BigramCorrectionHead(nn.Module):
    """``s_i = lambda * l_i + O_i W_o^T MLP(W_h h_i + W_e e_{x_{i-1}})``.

    Inputs are detached, so the bigram loss trains this head and nothing else.
    The last MLP layer starts at zero: an untrained head returns the draft's own
    top-K logits.
    """

    def __init__(self, hidden_size: int, *, top_k: int = BIGRAM_TOP_K) -> None:
        super().__init__()
        self.top_k = top_k
        self.proj_hidden = nn.Linear(hidden_size, BIGRAM_WIDTH, bias=False)
        self.proj_prev = nn.Linear(hidden_size, BIGRAM_WIDTH, bias=False)
        self.proj_out = nn.Linear(hidden_size, BIGRAM_WIDTH, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(BIGRAM_WIDTH, BIGRAM_MLP_HIDDEN),
            nn.SiLU(),
            nn.Linear(BIGRAM_MLP_HIDDEN, BIGRAM_WIDTH),
        )
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)
        self.logit_scale = nn.Parameter(torch.ones(()))

    def forward(
        self,
        hidden: torch.Tensor,
        prev_embed: torch.Tensor,
        candidate_logits: torch.Tensor,
        candidate_embed: torch.Tensor,
    ) -> torch.Tensor:
        """Corrected logits ``[..., K]`` from ``[..., H]``, ``[..., H]``,
        ``[..., K]`` and ``[..., K, H]``."""
        dtype = self.logit_scale.dtype
        hidden, prev_embed, candidate_logits, candidate_embed = (
            x.detach().to(dtype)
            for x in (hidden, prev_embed, candidate_logits, candidate_embed)
        )
        query = self.mlp(self.proj_hidden(hidden) + self.proj_prev(prev_embed))
        correction = (self.proj_out(candidate_embed) @ query[..., None]).squeeze(-1)
        return self.logit_scale * candidate_logits + correction

    def propose(
        self,
        hidden: torch.Tensor,
        draft_logits: torch.Tensor,
        prev_token: torch.Tensor,
        embed_table: torch.Tensor,
        out_table: torch.Tensor,
        *,
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pick tokens left to right; each slot sees the token chosen before it.

        ``hidden`` is ``[blocks, slots, H]``, ``draft_logits`` is
        ``[blocks, slots, vocab]`` and ``prev_token`` is ``[blocks]``, the token in
        front of the first slot. Temperature 0 is greedy. Returns
        ``(tokens, candidate_ids, scores)``; ``scores`` keeps its graph.
        """
        top = draft_logits.detach().topk(min(self.top_k, draft_logits.shape[-1]), dim=-1)
        tokens, scores = [], []
        for slot in range(draft_logits.shape[1]):
            ids = top.indices[:, slot]
            score = self(
                hidden[:, slot], embed_table[prev_token], top.values[:, slot], out_table[ids]
            )
            if temperature > 0:
                pick = torch.multinomial((score.detach() / temperature).softmax(-1), 1)
            else:
                pick = score.detach().argmax(-1, keepdim=True)
            prev_token = ids.gather(-1, pick).squeeze(-1)
            tokens.append(prev_token)
            scores.append(score)
        return torch.stack(tokens, 1), top.indices, torch.stack(scores, 1)


# ---------------------------------------------------------------------------
# Eq. 12-13: two-round TV + CE objective
# ---------------------------------------------------------------------------


@dataclass
class DraftRound:
    """One draft round. Logits are ``[batch, seq, vocab]``, the rest ``[batch, seq]``.

    ``candidate_ids`` and ``bigram_scores`` are ``[batch, seq, K]`` from
    ``BigramCorrectionHead.propose``. Leave both out to train without the head.
    """

    draft_logits: torch.Tensor
    target_logits: torch.Tensor
    target_ids: torch.Tensor
    loss_mask: torch.Tensor
    candidate_ids: torch.Tensor | None = None
    bigram_scores: torch.Tensor | None = None


def block_position_weights(
    seq: int,
    *,
    positions_per_block: int,
    anchor_slots: int = 0,
    decay_tau: float = DECAY_TAU,
) -> torch.Tensor:
    """``exp(-j / tau)``, where ``j`` is 0 at each block's first draft slot.

    The ``anchor_slots`` leading positions of a block are not drafts and get 0.
    """
    if not 0 <= anchor_slots < positions_per_block:
        raise ValueError("anchor_slots must leave at least one draft slot per block")
    if seq % positions_per_block != 0:
        raise ValueError(
            f"seq ({seq}) must be divisible by positions_per_block ({positions_per_block})"
        )
    if decay_tau <= 0:
        raise ValueError("decay_tau must be positive")
    j = torch.arange(seq) % positions_per_block - anchor_slots
    return torch.where(j >= 0, torch.exp(-j / decay_tau), torch.zeros(()))


def total_variation(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return 0.5 * (p - q).abs().sum(dim=-1)


def two_round_loss(
    rounds: Sequence[DraftRound],
    *,
    positions_per_block: int,
    anchor_slots: int = 0,
    w_tv: float = TV_WEIGHT,
    w_ce: float = CE_WEIGHT,
    decay_tau: float = DECAY_TAU,
) -> tuple[torch.Tensor, dict[str, float]]:
    """``L_draft + L_bigram`` pooled over the valid tokens of both rounds.

    Each term is a position-weighted sum divided by its own count of valid tokens.
    The bigram CE counts only tokens whose target is among the candidates. Slots
    without supervision are dropped before any arithmetic, so their logits may
    hold anything.
    """
    if len(rounds) != ROUNDS:
        raise ValueError(f"FuseSpec trains on {ROUNDS} draft rounds, got {len(rounds)}")
    with_head = [r.bigram_scores is not None for r in rounds]
    if any(with_head) != all(with_head):
        raise ValueError("give bigram_scores for both rounds or for neither")

    zero = rounds[0].draft_logits.new_zeros((), dtype=torch.float32)
    sums = {k: zero for k in ("draft_tv", "draft_ce", "bigram_tv", "bigram_ce")}
    valid = hits = 0.0
    for r in rounds:
        weights = block_position_weights(
            r.loss_mask.shape[1],
            positions_per_block=positions_per_block,
            anchor_slots=anchor_slots,
            decay_tau=decay_tau,
        ).to(r.draft_logits.device)
        supervised = (r.loss_mask > 0) & (weights > 0)
        rows = supervised.flatten().nonzero().squeeze(1)

        def pick(x: torch.Tensor) -> torch.Tensor:
            """The supervised rows; a view, not a copy, when that is all of them."""
            x = x.flatten(0, 1)
            return x if len(rows) == len(x) else x.index_select(0, rows)

        weights = pick(weights.expand_as(supervised))
        target_ids = pick(r.target_ids)[:, None]
        valid += len(rows)

        teacher = pick(r.target_logits).detach().float()
        log_q = pick(r.draft_logits).float().log_softmax(-1)
        tv = total_variation(teacher.softmax(-1), log_q.exp())
        ce = -log_q.gather(-1, target_ids).squeeze(-1)
        sums["draft_tv"] = sums["draft_tv"] + (tv * weights).sum()
        sums["draft_ce"] = sums["draft_ce"] + (ce * weights).sum()

        if r.bigram_scores is not None:
            if r.candidate_ids is None:
                raise ValueError("bigram_scores need candidate_ids")
            candidate_ids = pick(r.candidate_ids)
            log_r = pick(r.bigram_scores).float().log_softmax(-1)
            tv = total_variation(teacher.gather(-1, candidate_ids).softmax(-1), log_r.exp())
            is_target = candidate_ids == target_ids
            # not log_r * is_target: a banned candidate scores -inf, and -inf * 0 is nan
            ce = -log_r.masked_fill(~is_target, 0.0).sum(-1)
            hits += float(is_target.any(-1).sum())
            sums["bigram_tv"] = sums["bigram_tv"] + (tv * weights).sum()
            sums["bigram_ce"] = sums["bigram_ce"] + (ce * weights).sum()

    counts = {"draft_tv": valid, "draft_ce": valid, "bigram_tv": valid, "bigram_ce": hits}
    terms = {k: sums[k] / max(counts[k], 1.0) for k in sums}
    loss = w_tv * (terms["draft_tv"] + terms["bigram_tv"]) + w_ce * (
        terms["draft_ce"] + terms["bigram_ce"]
    )
    stats = {k: float(v.detach()) for k, v in terms.items()}
    stats["supervised_slots"] = valid
    if all(with_head):
        stats["target_in_top_k"] = hits / max(valid, 1.0)
    return loss, stats


# ---------------------------------------------------------------------------
# Recipe options
# ---------------------------------------------------------------------------


@dataclass
class FuseSpecOptions:
    """Knobs a recipe card carries when FuseSpec training is on."""

    draft_tail_top_k: int = DRAFT_TAIL_TOP_K
    bigram_top_k: int = BIGRAM_TOP_K
    w_tv: float = TV_WEIGHT
    w_ce: float = CE_WEIGHT
    decay_tau: float = DECAY_TAU
    # None: no adapter on the verifier. Both recipes train a separate draft model.
    draft_lora_rank: int | None = None

    def validate(self) -> None:
        for name in ("draft_tail_top_k", "bigram_top_k", "draft_lora_rank"):
            value = getattr(self, name)
            if value is not None and type(value) is not int:
                raise ValueError(f"fusespec {name} must be a whole number, got {value!r}")
        if self.draft_tail_top_k < 1 or self.bigram_top_k < 2:
            raise ValueError("draft_tail_top_k must be >= 1 and bigram_top_k >= 2")
        for name in ("w_tv", "w_ce", "decay_tau"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"fusespec {name} must be finite and positive")
        rank = self.draft_lora_rank
        if rank is not None and not DRAFT_LORA_MIN_RANK <= rank <= DRAFT_LORA_MAX_RANK:
            raise ValueError(
                f"draft_lora_rank must be {DRAFT_LORA_MIN_RANK}-{DRAFT_LORA_MAX_RANK}, "
                f"got {rank}: the paper's rank 512 trains 370M-990M parameters "
                "through the full backbone"
            )

    def to_yaml_dict(self) -> dict[str, Any]:
        self.validate()
        d: dict[str, Any] = {
            "rounds": ROUNDS,
            "loss": {
                "w_tv": self.w_tv,
                "w_ce": self.w_ce,
                "position_weight": "exp(-j/tau)",
                "decay_tau": self.decay_tau,
            },
            "draft_tail_carry": {"top_k": self.draft_tail_top_k},
            "bigram_head": {
                "top_k": self.bigram_top_k,
                "width": BIGRAM_WIDTH,
                "mlp_hidden": BIGRAM_MLP_HIDDEN,
                "dtype": "float32",
            },
        }
        if self.draft_lora_rank is not None:
            d["draft_lora"] = {
                "rank": self.draft_lora_rank,
                "alpha": self.draft_lora_rank * DRAFT_LORA_ALPHA_PER_RANK,
                "target_modules": list(DRAFT_LORA_TARGETS),
                "row_gated": True,
            }
        return d

    def cli_argv(self) -> list[str]:
        self.validate()
        return [
            "--fusespec-rounds", str(ROUNDS),
            "--fusespec-tv-weight", str(self.w_tv),
            "--fusespec-ce-weight", str(self.w_ce),
            "--fusespec-decay-tau", str(self.decay_tau),
            "--fusespec-draft-tail-top-k", str(self.draft_tail_top_k),
            "--fusespec-bigram-top-k", str(self.bigram_top_k),
            *(
                ["--fusespec-draft-lora-rank", str(self.draft_lora_rank)]
                if self.draft_lora_rank is not None
                else []
            ),
        ]

    def aux_memory_gib(self, *, hidden_size: int, slots_per_round: int) -> float:
        """Head weights, gradients and AdamW state, plus the gathered embeddings."""
        head = bigram_head_params(hidden_size) * 4 * 4
        candidates = ROUNDS * slots_per_round * self.bigram_top_k * hidden_size * 4
        carry = slots_per_round * self.draft_tail_top_k * hidden_size * 4
        return (head + candidates + carry) / GIB


def demo_two_rounds(
    options: FuseSpecOptions, *, positions_per_block: int, anchor_slots: int
) -> dict[str, float]:
    """CPU smoke test: draft, correct, accept, carry, draft again, one backward."""
    torch.manual_seed(0)
    blocks, vocab, hidden_size = 4, 96, 32
    slots = positions_per_block - anchor_slots
    embed, out = torch.randn(vocab, hidden_size), torch.randn(vocab, hidden_size)
    mixer = nn.Linear(hidden_size, hidden_size)
    head = BigramCorrectionHead(hidden_size, top_k=min(options.bigram_top_k, vocab))
    mask_embed, prev_token = torch.zeros(hidden_size), torch.zeros(blocks, dtype=torch.long)
    queries = mask_embed.expand(blocks, slots, -1) + torch.randn(blocks, slots, hidden_size)

    def pad(x: torch.Tensor) -> torch.Tensor:
        """Put the anchor positions back, then lay the blocks out as one row."""
        shape = (blocks, anchor_slots, *x.shape[2:])
        return torch.cat([x.new_zeros(shape), x], dim=1).flatten(0, 1)[None]

    rounds = []
    for _ in range(ROUNDS):
        hidden = mixer(queries)
        logits = hidden @ out.T
        tokens, ids, scores = head.propose(hidden, logits, prev_token, embed, out)
        targets = torch.randint(0, vocab, (blocks, slots))
        mask = torch.ones(blocks, slots)
        rounds.append(
            DraftRound(
                *(pad(x) for x in (logits, torch.randn(blocks, slots, vocab), targets, mask)),
                candidate_ids=pad(ids),
                bigram_scores=pad(scores),
            )
        )
        shift = next_round_shift(tokens, targets, mask)
        # The next block follows the verifier's token at the first mismatch.
        prev_token = targets.gather(1, (shift - 1).clamp_max(slots - 1)[:, None]).squeeze(1)
        queries = draft_tail_carry(
            logits, shift, embed, mask_embed, top_k=options.draft_tail_top_k
        )
    loss, stats = two_round_loss(
        rounds,
        positions_per_block=positions_per_block,
        anchor_slots=anchor_slots,
        w_tv=options.w_tv,
        w_ce=options.w_ce,
        decay_tau=options.decay_tau,
    )
    loss.backward()
    return {"loss": float(loss.detach()), **stats}
