#!/usr/bin/env python3
"""CrossDLM suffix-gradient distillation for blockwise parallel drafters.

Implements the supervision of "Distilling Language Knowledge Across Generative
Processes" (Zhang et al., arXiv:2612.03006), for training a block-parallel
student (a diffusion LM, or a parallel draft head such as a DFlash2-style
drafter) from a frozen causal (AR) teacher.

Causal-prefix distillation asks the teacher for p(v | z_<i) on the final rollout
z. A parallel student at a denoising state sees visible tokens on BOTH sides of
a masked position and has other masked positions it cannot resolve. CrossDLM
instead targets the teacher's conditional token marginal

    pi_i(v | s) = p_AR(X_i = v | visible tokens of s)

and estimates it with one teacher forward + one input-embedding backward per
student-sampled completion (paper Sec. 3, Eq. 13-17):

1. Draw K completions z^(k) from the student's one-step product distribution
   Q(z | s) = prod_{i in M} F_i(z_i | s), visible tokens held fixed.
2. For each completion, ONE teacher forward gives log p(z) and the exact
   current-token term log p(v | z_<i); ONE backward to the input embeddings
   gives g_i = grad_{e_{z_i}} log p(z) (only the suffix depends on e_{z_i}).
   Substituting v at position i changes the block log-likelihood by

       Delta_i(v; z) ~= log p(v|z_<i) - log p(z_i|z_<i) + gamma * g_i^T (e_v - e_{z_i})

3. Local conditional  G_i = softmax_v Delta_i,  local mass
   log C_i = log p(z) + logsumexp_v Delta_i.
4. Importance weights  log w_ik = log C_i(z^(k)) - sum_{j in M\\{i}} log F_j(z^(k)_j),
   normalised over k (optionally tempered by beta), and the target
   pi_i = sum_k w~_ik G_i(. ; z^(k)).
5. Student loss  -(1/|M|) sum_i sum_v sg[pi_i(v)] log F_i(v | s); targets and
   weights carry no gradient, only the student log-probabilities do.

Everything is computed in float32 log space. ``scoring="exact"`` replaces step 2
with an explicit teacher forward per substituted token (O(K*|M|*V) forwards): a
reference for validation, not for training.

Teacher contract (HuggingFace-style): ``teacher.get_input_embeddings().weight``
is the [V, d] input embedding table and ``teacher(inputs_embeds=x)`` returns
logits [N, T, V] (a tensor or an object with ``.logits``). The teacher must be in
eval mode and causal. Its parameters are never updated.

Usage:
    python3 scripts/crossdlm.py selfcheck          # toy teacher, JSON receipt
    python3 scripts/crossdlm.py demo --crossdlm-block-size 4 --crossdlm-num-completions 4
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

SCORING_MODES = ("taylor", "exact")
MIN_BLOCK_SIZE = 4
MAX_BLOCK_SIZE = 16


@dataclass(frozen=True)
class CrossDLMConfig:
    """Hyper-parameters; defaults follow the paper's main runs (App. B.1)."""

    block_size: int = 4
    num_completions: int = 4          # K
    gamma: float = 1.0                # suffix-correction multiplier, [0, 1]
    beta: float = 1.0                 # importance-weight tempering, [0, 1]
    target_top_k: int | None = 16     # keep top-k target mass, unrenormalised
    scoring: str = "taylor"
    reveal_threshold: float = 0.9
    logits_to_keep: bool = False      # HF teachers: score only the block tail

    def __post_init__(self) -> None:
        if not MIN_BLOCK_SIZE <= self.block_size <= MAX_BLOCK_SIZE:
            raise ValueError(
                f"block_size must be in [{MIN_BLOCK_SIZE}, {MAX_BLOCK_SIZE}], "
                f"got {self.block_size}")
        if self.num_completions < 1:
            raise ValueError("num_completions must be >= 1")
        for name in ("gamma", "beta"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.target_top_k is not None and self.target_top_k < 1:
            raise ValueError("target_top_k must be >= 1 or None")
        if self.scoring not in SCORING_MODES:
            raise ValueError(f"scoring must be one of {SCORING_MODES}")
        if not 0.0 < self.reveal_threshold <= 1.0:
            raise ValueError("reveal_threshold must be in (0, 1]")


@dataclass(frozen=True)
class BlockState:
    """A denoising state: fixed prefix + a block with some tokens visible."""

    prefix_ids: torch.Tensor      # [P] long, P >= 1 (prompt + completed blocks)
    visible_tokens: torch.Tensor  # [L] long; entries at masked slots are ignored
    visible_mask: torch.Tensor    # [L] bool, True = visible

    def __post_init__(self) -> None:
        if self.prefix_ids.ndim != 1 or self.prefix_ids.numel() < 1:
            raise ValueError("prefix_ids must be 1-D with at least one token")
        if self.visible_tokens.ndim != 1 or self.visible_tokens.numel() < 1:
            raise ValueError("visible_tokens must be 1-D and non-empty")
        if self.visible_mask.shape != self.visible_tokens.shape:
            raise ValueError("visible_mask must match visible_tokens")
        if self.visible_mask.dtype != torch.bool:
            raise ValueError("visible_mask must be bool")

    @property
    def block_len(self) -> int:
        return int(self.visible_tokens.numel())

    @property
    def masked_idx(self) -> torch.Tensor:
        return (~self.visible_mask).nonzero(as_tuple=True)[0]


@dataclass
class CrossDLMTargets:
    """Aggregated teacher marginals for the masked positions of one state."""

    masked_idx: torch.Tensor   # [M]
    target: torch.Tensor       # [M, V] float32, rows sum to 1 (before top-k)
    ess: torch.Tensor          # [M] effective sample size of the K weights
    log_p_block: torch.Tensor  # [K] teacher log p(z^(k)) of the block
    completions: torch.Tensor  # [K, L]


def make_block_state(
    prefix_ids: torch.Tensor,
    block_tokens: torch.Tensor,
    visible_mask: torch.Tensor,
    block_size: int,
) -> BlockState:
    """Build a state, enforcing the supported block size range (4..16)."""
    if not MIN_BLOCK_SIZE <= block_size <= MAX_BLOCK_SIZE:
        raise ValueError(
            f"block_size must be in [{MIN_BLOCK_SIZE}, {MAX_BLOCK_SIZE}]")
    if block_tokens.numel() != block_size:
        raise ValueError(
            f"block has {block_tokens.numel()} tokens, expected {block_size}")
    return BlockState(prefix_ids, block_tokens, visible_mask)


# ---------------------------------------------------------------- teacher side
def _hi(x: torch.Tensor) -> torch.Tensor:
    """float32 working precision; float64 inputs stay float64 (tests, checks)."""
    return x if x.dtype == torch.float64 else x.float()


def _logits_of(out: Any) -> torch.Tensor:
    return out.logits if hasattr(out, "logits") else out


def _check_teacher(teacher: nn.Module) -> torch.Tensor:
    if teacher.training:
        raise ValueError("teacher must be in eval mode (call teacher.eval())")
    return teacher.get_input_embeddings().weight


def _block_logprobs(
    teacher: nn.Module,
    prefix_ids: torch.Tensor,
    z: torch.Tensor,
    *,
    need_grad: bool,
    logits_to_keep: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Teacher pass over prefix + each completion.

    Returns (logp [N, L, V] = log p(. | z_<i), log p(block) [N], g [N, L, d]
    or None). ``g`` is d log p(block) / d (input embedding at block slot i).
    """
    n, length = z.shape
    p = int(prefix_ids.numel())
    table = teacher.get_input_embeddings().weight
    ids = torch.cat([prefix_ids.unsqueeze(0).expand(n, p).to(z.device), z], 1)
    with torch.set_grad_enabled(need_grad):
        emb = table.detach()[ids].clone().requires_grad_(need_grad)
        kwargs: dict[str, Any] = {"inputs_embeds": emb}
        if logits_to_keep:
            kwargs["logits_to_keep"] = length + 1
        logits = _logits_of(teacher(**kwargs))
        if logits_to_keep:
            logits = logits[:, :length]
        else:
            logits = logits[:, p - 1:p - 1 + length]
        logp = F.log_softmax(_hi(logits), dim=-1)
        tok = logp.gather(-1, z.unsqueeze(-1)).squeeze(-1)
        block = tok.sum(-1)
        g = None
        if need_grad:
            (grad,) = torch.autograd.grad(block.sum(), emb)
            g = _hi(grad[:, p:, :])
    return logp.detach(), block.detach(), g


def _taylor_delta(
    logp: torch.Tensor, g: torch.Tensor, z: torch.Tensor,
    table: torch.Tensor, gamma: float,
) -> torch.Tensor:
    """Delta_hat [N, L, V] from Eq. 13 (exact current-token term + gradient)."""
    tab = _hi(table.detach())
    cur = logp - logp.gather(-1, z.unsqueeze(-1))
    proj = g @ tab.T                                           # [N, L, V]
    own = (g * tab[z]).sum(-1, keepdim=True)                   # g . e_{z_i}
    return cur + gamma * (proj - own)


def _exact_delta(
    teacher: nn.Module, prefix_ids: torch.Tensor, z: torch.Tensor,
    block: torch.Tensor, positions: torch.Tensor, vocab: int,
    logits_to_keep: bool, chunk: int = 4096,
) -> torch.Tensor:
    """Exact Delta [N, M, V]: one teacher forward per substituted token."""
    n, length = z.shape
    m = positions.numel()
    cand = torch.arange(vocab, device=z.device)
    var = z[:, None, None, :].repeat(1, m, vocab, 1)           # [N, M, V, L]
    for mi, i in enumerate(positions.tolist()):
        var[:, mi, :, i] = cand
    flat = var.reshape(-1, length)
    parts = []
    with torch.no_grad():
        for lo in range(0, flat.shape[0], chunk):
            _, blk, _ = _block_logprobs(
                teacher, prefix_ids, flat[lo:lo + chunk], need_grad=False,
                logits_to_keep=logits_to_keep)
            parts.append(blk)
    return torch.cat(parts).reshape(n, m, vocab) - block[:, None, None]


# ---------------------------------------------------------------- student side
def sample_completions(
    student_logits: torch.Tensor, state: BlockState, k: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """K independent one-step completions from the student's product heads.

    Returns (z [K, L] with visible tokens fixed, log_q [K, L] with
    log F_i(z_i | s) at masked slots and 0 at visible slots). Unit temperature
    over the full vocabulary: any truncation would have to enter log_q.
    """
    length = state.block_len
    if student_logits.shape[0] != length:
        raise ValueError("student_logits must be [L, V] for this state")
    logq = F.log_softmax(_hi(student_logits.detach()), dim=-1)
    midx = state.masked_idx.to(logq.device)
    z = state.visible_tokens.to(logq.device).unsqueeze(0).repeat(k, 1)
    log_q = torch.zeros(k, length, device=logq.device, dtype=logq.dtype)
    if midx.numel():
        draws = torch.multinomial(
            logq[midx].exp(), k, replacement=True, generator=generator)  # [M, K]
        z[:, midx] = draws.T
        log_q[:, midx] = logq[midx].gather(-1, draws).T
    return z, log_q


def build_targets(
    student_logits: torch.Tensor,
    state: BlockState,
    teacher: nn.Module,
    *,
    num_completions: int = 4,
    gamma: float = 1.0,
    beta: float = 1.0,
    scoring: str = "taylor",
    logits_to_keep: bool = False,
    generator: torch.Generator | None = None,
) -> CrossDLMTargets:
    """Teacher marginal targets pi_hat_i(v) for every masked slot (Eq. 15-16)."""
    if scoring not in SCORING_MODES:
        raise ValueError(f"scoring must be one of {SCORING_MODES}")
    table = _check_teacher(teacher)
    midx = state.masked_idx.to(student_logits.device)
    vocab = student_logits.shape[-1]
    if table.shape[0] != vocab:
        raise ValueError(
            f"student vocab {vocab} != teacher embedding rows {table.shape[0]}")
    if midx.numel() == 0:
        empty = torch.zeros(0, vocab, device=student_logits.device)
        return CrossDLMTargets(midx, empty, torch.zeros(0), torch.zeros(0),
                               torch.zeros(0, state.block_len, dtype=torch.long))
    z, log_q = sample_completions(student_logits, state, num_completions, generator)
    prefix = state.prefix_ids.to(z.device)
    logp, block, g = _block_logprobs(
        teacher, prefix, z, need_grad=scoring == "taylor",
        logits_to_keep=logits_to_keep)
    if scoring == "taylor":
        assert g is not None
        delta = _taylor_delta(logp, g, z, table, gamma)[:, midx]       # [K, M, V]
    else:
        delta = _exact_delta(teacher, prefix, z, block, midx, vocab,
                             logits_to_keep)
    log_b = torch.logsumexp(delta, dim=-1)                              # [K, M]
    s_total = log_q.sum(-1, keepdim=True)                               # [K, 1]
    log_r_minus_i = s_total - log_q[:, midx]                            # [K, M]
    log_w = block.unsqueeze(-1) + log_b - log_r_minus_i                 # [K, M]
    alpha = torch.softmax(beta * log_w, dim=0)                          # [K, M]
    local = torch.softmax(delta, dim=-1)                                # [K, M, V]
    target = (alpha.unsqueeze(-1) * local).sum(0)                       # [M, V]
    ess = 1.0 / (alpha ** 2).sum(0)
    return CrossDLMTargets(midx, target, ess, block, z)


def _sparsify(target: torch.Tensor, top_k: int | None) -> torch.Tensor:
    """Keep the top-k entries per row, unrenormalised (paper App. B.1)."""
    if top_k is None or top_k >= target.shape[-1]:
        return target
    vals, idx = target.topk(top_k, dim=-1)
    return torch.zeros_like(target).scatter(-1, idx, vals)


def crossdlm_marginal_loss(
    student_logits: torch.Tensor,
    state: BlockState,
    teacher: nn.Module,
    cfg: CrossDLMConfig | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """CrossDLM fitting loss (Eq. 17) for one denoising state.

    ``student_logits`` [L, V] carries the gradient; targets and importance
    weights are constants. Returns (loss, stats). A state with no masked slot
    gives a zero loss that still depends on the logits.
    """
    cfg = cfg or CrossDLMConfig()
    if state.block_len != cfg.block_size:
        raise ValueError(
            f"state block length {state.block_len} != cfg.block_size {cfg.block_size}")
    tg = build_targets(
        student_logits, state, teacher,
        num_completions=cfg.num_completions, gamma=cfg.gamma, beta=cfg.beta,
        scoring=cfg.scoring, logits_to_keep=cfg.logits_to_keep,
        generator=generator)
    if tg.masked_idx.numel() == 0:
        return _hi(student_logits).sum() * 0.0, {"n_masked": 0.0}
    target = _sparsify(tg.target, cfg.target_top_k)
    logq = F.log_softmax(_hi(student_logits), dim=-1)[tg.masked_idx]
    loss = -(target * logq).sum(-1).mean()
    ent = -(tg.target * tg.target.clamp_min(1e-30).log()).sum(-1)
    stats = {
        "n_masked": float(tg.masked_idx.numel()),
        "mean_ess": float(tg.ess.mean()),
        "min_ess": float(tg.ess.min()),
        "target_entropy": float(ent.mean()),
        "retained_mass": float(target.sum(-1).mean()),
        "teacher_logp_block": float(tg.log_p_block.mean()),
    }
    return loss, stats


def crossdlm_batch_loss(
    student_logits: Sequence[torch.Tensor],
    states: Sequence[BlockState],
    teacher: nn.Module,
    cfg: CrossDLMConfig | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Mean of per-state losses (prefix lengths differ, so states loop)."""
    if len(student_logits) != len(states) or not states:
        raise ValueError("need one logits tensor per state, and at least one")
    losses, stats = [], []
    for lg, st in zip(student_logits, states):
        loss, s = crossdlm_marginal_loss(lg, st, teacher, cfg, generator)
        losses.append(loss)
        stats.append(s)
    keys = {k for s in stats for k in s}
    agg = {k: sum(s.get(k, 0.0) for s in stats) / len(stats) for k in keys}
    return torch.stack(losses).mean(), agg


# ------------------------------------------------------ on-policy state source
def reveal_step(
    student_logits: torch.Tensor, state: BlockState, threshold: float,
) -> BlockState:
    """One denoising step: reveal every masked slot whose top probability
    exceeds ``threshold`` with its argmax token; if none qualifies, reveal the
    single most confident slot (paper App. B.1)."""
    midx = state.masked_idx
    if midx.numel() == 0:
        return state
    probs = torch.softmax(_hi(student_logits.detach()), -1)[midx]
    conf, tok = probs.max(-1)
    pick = conf > threshold
    if not bool(pick.any()):
        pick = torch.zeros_like(pick)
        pick[int(conf.argmax())] = True
    new_tokens = state.visible_tokens.clone()
    new_mask = state.visible_mask.clone()
    new_tokens[midx[pick]] = tok[pick].to(new_tokens.dtype)
    new_mask[midx[pick]] = True
    return BlockState(state.prefix_ids, new_tokens, new_mask)


def collect_denoising_states(
    student_fn: Callable[[BlockState], torch.Tensor],
    prefix_ids: torch.Tensor, block_size: int, threshold: float = 0.9,
) -> list[BlockState]:
    """Non-terminal states visited while the student denoises one block,
    starting fully masked. Each step reveals >= 1 slot, so at most L states."""
    state = make_block_state(
        prefix_ids, torch.zeros(block_size, dtype=torch.long),
        torch.zeros(block_size, dtype=torch.bool), block_size)
    states: list[BlockState] = []
    while state.masked_idx.numel() > 0:
        states.append(state)
        state = reveal_step(student_fn(state), state, threshold)
    return states


# ------------------------------------------------------------------ CLI / cfg
def add_crossdlm_args(ap: argparse.ArgumentParser) -> None:
    """Flags shared by SelfForge trainers that distil a parallel drafter."""
    d = CrossDLMConfig()
    ap.add_argument("--crossdlm", action="store_true",
                    help="enable CrossDLM suffix-gradient distillation")
    ap.add_argument("--crossdlm-block-size", type=int, default=d.block_size,
                    help=f"block size, {MIN_BLOCK_SIZE}..{MAX_BLOCK_SIZE}")
    ap.add_argument("--crossdlm-num-completions", type=int,
                    default=d.num_completions, help="K one-step completions")
    ap.add_argument("--crossdlm-gamma", type=float, default=d.gamma,
                    help="suffix-correction multiplier in [0, 1]")
    ap.add_argument("--crossdlm-beta", type=float, default=d.beta,
                    help="importance-weight tempering in [0, 1]")
    ap.add_argument("--crossdlm-top-k", type=int, default=d.target_top_k,
                    help="keep the top-k target entries (0 = dense)")
    ap.add_argument("--crossdlm-scoring", choices=SCORING_MODES,
                    default=d.scoring, help="taylor (training) or exact (reference)")
    ap.add_argument("--crossdlm-reveal-threshold", type=float,
                    default=d.reveal_threshold)
    ap.add_argument("--crossdlm-logits-to-keep", action="store_true",
                    help="HF teachers: compute logits only for the block tail")


def config_from_args(args: argparse.Namespace) -> CrossDLMConfig:
    return CrossDLMConfig(
        block_size=args.crossdlm_block_size,
        num_completions=args.crossdlm_num_completions,
        gamma=args.crossdlm_gamma,
        beta=args.crossdlm_beta,
        target_top_k=args.crossdlm_top_k or None,
        scoring=args.crossdlm_scoring,
        reveal_threshold=args.crossdlm_reveal_threshold,
        logits_to_keep=args.crossdlm_logits_to_keep,
    )


class _ToyTeacher(nn.Module):
    """Tiny causal teacher: embedding + causal mean-mix + MLP head."""

    def __init__(self, vocab: int, dim: int, seed: int = 0) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(vocab, dim)
        self.mix = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, vocab)
        for p in self.parameters():
            p.data = torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.5

    def get_input_embeddings(self) -> nn.Embedding:
        return self.emb

    def forward(self, inputs_embeds: torch.Tensor, **_: Any) -> torch.Tensor:
        t = inputs_embeds.shape[1]
        csum = inputs_embeds.cumsum(1) / torch.arange(
            1, t + 1, device=inputs_embeds.device).view(1, t, 1)
        h = torch.tanh(self.mix(csum)) + inputs_embeds
        return self.out(h)


def selfcheck(vocab: int = 7, dim: int = 6) -> dict[str, Any]:
    """Finite-difference parity of the suffix gradient on a toy teacher."""
    torch.manual_seed(0)
    teacher = _ToyTeacher(vocab, dim).double().eval()
    prefix = torch.tensor([1, 2, 3])
    z = torch.tensor([[4, 0, 5, 2]])
    block = z.shape[1]
    _, _, g = _block_logprobs(teacher, prefix, z, need_grad=True,
                              logits_to_keep=False)
    assert g is not None
    table = teacher.emb.weight.detach()
    worst = 0.0
    for i in range(block):
        direction = torch.randn(dim, dtype=torch.float64)
        eps = 1e-6
        vals = []
        for sign in (1.0, -1.0):
            emb = table[torch.cat([prefix, z[0]])].clone()
            emb[prefix.numel() + i] += sign * eps * direction
            with torch.no_grad():
                lp = F.log_softmax(teacher(inputs_embeds=emb.unsqueeze(0)), -1)[0]
            p = prefix.numel()
            vals.append(sum(float(lp[p - 1 + j, z[0, j]]) for j in range(block)))
        fd = (vals[0] - vals[1]) / (2 * eps)
        an = float((g[0, i] * direction).sum())
        worst = max(worst, abs(fd - an) / max(1.0, abs(an)))
    return {"schema": "crossdlm-selfcheck/1", "max_rel_err": worst,
            "ok": worst < 1e-6, "block": block, "vocab": vocab, "dtype": "float64"}


def _cmd_demo(args: argparse.Namespace) -> int:
    cfg = config_from_args(args)
    torch.manual_seed(args.seed)
    vocab = args.vocab
    teacher = _ToyTeacher(vocab, 16, seed=1).eval()
    prefix = torch.tensor([1, 2, 3])
    student = nn.Parameter(torch.randn(cfg.block_size, vocab))
    gen = torch.Generator().manual_seed(args.seed)
    states = collect_denoising_states(
        lambda st: student.detach(), prefix, cfg.block_size, cfg.reveal_threshold)
    loss, stats = crossdlm_batch_loss(
        [student] * len(states), states, teacher, cfg, gen)
    loss.backward()
    assert student.grad is not None
    print(json.dumps({"loss": float(loss.detach()), "states": len(states),
                      "grad_norm": float(student.grad.norm()),
                      "config": asdict(cfg), "stats": stats}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selfcheck", help="finite-difference gradient parity receipt")
    demo = sub.add_parser("demo", help="one loss/backward on a toy teacher")
    demo.add_argument("--vocab", type=int, default=32)
    demo.add_argument("--seed", type=int, default=0)
    add_crossdlm_args(demo)
    args = ap.parse_args(argv)
    if args.cmd == "selfcheck":
        res = selfcheck()
        print(json.dumps(res))
        return 0 if res["ok"] else 1
    return _cmd_demo(args)


if __name__ == "__main__":
    sys.exit(main())
