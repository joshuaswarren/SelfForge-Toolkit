"""prime-rl AsyncRL stabilization ports for SelfForge Gen-7.

Ports of two mechanisms from PrimeIntellect-ai/prime-rl @ ae84c92d64
(Apache-2.0), the Olam Labs per-task pass-rate curriculum filter
(Workbook #147), and the on-grid FP8 stochastic-rounding probe described
in the INTELLECT-4 technical report (Appendix K):

1. IcePop + exact score centering over the truncated sampling support.
   ``selective_log_softmax_with_support`` re-normalizes trainer logprobs
   strictly inside the sampler's captured support S_t (top-p / top-k
   truncation), so the importance ratio ``e^{lp_train - lp_infer}`` is exact
   on the truncated distribution instead of diverging off-policy. The
   sampler-side support is captured as CSR rows
   (``TokenSupport``: packed ``(id, logprob)`` entries per token, see
   ``TokenSupport``). ``icepop_loss`` adds the exact score-centering
   correction: accepted support head keeps ``p * mask``, the rejected tail
   is folded into a single multiple-importance-sampling ratio
   ``rho = (1 - q_head) / (1 - p_head)``, and a replayed support (the whole
   mask captured, no tail) makes the correction exact.

2. Mixed-outcome-only multi-effort linear length penalty.
   ``cost_length_penalty`` implements ``r = s - min(1, lambda_e *
   (w_out * n_out + w_in * n_in))`` from ``GRPOAlgorithm.score_group``:
   the penalty is charged ONLY on mixed-outcome groups (groups that are
   neither all-solved nor all-failed — those are never trained on),
   with a per-source ``weight`` = the slope of the base model's
   reward-vs-cost Pareto curve at that source's reasoning effort
   (INTELLECT-4 used 4.7e-6 / 2.8e-6 / 0.5e-6 for max/high/low),
   and ``skip_stop_conditions`` exempting framework-limit stops.

3. Per-task pass-rate curriculum filter (Olam Labs, Workbook #147).
   ``pass_rate_curriculum_filter`` keeps only tasks whose measured pass
   rate lands inside the moderate-difficulty band used for hill-climbing
   (default ``[0.25, 0.55]``): all-pass tasks carry no gradient signal,
   near-zero-pass tasks starve the batch — both are dropped from the
   training mix. Composes with the mixed-outcome gate above: the band
   filters which tasks enter the group, the gate filters which groups
   get charged.

4. On-grid FP8 stochastic-rounding probe ``update_kept`` (Appendix K).
   When SFT starts from FP8-released weights, quantizing each update back
   onto the FP8 grid with RTN destroys most of the update
   (``update_kept`` ~0.06-0.47 → ~10% higher loss); shared-seed stochastic
   rounding keeps it unbiased (``update_kept ~1.0``). Once updates move
   weights off-grid (simulated RTN ``update_kept ~0.96``), SR can be
   disabled in RL to cut trainer-inference variance.
   ``update_kept`` measures ``sum(d_Q * d_BF16) / sum(d_BF16^2)``;
   ``fp8_stochastic_round`` performs shared-seed unbiased rounding onto
   the e4m3 grid.

Source: prime_rl/trainer/rl/loss.py, trainer/models/layers/lm_head.py,
orchestrator/algo/grpo.py, configs/blocks/length_penalty.py
(https://github.com/PrimeIntellect-ai/prime-rl @ ae84c92d64)

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor

# ------------------------------------------------------- Token support


@dataclass(frozen=True)
class TokenSupport:
    """Per-token sampler support as CSR rows: token ``i`` owns entries
    ``offsets[i]:offsets[i + 1]``. ``offsets`` stays on the host, so slicing
    rows never waits on the device. ``logprobs`` are the sampler logprobs of
    the support entries; ``replayed`` marks rows whose full sampling mask was
    captured (no tail exists)."""

    ids: Tensor
    offsets: Tensor
    replayed: Tensor
    logprobs: Tensor | None = None
    sparse_backward: bool = False

    @property
    def num_rows(self) -> int:
        return self.offsets.numel() - 1

    def rows(self, start: int, end: int) -> "TokenSupport":
        first, last = int(self.offsets[start]), int(self.offsets[end])
        return replace(
            self,
            ids=self.ids[first:last],
            offsets=self.offsets[start:end + 1] - first,
            replayed=self.replayed[start:end],
            logprobs=self.logprobs[first:last] if self.logprobs is not None else None,
        )

    def shift_left(self) -> "TokenSupport":
        """Align with labels: drop the first token's row and append an empty one."""
        shifted = self.rows(1, self.num_rows)
        return replace(
            shifted,
            offsets=torch.cat([shifted.offsets, shifted.offsets[-1:]]),
            replayed=torch.cat([shifted.replayed, shifted.replayed.new_zeros(1)]),
        )

    def to(self, device, non_blocking: bool = False) -> "TokenSupport":
        return replace(
            self,
            ids=self.ids.to(device, non_blocking=non_blocking),
            replayed=self.replayed.to(device, non_blocking=non_blocking),
            logprobs=self.logprobs.to(device, non_blocking=non_blocking)
            if self.logprobs is not None else None,
        )

    def row_index(self) -> Tensor:
        """The token row of every entry, int32 on the device of ``ids``."""
        counts = self.offsets.diff().to(self.ids.device)
        rows = torch.arange(self.num_rows, device=self.ids.device, dtype=torch.int32)
        return torch.repeat_interleave(rows, counts, output_size=self.ids.numel())


def support_replay_mask(support: TokenSupport, labels: Tensor, rows: Tensor) -> Tensor:
    """Tokens replayable against their sampling mask: the row is a replayed
    mask and contains the label (a label outside its mask means misaligned
    data, so those tokens fall back to full-vocab normalization)."""
    hits = (support.ids == labels[rows]).to(torch.int32)
    return support.replayed & (hits.new_zeros(support.num_rows).index_add_(0, rows, hits) > 0)


# ------------------------------------------------- Support log-softmax


def selective_log_softmax(logits: Tensor, index: Tensor) -> Tensor:
    """Per-token logprob of ``index`` under full-vocab normalization."""
    logprobs = logits.log_softmax(dim=-1)
    return torch.gather(logprobs, dim=-1, index=index.unsqueeze(-1)).squeeze(-1)


def _segment_logsumexp(values: Tensor, rows: Tensor, num_rows: int) -> Tensor:
    """Differentiable logsumexp per row of flat ``values``; -inf for empty
    rows (their gradient is zero)."""
    row_max = values.new_full((num_rows,), float("-inf")).scatter_reduce(
        0, rows, values.detach(), "amax")
    total = values.new_zeros(num_rows).index_add(
        0, rows, torch.exp(values - row_max[rows]))
    return row_max + torch.where(total > 0, total, 1.0).log()


def selective_log_softmax_with_support(
    logits: Tensor, index: Tensor, support: TokenSupport
) -> tuple[Tensor, Tensor]:
    """Per-token logprobs with support replay, and the logprob of every
    support entry under the same normalization: tokens with a usable
    sampling mask (see ``support_replay_mask``) get
    ``logits[index] - logsumexp(logits[mask])``, others full-vocab.

    ``logits``/``index`` are ``[1, seq, vocab]`` / ``[1, seq]``; returns
    ``([1, seq] token logprobs, [entries] support-entry logprobs)``.
    """
    logits, index = logits.squeeze(0), index.squeeze(0)
    rows = support.row_index().long()
    # Out-of-vocabulary ids (invalid evidence, raised after the step) get -inf like in the fused head
    in_vocab = (support.ids >= 0) & (support.ids < logits.shape[-1])
    support_logits = logits[rows, torch.where(in_vocab, support.ids, 0).long()].masked_fill(
        ~in_vocab, float("-inf"))
    replay = support_replay_mask(support, index, rows)
    logz = torch.where(replay, _segment_logsumexp(support_logits, rows, support.num_rows),
                       logits.logsumexp(-1))
    target_logits = logits.gather(-1, index.unsqueeze(-1)).squeeze(-1)
    return (target_logits - logz).unsqueeze(0), support_logits - logz[rows]


# --------------------------------------------------------- IcePop loss


def _safe_mean(values: Tensor, mask: Tensor) -> Tensor:
    """Mean of values over a boolean mask; returns 0 when mask is empty."""
    denom = torch.clamp_min(mask.sum(), 1)
    return (values[mask] / denom).sum()


def _mismatch_kl_from_log_ratio(log_importance_ratio: Tensor) -> Tensor:
    # Keep headroom for FP32 reductions across tokens and ranks.
    metric_limit = log_importance_ratio.new_tensor(1e30)
    mismatch_kl = torch.expm1(log_importance_ratio.clamp(max=metric_limit.log())) - log_importance_ratio
    return mismatch_kl.clamp(max=metric_limit)


def icepop_loss(
    trainer_logprobs: Tensor,
    inference_logprobs: Tensor,
    advantages: Tensor,
    loss_mask: Tensor,
    *,
    loss_weights: Tensor | None = None,
    ratio_low: float = 0.2,
    ratio_high: float = 5.0,
    adv_tau: float = 1.0,
    score_centering: bool = False,
    trainer_support_logprobs: Tensor | None = None,
    sampler_support_logprobs: Tensor | None = None,
    support_rows: Tensor | None = None,
    support_replayed: Tensor | None = None,
) -> tuple[Tensor, dict]:
    """IcePop policy gradient: tokens are accepted only inside a fixed
    importance-ratio band ``[ratio_low, ratio_high]`` (prime-rl uses
    [0.2, 5.0]); the gradient is the PG term on accepted tokens plus —
    with ``score_centering`` — the exact score-centering correction over
    the captured sampling support.

    Returns ``(loss, metrics)``; ``metrics`` mirrors the upstream key set.
    """
    log_importance_ratio = trainer_logprobs[loss_mask] - inference_logprobs[loss_mask]
    advantages = advantages[loss_mask]
    weights = loss_weights[loss_mask] if loss_weights is not None else None

    log_ratio_low = log_importance_ratio.new_tensor(ratio_low).log()
    log_ratio_high = log_importance_ratio.new_tensor(ratio_high).log()
    detached_log_ratio = log_importance_ratio.detach()
    is_masked = (detached_log_ratio < log_ratio_low) | (detached_log_ratio > log_ratio_high)
    keep_mask = ~is_masked

    importance_ratio = torch.exp(log_importance_ratio[keep_mask])
    per_token_loss = -adv_tau * advantages[keep_mask] * importance_ratio
    if weights is not None:
        per_token_loss = per_token_loss * weights[keep_mask]

    loss = per_token_loss.sum()
    centering_metrics = {}
    if score_centering and log_importance_ratio.numel():
        if support_rows is None:
            raise ValueError("Score centering requires sampler top logprobs on every RL token")
        mask = loss_mask
        rows = support_rows.long()

        def row_sum(values: Tensor) -> Tensor:
            return values.new_zeros(mask.shape[0]).index_add(0, rows, values)

        head = trainer_support_logprobs
        sampler = sampler_support_logprobs.detach()
        if not bool((row_sum(torch.ones_like(sampler)) > 0)[mask].all()):
            raise ValueError("Score centering is missing sampler heads on RL tokens")
        with torch.no_grad():
            p = head.exp()
            p_head, q_head = row_sum(p), row_sum(sampler.exp())
            head_log_ratio = head - sampler
            accepted = (head_log_ratio >= log_ratio_low) & (head_log_ratio <= log_ratio_high)
            # q * (p/q) * mask = p * mask, without unstable exponentiation.
            mass = p * accepted
            rho = (1.0 - q_head).clamp_min(1e-6) / (1.0 - p_head).clamp_min(1e-6)
            tail_log_ratio = -rho.log()
            # The proportional tail has one ratio; MIS accepts all or none.
            alpha = ((tail_log_ratio >= log_ratio_low) & (tail_log_ratio <= log_ratio_high)).to(p.dtype)
            # A replayed support has no sampler tail: its centering is exact.
            replayed = support_replayed
            alpha = alpha.masked_fill(replayed, 0.0)
            mass = mass - alpha[rows] * p
            total_mass = row_sum(mass)
            centering_metrics["score_centering/replayed"] = replayed[mask].to(p.dtype)
            centering_metrics["score_centering/tail_scale"] = alpha[mask]
            centering_metrics["score_centering/head_mass"] = q_head[mask]
            centering_metrics["score_centering/logit_correction_l1"] = (
                row_sum((mass - p * total_mass[rows]).abs())
                + (1.0 - p_head).clamp_min(0.0) * total_mass.abs()
            )[mask]
        correction = adv_tau * advantages.detach() * row_sum(mass * head)[mask]
        if weights is not None:
            correction = correction * weights
        # Rejected sampled actions still contribute the centering correction.
        loss = loss + correction.sum()

    mismatch_kl = _mismatch_kl_from_log_ratio(log_importance_ratio)
    metrics = {
        "masked_mismatch_kl": _safe_mean(mismatch_kl, is_masked),
        "unmasked_mismatch_kl": _safe_mean(mismatch_kl, keep_mask),
        "is_masked": is_masked.sum() / max(is_masked.numel(), 1),
        **centering_metrics,
    }
    return loss, metrics


# ------------------------------------ Mixed-outcome cost length penalty


def is_solved_all(rewards: Tensor) -> bool:
    """Every rollout in the group solved the task (``reward >= 1``)."""
    return rewards.numel() > 0 and bool((rewards >= 1.0).all())


def is_solved_none(rewards: Tensor) -> bool:
    """No rollout in the group achieved a positive reward (``reward <= 0``)."""
    return rewards.numel() > 0 and bool((rewards <= 0.0).all())


def cost_length_penalty(
    rewards: Tensor,
    output_tokens: Tensor,
    input_tokens: Tensor,
    *,
    weight: float,
    output_token_weight: float = 1.0,
    input_token_weight: float = 1.0,
    exempt_mask: Tensor | None = None,
) -> Tensor:
    """Multi-effort linear cost penalty (``CostLengthPenaltyConfig``):
    ``r - clip(weight * cost, 0, 1)`` with
    ``cost = out_w * n_out + in_w * n_in`` in tokens.

    Called only for mixed-outcome groups (``is_solved_all`` /
    ``is_solved_none`` must gate the call site — those groups are never
    trained on or charged). ``weight`` is lambda_e, the slope of the base
    model's reward-vs-cost Pareto curve at that source's reasoning effort
    (INTELLECT-4: 4.7e-6 / 2.8e-6 / 0.5e-6 for max/high/low); each source
    carries its own slope, so run one call per effort and concatenate.
    ``exempt_mask`` zeroes the penalty for skip_stop_conditions rollouts
    (e.g. ``max_turn_tokens``); run-wide caps stay charged.
    """
    rewards = rewards.to(torch.float64)
    cost = output_token_weight * output_tokens.to(torch.float64) \
        + input_token_weight * input_tokens.to(torch.float64)
    penalty = (weight * cost).clamp(0, 1)
    if exempt_mask is not None:
        penalty = penalty.masked_fill(exempt_mask, 0.0)
    return (rewards - penalty).float()


# ------------------------------- Pass-rate curriculum filter


def pass_rate_curriculum_filter(
    pass_rates: Tensor,
    low: float = 0.25,
    high: float = 0.55,
) -> Tensor:
    """Per-task curriculum filter (Olam Labs): boolean mask keeping tasks
    whose measured pass rate falls inside ``[low, high]``. Tasks below the
    band (too hard / no signal yet) and above it (saturated / no gradient)
    are excluded from the training mix."""
    if not (0.0 <= low <= high <= 1.0):
        raise ValueError("need 0 <= low <= high <= 1")
    return (pass_rates >= low) & (pass_rates <= high)


# --------------------------- On-grid FP8 stochastic-rounding probe


def _e4m3_grid() -> Tensor:
    """All finite e4m3 values, sorted (sign * 2^(e-7) * (1 + m/8);
    exp-field 0 = subnormals m * 2^-9; exp-field 15 m=7 is NaN)."""
    vals = [0.0]
    for e in range(0, 16):
        for m in range(0, 8):
            if e == 15 and m == 7:
                continue  # NaN
            v = (m / 8.0) * (2.0 ** -6) if e == 0 else (1.0 + m / 8.0) * (2.0 ** (e - 7))
            vals.append(v)
    g = torch.tensor(sorted(set(vals)))
    return torch.cat([-g.flip(0), g[1:]])


_E4M3_GRID = _e4m3_grid()


def fp8_stochastic_round(x: Tensor, generator: torch.Generator | None = None) -> Tensor:
    """Unbiased shared-seed stochastic rounding onto the e4m3 grid.

    Each element rounds to the bracketing grid points with probability
    proportional to the distance, so E[round(x)] = x exactly — the same
    quantized value is produced wherever the generator seed matches
    (shared-seed SR between trainer and inference in SFT). Saturating:
    values beyond +-448 clamp to +-448.
    """
    g = _E4M3_GRID.to(x.device)
    clamped = x.clamp(float(g[0]), float(g[-1]))
    hi = torch.searchsorted(g, clamped.contiguous(), right=True).clamp(max=g.numel() - 1)
    lo = (hi - 1).clamp_min(0)
    lo = torch.where(g[hi] == clamped, hi, lo)
    lo_v, hi_v = g[lo], g[hi]
    span = hi_v - lo_v
    p_up = torch.where(span > 0, (clamped - lo_v) / span.clamp_min(1e-30),
                       torch.zeros_like(clamped))
    u = torch.rand(x.shape, generator=generator, device=x.device, dtype=x.dtype)
    return torch.where(u < p_up, hi_v, lo_v)


def fp8_rtn_round(x: Tensor) -> Tensor:
    """Round-to-nearest onto the e4m3 grid (off-grid RTN reference)."""
    g = _E4M3_GRID.to(x.device)
    clamped = x.clamp(float(g[0]), float(g[-1]))
    hi = torch.searchsorted(g, clamped.contiguous(), right=True).clamp(max=g.numel() - 1)
    lo = (hi - 1).clamp_min(0)
    lo = torch.where(g[hi] == clamped, hi, lo)
    return torch.where(clamped - g[lo] <= g[hi] - clamped, g[lo], g[hi])


def update_kept(d_quantized: Tensor, d_bf16: Tensor, eps: float = 1e-30) -> Tensor:
    """On-grid quantization probe (Appendix K):
    ``sum(d_Q * d_BF16) / sum(d_BF16^2)`` — the fraction of the BF16 update
    direction that survives quantization. RTN on already-on-grid weights
    destroys most of the update (0.06-0.47, ~10% higher loss); shared-seed
    stochastic rounding keeps it unbiased (~1.0); once SFT moves weights
    off-grid (~0.96) SR can be disabled in RL."""
    dq = d_quantized.reshape(-1).double()
    db = d_bf16.reshape(-1).double()
    return (dq * db).sum() / (db * db).sum().clamp_min(eps)
