#!/usr/bin/env python3
"""LoRA-NPO (Nesterov Policy Optimization) for async off-policy RLVR (WB #392).

Clean-room implementation of Nesterov Policy Optimization (arXiv:2612.41057)
adapted for LoRA adapters in SelfForge-Toolkit async quantized-rollout RLVR:

1. LoRA-only Nesterov moving anchor (``LoRANesterovAnchor``):
   Maintains slow EMA ``m_k`` and lookahead anchor ``phi_k`` strictly over
   LoRA adapter parameters (``<200 MB`` on a 35B model instead of two full
   BF16 weight copies):

       m_{k+1}   = beta * m_k + (1 - beta) * theta_{k+1}
       phi_{k+1} = alpha * theta_{k+1} + (1 - alpha) * m_{k+1}

   Universal default: ``beta = 0.99``, ``alpha = 0.90``. Explicitly rejects
   ``alpha >= 0.99`` (the paper's Qwen3.5-2B ablation collapses by -40.6 pp
   at ``alpha = 0.99``).

2. Ratio-free Policy Mirror Descent variance objective (Eq. 3):
   Eliminates importance ratios ``pi_theta / mu`` completely by minimizing

       -Cov_mu(A, log(pi_theta / pi_phi)) + 0.5 * Var_mu(log(pi_theta / pi_phi))

   computed in FP64 (or FP32) over the rollout sampler's top-128 tokens plus
   one residual tail probability bucket ``p_tail = 1 - sum(top128)``. For
   single-action RLVR trajectories ``a_t ~ mu``, the unbiased shift-invariant
   covariance estimator ``A_t * (r(a_t) - E_mu[r])`` satisfies
   ``E_{a~mu}[A(a) * (r(a) - E_mu[r])] = Cov_mu(A, r)`` identically.

3. Zero-dropout anchor integrity (``validate_npo_anchor_model``):
   Enforces ``dropout == 0.0`` across all model modules and config fields so
   the no-grad anchor forward pass (``capture_reference_logits``) and policy
   forward pass see identical deterministic activations.

``negative_preference_loss`` is a separate objective for training LoRA on
verifier-rejected completions against a frozen reference, not the Nesterov
objective above.

Usage:
    python3 scripts/npo_rlvr.py --demo
    python3 scripts/npo_rlvr.py --compare-stale
    python3 scripts/npo_rlvr.py --estimate-footprint --num-layers 40 --hidden-size 4096 --rank 32
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import sys
from typing import Any, Iterable, Iterator, Mapping

import torch
from torch import Tensor, nn
from torch.autograd.function import once_differentiable
import torch.nn.functional as F

if __package__:
    from . import rlvr_rollout_pack
else:
    import rlvr_rollout_pack

SCHEMA = "lora-npo-rlvr/1"

DEFAULT_BETA = 0.99
DEFAULT_ALPHA = 0.90
MAX_SAFE_ALPHA = 0.99
DEFAULT_TOP_K = rlvr_rollout_pack.NPO_TOP_K
DEFAULT_VAR_COEF = 1.0
IGNORE_INDEX = -100

# Tolerance for tiny FP16/BF16 sampler probability overshoot above 1.0.
_MAX_SAMPLER_OVERSHOOT = 1e-3
# Max positive sampler logprob jitter tolerated before failing closed.
_MAX_SAMPLER_LOGP_JITTER = 1e-4

_DROPOUT_CONFIG_FIELDS = (
    "dropout",
    "attention_dropout",
    "hidden_dropout",
    "hidden_dropout_prob",
    "attention_probs_dropout_prob",
    "resid_pdrop",
    "embd_pdrop",
    "attn_pdrop",
    "classifier_dropout",
    "lora_dropout",
)


def _check_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def validate_npo_hyperparams(
    *,
    beta: float = DEFAULT_BETA,
    alpha: float = DEFAULT_ALPHA,
    top_k: int = DEFAULT_TOP_K,
    var_coef: float = DEFAULT_VAR_COEF,
) -> tuple[float, float, int, float]:
    """Validate NPO hyperparameters, including the ``alpha >= 0.99`` cliff guard."""
    b = _check_finite_float(beta, "beta")
    a = _check_finite_float(alpha, "alpha")
    vc = _check_finite_float(var_coef, "var_coef")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k must be a positive integer, got {top_k!r}")
    if not (0.0 <= b < 1.0):
        raise ValueError(f"beta must lie in [0.0, 1.0), got {b}")
    if a < 0.0:
        raise ValueError(f"alpha must be >= 0.0, got {a}")
    if a >= MAX_SAFE_ALPHA:
        raise ValueError(
            f"alpha={a} triggers the NPO instability cliff (must be < {MAX_SAFE_ALPHA}; "
            f"recommended default {DEFAULT_ALPHA})"
        )
    if vc <= 0.0:
        raise ValueError(f"var_coef must be positive, got {vc}")
    return b, a, top_k, vc


def _resolve_compute_dtype(compute_dtype: torch.dtype | str) -> torch.dtype:
    if isinstance(compute_dtype, str):
        key = compute_dtype.strip().lower()
        if key in ("float64", "fp64", "double"):
            return torch.float64
        if key in ("float32", "fp32", "float"):
            return torch.float32
        raise ValueError(f"compute_dtype must be float32 or float64, got {compute_dtype!r}")
    if compute_dtype in (torch.float32, torch.float64):
        return compute_dtype
    raise ValueError(f"compute_dtype must be torch.float32 or torch.float64, got {compute_dtype!r}")


@dataclass(frozen=True)
class NPOConfig:
    """Configuration for LoRA-NPO RLVR training."""

    beta: float = DEFAULT_BETA
    alpha: float = DEFAULT_ALPHA
    top_k: int = DEFAULT_TOP_K
    var_coef: float = DEFAULT_VAR_COEF
    compute_dtype: str = "float64"
    lora_only: bool = True
    enforce_zero_dropout: bool = True

    def __post_init__(self) -> None:
        validate_npo_hyperparams(
            beta=self.beta,
            alpha=self.alpha,
            top_k=self.top_k,
            var_coef=self.var_coef,
        )
        _resolve_compute_dtype(self.compute_dtype)

    @property
    def torch_compute_dtype(self) -> torch.dtype:
        return _resolve_compute_dtype(self.compute_dtype)


# ---------------------------------------------------------------------------
# Zero-dropout validation & LoRA parameter selection
# ---------------------------------------------------------------------------


def validate_npo_anchor_model(model: nn.Module) -> None:
    """Enforce zero dropout across every submodule and config attribute.

    Nonzero dropout injects independent stochastic noise between the learner
    forward pass and the no-grad anchor forward pass, corrupting
    ``log(pi_theta / pi_phi)``.
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"expected nn.Module, got {type(model).__name__}")

    violations: list[str] = []
    for mod_name, module in model.named_modules():
        label = mod_name or "<root>"
        cls_lower = type(module).__name__.lower()

        if isinstance(module, nn.modules.dropout._DropoutNd):
            if float(module.p) != 0.0:
                violations.append(f"{label} ({type(module).__name__}.p={module.p})")
            continue

        if "dropout" in cls_lower or "dropout" in label.lower():
            p_val = getattr(module, "p", None)
            if isinstance(p_val, (int, float)) and not isinstance(p_val, bool):
                if float(p_val) != 0.0:
                    violations.append(f"{label} ({type(module).__name__}.p={p_val})")

        if isinstance(module, (nn.MultiheadAttention, nn.RNNBase)):
            d_val = getattr(module, "dropout", 0.0)
            if isinstance(d_val, (int, float)) and not isinstance(d_val, bool) and float(d_val) != 0.0:
                violations.append(f"{label} ({type(module).__name__}.dropout={d_val})")

        cfg = getattr(module, "config", None)
        if cfg is not None:
            for field in _DROPOUT_CONFIG_FIELDS:
                val = getattr(cfg, field, None)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) != 0.0:
                    violations.append(f"{label}.config.{field}={val}")

    if violations:
        details = "; ".join(violations)
        raise ValueError(f"NPO requires zero dropout across policy and anchor model: {details}")


def is_lora_parameter_name(name: str) -> bool:
    """Return True if ``name`` refers to a LoRA adapter parameter."""
    lower = name.lower()
    segments = lower.split(".")
    return any(
        seg.startswith("lora_")
        or seg in ("lora_a", "lora_b", "lora_embedding_a", "lora_embedding_b")
        for seg in segments
    )


def _extract_named_tensors(
    model_or_params: nn.Module | Mapping[str, Tensor] | Iterable[tuple[str, Tensor]],
) -> dict[str, Tensor]:
    if isinstance(model_or_params, nn.Module):
        return {name: p for name, p in model_or_params.named_parameters()}
    if isinstance(model_or_params, Mapping):
        return {str(k): v for k, v in model_or_params.items()}
    return {str(k): v for k, v in model_or_params}


def estimate_lora_anchor_footprint_mb(
    *,
    num_layers: int,
    hidden_size: int,
    rank: int,
    num_target_projections: int = 4,
    state_dtype: torch.dtype = torch.float32,
) -> float:
    """Estimate combined ``m + phi`` footprint (MiB) for LoRA-NPO on a model.

    Each target projection ``(hidden_size x hidden_size)`` has two LoRA factors
    (``A: rank x hidden``, ``B: hidden x rank``), and NPO stores two buffers
    (``m`` and ``phi``) per LoRA parameter.
    """
    if num_layers < 1 or hidden_size < 1 or rank < 1 or num_target_projections < 1:
        raise ValueError("num_layers, hidden_size, rank, num_target_projections must be >= 1")
    elem_bytes = torch.empty((), dtype=state_dtype).element_size()
    lora_params = num_layers * num_target_projections * 2 * rank * hidden_size
    total_bytes = 2 * lora_params * elem_bytes
    return total_bytes / (1024.0 * 1024.0)


class LoRANesterovAnchor:
    """Nesterov moving anchor ``(m_k, phi_k)`` tracked strictly over LoRA weights.

    Update equations at learner step ``k -> k + 1``:
        m_{k+1}   = beta * m_k + (1 - beta) * theta_{k+1}
        phi_{k+1} = alpha * theta_{k+1} + (1 - alpha) * m_{k+1}

    With ``lora_only=True`` (default), frozen base weights are never copied;
    only LoRA adapter parameters are held in ``m`` and ``phi``. The anchor
    state is 2 * num_layers * num_projections * 2 * rank * hidden elements in
    ``state_dtype``; a 35B shape (40 layers, hidden 4096, 4 projections) is
    160 MiB at rank 16 in FP32 or rank 32 in BF16, and 320 MiB at rank 32 in
    FP32, so the 200 MiB bound holds for rank <= 19 in FP32.
    """

    def __init__(
        self,
        model_or_params: nn.Module | Mapping[str, Tensor] | Iterable[tuple[str, Tensor]],
        *,
        beta: float = DEFAULT_BETA,
        alpha: float = DEFAULT_ALPHA,
        lora_only: bool = True,
        state_dtype: torch.dtype = torch.float32,
        enforce_zero_dropout: bool = True,
    ) -> None:
        self.beta, self.alpha, _, _ = validate_npo_hyperparams(beta=beta, alpha=alpha)
        if state_dtype not in (torch.float32, torch.float64, torch.bfloat16, torch.float16):
            raise ValueError(f"unsupported state_dtype: {state_dtype}")
        self.lora_only = bool(lora_only)
        self.state_dtype = state_dtype
        self.enforce_zero_dropout = bool(enforce_zero_dropout)

        if isinstance(model_or_params, nn.Module) and self.enforce_zero_dropout:
            validate_npo_anchor_model(model_or_params)

        all_params = _extract_named_tensors(model_or_params)
        if self.lora_only:
            selected = {k: v for k, v in all_params.items() if is_lora_parameter_name(k)}
            if not selected:
                raise ValueError(
                    "lora_only=True found no LoRA parameters (expected names containing 'lora_'); "
                    "refusing to silently allocate full-model anchor buffers"
                )
        else:
            if isinstance(model_or_params, nn.Module):
                selected = {k: v for k, v in all_params.items() if v.requires_grad}
            else:
                selected = dict(all_params)
            if not selected:
                raise ValueError("no parameters selected for Nesterov anchor")

        self.ema: dict[str, Tensor] = {}
        self.anchor: dict[str, Tensor] = {}
        for name, param in selected.items():
            snap = param.detach().to(dtype=self.state_dtype).clone()
            self.ema[name] = snap
            self.anchor[name] = snap.clone()
        self.step_count = 0

    @property
    def param_names(self) -> tuple[str, ...]:
        return tuple(self.anchor.keys())

    @property
    def num_parameters(self) -> int:
        return sum(t.numel() for t in self.anchor.values())

    def footprint_bytes(self) -> int:
        """Exact memory footprint in bytes of ``m`` and ``phi`` buffers combined."""
        return sum(t.numel() * t.element_size() for t in self.ema.values()) + sum(
            t.numel() * t.element_size() for t in self.anchor.values()
        )

    def footprint_mb(self) -> float:
        return self.footprint_bytes() / (1024.0 * 1024.0)

    @torch.no_grad()
    def step(
        self,
        model_or_params: nn.Module | Mapping[str, Tensor] | Iterable[tuple[str, Tensor]],
    ) -> dict[str, float]:
        """Advance slow EMA ``m`` and Nesterov lookahead anchor ``phi`` by one step."""
        params = _extract_named_tensors(model_or_params)
        missing = [k for k in self.anchor if k not in params]
        if missing:
            raise KeyError(f"tracked LoRA parameters missing from model: {missing[:4]}")

        ema_drift_sq = 0.0
        anchor_drift_sq = 0.0
        anchor_to_policy_sq = 0.0

        for name in self.anchor:
            theta = params[name].detach().to(device=self.ema[name].device, dtype=self.state_dtype)
            if theta.shape != self.ema[name].shape:
                raise ValueError(
                    f"shape mismatch for {name}: expected {tuple(self.ema[name].shape)}, "
                    f"got {tuple(theta.shape)}"
                )
            prev_m = self.ema[name]
            prev_phi = self.anchor[name]
            new_m = self.beta * prev_m + (1.0 - self.beta) * theta
            new_phi = self.alpha * theta + (1.0 - self.alpha) * new_m

            ema_drift_sq += float((new_m - prev_m).pow(2).sum().item())
            anchor_drift_sq += float((new_phi - prev_phi).pow(2).sum().item())
            anchor_to_policy_sq += float((theta - new_phi).pow(2).sum().item())

            self.ema[name] = new_m
            self.anchor[name] = new_phi

        self.step_count += 1
        return {
            "step": float(self.step_count),
            "ema_drift_l2": math.sqrt(ema_drift_sq),
            "anchor_drift_l2": math.sqrt(anchor_drift_sq),
            "anchor_to_policy_l2": math.sqrt(anchor_to_policy_sq),
            "footprint_mb": self.footprint_mb(),
        }

    @contextmanager
    def apply_anchor(self, model: nn.Module) -> Iterator[nn.Module]:
        """Temporarily swap tracked LoRA parameters with ``phi`` for anchor forward passes.

        Swaps parameter ``.data`` references instead of mutating live parameter
        storage in place so autograd version counters on any existing policy
        graph remain intact.
        """
        if self.enforce_zero_dropout:
            validate_npo_anchor_model(model)
        params = dict(model.named_parameters())
        missing = [k for k in self.anchor if k not in params]
        if missing:
            raise KeyError(f"tracked LoRA parameters missing from model: {missing[:4]}")

        saved: dict[str, Tensor] = {}
        with torch.no_grad():
            for name, phi in self.anchor.items():
                p = params[name]
                saved[name] = p.data
                p.data = phi.to(device=p.device, dtype=p.dtype, copy=True)
        try:
            with torch.no_grad():
                yield model
        finally:
            with torch.no_grad():
                for name, orig_data in saved.items():
                    params[name].data = orig_data

    @torch.no_grad()
    def capture_reference_logits(self, model: nn.Module, *args: Any, **kwargs: Any) -> Tensor:
        """Run a no-grad anchor forward pass (mirrors ``npo_capture_reference``)."""
        with self.apply_anchor(model) as anchor_model:
            out = anchor_model(*args, **kwargs)
        logits = out.logits if hasattr(out, "logits") else out
        if not isinstance(logits, Tensor):
            raise TypeError(f"expected Tensor or object with .logits, got {type(logits).__name__}")
        return logits.detach()

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "beta": self.beta,
            "alpha": self.alpha,
            "lora_only": self.lora_only,
            "step_count": self.step_count,
            "ema": {k: v.detach().cpu().clone() for k, v in self.ema.items()},
            "anchor": {k: v.detach().cpu().clone() for k, v in self.anchor.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        validate_npo_hyperparams(beta=state["beta"], alpha=state["alpha"])
        ema_in = state["ema"]
        anchor_in = state["anchor"]
        if set(ema_in.keys()) != set(self.ema.keys()) or set(anchor_in.keys()) != set(self.anchor.keys()):
            raise ValueError("state_dict parameter keys do not match tracked anchor keys")
        for k in self.ema:
            self.ema[k] = ema_in[k].to(device=self.ema[k].device, dtype=self.state_dtype).clone()
            self.anchor[k] = anchor_in[k].to(device=self.anchor[k].device, dtype=self.state_dtype).clone()
        self.beta = float(state["beta"])
        self.alpha = float(state["alpha"])
        self.step_count = int(state["step_count"])


# ---------------------------------------------------------------------------
# Ratio-free NPO variance/covariance objective over top-K + 1 tail bucket
# ---------------------------------------------------------------------------


def _log1mexp(x: Tensor) -> Tensor:
    """Numerically accurate ``log(1 - exp(x))`` for ``x < 0`` with finite gradients."""
    ln2 = math.log(2.0)
    high = x > -ln2
    x_high = torch.where(high, x, x.new_full((), -0.5))
    x_low = torch.where(high, x.new_full((), -1.0), x)
    return torch.where(
        high,
        torch.log(-torch.expm1(x_high)),
        torch.log1p(-torch.exp(x_low)),
    )


def _tail_eps_for_dtype(dtype: torch.dtype) -> float:
    return 1e-12 if dtype == torch.float64 else 1e-6


def build_sampler_distribution(
    top_sampler_logp: Tensor,
    *,
    top_valid_mask: Tensor | None = None,
    compute_dtype: torch.dtype | str = torch.float64,
) -> tuple[Tensor, Tensor, Tensor]:
    """Construct probability-conserving ``(top_probs, tail_prob, has_tail)`` over top-K + 1 tail bucket.

    Returns ``top_probs`` of shape ``[..., K]``, ``tail_prob`` of shape ``[...]``,
    and boolean ``has_tail`` of shape ``[...]`` in ``compute_dtype`` (FP64 or FP32).
    Guarantees ``top_probs.sum(-1) + tail_prob == 1.0`` on every position.
    """
    dtype = _resolve_compute_dtype(compute_dtype)
    if top_sampler_logp.ndim < 1 or top_sampler_logp.shape[-1] < 1:
        raise ValueError(f"top_sampler_logp must have shape [..., K>=1], got {tuple(top_sampler_logp.shape)}")

    if top_valid_mask is None:
        valid = torch.isfinite(top_sampler_logp)
    else:
        if top_valid_mask.shape != top_sampler_logp.shape:
            raise ValueError(
                f"top_valid_mask {tuple(top_valid_mask.shape)} must match "
                f"top_sampler_logp {tuple(top_sampler_logp.shape)}"
            )
        valid = top_valid_mask.bool()
        if (valid & ~torch.isfinite(top_sampler_logp)).any():
            raise ValueError("top_sampler_logp contains non-finite values on valid top-K entries")

    if (torch.isnan(top_sampler_logp) | (top_sampler_logp == math.inf)).any():
        raise ValueError("top_sampler_logp contains NaN or +inf")

    # Reduce over the fixed-shape mask instead of gathering valid entries;
    # exp(-inf) already zeroes the masked probabilities.
    lp = top_sampler_logp.detach().to(dtype).masked_fill(~valid, -math.inf)
    max_lp = float(lp.max().item())
    if max_lp > _MAX_SAMPLER_LOGP_JITTER:
        raise ValueError(f"top_sampler_logp contains positive log-probability {max_lp:.6f}")

    top_probs = lp.clamp(max=0.0).exp()
    head_mass = top_probs.sum(dim=-1)

    if float(head_mass.max().item()) > 1.0 + _MAX_SAMPLER_OVERSHOOT:
        raise ValueError(
            f"sampler top-K probabilities sum to {float(head_mass.max().item()):.6f} > 1.0 + {_MAX_SAMPLER_OVERSHOOT}"
        )

    overshoot = head_mass > 1.0
    norm = torch.where(overshoot, head_mass, torch.ones_like(head_mass))
    top_probs = top_probs / norm.unsqueeze(-1)
    head_mass = top_probs.sum(dim=-1)
    tail_prob = torch.where(overshoot, torch.zeros_like(head_mass), (1.0 - head_mass).clamp(min=0.0))
    eps = _tail_eps_for_dtype(dtype)
    has_tail = tail_prob > eps
    # Fold sub-epsilon dust into exact zero so tail never divides by noise, and
    # re-absorb tiny residual into top_probs when total mass is still positive.
    dust_only = (~has_tail) & (tail_prob > 0.0) & (head_mass > 0.0)
    top_probs = torch.where(
        dust_only.unsqueeze(-1),
        top_probs / head_mass.clamp(min=eps).unsqueeze(-1),
        top_probs,
    )
    tail_prob = torch.where(has_tail, tail_prob, torch.zeros_like(tail_prob))
    return top_probs, tail_prob, has_tail


def compute_bucket_log_ratios(
    top_policy_logp: Tensor,
    top_anchor_logp: Tensor,
    has_tail: Tensor,
    *,
    top_valid_mask: Tensor | None = None,
    compute_dtype: torch.dtype | str = torch.float64,
) -> tuple[Tensor, Tensor]:
    """Compute ``r_j = log(pi_theta(j) / pi_phi(j))`` for top-K tokens and the 1 tail bucket."""
    dtype = _resolve_compute_dtype(compute_dtype)
    if top_policy_logp.shape != top_anchor_logp.shape:
        raise ValueError(
            f"top_policy_logp {tuple(top_policy_logp.shape)} must match "
            f"top_anchor_logp {tuple(top_anchor_logp.shape)}"
        )

    pol = top_policy_logp.to(dtype)
    anc = top_anchor_logp.detach().to(dtype)

    if top_valid_mask is None:
        valid = torch.ones_like(pol, dtype=torch.bool)
    else:
        if top_valid_mask.shape != pol.shape:
            raise ValueError(
                f"top_valid_mask {tuple(top_valid_mask.shape)} must match "
                f"top_policy_logp {tuple(pol.shape)}"
            )
        valid = top_valid_mask.bool()

    safe_pol = torch.where(valid, pol, pol.new_zeros(()))
    safe_anc = torch.where(valid, anc, anc.new_zeros(()))
    top_log_ratios = torch.where(valid, safe_pol - safe_anc, pol.new_zeros(()))

    # Log-probability of the head set under policy and anchor.
    neg_inf = pol.new_full((), -math.inf)
    pol_for_lse = torch.where(valid, pol, neg_inf)
    anc_for_lse = torch.where(valid, anc, neg_inf)
    has_any_valid = valid.any(dim=-1)

    log_head_pol = torch.where(
        has_any_valid,
        torch.logsumexp(torch.where(has_any_valid.unsqueeze(-1), pol_for_lse, pol.new_full((), -1.0)), dim=-1),
        neg_inf,
    )
    log_head_anc = torch.where(
        has_any_valid,
        torch.logsumexp(torch.where(has_any_valid.unsqueeze(-1), anc_for_lse, anc.new_full((), -1.0)), dim=-1),
        neg_inf,
    )

    eps = _tail_eps_for_dtype(dtype)
    # When has_tail is False (top-K covers 100% of sampler support), substitute
    # a safe constant -1.0 before log1mexp so backward never touches 0 * inf.
    safe_head_pol = torch.where(has_tail, log_head_pol.clamp(max=-eps), pol.new_full((), -1.0))
    safe_head_anc = torch.where(has_tail, log_head_anc.clamp(max=-eps), anc.new_full((), -1.0))

    log_tail_pol = torch.where(has_any_valid, _log1mexp(safe_head_pol), pol.new_zeros(()))
    log_tail_anc = torch.where(has_any_valid, _log1mexp(safe_head_anc), anc.new_zeros(()))
    tail_log_ratio = torch.where(has_tail, log_tail_pol - log_tail_anc, pol.new_zeros(()))
    return top_log_ratios, tail_log_ratio


def npo_bucket_moments(
    top_policy_logp: Tensor,
    top_anchor_logp: Tensor,
    top_sampler_logp: Tensor,
    *,
    top_valid_mask: Tensor | None = None,
    compute_dtype: torch.dtype | str = torch.float64,
) -> dict[str, Tensor]:
    """Compute exact ``E_mu[r]`` and centered ``Var_mu(r)`` over top-K + 1 tail bucket."""
    top_probs, tail_prob, has_tail = build_sampler_distribution(
        top_sampler_logp,
        top_valid_mask=top_valid_mask,
        compute_dtype=compute_dtype,
    )
    valid = top_valid_mask.bool() if top_valid_mask is not None else torch.isfinite(top_sampler_logp)
    top_r, tail_r = compute_bucket_log_ratios(
        top_policy_logp,
        top_anchor_logp,
        has_tail,
        top_valid_mask=valid,
        compute_dtype=compute_dtype,
    )
    mean_r = (top_probs * top_r).sum(dim=-1) + tail_prob * tail_r
    top_centered = top_r - mean_r.unsqueeze(-1)
    tail_centered = tail_r - mean_r
    var_r = (top_probs * top_centered.pow(2)).sum(dim=-1) + tail_prob * tail_centered.pow(2)
    return {
        "mean_r": mean_r,
        "var_r": var_r,
        "top_probs": top_probs,
        "tail_prob": tail_prob,
        "top_log_ratios": top_r,
        "tail_log_ratio": tail_r,
    }


def npo_exact_distribution_loss(
    top_policy_logp: Tensor,
    top_anchor_logp: Tensor,
    top_sampler_logp: Tensor,
    top_advantages: Tensor,
    tail_advantage: Tensor,
    *,
    loss_mask: Tensor | None = None,
    top_valid_mask: Tensor | None = None,
    var_coef: float = DEFAULT_VAR_COEF,
    compute_dtype: torch.dtype | str = torch.float64,
) -> tuple[Tensor, dict[str, float]]:
    """Exact discrete NPO objective over all ``K + 1`` buckets:

        L = -Cov_mu(A, log(pi_theta / pi_phi)) + 0.5 * var_coef * Var_mu(log(pi_theta / pi_phi))

    When ``var_coef == 1.0``, this satisfies the exact PMD identity
    ``L == 0.5 * Var_mu(r - A) - 0.5 * Var_mu(A)``.
    """
    _, _, _, vc = validate_npo_hyperparams(var_coef=var_coef)
    dtype = _resolve_compute_dtype(compute_dtype)
    if top_advantages.shape != top_policy_logp.shape:
        raise ValueError(
            f"top_advantages {tuple(top_advantages.shape)} must match "
            f"top_policy_logp {tuple(top_policy_logp.shape)}"
        )
    if tail_advantage.shape != top_policy_logp.shape[:-1]:
        raise ValueError(
            f"tail_advantage {tuple(tail_advantage.shape)} must match "
            f"leading dims {tuple(top_policy_logp.shape[:-1])}"
        )

    moments = npo_bucket_moments(
        top_policy_logp,
        top_anchor_logp,
        top_sampler_logp,
        top_valid_mask=top_valid_mask,
        compute_dtype=dtype,
    )
    top_probs = moments["top_probs"]
    tail_prob = moments["tail_prob"]
    top_r = moments["top_log_ratios"]
    tail_r = moments["tail_log_ratio"]
    mean_r = moments["mean_r"]
    var_r = moments["var_r"]

    top_a = top_advantages.detach().to(dtype)
    tail_a = tail_advantage.detach().to(dtype)
    mean_a = (top_probs * top_a).sum(dim=-1) + tail_prob * tail_a
    cov_ar = (
        (top_probs * (top_a - mean_a.unsqueeze(-1)) * (top_r - mean_r.unsqueeze(-1))).sum(dim=-1)
        + tail_prob * (tail_a - mean_a) * (tail_r - mean_r)
    )
    per_pos = -cov_ar + 0.5 * vc * var_r

    if loss_mask is None:
        mask = torch.ones_like(per_pos, dtype=torch.bool)
    else:
        if loss_mask.shape != per_pos.shape:
            raise ValueError(f"loss_mask {tuple(loss_mask.shape)} must match {tuple(per_pos.shape)}")
        mask = loss_mask.bool()
        if not mask.any():
            raise ValueError("loss_mask selects no tokens")

    w = mask.to(dtype)
    denom = w.sum()
    loss = (per_pos.masked_fill(~mask, 0.0) * w).sum() / denom
    if not torch.isfinite(loss):
        raise ValueError("non-finite NPO loss")

    metrics = {
        "loss": float(loss.detach().item()),
        "cov_mean": float((cov_ar.detach().masked_fill(~mask, 0.0) * w).sum().item() / denom.item()),
        "var_mean": float((var_r.detach().masked_fill(~mask, 0.0) * w).sum().item() / denom.item()),
        "mean_log_ratio": float((mean_r.detach().masked_fill(~mask, 0.0) * w).sum().item() / denom.item()),
        "tail_mass_mean": float((tail_prob.detach().masked_fill(~mask, 0.0) * w).sum().item() / denom.item()),
        "valid_tokens": float(denom.item()),
    }
    return loss, metrics


_LOG_SOFTMAX_CHUNK_BYTES_CPU = 1 << 20
_LOG_SOFTMAX_CHUNK_BYTES_CUDA = 8 << 20


def _log_softmax_chunk_rows(num_rows: int, vocab: int, dtype: torch.dtype, device: torch.device) -> int:
    """Choose row-chunk height keeping FP32/FP64 vocab workspace L2/L3-resident."""
    elem_bytes = 8 if dtype == torch.float64 else 4
    target = _LOG_SOFTMAX_CHUNK_BYTES_CPU if device.type == "cpu" else _LOG_SOFTMAX_CHUNK_BYTES_CUDA
    rows = max(1, target // max(vocab * elem_bytes, 1))
    if device.type == "cpu":
        # Give ATen's row-parallel log_softmax at least one row per active CPU thread.
        rows = max(rows, torch.get_num_threads())
    return min(num_rows, rows)


def _read_logits_chunk(
    logits_flat: Tensor,
    active_idx: Tensor | None,
    start: int,
    end: int,
    out_buf: Tensor,
) -> tuple[int, int] | Tensor | None:
    """Copy a row chunk into ``out_buf`` without intermediate BF16 copies on contiguous slices."""
    if active_idx is None:
        out_buf.copy_(logits_flat[start:end])
        return None
    idx_c = active_idx[start:end]
    if logits_flat.device.type == "cpu":
        first = int(idx_c[0])
        last = int(idx_c[-1])
        if last - first == (end - start) - 1:
            out_buf.copy_(logits_flat[first : last + 1])
            return (first, last + 1)
    out_buf.copy_(logits_flat.index_select(0, idx_c))
    return idx_c


def _chunked_gathered_log_softmax_nograd(
    logits_flat: Tensor,
    active_idx: Tensor | None,
    sampled_ids: Tensor,
    head_ids: Tensor,
    compute_dtype: torch.dtype,
    chunk_rows: int,
) -> tuple[Tensor, Tensor]:
    """Gather sampled and top-K log-softmax entries chunk-by-chunk without a full-vocab FP64 buffer."""
    n = int(sampled_ids.shape[0])
    k = int(head_ids.shape[1])
    v = int(logits_flat.shape[1])
    device = logits_flat.device
    out_s = torch.empty((n,), device=device, dtype=compute_dtype)
    out_h = torch.empty((n, k), device=device, dtype=compute_dtype)
    c = min(chunk_rows, n)
    cast_buf = torch.empty((c, v), device=device, dtype=compute_dtype)
    for s in range(0, n, c):
        e = min(s + c, n)
        cb = cast_buf[: e - s]
        _read_logits_chunk(logits_flat, active_idx, s, e, cb)
        lp = F.log_softmax(cb, dim=-1)
        out_s[s:e] = lp.gather(-1, sampled_ids[s:e].unsqueeze(-1)).squeeze(-1)
        out_h[s:e] = lp.gather(-1, head_ids[s:e])
    return out_s, out_h


class _ChunkedGatheredLogSoftmax(torch.autograd.Function):
    """Bit-exact chunked gathered ``log_softmax`` that retains zero FP64 full-vocab buffers.

    Forward runs ATen's fused ``F.log_softmax`` on L2/L3-resident row chunks and
    gathers only the ``K + 1`` required log-probabilities, never materializing or
    saving ``[N_active, V]`` FP64 tensors. Backward recomputes each cache-resident
    chunk with ``F.log_softmax`` and runs ``torch._log_softmax_backward_data``
    using a sparsely cleared chunk gradient buffer, preserving exact bit-for-bit
    parity with dense ``F.log_softmax`` forward and backward.
    """

    @staticmethod
    def forward(
        ctx: Any,
        logits_flat: Tensor,
        active_idx: Tensor | None,
        sampled_ids: Tensor,
        head_ids: Tensor,
        compute_dtype: torch.dtype,
        chunk_rows: int,
    ) -> tuple[Tensor, Tensor]:
        out_s, out_h = _chunked_gathered_log_softmax_nograd(
            logits_flat, active_idx, sampled_ids, head_ids, compute_dtype, chunk_rows
        )
        ctx.compute_dtype = compute_dtype
        ctx.chunk_rows = min(chunk_rows, int(sampled_ids.shape[0]))
        ctx.has_active = active_idx is not None
        if active_idx is not None:
            ctx.save_for_backward(logits_flat, active_idx, sampled_ids, head_ids)
        else:
            ctx.save_for_backward(logits_flat, sampled_ids, head_ids)
        return out_s, out_h

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_s: Tensor | None, grad_h: Tensor | None):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        if ctx.has_active:
            logits_flat, active_idx, sampled_ids, head_ids = ctx.saved_tensors
        else:
            logits_flat, sampled_ids, head_ids = ctx.saved_tensors
            active_idx = None
        n = int(sampled_ids.shape[0])
        v = int(logits_flat.shape[1])
        dtype = ctx.compute_dtype
        c = ctx.chunk_rows
        device = logits_flat.device
        grad_out = torch.zeros_like(logits_flat) if active_idx is not None else torch.empty_like(logits_flat)
        cast_buf = torch.empty((c, v), device=device, dtype=dtype)
        g_buf = torch.zeros((c, v), device=device, dtype=dtype)
        for s in range(0, n, c):
            e = min(s + c, n)
            m = e - s
            cb = cast_buf[:m]
            gb = g_buf[:m]
            slice_or_idx = _read_logits_chunk(logits_flat, active_idx, s, e, cb)
            lp = F.log_softmax(cb, dim=-1)
            h_c = head_ids[s:e]
            s_c = sampled_ids[s:e].unsqueeze(-1)
            if grad_h is not None:
                gb.scatter_add_(-1, h_c, grad_h[s:e])
            if grad_s is not None:
                gb.scatter_add_(-1, s_c, grad_s[s:e].unsqueeze(-1))
            dx = torch._log_softmax_backward_data(gb, lp, -1, dtype)
            if active_idx is None:
                grad_out[s:e] = dx
            elif isinstance(slice_or_idx, tuple):
                grad_out[slice_or_idx[0] : slice_or_idx[1]] = dx
            else:
                grad_out.index_copy_(0, slice_or_idx, dx.to(logits_flat.dtype))
            if grad_h is not None:
                gb.scatter_(-1, h_c, 0.0)
            if grad_s is not None:
                gb.scatter_(-1, s_c, 0.0)
        return grad_out, None, None, None, None, None


def _npo_active_token_loss(
    sampled_pol_act: Tensor,
    sampled_anc_act: Tensor,
    top_pol_act: Tensor,
    top_anc_act: Tensor,
    top_sampler_act: Tensor,
    adv_act: Tensor,
    *,
    top_valid_act: Tensor | None,
    active_flat: Tensor | None,
    total_positions: int,
    var_coef: float,
    dtype: torch.dtype,
) -> tuple[Tensor, dict[str, float]]:
    """Compute NPO token loss on compacted active rows while preserving exact dense reduction order."""
    moments = npo_bucket_moments(
        top_pol_act,
        top_anc_act,
        top_sampler_act,
        top_valid_mask=top_valid_act,
        compute_dtype=dtype,
    )
    mean_r = moments["mean_r"]
    var_r = moments["var_r"]
    tail_prob = moments["tail_prob"]

    pol_s = sampled_pol_act.to(dtype)
    anc_s = sampled_anc_act.detach().to(dtype)
    adv = adv_act.detach().to(dtype)
    cov_est = adv * ((pol_s - anc_s) - mean_r)
    per_token = -cov_est + 0.5 * var_coef * var_r

    n_active = int(sampled_pol_act.shape[0])
    denom = pol_s.new_full((), float(n_active))
    if active_flat is not None:
        # Scatter only the 5 tiny 1-D active vectors into dense zeros so the
        # summation tree order matches dense [B, L] reductions bit-for-bit.
        def _sum_dense(values: Tensor) -> Tensor:
            return values.new_zeros((total_positions,)).index_copy_(0, active_flat, values).sum()

        loss = _sum_dense(per_token) / denom
        if not torch.isfinite(loss):
            raise ValueError("non-finite NPO loss on active tokens")
        d_val = denom.item()
        metrics = {
            "loss": float(loss.detach().item()),
            "cov_mean": float(_sum_dense(cov_est.detach()).item() / d_val),
            "var_mean": float(_sum_dense(var_r.detach()).item() / d_val),
            "mean_log_ratio": float(_sum_dense(mean_r.detach()).item() / d_val),
            "tail_mass_mean": float(_sum_dense(tail_prob.detach()).item() / d_val),
            "valid_tokens": float(d_val),
        }
        return loss, metrics

    loss = per_token.sum() / denom
    if not torch.isfinite(loss):
        raise ValueError("non-finite NPO loss on active tokens")
    d_val = denom.item()
    metrics = {
        "loss": float(loss.detach().item()),
        "cov_mean": float(cov_est.detach().sum().item() / d_val),
        "var_mean": float(var_r.detach().sum().item() / d_val),
        "mean_log_ratio": float(mean_r.detach().sum().item() / d_val),
        "tail_mass_mean": float(tail_prob.detach().sum().item() / d_val),
        "valid_tokens": float(d_val),
    }
    return loss, metrics


def npo_token_loss(
    sampled_policy_logp: Tensor,
    sampled_anchor_logp: Tensor,
    top_policy_logp: Tensor,
    top_anchor_logp: Tensor,
    top_sampler_logp: Tensor,
    advantages: Tensor,
    loss_mask: Tensor,
    *,
    top_valid_mask: Tensor | None = None,
    var_coef: float = DEFAULT_VAR_COEF,
    compute_dtype: torch.dtype | str = torch.float64,
) -> tuple[Tensor, dict[str, float]]:
    """Ratio-free NPO trajectory RLVR loss computed in FP64/FP32.

    For each response token ``a_t ~ mu`` with advantage ``A_t``:
        r(a_t) = log pi_theta(a_t) - log pi_phi(a_t)
        L_t    = -A_t * (r(a_t) - E_mu[r]) + 0.5 * var_coef * Var_mu(r)

    where ``E_mu[r]`` and ``Var_mu(r)`` are evaluated over the sampler's
    top-K tokens plus one residual tail probability bucket ``1 - sum(topK)``.
    """
    _, _, _, vc = validate_npo_hyperparams(var_coef=var_coef)
    dtype = _resolve_compute_dtype(compute_dtype)

    lead_shape = sampled_policy_logp.shape
    for name, tensor in (
        ("sampled_anchor_logp", sampled_anchor_logp),
        ("advantages", advantages),
        ("loss_mask", loss_mask),
    ):
        if tensor.shape != lead_shape:
            raise ValueError(f"{name} {tuple(tensor.shape)} must match sampled_policy_logp {tuple(lead_shape)}")
    if top_policy_logp.shape[:-1] != lead_shape or top_sampler_logp.shape != top_policy_logp.shape:
        raise ValueError(
            f"top-K tensors must have shape {tuple(lead_shape) + ('K',)}, got "
            f"top_policy_logp={tuple(top_policy_logp.shape)}, "
            f"top_sampler_logp={tuple(top_sampler_logp.shape)}"
        )
    if top_anchor_logp.shape != top_policy_logp.shape:
        raise ValueError(
            f"top_policy_logp {tuple(top_policy_logp.shape)} must match "
            f"top_anchor_logp {tuple(top_anchor_logp.shape)}"
        )
    if top_valid_mask is not None and top_valid_mask.shape != top_policy_logp.shape:
        raise ValueError(
            f"top_valid_mask {tuple(top_valid_mask.shape)} must match "
            f"top_sampler_logp {tuple(top_sampler_logp.shape)}"
        )

    mask = loss_mask.bool()
    flat_mask = mask.reshape(-1)
    active_flat = flat_mask.nonzero(as_tuple=True)[0]
    n_active = int(active_flat.numel())
    if n_active == 0:
        raise ValueError("loss_mask selects no tokens")

    total = int(flat_mask.numel())
    k = int(top_policy_logp.shape[-1])
    if n_active != total:
        # Compact to active rows before bucket moments so padded positions do
        # no exp/logsumexp/log1mexp work and cannot inject NaN/inf logprobs.
        sampled_pol_act = sampled_policy_logp.reshape(-1).index_select(0, active_flat)
        sampled_anc_act = sampled_anchor_logp.reshape(-1).index_select(0, active_flat)
        top_pol_act = top_policy_logp.reshape(-1, k).index_select(0, active_flat)
        top_anc_act = top_anchor_logp.reshape(-1, k).index_select(0, active_flat)
        top_sampler_act = top_sampler_logp.reshape(-1, k).index_select(0, active_flat)
        adv_act = advantages.reshape(-1).index_select(0, active_flat)
        top_valid_act = (
            top_valid_mask.reshape(-1, k).index_select(0, active_flat).bool()
            if top_valid_mask is not None
            else None
        )
        return _npo_active_token_loss(
            sampled_pol_act,
            sampled_anc_act,
            top_pol_act,
            top_anc_act,
            top_sampler_act,
            adv_act,
            top_valid_act=top_valid_act,
            active_flat=active_flat,
            total_positions=total,
            var_coef=vc,
            dtype=dtype,
        )

    return _npo_active_token_loss(
        sampled_policy_logp.reshape(-1),
        sampled_anchor_logp.reshape(-1),
        top_policy_logp.reshape(-1, k),
        top_anchor_logp.reshape(-1, k),
        top_sampler_logp.reshape(-1, k),
        advantages.reshape(-1),
        top_valid_act=top_valid_mask.reshape(-1, k).bool() if top_valid_mask is not None else None,
        active_flat=None,
        total_positions=total,
        var_coef=vc,
        dtype=dtype,
    )


def npo_loss_from_logits(
    policy_logits: Tensor,
    anchor_logits: Tensor,
    labels: Tensor,
    top_token_ids: Tensor,
    top_sampler_logp: Tensor,
    advantages: Tensor,
    loss_mask: Tensor,
    *,
    top_valid_mask: Tensor | None = None,
    var_coef: float = DEFAULT_VAR_COEF,
    compute_dtype: torch.dtype | str = torch.float64,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[Tensor, dict[str, float]]:
    """Compute LoRA-NPO loss directly from ``[B, L, V]`` policy and anchor logits."""
    _, _, _, vc = validate_npo_hyperparams(var_coef=var_coef)
    dtype = _resolve_compute_dtype(compute_dtype)
    if policy_logits.shape != anchor_logits.shape or policy_logits.ndim < 2:
        raise ValueError(
            f"policy_logits {tuple(policy_logits.shape)} and anchor_logits "
            f"{tuple(anchor_logits.shape)} must share shape [..., V]"
        )
    vocab = policy_logits.shape[-1]
    lead = policy_logits.shape[:-1]
    if labels.shape != lead:
        raise ValueError(f"labels {tuple(labels.shape)} must match {tuple(lead)}")
    if advantages.shape != lead:
        raise ValueError(f"advantages {tuple(advantages.shape)} must match {tuple(lead)}")
    if loss_mask.shape != lead:
        raise ValueError(f"loss_mask {tuple(loss_mask.shape)} must match {tuple(lead)}")
    if top_token_ids.shape != top_sampler_logp.shape or top_token_ids.shape[:-1] != lead:
        raise ValueError(
            f"top_token_ids {tuple(top_token_ids.shape)} and top_sampler_logp "
            f"{tuple(top_sampler_logp.shape)} must match {tuple(lead) + ('K',)}"
        )
    if top_valid_mask is not None and top_valid_mask.shape != top_token_ids.shape:
        raise ValueError(
            f"top_valid_mask {tuple(top_valid_mask.shape)} must match "
            f"top_token_ids {tuple(top_token_ids.shape)}"
        )

    eff_mask = loss_mask.bool() & (labels != ignore_index)
    flat_mask = eff_mask.reshape(-1)
    active_flat = flat_mask.nonzero(as_tuple=True)[0]
    n_active = int(active_flat.numel())
    if n_active == 0:
        raise ValueError("loss_mask (after ignore_index) selects no tokens")

    total = int(flat_mask.numel())
    compact = n_active != total
    k = int(top_token_ids.shape[-1])

    safe_labels = torch.where(eff_mask, labels.long(), torch.zeros_like(labels, dtype=torch.long))
    if ((safe_labels < 0) | (safe_labels >= vocab)).any():
        raise ValueError("labels contain out-of-range token ids on active positions")

    if top_valid_mask is None:
        in_range = (top_token_ids >= 0) & (top_token_ids < vocab) & torch.isfinite(top_sampler_logp)
    else:
        in_range = top_valid_mask.bool()
        if ((top_token_ids[in_range] < 0) | (top_token_ids[in_range] >= vocab)).any():
            raise ValueError("top_token_ids contain out-of-range token ids on valid entries")

    safe_top_ids = torch.where(in_range, top_token_ids.long(), torch.zeros_like(top_token_ids, dtype=torch.long))

    if compact:
        sampled_ids = safe_labels.reshape(-1).index_select(0, active_flat)
        head_ids = safe_top_ids.reshape(-1, k).index_select(0, active_flat)
        sampler_act = top_sampler_logp.reshape(-1, k).index_select(0, active_flat)
        adv_act = advantages.reshape(-1).index_select(0, active_flat)
        valid_act = in_range.reshape(-1, k).index_select(0, active_flat)
    else:
        sampled_ids = safe_labels.reshape(-1)
        head_ids = safe_top_ids.reshape(-1, k)
        sampler_act = top_sampler_logp.reshape(-1, k)
        adv_act = advantages.reshape(-1)
        valid_act = in_range.reshape(-1, k)

    chunk_rows = _log_softmax_chunk_rows(n_active, vocab, dtype, policy_logits.device)
    need_grad = torch.is_grad_enabled() and policy_logits.requires_grad

    # Process full-vocab normalization in cache-sized chunks so we never
    # materialize or retain [N_active, V] FP64 log-probability buffers.
    active_tuple: tuple[Tensor, ...] | None = None
    if policy_logits.is_contiguous():
        pol_flat = policy_logits.view(-1, vocab)
        pol_idx = active_flat if compact else None
    elif compact:
        active_tuple = eff_mask.nonzero(as_tuple=True)
        pol_flat = policy_logits[active_tuple]
        pol_idx = None
    else:
        pol_flat = policy_logits.reshape(-1, vocab)
        pol_idx = None

    if need_grad:
        sampled_pol, top_pol = _ChunkedGatheredLogSoftmax.apply(
            pol_flat, pol_idx, sampled_ids, head_ids, dtype, chunk_rows
        )
    else:
        sampled_pol, top_pol = _chunked_gathered_log_softmax_nograd(
            pol_flat, pol_idx, sampled_ids, head_ids, dtype, chunk_rows
        )

    anchor = anchor_logits.detach()
    if anchor.is_contiguous():
        anc_flat = anchor.view(-1, vocab)
        anc_idx = active_flat if compact else None
    elif compact:
        if active_tuple is None:
            active_tuple = eff_mask.nonzero(as_tuple=True)
        anc_flat = anchor[active_tuple]
        anc_idx = None
    else:
        anc_flat = anchor.reshape(-1, vocab)
        anc_idx = None

    sampled_anc, top_anc = _chunked_gathered_log_softmax_nograd(
        anc_flat, anc_idx, sampled_ids, head_ids, dtype, chunk_rows
    )

    return _npo_active_token_loss(
        sampled_pol,
        sampled_anc,
        top_pol,
        top_anc,
        sampler_act,
        adv_act,
        top_valid_act=valid_act,
        active_flat=active_flat if compact else None,
        total_positions=total,
        var_coef=vc,
        dtype=dtype,
    )


def negative_preference_loss(
    policy_logprobs: Tensor,
    reference_logprobs: Tensor,
    *,
    rollout_lengths: Tensor,
    rewards: Tensor,
    loss_mask: Tensor | None = None,
    beta: float = 0.1,
    max_negative_reward: float = 0.0,
) -> Tensor:
    """Negative Preference Optimization on verifier-rejected completions.

    Inputs are flat sampled-token logprobs from the trainable policy and a
    frozen reference (not the rollout sampler), in rollout order. Lengths
    partition the flat tensors; the optional mask excludes prompt/pad tokens.
    For each nonempty completion with reward <= max_negative_reward, apply
    (2 / beta) * softplus(beta * sum(log pi - log pi_ref)) and average over
    those completions, not tokens. With no eligible completions the loss
    and policy gradient are zero. No sampler top-K evidence is needed.
    """
    if not 0 < beta < math.inf:
        raise ValueError("beta must be finite and positive")
    dtype = torch.promote_types(torch.float32, torch.promote_types(policy_logprobs.dtype, reference_logprobs.dtype))
    device = policy_logprobs.device
    lengths = rollout_lengths.to(device=device, dtype=torch.long, non_blocking=True)
    negative = (rewards.to(device, non_blocking=True) <= max_negative_reward) & (lengths > 0)
    ratio = policy_logprobs.to(dtype) - reference_logprobs.detach().to(dtype)
    if loss_mask is not None:
        mask = loss_mask.to(device=device, dtype=torch.bool, non_blocking=True)
        ratio = ratio.masked_fill(~mask, 0)
        negative = negative & (torch.segment_reduce(mask.to(dtype), "sum", lengths=lengths) > 0)
    per_rollout = torch.segment_reduce(ratio, "sum", lengths=lengths).masked_fill(~negative, 0)
    penalties = F.softplus(beta * per_rollout).masked_fill(~negative, 0)
    return 2 * (penalties.sum() / negative.sum().clamp_min(1)) / beta


def support_to_top_k_tensors(
    support: Any,
    *,
    max_k: int = DEFAULT_TOP_K,
) -> tuple[Tensor, Tensor, Tensor]:
    """Convert a CSR ``prime_rl_icepop.TokenSupport`` object into padded top-K tensors.

    Returns ``(top_token_ids, top_sampler_logp, top_valid_mask)`` with shape
    ``[num_rows, k]`` where ``k <= max_k``.
    """
    return rlvr_rollout_pack.support_to_top_k_tensors(support, max_k=max_k)


# ---------------------------------------------------------------------------
# Stale quantized-rollout stability simulation (NPO vs unanchored GRPO)
# ---------------------------------------------------------------------------


class _ToyLoRAPolicy(nn.Module):
    """Minimal frozen-base + trainable-LoRA policy for demos and stability tests."""

    def __init__(self, hidden_dim: int, vocab_size: int, rank: int = 8, seed: int = 0) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.base_weight = nn.Parameter(
            torch.randn(vocab_size, hidden_dim, generator=gen) * 0.2,
            requires_grad=False,
        )
        self.lora_A = nn.Parameter(torch.randn(rank, hidden_dim, generator=gen) * 0.25)
        self.lora_B = nn.Parameter(torch.zeros(vocab_size, rank))

    def forward(self, x: Tensor) -> Tensor:
        base_out = F.linear(x, self.base_weight)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return base_out + lora_out


def compare_npo_vs_unanchored_grpo(
    *,
    steps: int = 60,
    vocab_size: int = 64,
    top_k: int = 32,
    staleness_lag: int = 8,
    quant_noise_std: float = 0.8,
    lr: float = 0.4,
    beta: float = DEFAULT_BETA,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 7,
) -> dict[str, Any]:
    """Compare LoRA-NPO vs unanchored importance-sampling GRPO under stale quantized rollouts.

    Simulates an asynchronous off-policy RLVR loop where the rollout server
    lags ``staleness_lag`` updates behind the learner and injects simulated
    quantization logit mismatch ``N(0, quant_noise_std^2)``.
    """
    validate_npo_hyperparams(beta=beta, alpha=alpha, top_k=top_k)
    hidden_dim = 16
    batch_size = 32
    k = min(top_k, vocab_size)

    gen = torch.Generator().manual_seed(seed)
    contexts = torch.randn(batch_size, hidden_dim, generator=gen)
    # Fixed reward vector over actions (zero-mean unit-std).
    action_rewards = torch.randn(vocab_size, generator=gen)
    action_rewards = (action_rewards - action_rewards.mean()) / (action_rewards.std() + 1e-8)

    def _run_method(use_npo: bool) -> dict[str, float]:
        run_gen = torch.Generator().manual_seed(seed + 101)
        model = _ToyLoRAPolicy(hidden_dim, vocab_size, rank=8, seed=seed)
        with torch.no_grad():
            base_logits = model(contexts).double()
            base_logp = F.log_softmax(base_logits, dim=-1)
            initial_expected_reward = float((base_logp.exp() @ action_rewards.double()).mean().item())

        anchor = (
            LoRANesterovAnchor(model, beta=beta, alpha=alpha, lora_only=True, state_dtype=torch.float64)
            if use_npo
            else None
        )
        opt = torch.optim.SGD([model.lora_A, model.lora_B], lr=lr)

        # Ring buffer of stale sampler distributions (lagged + quantized).
        stale_queue: list[Tensor] = []
        grad_norms: list[float] = []
        max_ratio = 1.0

        for _ in range(steps):
            with torch.no_grad():
                live_logits = model(contexts).double()
                q_noise = torch.randn(live_logits.shape, generator=run_gen, dtype=torch.float64) * quant_noise_std
                sampler_logits = live_logits + q_noise
                stale_queue.append(sampler_logits)
                behavior_logits = stale_queue[0] if len(stale_queue) > staleness_lag else stale_queue[-1]
                if len(stale_queue) > staleness_lag:
                    stale_queue.pop(0)

                behavior_logp = F.log_softmax(behavior_logits, dim=-1)
                behavior_probs = behavior_logp.exp()
                sampled = torch.multinomial(behavior_probs, num_samples=1, generator=run_gen).squeeze(-1)
                rewards = action_rewards[sampled]
                advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
                top_lp, top_ids = torch.topk(behavior_logp, k=k, dim=-1)

            opt.zero_grad()
            if use_npo:
                assert anchor is not None
                anc_logits = anchor.capture_reference_logits(model, contexts).double()
                pol_logits = model(contexts).double()
                mask = torch.ones(batch_size, dtype=torch.bool)
                loss, _ = npo_loss_from_logits(
                    pol_logits,
                    anc_logits,
                    sampled,
                    top_ids,
                    top_lp,
                    advantages,
                    mask,
                    compute_dtype=torch.float64,
                )
            else:
                pol_logits = model(contexts).double()
                pol_logp = F.log_softmax(pol_logits, dim=-1)
                pol_s = pol_logp.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
                beh_s = behavior_logp.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp((pol_s - beh_s).clamp(-10.0, 10.0))
                max_ratio = max(max_ratio, float(ratio.max().item()))
                loss = -(advantages.double() * ratio).mean()

            loss.backward()
            gnorm = math.sqrt(
                sum(float(p.grad.detach().pow(2).sum().item()) for p in (model.lora_A, model.lora_B) if p.grad is not None)
            )
            grad_norms.append(gnorm)
            opt.step()
            if anchor is not None:
                anchor.step(model)

        with torch.no_grad():
            final_logp = F.log_softmax(model(contexts).double(), dim=-1)
            final_probs = final_logp.exp()
            expected_reward = float((final_probs @ action_rewards.double()).mean().item())
            # Forward KL(pi_final || pi_0) as general-capability drift proxy.
            kl_from_base = float((final_probs * (final_logp - base_logp)).sum(dim=-1).mean().item())

        mean_gnorm = sum(grad_norms) / len(grad_norms)
        return {
            "initial_expected_reward": initial_expected_reward,
            "expected_reward": expected_reward,
            "reward_gain": expected_reward - initial_expected_reward,
            "kl_from_base": kl_from_base,
            "max_grad_norm": max(grad_norms),
            "mean_grad_norm": mean_gnorm,
            "max_importance_ratio": 1.0 if use_npo else max_ratio,
        }

    return {
        "schema": SCHEMA,
        "staleness_lag": staleness_lag,
        "quant_noise_std": quant_noise_std,
        "npo": _run_method(use_npo=True),
        "unanchored_grpo": _run_method(use_npo=False),
    }


def _run_demo() -> dict[str, Any]:
    torch.manual_seed(0)
    model = _ToyLoRAPolicy(hidden_dim=16, vocab_size=256, rank=8, seed=0)
    validate_npo_anchor_model(model)
    anchor = LoRANesterovAnchor(model, beta=DEFAULT_BETA, alpha=DEFAULT_ALPHA, lora_only=True)

    x = torch.randn(2, 4, 16)
    anchor_logits = anchor.capture_reference_logits(model, x)
    policy_logits = model(x)

    with torch.no_grad():
        sampler_logp_all = F.log_softmax(anchor_logits.double() + 0.1 * torch.randn_like(anchor_logits), dim=-1)
        top_sampler_logp, top_ids = torch.topk(sampler_logp_all, k=DEFAULT_TOP_K, dim=-1)
        labels = top_ids[..., 0]
        advantages = torch.randn(2, 4)
        mask = torch.ones(2, 4, dtype=torch.bool)

    loss, metrics = npo_loss_from_logits(
        policy_logits,
        anchor_logits,
        labels,
        top_ids,
        top_sampler_logp,
        advantages,
        mask,
        compute_dtype=torch.float64,
    )
    loss.backward()
    with torch.no_grad():
        model.lora_A -= 1e-2 * model.lora_A.grad
        model.lora_B -= 1e-2 * model.lora_B.grad
    step_info = anchor.step(model)
    return {
        "schema": SCHEMA,
        "loss": float(loss.detach().item()),
        "metrics": metrics,
        "anchor_step": step_info,
        "lora_param_count": anchor.num_parameters,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--demo", action="store_true", help="Run a LoRA-NPO forward/backward/anchor-step smoke demo.")
    ap.add_argument(
        "--compare-stale",
        action="store_true",
        help="Compare LoRA-NPO vs unanchored IS-GRPO under stale quantized rollouts.",
    )
    ap.add_argument(
        "--estimate-footprint",
        action="store_true",
        help="Print estimated m + phi LoRA anchor memory footprint in MiB.",
    )
    ap.add_argument("--beta", type=float, default=DEFAULT_BETA)
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--num-layers", type=int, default=40)
    ap.add_argument("--hidden-size", type=int, default=4096)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--num-projections", type=int, default=4)
    args = ap.parse_args(argv)

    validate_npo_hyperparams(beta=args.beta, alpha=args.alpha, top_k=args.top_k)

    if args.demo:
        print(json.dumps(_run_demo(), indent=2))
        return 0
    if args.compare_stale:
        res = compare_npo_vs_unanchored_grpo(beta=args.beta, alpha=args.alpha, top_k=args.top_k)
        print(json.dumps(res, indent=2))
        return 0
    if args.estimate_footprint:
        fp32_mb = estimate_lora_anchor_footprint_mb(
            num_layers=args.num_layers,
            hidden_size=args.hidden_size,
            rank=args.rank,
            num_target_projections=args.num_projections,
            state_dtype=torch.float32,
        )
        bf16_mb = estimate_lora_anchor_footprint_mb(
            num_layers=args.num_layers,
            hidden_size=args.hidden_size,
            rank=args.rank,
            num_target_projections=args.num_projections,
            state_dtype=torch.bfloat16,
        )
        print(
            json.dumps(
                {
                    "schema": SCHEMA,
                    "num_layers": args.num_layers,
                    "hidden_size": args.hidden_size,
                    "rank": args.rank,
                    "num_projections": args.num_projections,
                    "anchor_footprint_fp32_mib": round(fp32_mb, 3),
                    "anchor_footprint_bf16_mib": round(bf16_mb, 3),
                },
                indent=2,
            )
        )
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
