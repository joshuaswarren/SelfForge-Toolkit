"""SID-1 RLVR collapse guards (workbook #81, Joshua #14223)."""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Mapping, Sequence

import torch


class TitoIntegrityError(ValueError):
    """Round-trip tokenization disagrees with the stored rollout ids."""


def labels_for_continuation_training(
    prompt_ids: Sequence[int],
    gen_ids: Sequence[int],
    *,
    ignore_index: int = -100,
) -> list[int]:
    """Labels aligned with ``prompt_ids + gen_ids``: the prompt masked, each sampled id its own label.

    They are not shifted. The losses do that: ``logits[:, :-1]`` against ``labels[:, 1:]``. Shifted
    here as well, the logits at position ``t`` would learn the id at ``t + 2``.
    """
    return [ignore_index] * len(prompt_ids) + list(gen_ids)


def continuation_drift_positions(
    stored_gen_ids: Sequence[int],
    roundtrip_gen_ids: Sequence[int],
) -> list[int]:
    a, b = list(stored_gen_ids), list(roundtrip_gen_ids)
    n = max(len(a), len(b))
    drift = []
    for i in range(n):
        ta = a[i] if i < len(a) else None
        tb = b[i] if i < len(b) else None
        if ta != tb:
            drift.append(i)
    return drift


def assert_tito_continuation_exact(
    stored_gen_ids: Sequence[int],
    roundtrip_gen_ids: Sequence[int],
) -> None:
    if list(stored_gen_ids) != list(roundtrip_gen_ids):
        drift = continuation_drift_positions(stored_gen_ids, roundtrip_gen_ids)
        raise TitoIntegrityError(
            f"TI/TO drift at {len(drift)} continuation position(s); "
            f"first indexes {drift[:8]}"
        )


def validate_policy_rollout_tito(
    rollout,
    *,
    labels: torch.Tensor | Sequence[int] | None = None,
) -> dict:
    prompt_ids = getattr(rollout, "prompt_ids", None)
    gen_ids = getattr(rollout, "gen_ids", None)
    if prompt_ids is None or gen_ids is None:
        raise TitoIntegrityError(
            "TI/TO: rollout missing prompt_ids/gen_ids; "
            "cannot train without exact sampled token ids"
        )
    expected = labels_for_continuation_training(prompt_ids, gen_ids)
    if labels is not None:
        lab = labels.tolist() if isinstance(labels, torch.Tensor) else list(labels)
        if lab != expected:
            raise TitoIntegrityError(
                "TI/TO: labels disagree with ids-only construction "
                "(chat re-tokenization, manual drift, or labels already shifted: "
                "they must line up with prompt_ids + gen_ids)"
            )
    return {
        "prompt_len": len(prompt_ids),
        "gen_len": len(gen_ids),
        "train_label_positions": sum(1 for x in expected[1:] if x != -100),
    }


def dr_grpo_advantages(rewards, eps: float = 1e-6):
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if r.dim() == 0:
        r = r.view(1, 1)
    if not torch.isfinite(r).all():
        raise ValueError("rewards must be finite")
    # An infinite eps calls every group a tie, and nothing trains.
    if not 0 <= eps < float("inf"):
        raise ValueError(f"eps must be finite and at least 0, got {eps}")
    mean = r.mean(dim=-1, keepdim=True)
    std = r.std(dim=-1, unbiased=False)
    # Equal rewards above about 10 can miss eps: their float32 mean is rounded.
    flat = (std <= eps) | (r.amax(-1) == r.amin(-1))
    adv = r - mean
    adv = torch.where(flat.unsqueeze(-1), torch.zeros_like(adv), adv)
    # Finite rewards near the float32 limit overflow the mean.
    if not torch.isfinite(adv).all():
        raise ValueError("rewards are too large to center in float32")
    return adv, flat


def _pearson_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.detach().float().reshape(-1)
    y = y.detach().float().reshape(-1)
    if x.numel() < 2:
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    denom = (x.std(unbiased=False) * y.std(unbiased=False)).clamp(min=1e-12)
    return float((x * y).mean() / denom)


def rollout_logits_tensor(rollout) -> torch.Tensor | None:
    """Trainer logits if present, else rollout-engine logits (never ``or`` on tensors)."""
    lg = getattr(rollout, "train_logits", None)
    if lg is not None:
        return lg
    return getattr(rollout, "logits", None)


def oov_logit_mass(logits: torch.Tensor, *, valid_vocab_size: int) -> torch.Tensor:
    if logits.shape[-1] <= valid_vocab_size:
        return torch.zeros(logits.shape[:-1], dtype=torch.float32)
    p = torch.softmax(logits.float(), dim=-1)
    return p[..., valid_vocab_size:].sum(dim=-1)


def soft_length_penalty(
    advantages: torch.Tensor,
    lengths: torch.Tensor,
    *,
    coef: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    if coef == 0.0:
        return advantages
    L = lengths.detach().float().reshape_as(advantages)
    z = (L - L.mean()) / (L.std(unbiased=False) + eps)
    return advantages - coef * z


def dr_grpo_step_watchdog(
    advantages: torch.Tensor,
    lengths: torch.Tensor,
    rollout_logits: torch.Tensor | None,
    *,
    valid_vocab_size: int,
    length_penalty_coef: float = 0.05,
    corr_alert: float = -0.35,
    oov_mass_alert: float = 1e-4,
) -> dict:
    adv = advantages.detach().float().reshape(-1)
    lens = lengths.detach().float().reshape(-1)
    corr = _pearson_corr(adv, lens)
    if rollout_logits is not None:
        lg = rollout_logits.detach()
        if lg.dim() == 3:
            lg = lg[:, -1, :]
        oov = float(oov_logit_mass(lg, valid_vocab_size=valid_vocab_size).mean().item())
    else:
        oov = 0.0
    alerts = []
    if corr <= corr_alert:
        alerts.append("negative_corr_advantage_length")
    if oov >= oov_mass_alert:
        alerts.append("elevated_oov_logit_mass")
    adj = soft_length_penalty(
        advantages.reshape(-1),
        lengths.reshape(-1),
        coef=length_penalty_coef if corr <= corr_alert else 0.0,
    )
    return {
        "corr_advantage_length": corr,
        "oov_logit_mass_mean": oov,
        "alerts": alerts,
        "advantages_adjusted": adj,
    }


def stack_rollout_last_logits(rollouts, valid_vocab_size: int) -> torch.Tensor | None:
    rows = []
    for r in rollouts:
        lg = getattr(r, "train_logits", None)
        if lg is None:
            lg = getattr(r, "logits", None)
        if lg is None:
            return None
        if lg.dim() == 2:
            rows.append(lg[-1])
        elif lg.dim() == 3:
            rows.append(lg[0, -1])
        else:
            return None
        if rows[-1].shape[-1] < valid_vocab_size + 1:
            pad = valid_vocab_size + 1 - rows[-1].shape[-1]
            rows[-1] = torch.nn.functional.pad(
                rows[-1],
                (0, pad),
                value=float("-inf"),
            )
    return torch.stack(rows)


HYBRID_SWA_PATTERNS = ("3L2G",)


@dataclass(frozen=True)
class HybridSwaConfig:
    pattern: str = "3L2G"
    swa_window: int = 1024
    pin_terminal_global_layer: bool = True

    def validate(self) -> None:
        """Refuse a plan no attention stack can apply.

        ``swa_window`` follows the usual sliding-window convention (a query
        sees keys less than ``swa_window`` positions away), so it is a
        positive int: MLX rejects 0 and reads -1 as "no window".
        """
        if self.pattern not in HYBRID_SWA_PATTERNS:
            raise ValueError(f"unsupported hybrid pattern {self.pattern!r}")
        window = self.swa_window
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError(f"swa_window must be a positive int, got {window!r}")
        if not isinstance(self.pin_terminal_global_layer, bool):
            raise ValueError(
                "pin_terminal_global_layer must be true or false, got "
                f"{self.pin_terminal_global_layer!r}"
            )


def attention_modes_for_stack(n_layers: int, cfg: HybridSwaConfig) -> list[str]:
    """Map layers to ``swa`` / ``global`` for hybrid pattern ``3L2G``.

    One period is five layers: three SWA (local) then two global. Cycles repeat
    for stacks deeper than five. The terminal layer may be forced to global when
    ``pin_terminal_global_layer`` is set.
    """
    if n_layers < 1:
        raise ValueError("n_layers must be >= 1")
    cfg.validate()
    modes: list[str] = []
    for i in range(n_layers):
        if cfg.pin_terminal_global_layer and i == n_layers - 1:
            modes.append("global")
            continue
        if (i % 5) < 3:
            modes.append("swa")
        else:
            modes.append("global")
    return modes


def hybrid_swa_from_dict(raw: dict | None) -> HybridSwaConfig | None:
    """Build the config from a recipe dict; ``None`` or ``{}`` means no hybrid.

    Values are taken as written, never coerced: ``int(1.5)`` would shrink a
    window and ``bool("false")`` would pin the layer. A key this function
    does not know is an error, so a misspelled key cannot fall back to a
    default.
    """
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"hybrid_swa must be a mapping, got {type(raw).__name__}")
    if not raw:
        return None
    known = {f.name for f in fields(HybridSwaConfig)}
    unknown = sorted(str(k) for k in raw if k not in known)
    if unknown:
        raise ValueError(f"unknown hybrid_swa keys {unknown}; known: {sorted(known)}")
    cfg = HybridSwaConfig(**raw)
    cfg.validate()
    return cfg
