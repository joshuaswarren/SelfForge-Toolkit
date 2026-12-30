"""WaveMuon wave-damped spectral-orthogonal optimizer (Workbook #286, Joshua #16327).

Clean-room PyTorch optimizer adapter for the LoRA and full-parameter
post-training loops.  No reference code copied; the mechanism is a Muon-style
orthogonalized step with a wave-damping filter on the update signal:

    m = beta * m + (1 - beta) * g          # EMA momentum
    x = beta * m + (1 - beta) * g          # Nesterov-style lookahead
    O = ns5(x)                             # spectral-orthogonal polar factor
    u = damp(O, carrier)                   # wave-damped step (below)
    carrier = rho * carrier + (1 - rho) * O
    W *= 1 - lr * alpha_asp * wd           # decoupled weight decay
    W -= lr * alpha_asp * u

The orthogonalized update O is a ~unit-spectral-norm matrix; its step-to-step
sequence behaves like a sampled wave.  The carrier is that wave's
low-frequency component (an EMA of past O).  Each step splits O against the
carrier from *before* this step:

    kappa = <O, c_prev>_F / ||c_prev||_F   # signed amplitude along the carrier
    perp  = O - kappa * c_prev_hat         # carrier-orthogonal residual
    u     = max(kappa, 0) * c_prev_hat
            + (1 - zeta) * (perp + min(kappa, 0) * c_prev_hat)

The carrier-aligned component of the step survives whole; the oscillatory
residual and any carrier-reversing component are damped by ``1 - zeta``
(zeta = damping ratio).  Coherent gradients take the full Muon step;
alternating gradients (O_t ~ -O_{t-1}) leave the carrier pointing the other
way, so kappa < 0 and the step shrinks by ``1 - zeta``.  Because the split is
an orthogonal decomposition, ``||u||_F <= ||O||_F`` for every zeta in [0, 1]:
damping can only shrink a step, never amplify one.  ``zeta = 0`` recovers
undamped Muon exactly.

1D parameters and embed_tokens / lm_head stay on a step-clocked AdamW
companion (``BETA_1D``), matching the rc_muon.py partition: 2D matrices get
polar updates, everything else gets AdamW.  All optimizer math runs in
float32 — moments, carriers, polar factors — and only the applied update
casts down to the parameter dtype (at fp16 a naive eps underflows to zero
and zero-gradient rows NaN).

state_dict() / load_state_dict() are keyed by parameter name, so a
checkpoint round-trips through torch.save without id() addresses leaking
into the file.  The loader validates the whole checkpoint (``_format``
marker, managed names, complete per-entry slots, matching shapes) and swaps
``self.state`` in one atomic step: a rejected checkpoint mutates nothing,
and a restored snapshot carries no post-snapshot momentum.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Iterable

import torch

BETA = 0.95               # momentum EMA for the polar signal
BETA_1D = (0.90, 0.95)    # companion step-clocked AdamW (beta_1, beta_2)
RHO = 0.9                 # carrier EMA for the wave decomposition
ZETA = 0.5                # damping ratio on the oscillatory residual
_EMBED_KEYS = ("embed", "lm_head", "wte")
_STATE_FORMAT = "selfforge-wavemuon-state/1"
_REQUIRED_SLOTS = {"matrix": {"m", "c"}, "companion": {"m", "v", "t"}}


def ns5(x: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate the polar factor (semi-orthogonal) of ``x``.

    Quintic Newton-Schulz iteration; returns ``x`` pressed to singular values
    near 1.  A zero or tiny input returns ~zeros — the 1e-7 guard keeps the
    normalizer finite rather than fabricating a direction.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    transpose = x.shape[0] > x.shape[1]
    t = x.T if transpose else x
    t = t / (t.norm() + 1e-7)
    for _ in range(steps):
        a2 = t @ t.T
        t = a * t + (b * a2 + c * (a2 @ a2)) @ t
    return t.T if transpose else t


class WaveMuon:
    """Wave-damped spectral-orthogonal updates + step-clocked AdamW companion."""

    def __init__(
        self,
        named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
        *,
        lr: float = 2e-2,
        wd: float = 0.05,
        beta: float = BETA,
        rho: float = RHO,
        zeta: float = ZETA,
        eps: float = 1e-8,
        ns_steps: int = 5,
        companion_lr: float | None = None,
        companion_wd: float = 0.01,
    ):
        if not 0.0 <= zeta <= 1.0:
            raise ValueError("zeta must be in [0, 1]: 0 = undamped Muon, "
                             "1 = carrier-only")
        if not 0.0 <= rho < 1.0:
            raise ValueError("rho must be in [0, 1)")
        if not 0.0 < beta < 1.0:
            raise ValueError("beta must be in (0, 1)")
        self.lr, self.wd, self.beta = lr, wd, beta
        self.rho, self.zeta, self.eps, self.ns_steps = rho, zeta, eps, ns_steps
        self.companion_lr = lr if companion_lr is None else companion_lr
        self.companion_wd = companion_wd
        self.matrices: list[tuple[str, torch.nn.Parameter]] = []
        self.companion: list[tuple[str, torch.nn.Parameter]] = []
        for name, p in named_parameters:
            if not p.requires_grad:
                continue
            key = name.lower()
            if p.ndim > 2:
                raise ValueError(
                    f"WaveMuon supports ndim <= 2 parameters only: "
                    f"{name} has shape {tuple(p.shape)}")
            if p.ndim == 2 and not any(k in key for k in _EMBED_KEYS):
                self.matrices.append((name, p))
            else:  # 1D, or embed_tokens / lm_head: step-clocked companion
                self.companion.append((name, p))
        self.state: dict[int, dict] = {}

    @torch.no_grad()
    def step(self) -> None:
        for _, p in self.matrices:
            g = p.grad
            if g is None:
                continue
            st = self.state.setdefault(id(p), {})
            if "m" not in st:
                st["m"] = torch.zeros_like(p, dtype=torch.float32)
                st["c"] = torch.zeros_like(p, dtype=torch.float32)
            m = st["m"].mul_(self.beta).add_(g.float(), alpha=1.0 - self.beta)
            x = m * self.beta + (1.0 - self.beta) * g.float()
            o = ns5(x, self.ns_steps)
            c = st["c"]
            u = self._damp(o, c)               # damped against pre-step carrier
            c.mul_(self.rho).add_(o, alpha=1.0 - self.rho)
            alpha = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
            p.mul_(1.0 - self.lr * alpha * self.wd)
            p.add_(u.to(p.dtype), alpha=-self.lr * alpha)
        self._companion_step()

    def _damp(self, o: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Keep the carrier-aligned part of O; damp the rest by ``1 - zeta``.

        ``u = kappa_+ * c_hat + (1-zeta) * (perp + kappa_- * c_hat)`` is an
        orthogonal split of O, so ``||u||_F <= ||O||_F`` always — damping can
        only shrink the step.  An empty carrier (first step) has no wave
        history to damp against and returns O unchanged.  A pathologically
        tiny carrier (FP32 underflowed, e.g. near-zero momentum) is rescaled
        by its max-abs before normalization — without the rescale the norm
        division cannot produce a unit ``c_hat`` and the split stops being a
        contraction.
        """
        if self.zeta == 0.0:
            return o
        scale = c.abs().max()
        if not bool(torch.isfinite(scale)) or not bool(scale > 0):
            return o
        c_hat = c / scale
        c_hat = c_hat / c_hat.norm()
        kappa = (o * c_hat).sum()
        perp = o - kappa * c_hat
        return (kappa.clamp(min=0) * c_hat
                + (1.0 - self.zeta) * (perp + kappa.clamp(max=0) * c_hat))

    def _companion_step(self) -> None:
        b1, b2 = BETA_1D
        for _, p in self.companion:
            g = p.grad
            if g is None:
                continue
            st = self.state.setdefault(id(p), {})
            if "m" not in st:
                # FP32 moments and update math: at fp16 an eps=1e-8 rounds
                # to zero and zero-grad rows hit 0/0 -> NaN. Only the final
                # add casts down to the parameter dtype.
                st["m"] = torch.zeros_like(p, dtype=torch.float32)
                st["v"] = torch.zeros_like(p, dtype=torch.float32)
                st["t"] = 0
            st["t"] += 1
            gf = g.float()
            m, v = st["m"], st["v"]
            m.mul_(b1).add_(gf, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(gf, gf, value=1.0 - b2)
            bc1 = 1.0 - b1 ** st["t"]
            bc2 = 1.0 - b2 ** st["t"]
            update = (m / bc1) / (v / bc2).sqrt().add_(self.eps)
            p.mul_(1.0 - self.companion_lr * self.companion_wd)
            p.add_(update.to(p.dtype), alpha=-self.companion_lr)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, p in self.matrices + self.companion:
            if p.grad is None:
                continue
            if set_to_none:
                p.grad = None
            else:
                p.grad.zero_()

    # ------------------------------------------------------------- checkpoint

    def state_dict(self) -> dict:
        """Name-keyed optimizer state; safe for torch.save."""
        out: dict[str, Any] = {"_format": _STATE_FORMAT,
                               "matrix": {}, "companion": {}}
        for group, params in (("matrix", self.matrices),
                              ("companion", self.companion)):
            for name, p in params:
                st = self.state.get(id(p))
                if st:
                    out[group][name] = {k: (v.clone() if torch.is_tensor(v) else v)
                                        for k, v in st.items()}
        return out

    def load_state_dict(self, sd: dict) -> None:
        """Load a state_dict produced by :meth:`state_dict`.

        Validates the whole checkpoint before touching live state: the
        ``_format`` marker must match, every stored name must resolve to a
        managed parameter, every entry must carry its full slot set
        (``m``/``c`` for matrices, ``m``/``v``/``t`` for the companion) with
        matching shapes, and nothing extra may ride along. Only then is
        ``self.state`` replaced atomically — a rejected load leaves the
        optimizer untouched, and a param absent from the checkpoint starts
        fresh (legitimate lazy params), so a restored snapshot can never
        keep post-snapshot momentum.
        """
        if not isinstance(sd, dict) or sd.get("_format") != _STATE_FORMAT:
            raise ValueError("not a WaveMuon state dict "
                             f"(_format {sd.get('_format')!r} != "
                             f"{_STATE_FORMAT!r})")
        pending: dict[int, dict] = {}
        lazy: list[str] = []
        for group, params in (("matrix", self.matrices),
                              ("companion", self.companion)):
            want = {name: p for name, p in params}
            stored = sd.get(group) or {}
            if not isinstance(stored, dict):
                raise ValueError(f"{group!r} group is not a name->state dict")
            required = _REQUIRED_SLOTS[group]
            for name, st in stored.items():
                if name not in want:
                    raise ValueError(f"checkpoint holds unknown {group} "
                                     f"parameter {name!r}")
                if not isinstance(st, dict) or set(st) != required:
                    raise ValueError(
                        f"{name!r} checkpoint entry must carry exactly "
                        f"{sorted(required)} (got {sorted(st) if isinstance(st, dict) else type(st).__name__})")
                p = want[name]
                dst: dict = {}
                for k in sorted(st):
                    v = st[k]
                    if k == "t":
                        if not isinstance(v, int):
                            raise ValueError(
                                f"{name!r} slot 't' must be an int step "
                                f"counter, got {type(v).__name__}")
                        dst[k] = v
                        continue
                    if not torch.is_tensor(v):
                        raise ValueError(
                            f"{name!r} slot {k!r} must be a tensor, got "
                            f"{type(v).__name__}")
                    if v.shape != p.shape:
                        raise ValueError(
                            f"{name!r} state {k!r} shape {tuple(v.shape)} "
                            f"!= param shape {tuple(p.shape)}")
                    dst[k] = v.to(device=p.device,
                                  dtype=torch.float32).clone()
                pending[id(p)] = dst
            lazy.extend(n for n in want if n not in stored)
        self.state = pending
        stored_any = any(sd.get(g) for g in ("matrix", "companion"))
        if stored_any and lazy:
            warnings.warn(f"WaveMuon: params without checkpoint state start "
                          f"fresh: {lazy}", stacklevel=2)
