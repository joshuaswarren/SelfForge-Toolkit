"""RC-Muon data-clocked optimizer wrapper (Workbook #190, Joshua #15251).

Clean-room PyTorch wrapper for the RC-Muon clock of "RC-Muon: Submodule
Data-Clocked Spectral Orthogonal Optimization for Non-Stationary Dynamic-Token
Models" (mikan-919, Zenodo 10.5281/zenodo.25423793; reference implementation
mikan-919/galois, MIT/Apache-2.0).  Written from the paper's equations; no
Rust/CUDA port and no reference code copied.

Per 2D polar matrix k with M[k] active supervision tokens this step:

    dtau_k = clamp(M[k] / M_ref, 1e-3, 64),  dtau_k = 0 when M[k] == 0
    tau_k += dtau_k
    beta_1,t = beta_2,t = beta_ref ** dtau_k     (beta_ref = 0.95)
    b_c,t = 1 - beta_ref ** tau_k                (telescoping denominator)
    mu_k = sqrt(dtau_k) [adaptation] or 1.0 [retention]
    W_k *= 1 - lr * alpha_asp * wd * dtau_k      (per-token decoupled WD)

M[k] == 0 (an idle MoE expert) skips the matrix outright: 0 FLOPs, 0 weight
decay.  1D parameters and embed_tokens / lm_head are never data-clocked: they
keep the step-clocked companion (beta_1D,s = beta_ref_1D ** kappa_1D,s, b_c =
1 - prod_s beta_ref_1D ** kappa_1D,s = 1 - beta_ref_1D ** sum(kappa_1D,s),
lr * sqrt(kappa_1D), wd * kappa_1D) at the causal running mean
kappa_1D = tau_1D / t, and a token count for one raises ValueError.  M_ref is
the calibration anchor (M_ref = B_cal * L_cal for a dense model, K/E of that
for one of E Top-K MoE experts); passing none warns MRefCalibrationWarning.
"""

from __future__ import annotations

import math
import warnings
from typing import NamedTuple

import torch

BETA_REF = 0.95           # 2D polar beta_1 == beta_2 reference (NorMuon)
BETA_1D = (0.90, 0.95)    # companion step-clocked AdamW (beta_1, beta_2)
DT_MIN, DT_MAX = 1e-3, 64.0
_EMBED_KEYS = ("embed", "lm_head", "wte")


class MRefCalibrationWarning(UserWarning):
    """M_ref is not anchored to the calibration workload B_cal * L_cal."""


class Clock(NamedTuple):
    """One RC-Muon clock step of a 2D polar matrix."""

    dtau: float
    tau: float
    beta: float
    bc: float
    mu: float

    @property
    def active(self) -> bool:
        return self.dtau > 0.0


def calibrated_m_ref(batch: int, seq: int, *, top_k: int = 1, num_experts: int = 1) -> float:
    """Eq. (mref): M_ref,dense = B_cal * L_cal; a Top-K of E expert gets K/E of it."""
    return float(batch) * float(seq) * top_k / num_experts


def clock(tau: float, tokens: float, m_ref: float, *, beta_ref: float = BETA_REF,
          mu: str = "sqrt") -> Clock:
    """Advance one matrix clock by ``tokens`` active supervision tokens."""
    if mu not in ("sqrt", "one"):
        raise ValueError("mu must be 'sqrt' (adaptation) or 'one' (retention)")
    if tokens <= 0:  # idle: dtau = 0, no update, no weight decay
        return Clock(0.0, tau, 1.0, 1.0 - beta_ref ** tau, 0.0)
    if not m_ref or m_ref <= 0:
        raise ValueError("m_ref must be positive")
    dtau = min(max(tokens / m_ref, DT_MIN), DT_MAX)
    tau += dtau
    return Clock(dtau, tau, beta_ref ** dtau, 1.0 - beta_ref ** tau,
                 math.sqrt(dtau) if mu == "sqrt" else 1.0)


class RCMuon:
    """Data-clocked 2D polar updates with a step-clocked 1D AdamW companion."""

    def __init__(
        self,
        named_parameters,
        *,
        m_ref: float | None = None,
        lr: float = 2e-2,
        wd: float = 0.05,
        mu: str = "sqrt",
        beta_ref: float = BETA_REF,
        eps: float = 1e-8,
        ns_steps: int = 5,
        companion_lr: float | None = None,
        companion_wd: float = 0.01,
    ):
        if mu not in ("sqrt", "one"):
            raise ValueError("mu must be 'sqrt' (adaptation) or 'one' (retention)")
        if m_ref is not None and m_ref <= 0:
            raise ValueError("m_ref must be positive")
        if m_ref is None:
            warnings.warn(
                "RC-Muon: M_ref is not anchored to the calibration workload "
                "(M_ref = B_cal * L_cal); a mis-anchored M_ref degrades BPB",
                MRefCalibrationWarning, stacklevel=2,
            )
        self.m_ref = None if m_ref is None else float(m_ref)
        self.lr, self.wd, self.mu, self.beta_ref = lr, wd, mu, beta_ref
        self.eps, self.ns_steps = eps, ns_steps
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
                    f"RC-Muon supports ndim <= 2 parameters only: "
                    f"{name} has shape {tuple(p.shape)}")
            if p.ndim >= 2 and not any(k in key for k in _EMBED_KEYS):
                self.matrices.append((name, p))
            else:  # 1D, or embed_tokens / lm_head: step-clocked companion
                self.companion.append((name, p))
        self._companion_names = {name for name, _ in self.companion}
        self.state: dict[int, dict] = {}
        self.frozen = 0          # matrices skipped idle: 0 FLOPs, 0 weight decay
        self._tau_1d, self._t_1d = 0.0, 0

    @torch.no_grad()
    def step(self, active_tokens=None) -> None:
        """One step: ``active_tokens`` is a scalar for every matrix or ``{name: tokens}``.

        A name absent from the map is idle (0 FLOPs, 0 weight decay), as is tokens <= 0.
        """
        if active_tokens is None:
            raise ValueError("active_tokens is required: the RC-Muon clock is token-driven")
        names = None
        if isinstance(active_tokens, dict):
            names = set(active_tokens)
            bad = sorted(names & self._companion_names)
            if bad:  # guard: 1D embed_tokens / lm_head stay step-clocked
                raise ValueError("1D embed_tokens/lm_head stay step-clocked, not "
                                 "data-clocked: " + ", ".join(bad))
        if self.m_ref is None:
            top = max(active_tokens.values(), default=0.0) if names is not None else active_tokens
            if top > 0:
                self.m_ref = float(top)
        dtaus = []
        for name, p in self.matrices:
            tokens = active_tokens.get(name, 0.0) if names is not None else active_tokens
            st = self.state.setdefault(id(p), {"tau": 0.0})
            c = clock(st["tau"], tokens, self.m_ref, beta_ref=self.beta_ref, mu=self.mu)
            if not c.active:  # idle expert: 0 FLOPs, 0 weight decay
                self.frozen += 1
                continue
            st["tau"] = c.tau
            dtaus.append(c.dtau)
            self._matrix_step(p, st, c)
        if dtaus or not self.matrices:
            self._companion_step(sum(dtaus) / len(dtaus) if dtaus else 1.0)

    def _matrix_step(self, p: torch.nn.Parameter, st: dict, c: Clock) -> None:
        g = p.grad
        if g is None:
            return
        if "m" not in st:  # lazy: a never-active matrix holds no buffers
            st["m"] = torch.zeros_like(p, dtype=torch.float32)
            st["v"] = torch.zeros(p.shape[0], dtype=torch.float32, device=p.device)
        buf = st["m"]
        buf.mul_(c.beta).add_(g.float(), alpha=1.0 - c.beta)   # M_t = b1 M_{t-1} + (1-b1) G_t
        x = buf * c.beta + (1.0 - c.beta) * g.float()          # X_t = b1 M_t + (1-b1) G_t
        u = self._ns5(x)                                        # approximate polar factor
        v = st["v"].mul_(c.beta).add_(u.pow(2).mean(dim=1), alpha=1.0 - c.beta)
        u = u / (v.div(c.bc).sqrt().add_(self.eps)).unsqueeze(1)  # NorMuon row-RMS
        alpha = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))   # alpha_asp
        p.mul_(1.0 - self.lr * alpha * self.wd * c.dtau)       # per-token decoupled WD
        p.add_(u.to(p.dtype), alpha=-self.lr * alpha * c.mu)

    def _ns5(self, x: torch.Tensor) -> torch.Tensor:
        a, b, c = 3.4445, -4.7750, 2.0315
        transpose = x.shape[0] > x.shape[1]
        t = x.T if transpose else x
        t = t / (t.norm() + 1e-7)
        for _ in range(self.ns_steps):
            a2 = t @ t.T
            t = a * t + (b * a2 + c * (a2 @ a2)) @ t
        return t.T if transpose else t

    def _companion_step(self, dtau: float) -> None:
        self._tau_1d += dtau
        self._t_1d += 1
        kappa = self._tau_1d / self._t_1d             # causal running mean tau_1D / t
        b1, b2 = BETA_1D[0] ** kappa, BETA_1D[1] ** kappa
        # kappa varies between steps, so each step's EMA beta differs. The
        # bias correction is the product of the betas actually applied,
        # prod_s beta**kappa_s = beta ** sum(kappa_s) — correcting by
        # beta**(kappa_t * t) would retroactively apply today's beta to
        # every past step. The product is per-parameter: a param whose grad
        # was None on a step never had that step's beta applied to it, so
        # its sum counts only the steps it actually took.
        lr = self.companion_lr * math.sqrt(kappa)
        wd = self.companion_wd * kappa
        for _, p in self.companion:
            g = p.grad
            if g is None:
                continue
            st = self.state.setdefault(id(p), {})
            if "m" not in st:
                st["m"] = torch.zeros_like(p)
                st["v"] = torch.zeros_like(p)
                st["kappa_sum"] = 0.0
            st["kappa_sum"] += kappa
            bc1 = 1.0 - BETA_1D[0] ** st["kappa_sum"]
            bc2 = 1.0 - BETA_1D[1] ** st["kappa_sum"]
            m, v = st["m"], st["v"]
            m.mul_(b1).add_(g, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            p.mul_(1.0 - lr * wd)              # AdamW order: decay, then the update
            p.addcdiv_(m.div(bc1), v.div(bc2).sqrt().add_(self.eps), value=-lr)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, p in self.matrices + self.companion:
            if p.grad is None:
                continue
            if set_to_none:
                p.grad = None
            else:
                p.grad.zero_()
