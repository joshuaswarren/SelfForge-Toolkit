"""Polyak-Nesterov KM (M2) outer-optimizer wrapper (Workbook #234).

Clean-room PyTorch wrapper for the constant-parameter M2 optimizer of
"Optimizers through the Lens of Fixed-Point Iterations" (Jiang, Yang, Chi,
Cutkosky, Kallusky, Defazio, Xiao; arXiv:2612.29715, Algorithm 1).  Written
from the paper's equations; no reference code copied.  The paper's adapted
time-varying iKM schedule (its seven-knob softplus form) is intentionally
not implemented: ``lam``, ``omega`` and ``nu`` are constants.

Each outer step runs ``inner_steps`` inner-optimizer updates from the current
point ``x_t`` (single-loop M2 uses 1; the double-loop low-sync option uses
N = 4 or 16 so the outer momentum update — and any outer communication it
carries in multi-node training — fires once per N inner steps), forms
``Delta_t = x_t - T_t(x_t)``, and applies

    m_t     = omega * m_{t-1} + lam * Delta_t        (m_{-1} = Delta_0)
    x_{t+1} = x_t - (m_t + nu * (m_t - m_{t-1}))

``inner`` is any step-clocked optimizer object with ``.step(*args, **kwargs)``
— ``torch.optim.AdamW`` or the repo's ``RCMuon`` (forward ``active_tokens``
through ``M2KM.step`` when the inner clock is token-driven; note N > 1
replays the same arguments on every inner substep).  With
``(lam, omega, nu) = (1, 0, 0)`` the wrapper is the identity on the inner
optimizer's own trajectory.

Momentum state is two buffers per parameter.  ``momentum_dtype`` keeps them
in scaled low precision — each tensor stores ``q = m / s`` in float16 or
bfloat16 plus one float32 scale ``s = max|m|`` — halving the extra memory,
or pass ``param_filter`` to wrap only a subset (e.g. LoRA matrices).
"""

from __future__ import annotations

import torch


class M2KM:
    """Constant Polyak-Nesterov KM (M2) wrapper around an inner optimizer."""

    def __init__(
        self,
        named_parameters,
        inner,
        *,
        lam: float = 0.01,
        omega: float = 0.99,
        nu: float = 1.0,
        inner_steps: int = 1,
        momentum_dtype: torch.dtype | None = None,
        param_filter=None,
    ):
        if not (0.0 <= lam <= 1.0 and 0.0 <= omega <= 1.0):
            raise ValueError("lam and omega must lie in [0, 1]")
        if nu < 0.0:
            raise ValueError("nu must be non-negative")
        if inner_steps < 1:
            raise ValueError("inner_steps must be >= 1")
        if momentum_dtype is not None and momentum_dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            raise ValueError("momentum_dtype must be float16 or bfloat16")
        self.inner = inner
        self.lam, self.omega, self.nu = float(lam), float(omega), float(nu)
        self.inner_steps = int(inner_steps)
        self.momentum_dtype = momentum_dtype
        self.param_filter = param_filter
        self._params: list[tuple[str, torch.nn.Parameter]] = []
        seen = set()
        for name, p in named_parameters:
            if id(p) in seen or not p.requires_grad or not p.is_floating_point():
                continue
            if param_filter is not None and not param_filter(name, p):
                continue
            seen.add(id(p))
            self._params.append((name, p))
        if not self._params:
            raise ValueError("M2KM got no differentiable floating-point parameters")
        # id(p) -> {"x", "mp", "mc"} plus "sp"/"sc" scales in low-precision mode.
        # "mp" holds m_{t-1}; "mc" is the scratch slot for the new m_t.  After
        # each step the two swap roles, so no copy is needed.
        self._st: dict[int, dict[str, torch.Tensor]] = {}
        self._steps = 0

    def _state(self, p: torch.nn.Parameter) -> dict[str, torch.Tensor]:
        st = self._st.get(id(p))
        if st is None:
            dt = self.momentum_dtype or p.dtype
            st = {"x": torch.empty_like(p),
                  "mp": torch.empty_like(p, dtype=dt),
                  "mc": torch.empty_like(p, dtype=dt)}
            if self.momentum_dtype is not None:
                st["sp"] = torch.zeros((), dtype=torch.float32)
                st["sc"] = torch.zeros((), dtype=torch.float32)
            self._st[id(p)] = st
        return st

    @staticmethod
    def _deq(st: dict[str, torch.Tensor], key: str) -> torch.Tensor:
        """Momentum buffer back to fp32 (identity in plain mode)."""
        if key == "mp":
            m = st["mp"].float()
            return m * st["sp"] if "sp" in st else m
        m = st["mc"].float()
        return m * st["sc"] if "sc" in st else m

    @staticmethod
    def _enq(st: dict[str, torch.Tensor], key: str, m: torch.Tensor) -> None:
        """Store fp32 momentum m into buffer ``key`` (mp or mc)."""
        scale_key = "sp" if key == "mp" else "sc"
        if scale_key in st:
            s = m.abs().amax().clamp_min(1e-12)
            st[scale_key].fill_(s)
            st[key].copy_((m / s).to(st[key].dtype))
        else:
            st[key].copy_(m.to(st[key].dtype))

    @torch.no_grad()
    def step(self, *args, **kwargs) -> None:
        """One M2 outer step: ``inner_steps`` inner updates, then the KM update."""
        for _, p in self._params:
            self._state(p)["x"].copy_(p)  # snapshot x_t before inner steps
        for _ in range(self.inner_steps):
            self.inner.step(*args, **kwargs)
        for _, p in self._params:
            st = self._state(p)
            delta = st["x"] - p.detach()  # Delta_t = x_t - T_t(x_t)
            m_prev = self._deq(st, "mp")
            if self._steps == 0:
                m_prev = delta.clone()  # m_{-1} = Delta_0
            m_new = m_prev * self.omega + delta * self.lam
            upd = m_new + (m_new - m_prev) * self.nu
            p.copy_(st["x"] - upd)
            self._enq(st, "mc", m_new)
            st["mp"], st["mc"] = st["mc"], st["mp"]  # m_t becomes m_{t-1}; swap scales too
            if "sp" in st:
                st["sp"], st["sc"] = st["sc"], st["sp"]
        self._steps += 1

    def zero_grad(self, set_to_none: bool = True) -> None:
        if hasattr(self.inner, "zero_grad"):
            self.inner.zero_grad(set_to_none=set_to_none)
        else:
            for _, p in self._params:
                p.grad = None if set_to_none else torch.zeros_like(p)

    def state_dict(self) -> dict:
        return {"steps": self._steps,
                "lam": self.lam, "omega": self.omega, "nu": self.nu,
                "inner_steps": self.inner_steps,
                "params": {n: {k: v.detach().clone() for k, v in self._state(p).items()}
                           for n, p in self._params}}

    def load_state_dict(self, sd: dict) -> None:
        self._steps = sd["steps"]
        self.lam, self.omega, self.nu = sd["lam"], sd["omega"], sd["nu"]
        self.inner_steps = sd["inner_steps"]
        for n, p in self._params:
            saved = sd["params"].get(n)
            if saved is None:
                continue
            st = self._state(p)
            for k, v in saved.items():
                st[k].copy_(v.to(st[k].dtype))
