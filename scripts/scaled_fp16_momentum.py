#!/usr/bin/env python3
"""1,024x-scaled FP16 momentum optimizer state (WB #15724, recipe 341).

Wraps ``torch.optim.AdamW`` so the first-moment buffer (``exp_avg``) is
persistently stored in FP16 at a fixed 1,024x scale instead of FP32 —
halving that state's bytes with zero extra persistent VRAM (no second
copy kept alongside).

Why the scale: Adam's running mean of squared gradients, ``exp_avg_sq``,
regularly sits below ~1e-4 where FP16 subnormals lose most of their
mantissa (and underflow to zero below ~6e-8, which zeroes the effective
learning rate). Storing ``exp_avg_sq * 1024`` keeps the buffer inside
FP16's normal range for gradient scales seen in practice; the buffer is
unscaled to FP32 only transiently inside ``step()``.

Design:

  - ``ScaledFP16AdamW(params, ...)`` — drop-in AdamW; ``state["exp_avg_sq"]``
    is ``torch.float16`` holding ``true_value * 1024`` between steps.
  - ``ScaledSGDMomentum(params, ...)`` — same scheme for SGD's
    ``momentum_buffer``.
  - Updates run in FP32 inside ``step()``: unscale -> optimizer math ->
    rescale to FP16. Params, grads, and step counts stay in their
    normal dtypes.
  - Both optimizers override ``load_state_dict`` to keep the saved buffer
    dtypes (``torch.optim.preserve_state_dtype_on_load``): the default
    loader would cast the scaled FP16 buffer to the fp32 param dtype,
    which ``step()`` would then read as unscaled values (1024x step).

The scale is a power of two so rescaling is exact in binary floating
point — the only rounding is the FP16 storage itself.
"""
from __future__ import annotations

import torch

DEFAULT_SCALE = 1024.0


class ScaledFP16AdamW(torch.optim.AdamW):
    """AdamW with ``exp_avg_sq`` held as FP16 * scale between steps."""

    def __init__(self, params, *args, momentum_scale: float = DEFAULT_SCALE, **kwargs) -> None:
        if momentum_scale <= 0:
            raise ValueError("momentum_scale must be positive")
        kwargs.setdefault("fused", False)
        super().__init__(params, *args, **kwargs)
        self.momentum_scale = float(momentum_scale)

    def load_state_dict(self, state_dict) -> None:
        # Dtype is the scale marker: an fp16 buffer holds scaled values,
        # an fp32 one (e.g. migrated from a plain AdamW checkpoint) holds
        # unscaled values. Preserve saved dtypes so round-trips keep the
        # fp16 buffers fp16 instead of upcasting them to param dtype.
        with torch.optim.preserve_state_dtype_on_load():
            super().load_state_dict(state_dict)

    @torch.no_grad()
    def step(self, closure=None):  # noqa: D102
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                buf = st.get("exp_avg_sq")
                if isinstance(buf, torch.Tensor) and buf.dtype == torch.float16:
                    st["exp_avg_sq"] = buf.float().div_(self.momentum_scale)
        try:
            loss = super().step(closure)
        finally:
            for group in self.param_groups:
                for p in group["params"]:
                    st = self.state.get(p)
                    buf = st.get("exp_avg_sq") if st else None
                    if isinstance(buf, torch.Tensor) and buf.dtype != torch.float16:
                        st["exp_avg_sq"] = buf.mul_(self.momentum_scale).half()
        return loss


class ScaledSGDMomentum(torch.optim.SGD):
    """SGD with the momentum buffer held as FP16 * scale between steps."""

    def __init__(self, params, *args, momentum_scale: float = DEFAULT_SCALE, **kwargs) -> None:
        if momentum_scale <= 0:
            raise ValueError("momentum_scale must be positive")
        kwargs.setdefault("fused", False)
        super().__init__(params, *args, **kwargs)
        self.momentum_scale = float(momentum_scale)

    def load_state_dict(self, state_dict) -> None:
        # Same dtype-is-the-scale-marker contract as ScaledFP16AdamW: the
        # default Optimizer.load_state_dict casts state tensors to the param
        # dtype, which would upcast a scaled fp16 momentum buffer to fp32 —
        # step() would then read it unscaled (1024x step) and re-scale it to
        # overflow on the way back. Preserve the saved buffer dtypes.
        with torch.optim.preserve_state_dtype_on_load():
            super().load_state_dict(state_dict)

    @torch.no_grad()
    def step(self, closure=None):  # noqa: D102
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                buf = st.get("momentum_buffer")
                if isinstance(buf, torch.Tensor) and buf.dtype == torch.float16:
                    st["momentum_buffer"] = buf.float().div_(self.momentum_scale)
        try:
            loss = super().step(closure)
        finally:
            for group in self.param_groups:
                for p in group["params"]:
                    st = self.state.get(p)
                    buf = st.get("momentum_buffer") if st else None
                    if isinstance(buf, torch.Tensor) and buf.dtype != torch.float16:
                        st["momentum_buffer"] = buf.mul_(self.momentum_scale).half()
        return loss
