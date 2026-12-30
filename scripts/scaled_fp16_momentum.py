#!/usr/bin/env python3
"""1,024x-scaled FP16 momentum optimizer state (WB #15724, recipe 341).

Wraps ``torch.optim.AdamW`` so the first-moment buffer (``exp_avg``) is
persistently stored in FP16 at a fixed 1,024x scale instead of FP32 —
halving that state's bytes with zero extra persistent VRAM (no second
copy kept alongside).

Why the scale: unscaled FP16 is coarse (subnormal) below ~6e-5 and rounds
anything under ~3e-8 to zero, both ordinary sizes for a mean of gradients.
Storing ``exp_avg * 1024`` moves those limits to ~6e-8 and ~3e-11; the
buffer is unscaled only transiently inside ``step()``.

``exp_avg_sq`` stays FP32. It is a mean of *squared* gradients and each step
adds only ``(1 - beta2) * grad**2``: at 1024x and beta2=0.999, FP16 rounds
that to zero for every |grad| below ~1.7e-4, step after step, so the buffer
never accumulates and the update grows to ~sqrt(1 / (1 - beta2)) = 32x the
learning rate.

Design:

  - ``ScaledFP16AdamW(params, ...)`` — drop-in AdamW; ``state["exp_avg"]``
    is ``torch.float16`` holding ``true_value * 1024`` between steps. FP16
    params already have an FP16 ``exp_avg``, which is left as AdamW made it.
  - ``ScaledSGDMomentum(params, ...)`` — same scheme for SGD's
    ``momentum_buffer``.
  - Updates run unscaled inside ``step()``: unscale -> optimizer math ->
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
_FP16_MAX = torch.finfo(torch.float16).max


class ScaledFP16AdamW(torch.optim.AdamW):
    """AdamW with ``exp_avg`` held as FP16 * scale between steps."""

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
        # So a plain AdamW checkpoint of fp16 params cannot be migrated: its
        # fp16 exp_avg_sq is unscaled but would be read as scaled.
        with torch.optim.preserve_state_dtype_on_load():
            super().load_state_dict(state_dict)

    @torch.no_grad()
    def step(self, closure=None):  # noqa: D102
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                buf = st.get("exp_avg")
                if (isinstance(buf, torch.Tensor) and buf.dtype == torch.float16
                        and p.dtype != torch.float16):
                    # AdamW's lerp_ needs exp_avg in the grad's dtype.
                    st["exp_avg"] = buf.float().div_(self.momentum_scale).to(p.dtype)
                sq = st.get("exp_avg_sq")
                if isinstance(sq, torch.Tensor) and sq.dtype == torch.float16:
                    # Checkpoints from before exp_avg_sq moved to FP32 hold it scaled.
                    st["exp_avg_sq"] = sq.float().div_(self.momentum_scale)
        try:
            loss = super().step(closure)
        finally:
            for group in self.param_groups:
                for p in group["params"]:
                    st = self.state.get(p)
                    if not st:
                        continue
                    buf = st.get("exp_avg")
                    if (isinstance(buf, torch.Tensor) and buf.dtype != torch.float16
                            and p.dtype != torch.float16):
                        # Saturate: an inf here would reach the params next step.
                        st["exp_avg"] = buf.float().mul_(self.momentum_scale).clamp_(
                            -_FP16_MAX, _FP16_MAX).half()
                    # AdamW creates these in the param dtype; amsgrad divides by the max.
                    for key in ("exp_avg_sq", "max_exp_avg_sq"):
                        sq = st.get(key)
                        if isinstance(sq, torch.Tensor) and sq.dtype in (
                                torch.float16, torch.bfloat16):
                            st[key] = sq.float()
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
