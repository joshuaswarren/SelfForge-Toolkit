"""Pion for RLVR policy matrices (arXiv:2605.12492, alternating verl rule).

https://github.com/Sphere-AI-Lab/pion/blob/main/verl/verl/custom_optimizer/pion.py (MIT)
Both skew moments advance every step. Alternate right and left rotations using
Pion's RMS scale and degree-two approximation to exp, so spectrum preservation
is approximate. Pass trainable projection weights, not logits or embeddings.

MIT License

Copyright (c) 2026 SphereLab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
import math

import torch


class PionOptimizer(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 1e-6, momentum: float = 0.9):
        if not math.isfinite(lr) or lr < 0 or not 0 <= momentum < 1:
            raise ValueError("need a finite nonnegative lr and momentum in [0, 1)")
        matrices = [p for p in params if p.requires_grad]
        if any(p.ndim != 2 or not p.is_floating_point() for p in matrices):
            raise ValueError("Pion requires 2-D real weights; keep vectors on a separate optimizer")
        super().__init__(matrices, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    self._rotate(p, group, self.state[p])
        return loss

    @staticmethod
    def _rotate(p, group, state):
        dtype = torch.promote_types(p.dtype, torch.float32)
        w, g = p.to(dtype), p.grad.to(dtype)
        if not state:
            state["step"] = 0
            state["right"] = w.new_zeros(w.size(1), w.size(1))
            state["left"] = w.new_zeros(w.size(0), w.size(0))
        state["step"] += 1
        for key, x, y in (("right", w.T, g), ("left", g, w.T)):
            product = x @ y
            state[key] = state[key].to(dtype).lerp_(product - product.T, 1 - group["momentum"])

        right = state["step"] % 2 == 1
        skew = state["right" if right else "left"]
        tangent = w @ skew if right else skew @ w
        scale = -group["lr"] * 0.2 * math.sqrt(p.numel()) / (tangent.norm() + 1e-12)
        first = tangent.mul_(scale)
        second = first @ skew if right else skew @ first
        p.add_(first.addcmul_(second, scale, value=0.5))

    def step_from_receipt(self, receipt: dict) -> None:
        """Consume a successful Gen-5/7 receipt once, with no stale gradients."""
        if receipt.get("ok") is not True:
            raise ValueError(f"failed RLVR receipt: {receipt.get('error')}")
        loss = receipt.get("loss")
        if not isinstance(loss, torch.Tensor) or loss.ndim or not loss.requires_grad or not torch.isfinite(loss):
            raise ValueError("expected a finite differentiable scalar loss")
        self.zero_grad(set_to_none=True)
        loss.backward()
        receipt["loss"] = None
        grads = [p.grad for group in self.param_groups for p in group["params"] if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise ValueError("missing or nonfinite policy gradient")
        self.step()
