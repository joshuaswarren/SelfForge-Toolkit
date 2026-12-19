"""Shared loss handoff for Gen-5 and Gen-7 policy optimizers."""
import torch


class PolicyOptimizer(torch.optim.Optimizer):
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
