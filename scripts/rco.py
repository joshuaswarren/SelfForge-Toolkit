"""RCO mixed-precision allocation (arXiv:2605.00649), independent of the weight codec.

Keep small allocation logits on CPU in float64. The supplied codec runs on each
weight's device. Costs count payload bits, not container headers or scale tables.
"""
import math
from collections.abc import Callable, Sequence

import torch
from torch import Tensor


def _project(vector: Tensor, normal: Tensor) -> None:
    squared_norm = normal.square().sum()
    if not (torch.isfinite(squared_norm) and squared_norm > 0):
        raise ArithmeticError("the RCO budget has no usable normal")
    vector.sub_(normal * ((vector * normal).sum() / squared_norm))


class RCO:
    """One shared bit-width menu, one group per tensor, one exact integer bit budget."""

    def __init__(self, sizes: Sequence[int], bits: Sequence[int], budget: int, *, lr: float = 0.01):
        if not sizes or any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError("expected positive integer group sizes")
        if len(set(bits)) < 2 or len(set(bits)) != len(bits) or any(type(b) is not int or b < 0 for b in bits):
            raise ValueError("expected at least two distinct nonnegative integer costs")
        total = sum(sizes)
        if type(budget) is not int or not min(bits) * total < budget < max(bits) * total:
            raise ValueError("expected an integer budget strictly inside the cost range")
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("expected a finite positive learning rate")
        self.sizes = tuple(sizes)
        self.bits = tuple(bits)
        self.budget = budget
        self._cost = torch.tensor(bits, dtype=torch.float64)
        self._size = torch.tensor(sizes, dtype=torch.float64)[:, None]
        self.logits = torch.nn.Parameter(torch.zeros(len(sizes), len(bits), dtype=torch.float64))
        self._indices(self.logits)
        self._retract()
        self.optimizer = torch.optim.Adam([self.logits], lr=lr)

    def _indices(self, scores: Tensor) -> list[int]:
        """Sparse multiple-choice knapsack. Keep only reachable costs that can still hit the target."""
        remaining = sum(self.sizes)
        low, high = min(self.bits), max(self.bits)
        frontier = {0: 0.0}
        history = []
        for size, row in zip(self.sizes, scores.detach().tolist(), strict=True):
            remaining -= size
            lower = self.budget - remaining * high
            upper = self.budget - remaining * low
            best, choices = {}, {}
            for spent, score in frontier.items():
                for k, bit in enumerate(self.bits):
                    cost = spent + size * bit
                    value = score + row[k]
                    if lower <= cost <= upper and value > best.get(cost, -math.inf):
                        best[cost] = value
                        choices[cost] = k
            if not best:
                raise ValueError("no discrete assignment meets the exact budget")
            history.append(choices)
            frontier = best
        cost = self.budget
        result = []
        for size, choices in zip(reversed(self.sizes), reversed(history)):
            k = choices[cost]
            result.append(k)
            cost -= size * self.bits[k]
        return result[::-1]

    def assignment(self) -> list[int]:
        """Return the deterministic export costs in input order."""
        return [self.bits[i] for i in self._indices(self.logits)]

    def _normal(self) -> Tensor:
        p = self.logits.softmax(-1)
        return self._size * p * (self._cost - (p * self._cost).sum(-1, keepdim=True))

    @torch.no_grad()
    def _retract(self) -> None:
        # Integer costs differ by at least one. These shifts dominate even the widest logit gap.
        hi = float(self.logits.max() - self.logits.min()) + 64
        lo = -hi
        for _ in range(64):
            shift = (lo + hi) / 2
            probs = (self.logits + shift * self._cost).softmax(-1)
            error = float((self._size * probs * self._cost).sum()) - self.budget
            if abs(error) <= self.budget * 1e-13:
                break
            if error < 0:
                lo = shift
            else:
                hi = shift
        else:
            raise ArithmeticError("could not retract logits to the requested budget")
        self.logits.add_(self._cost, alpha=shift)

    def step(self, loss: Tensor) -> None:
        """Project the loss gradient, take an Adam step, retract, then transport the first moment."""
        if loss.ndim or not torch.isfinite(loss) or not loss.requires_grad:
            raise ValueError("expected a finite differentiable scalar loss")
        grad, = torch.autograd.grad(loss, self.logits)
        if not torch.isfinite(grad).all():
            raise ValueError("nonfinite compression gradient")
        with torch.no_grad():
            self.logits.grad = grad.clone()
            _project(self.logits.grad, self._normal())
            self.optimizer.step()
            self._retract()
            _project(self.optimizer.state[self.logits]["exp_avg"], self._normal())

    def compress(self, weights: Sequence[Tensor], codec: Callable[[Tensor, int], Tensor], *,
                 temperature: float = 0, generator: torch.Generator | None = None) -> list[Tensor]:
        """Apply an exact-budget choice with a straight-through gradient through the soft allocation.

        codec(weight, cost) returns a dequantized candidate of the same shape. Use
        torch.no_grad() for export to evaluate only the selected candidate per group.
        """
        if tuple(w.numel() for w in weights) != self.sizes:
            raise ValueError("weight sizes do not match the RCO groups")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("expected a finite nonnegative temperature")
        scores = self.logits
        if temperature:
            noise = torch.empty_like(scores).exponential_(generator=generator).log_()
            scores = scores - temperature * noise
        indices = self._indices(scores)

        def candidate(weight, bit):
            result = codec(weight, bit)
            if result.shape != weight.shape:
                raise ValueError("the codec must preserve the weight shape")
            return result

        if not torch.is_grad_enabled():
            return [candidate(w, self.bits[i]) for w, i in zip(weights, indices)]
        soft = scores.softmax(-1)
        gates = soft - soft.detach()
        gates[range(len(weights)), indices] += 1
        return [sum(g * candidate(w, b) for g, b in zip(row.to(w), self.bits)) for w, row in zip(weights, gates)]
