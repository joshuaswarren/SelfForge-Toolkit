"""Compare uniform LoRA rank with a fixed budget shared across projections.

Each module gets one rank, even when its QR core is empty. The marginal energy
gains are non-increasing, so taking the largest remaining gain is optimal.
Equal gains favor the lexicographically first module. Zero energy is fully retained.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

import torch


def _energy(name: str, spectrum: torch.Tensor) -> torch.Tensor:
    if not isinstance(spectrum, torch.Tensor):
        raise TypeError(f"{name}: expected a 1-D torch.Tensor")
    if spectrum.ndim != 1:
        raise ValueError(f"{name}: expected a 1-D spectrum")
    if spectrum.is_complex() or (spectrum < 0).any():
        raise ValueError(f"{name}: singular values must be real and nonnegative")
    values = spectrum.detach().to("cpu", torch.float64)
    if (values[1:] > values[:-1]).any():
        values = values.sort(descending=True).values
    return values.square()


def _allocate(squared: dict[str, torch.Tensor], budget: int) -> dict[str, int]:
    ranks = dict.fromkeys(squared, 1)
    heap = [(-float(v[1]), name) for name, v in squared.items() if v.numel() > 1]
    heapq.heapify(heap)
    for _ in range(budget - len(ranks)):
        if not heap or heap[0][0] == 0:
            break
        _, name = heapq.heappop(heap)
        ranks[name] += 1
        if ranks[name] < squared[name].numel():
            heapq.heappush(heap, (-float(squared[name][ranks[name]]), name))
    return ranks


def _rank_budget(spectra: dict[str, torch.Tensor], target_rank: int, budget: int | None) -> int:
    if not isinstance(spectra, dict) or not spectra:
        raise ValueError("spectra must be a non-empty dict of module -> 1-D tensor")
    if type(target_rank) is not int or target_rank < 1:
        raise ValueError(f"target_rank must be a positive int, got {target_rank!r}")
    if budget is None:
        return target_rank * len(spectra)
    if type(budget) is not int or budget < len(spectra):
        raise ValueError(f"budget must be an int >= module count ({len(spectra)}), got {budget!r}")
    return budget


def rank_diagnostic(
    spectra: dict[str, torch.Tensor], target_rank: int, budget: int | None = None
) -> dict[str, Any]:
    budget = _rank_budget(spectra, target_rank, budget)
    names = sorted(spectra)
    squared = {n: _energy(n, spectra[n]) for n in names}
    energy = {n: float(squared[n].sum()) for n in names}
    total_energy = sum(energy.values())
    if not math.isfinite(total_energy):
        raise ValueError("non-finite singular energy")

    ranks = _allocate(squared, budget)
    uniform = {n: float(squared[n][:target_rank].sum()) for n in names}
    allocated = {n: float(squared[n][:ranks[n]].sum()) for n in names}
    used = sum(ranks.values())

    def rank_95(name: str) -> int:
        if not energy[name]:
            return 0
        cumulative = squared[name].cumsum(0)
        return int(torch.searchsorted(cumulative, 0.95 * cumulative[-1])) + 1

    return {
        "budget": budget,
        "used": used,
        "unused": budget - used,
        "uniform_retained": sum(uniform.values()) / total_energy if total_energy else 1.0,
        "allocated_retained": sum(allocated.values()) / total_energy if total_energy else 1.0,
        "modules": {
            n: {
                "allocated_rank": ranks[n],
                "uniform_rank": min(target_rank, squared[n].numel()),
                "uniform_retained": uniform[n] / energy[n] if energy[n] else 1.0,
                "allocated_retained": allocated[n] / energy[n] if energy[n] else 1.0,
                "energy": energy[n],
                "rank_95": rank_95(n),
            }
            for n in names
        },
    }
