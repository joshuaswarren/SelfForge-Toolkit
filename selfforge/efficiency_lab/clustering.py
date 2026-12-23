"""Orthogonal clustering of verified traces (arm d).

Traces are clustered by cosine k-means and the centroids are re-orthogonalized
(Gram-Schmidt, largest cluster first) every iteration, so the clusters the
budget is spread over are decorrelated directions in trace space rather than
near-duplicates. The sample budget is then allocated across clusters in
proportion to cluster size (largest-remainder rounding, summing exactly to the
budget) and filled from the nested plan's order inside each cluster.
"""
from __future__ import annotations

import torch

from .budgets import BudgetGuard


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-8)


@torch.no_grad()
def orthogonalize(centroids: torch.Tensor, order: list[int] | None = None) -> torch.Tensor:
    """Gram-Schmidt the rows (in ``order``, default given order) and renormalize."""
    k = centroids.shape[0]
    order = list(order) if order is not None else list(range(k))
    basis: list[torch.Tensor] = []
    out = centroids.clone()
    for idx in order:
        v = centroids[idx].clone()
        for b in basis:
            v = v - (v @ b) * b
        v = _unit(v)
        out[idx] = v
        basis.append(v)
    return out


def max_abs_cosine(centroids: torch.Tensor) -> float:
    c = _unit(centroids)
    g = c @ c.T
    off = g - torch.eye(g.shape[0])
    return float(off.abs().max())


@torch.no_grad()
def orthogonal_kmeans(vectors: torch.Tensor, k: int, iters: int = 10, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns ``(assignment [n], centroids [k, d])`` with (near-)orthogonal centroids."""
    n = vectors.shape[0]
    if k <= 0 or k > n:
        raise ValueError(f"need 1 <= k <= n (k={k}, n={n})")
    g = torch.Generator().manual_seed(seed)
    unit = _unit(vectors)
    # k-means++ style seeding by cosine distance
    first = int(torch.randint(n, (1,), generator=g))
    chosen = [first]
    d = 1.0 - unit @ unit[first]
    for _ in range(1, k):
        probs = d.clamp(min=0) + 1e-9
        nxt = int(torch.multinomial(probs, 1, generator=g))
        chosen.append(nxt)
        d = torch.minimum(d, 1.0 - unit @ unit[nxt])
    centroids = orthogonalize(unit[chosen].clone())
    assign = torch.zeros(n, dtype=torch.long)
    for _ in range(iters):
        sim = unit @ centroids.T
        new_assign = sim.argmax(-1)
        if torch.equal(new_assign, assign) and _ > 0:
            break
        assign = new_assign
        sizes = torch.bincount(assign, minlength=k)
        order = sorted(range(k), key=lambda c: (-int(sizes[c]), c))
        means = torch.stack([(unit[assign == c].mean(0) if sizes[c] > 0 else centroids[c]) for c in range(k)])
        centroids = orthogonalize(means, order)
    return assign, centroids


def allocate(sizes: list[int], budget: int) -> list[int]:
    """Proportional largest-remainder allocation; ``sum == budget`` exactly."""
    total = sum(sizes)
    if total <= 0 or budget <= 0:
        raise ValueError("clusters and budget must be non-empty")
    raw = [s * budget / total for s in sizes]
    out = [int(x) for x in raw]
    remainder = sorted(range(len(sizes)), key=lambda c: (-(raw[c] - out[c]), c))
    for c in remainder[: budget - sum(out)]:
        out[c] += 1
    return out


def select_budgeted(plan: list[int], vectors: torch.Tensor, budget: int, k: int,
                    seed: int = 0) -> dict:
    """Pick ``budget`` traces out of ``plan`` (indices into the pool), spread over
    ``k`` orthogonal clusters; returns the selection plus the clustering it used."""
    if budget > len(plan):
        raise ValueError(f"budget {budget} exceeds the {len(plan)} planned traces")
    assign, centroids = orthogonal_kmeans(vectors[plan], k, seed=seed)
    sizes = [int((assign == c).sum()) for c in range(k)]
    quota = allocate(sizes, budget)
    guard = BudgetGuard(budget)
    chosen: list[int] = []
    # round-robin over clusters in plan order until each cluster's quota is filled
    per_cluster = [[p for p, a in zip(plan, assign.tolist()) if a == c] for c in range(k)]
    fill = [0] * k
    progress = True
    while len(chosen) < budget and progress:
        progress = False
        for c in range(k):
            if fill[c] < quota[c] and fill[c] < len(per_cluster[c]):
                guard.take(per_cluster[c][fill[c]])
                chosen.append(per_cluster[c][fill[c]])
                fill[c] += 1
                progress = True
                if len(chosen) == budget:
                    break
    if len(chosen) < budget:               # a cluster short of its quota: take leftovers anywhere
        for p in plan:
            if p not in chosen:
                guard.take(p)
                chosen.append(p)
                if len(chosen) == budget:
                    break
    return {"selection": chosen, "sizes": sizes, "quota": quota,
            "max_abs_cosine": max_abs_cosine(centroids), "k": k}
