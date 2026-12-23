"""Cross-loop expert reuse during looped-MoE post-training (Workbook #234).

For one physical MoE layer, stack the actual dispatched expert IDs from
``R >= 2`` visits, aligned by token, before any capacity-based token packing:

    monitor = LoopRoutingMonitor()
    # Each step, once per shared layer; each visit is [batch, tokens, 8].
    monitor.update(layer_name, torch.stack(visits), attention_mask)
    # At the logging boundary:
    log(monitor.report())
    monitor.reset()

U_R = |union of the R visits|. Identical sets (even in a different order)
give the per-visit budget (8 below), disjoint sets give 8 * R. Count within
a token and layer: a globally balanced router can still repeat all eight
choices per token. A two-pass loop (GLM-5.4 runs its shared block twice)
takes R = 2.
"""

from __future__ import annotations

import torch


def unique_experts_uR(expert_ids: torch.Tensor, token_mask: torch.Tensor | None = None) -> torch.Tensor:
    """One count per valid token: the union over the R visits, R >= 2."""
    if expert_ids.ndim < 2 or expert_ids.size(0) < 2 or expert_ids.size(-1) < 1:
        raise ValueError("expected [R, ..., experts] expert IDs with R >= 2")
    if expert_ids.dtype not in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        raise ValueError("expert IDs must be integers")
    visits, experts = expert_ids.size(0), expert_ids.size(-1)
    ids = expert_ids.reshape(visits, -1, experts)
    if token_mask is not None:
        if token_mask.shape != expert_ids.shape[1:-1] or not ((token_mask == 0) | (token_mask == 1)).all():
            raise ValueError("expected a binary mask matching the token axes")
        ids = ids[:, token_mask.to(device=ids.device, dtype=torch.bool).flatten()]
    ordered = ids.sort(dim=-1).values
    if (ordered[..., 0] < 0).any() or (ordered[..., 1:] == ordered[..., :-1]).any():
        raise ValueError("each visit must select distinct nonnegative expert IDs")

    # Sort only R * experts IDs per token; no [tokens, num_experts] one-hot buffer.
    union = ids.transpose(0, 1).reshape(-1, visits * experts).sort(dim=-1).values
    return 1 + (union[:, 1:] != union[:, :-1]).sum(dim=-1)


class LoopRoutingMonitor:
    """Accumulate token-weighted histograms, not averages of batch averages.

    Exact collapse is U_R == 8 by default. Raise collapse_at to track near
    repeats as well. Counts are local to the process and logging window.
    """

    def __init__(self, collapse_at: int = 8):
        if type(collapse_at) is not int or collapse_at < 8:
            raise ValueError("collapse_at must be an integer >= 8")
        self.collapse_at = collapse_at
        self._counts: dict[str, torch.Tensor] = {}
        self._experts: dict[str, int] = {}

    def update(self, layer: str, expert_ids: torch.Tensor, token_mask: torch.Tensor | None = None) -> None:
        experts, visits = expert_ids.size(-1), expert_ids.size(0)
        if self.collapse_at > experts * visits:
            raise ValueError(
                f"collapse_at {self.collapse_at} is above the {experts * visits} "
                f"experts {visits} visits can reach")
        counts = unique_experts_uR(expert_ids, token_mask)
        if not counts.numel():
            return
        self._experts[layer] = experts
        hist = torch.bincount(counts - experts, minlength=experts * visits - experts + 1)
        if layer in self._counts:
            self._counts[layer] += hist
        else:
            self._counts[layer] = hist

    def report(self) -> dict[str, dict]:
        report = {}
        for layer, hist in self._counts.items():
            start = self._experts[layer]
            bins = {k: n for k, n in enumerate(hist.tolist(), start=start) if n}
            tokens = sum(bins.values())
            collapsed = sum(n for k, n in bins.items() if k <= self.collapse_at)
            report[layer] = {
                "tokens": tokens,
                "mean_uR": sum(k * n for k, n in bins.items()) / tokens,
                "histogram": bins,
                "collapse_at": self.collapse_at,
                "collapsed_fraction": collapsed / tokens,
            }
        return report

    def reset(self) -> None:
        self._counts.clear()
        self._experts.clear()
