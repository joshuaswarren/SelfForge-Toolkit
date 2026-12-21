"""Cross-loop expert reuse during looped-MoE post-training (Workbook #234).

For one physical MoE layer, stack the actual dispatched expert IDs from
three visits, aligned by token, before any capacity-based token packing:

    monitor = LoopRoutingMonitor()
    # Each step, once per shared layer; each visit is [batch, tokens, 8].
    monitor.update(layer_name, torch.stack(visits), attention_mask)
    # At the logging boundary:
    log(monitor.report())
    monitor.reset()

U_3 = |S_1 union S_2 union S_3|. Identical sets (even in a different
order) give 8, disjoint sets give 24. Count within a token and layer:
a globally balanced router can still repeat all eight choices per token.
"""

from __future__ import annotations

import torch


def unique_experts_u3(expert_ids: torch.Tensor, token_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Return one count per valid token from integer IDs [3, ..., 8]."""
    if expert_ids.ndim < 2 or expert_ids.size(0) != 3 or expert_ids.size(-1) != 8:
        raise ValueError("expected [3, ..., 8] expert IDs")
    if expert_ids.dtype not in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        raise ValueError("expert IDs must be integers")
    ids = expert_ids.reshape(3, -1, 8)
    if token_mask is not None:
        if token_mask.shape != expert_ids.shape[1:-1] or not ((token_mask == 0) | (token_mask == 1)).all():
            raise ValueError("expected a binary mask matching the token axes")
        ids = ids[:, token_mask.to(device=ids.device, dtype=torch.bool).flatten()]
    ordered = ids.sort(dim=-1).values
    if (ordered[..., 0] < 0).any() or (ordered[..., 1:] == ordered[..., :-1]).any():
        raise ValueError("each visit must select 8 distinct nonnegative expert IDs")

    # Sort only 24 IDs per token; no [tokens, num_experts] one-hot buffer.
    union = ids.transpose(0, 1).reshape(-1, 24).sort(dim=-1).values
    return 1 + (union[:, 1:] != union[:, :-1]).sum(dim=-1)


class LoopRoutingMonitor:
    """Accumulate token-weighted histograms, not averages of batch averages.

    Exact collapse is U_3 == 8 by default. Raise collapse_at to track near
    repeats as well. Counts are local to the process and logging window.
    """

    def __init__(self, collapse_at: int = 8):
        if type(collapse_at) is not int or not 8 <= collapse_at <= 24:
            raise ValueError("collapse_at must be an integer in [8, 24]")
        self.collapse_at = collapse_at
        self._counts: dict[str, torch.Tensor] = {}

    def update(self, layer: str, expert_ids: torch.Tensor, token_mask: torch.Tensor | None = None) -> None:
        counts = unique_experts_u3(expert_ids, token_mask)
        if not counts.numel():
            return
        hist = torch.bincount(counts - 8, minlength=17)
        if layer in self._counts:
            self._counts[layer] += hist
        else:
            self._counts[layer] = hist

    def report(self) -> dict[str, dict]:
        report = {}
        for layer, hist in self._counts.items():
            bins = {k: n for k, n in enumerate(hist.tolist(), start=8) if n}
            tokens = sum(bins.values())
            collapsed = sum(n for k, n in bins.items() if k <= self.collapse_at)
            report[layer] = {
                "tokens": tokens,
                "mean_u3": sum(k * n for k, n in bins.items()) / tokens,
                "histogram": bins,
                "collapse_at": self.collapse_at,
                "collapsed_fraction": collapsed / tokens,
            }
        return report

    def reset(self) -> None:
        self._counts.clear()
