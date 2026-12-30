"""Order a MoE's experts so that every memory budget is a prefix (Nested-MoE, arXiv:2612.37744, WB #333).

One expert order per layer gives a family of smaller models: the budget ``b`` keeps the first ``b`` routed experts
and their router rows. This module has the two parts of the method that need no probe rollouts:

* **Signed-Gram order with an ending floor** (stage 1, no training). ``order_experts`` removes experts greedily.
  Removing ``e`` after the set ``D`` adds ``G[e,e] + 2 * sum(G[e,d] for d in D)`` to the squared error of the
  layer's routed output, where ``G`` is the Gram matrix of the weighted expert outputs. The products keep their
  sign, so an expert that cancelled an already removed one gets cheap, also below zero. ``R_end >= R_response`` is
  the floor: a removal may not hurt the positions that predict ``</think>`` or the end of the turn more than it
  hurts the whole response. Those positions are under 1% of the tokens, so the total error alone does not show it.
* **The "All" mask** (stage 2). ``mask_shared_experts`` stops the larger budget's direct weight gradient on the
  experts that the smaller budget also has. The paper's default masks a prompt only after a probe of the smaller
  model passes a verifier. "All" masks every prompt and needs no probe. In the paper it costs 0.42 to 0.46 times as
  much training, and on Qwen3.5-35B-A3B it keeps 67% of the default's gain over no mask.

``restrict_routing`` runs a budget without an export: it gives the router's own ``forward`` only the kept rows, so
softmax, sigmoid and biased routers all follow their native rule. It works on transformers MoE blocks whose
``gate(x)`` returns ``(logits, weights, ids)`` and whose ``experts`` takes ``(x, ids, weights)``.

This is an independent implementation from the paper's equations. Nothing here measures quality: whether an order or
a mask helps a model is a question for a held-out eval.
"""
from __future__ import annotations

import contextlib
import functools
import json
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite

import torch

Pools = Sequence[Sequence[int]]
ORDER_SCHEMA = "selfforge-nested-order/1"


class LayerStats:
    """Gram matrices of one layer's weighted expert outputs, over all, response and ending positions."""

    def __init__(self, experts: int) -> None:
        self.experts = experts
        self.all, self.response, self.ending = (torch.zeros(experts, experts, dtype=torch.float64) for _ in range(3))

    def add(self, outputs: torch.Tensor, ids: torch.Tensor, response: torch.Tensor, ending: torch.Tensor) -> None:
        """Add ``[N, k, d]`` weighted outputs of the experts ``ids`` ``[N, k]``; the masks are ``[N]`` bools."""
        if outputs.ndim != 3 or ids.shape != outputs.shape[:2] or not response.shape == ending.shape == ids.shape[:1]:
            raise ValueError("expected outputs [N, k, d], ids [N, k] and two masks [N]")
        _check_masks((response, ending))
        if bool((ending & ~response).any()):
            raise ValueError("every ending position must be a response position")
        if ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError("expert ids must use an integer dtype")
        # Widen packed router IDs before the bounds check and the pair-index multiply.
        ids = ids.to(device="cpu", dtype=torch.int64)
        if bool(((ids < 0) | (ids >= self.experts)).any()):  # index_add_ would raise with half of the batch added
            raise ValueError(f"expert ids must be from 0 to {self.experts - 1}")
        values = outputs.float()
        blocks = (values @ values.transpose(1, 2)).cpu().double()  # in this order: Metal (MPS) has no float64
        response, ending = response.cpu(), ending.cpu()
        cells = ids[:, :, None] * self.experts + ids[:, None, :]
        for gram, mask in ((self.all, slice(None)), (self.response, response), (self.ending, ending)):
            gram.view(-1).index_add_(0, cells[mask].reshape(-1), blocks[mask].reshape(-1))


def _check_masks(masks: Iterable[torch.Tensor]) -> None:
    # To an index, a mask of int64 zeros and ones is a list of rows: it would measure rows 0 and 1 over and over.
    if any(mask.dtype != torch.bool for mask in masks):
        raise ValueError("the masks must be bool, as calibration_masks returns them")


@dataclass(frozen=True)
class Removal:
    expert: int
    cost: float        # change of the squared error over all positions; negative when it repairs an earlier removal
    r_ending: float    # share of the output kept at ending positions after this removal
    r_response: float  # the floor for r_ending
    fallback: bool     # no expert met the floor, so this one keeps r_ending highest


def remove_experts(stats: LayerStats, count: int, removed: Sequence[int] = ()) -> list[Removal]:
    """The next ``count`` removals after ``removed``, whose costs are worked out again on these statistics."""
    grams = torch.stack([stats.all, stats.response, stats.ending])
    energy = grams.sum(dim=(1, 2))
    if not bool(torch.isfinite(grams).all()):
        raise ValueError("the Gram matrices have a value that is not finite")
    if not bool((energy > 0).all()):
        raise ValueError("no output energy on all, response or ending positions; the floor needs calibration traces "
                         f"that end (energies {energy.tolist()})")
    if (type(count) is not int or len(set(removed)) != len(removed) or not 0 <= count <= stats.experts - len(removed)
            or any(type(e) is not int or not 0 <= e < stats.experts for e in removed)):
        raise ValueError(f"cannot remove {count} of {stats.experts} experts after {list(removed)}")
    alone = grams.diagonal(dim1=1, dim2=2)
    cross, error = torch.zeros_like(alone), torch.zeros_like(energy)
    left = set(range(stats.experts))

    def remove(expert: int) -> None:
        error.add_(alone[:, expert] + 2 * cross[:, expert])
        cross.add_(grams[:, :, expert])
        left.remove(expert)

    for expert in removed:
        remove(expert)
    out = []
    for _ in range(count):
        margin = alone + 2 * cross
        cost = margin[0].tolist()
        lost = (error[:, None] + margin) / energy[:, None]
        # The floor is decided on these shares, not on the retentions of the receipt below: a loss below
        # the float64 resolution of its energy rounds the retention to 1, and 1 >= 1 would admit anything.
        resp_loss, end_loss = lost[1:].tolist()
        if len(left) == 1:  # nothing stays, so every error share is 1 and the floor holds; here they are rounding noise
            resp_loss = end_loss = [1.0] * stats.experts
        admissible = [e for e in left if end_loss[e] <= resp_loss[e]]
        if admissible:
            pick = min(admissible, key=lambda e: (cost[e], e))
        else:
            pick = min(left, key=lambda e: (end_loss[e], e))
        out.append(Removal(pick, cost[pick], 1 - end_loss[pick], 1 - resp_loss[pick], not admissible))
        remove(pick)
    return out


@dataclass(frozen=True)
class NestedOrder:
    budgets: tuple[int, ...]              # experts per layer, largest first
    order: tuple[tuple[int, ...], ...]    # per layer, the expert to keep longest first
    removals: tuple[tuple[Removal, ...], ...]

    def pools(self, budget: int) -> list[list[int]]:
        """The kept expert ids of each layer, ascending as in an exported checkpoint."""
        if budget not in self.budgets:
            raise ValueError(f"budget {budget} is not one of {self.budgets}")
        return [sorted(layer[:budget]) for layer in self.order]

    def to_json(self) -> str:
        """The budgets and the order, for the run that trains or exports them. The removal costs are a
        receipt of this calibration and are written too, but ``from_json`` does not need them."""
        return json.dumps({"schema": ORDER_SCHEMA, "budgets": self.budgets, "order": self.order, "removals": [
            [{"expert": r.expert, "cost": r.cost, "r_ending": r.r_ending, "r_response": r.r_response,
              "fallback": r.fallback} for r in layer] for layer in self.removals]}, allow_nan=False)

    @classmethod
    def from_json(cls, text: str, *, layers: int | None = None, experts: int | None = None) -> NestedOrder:
        """Read ``to_json``. Give the model's ``layers`` and ``experts`` to refuse another model's order."""
        data = json.loads(text)
        if not isinstance(data, dict) or data.get("schema") != ORDER_SCHEMA:
            raise ValueError(f"not a {ORDER_SCHEMA} record")
        budgets, order, removals = data.get("budgets"), data.get("order"), data.get("removals", [])
        if not _whole(budgets) or not isinstance(order, list) or not order or not all(map(_whole, order)):
            raise ValueError("budgets must be a list of whole numbers and order one list of expert ids per layer")
        count = len(order[0])
        if any(sorted(layer) != list(range(count)) for layer in order):
            raise ValueError("every layer's order must name each expert once")
        if len(budgets) < 2 or budgets != sorted(set(budgets), reverse=True) or budgets[0] != count or budgets[-1] < 1:
            raise ValueError(f"budgets must fall from all {count} experts to at least 1, got {budgets}")
        if layers not in (None, len(order)) or experts not in (None, count):
            raise ValueError(f"the order is for {len(order)} layers of {count} experts, not {layers} of {experts}")
        # Older orders may omit the receipt, but a present receipt must describe the same pruning walk.
        if not isinstance(removals, list) or (removals and (
                len(removals) != len(order) or any(not isinstance(layer, list) or len(layer) != count
                                                  for layer in removals))):
            raise ValueError("malformed removals: expected a complete list per layer")
        try:
            steps = tuple(tuple(Removal(**r) for r in layer) for layer in removals)
            for kept, layer in zip(order, steps):
                for expert, step in zip(reversed(kept), layer):
                    if (type(step.expert) is not int or step.expert != expert or type(step.fallback) is not bool
                            or not all(type(value) in (int, float) and isfinite(value)
                                       for value in (step.cost, step.r_ending, step.r_response))):
                        raise ValueError("malformed removals: invalid expert, fallback flag or non-finite score")
        except (TypeError, OverflowError) as error:
            raise ValueError(f"malformed removals: {error}") from None
        return cls(tuple(budgets), tuple(map(tuple, order)), steps)


def _whole(rows: object) -> bool:
    """A JSON list of whole numbers. type() and not isinstance(): a JSON true is an int to isinstance."""
    return isinstance(rows, list) and all(type(n) is int for n in rows)


def order_experts(collect: Callable[[list[list[int]]], Sequence[LayerStats]], *, layers: int, experts: int,
                  budgets: Iterable[int], top_k: int) -> NestedOrder:
    """Order the experts of every layer. ``collect(pools)`` measures the model that has only ``pools`` left.

    It is called once per step from one budget to the next, because removals in early layers change what later layers
    read. Each call must use the same calibration traces and let the full router pick the experts to measure
    (``collect_stats`` does both).
    """
    sizes = tuple(sorted(set(budgets), reverse=True))
    if any(type(size) is not int for size in sizes) or len(sizes) < 2 or sizes[0] != experts or sizes[-1] < top_k:
        raise ValueError(f"budgets must start at all {experts} experts and stay at or above top_k {top_k}, got {sizes}")
    done: list[list[Removal]] = [[] for _ in range(layers)]
    for wide, narrow in zip(sizes, sizes[1:]):
        gone = [[r.expert for r in layer] for layer in done]
        stats = collect([[e for e in range(experts) if e not in set(g)] for g in gone])
        if len(stats) != layers or any(s.experts != experts for s in stats):
            raise ValueError(f"collect must return the statistics of {layers} layers with {experts} experts")
        # The last statistics also rank the experts that every budget keeps.
        last = narrow == sizes[-1]
        for layer, s in enumerate(stats):
            done[layer] += remove_experts(s, wide if last else wide - narrow, gone[layer])
    return NestedOrder(sizes, tuple(tuple(r.expert for r in reversed(layer)) for layer in done),
                       tuple(map(tuple, done)))


def moe_blocks(model: torch.nn.Module) -> list[torch.nn.Module]:
    """The model's MoE blocks in layer order."""
    blocks = [m for m in model.modules()
              if all(hasattr(getattr(m, "gate", None), a) for a in ("top_k", "num_experts", "weight"))
              and isinstance(getattr(m, "experts", None), torch.nn.Module)]
    if not blocks:
        raise ValueError("no MoE block with a gate (top_k, num_experts, weight) and experts")
    for block in blocks:
        if getattr(block.gate, "num_group", 1) != 1:
            raise ValueError("the router picks expert groups first; a prefix of the experts breaks the groups")
    return blocks


def _route_in_pool(gate: torch.nn.Module, forward: Callable, keep: torch.Tensor, x: torch.Tensor):
    full, ids = gate.num_experts, keep.to(x.device)
    rows = [(store, name, t) for store in (gate._parameters, gate._buffers) for name, t in store.items()
            if t is not None and t.ndim and t.shape[0] == full]
    try:
        for store, name, t in rows:
            store[name] = t[ids]
        gate.num_experts = len(keep)
        logits, weights, picked = forward(x)
    finally:
        for store, name, t in rows:
            store[name] = t
        gate.num_experts = full
    return logits, weights, ids[picked]


def _on_pool(gate: torch.nn.Module, forward: Callable, pool: Sequence[int]) -> Callable:
    # A partial and not a closure: copy.deepcopy gives a copied model a partial of its own gate. It shares
    # a closure as it is, so with one the copy routed by the original's router.
    run = functools.partial(_route_in_pool, gate, forward, torch.tensor(pool))
    run.nested_pool = tuple(pool)
    return run


def _own_forward(gate: torch.nn.Module) -> str:
    """The attribute that holds the router's own forward. accelerate puts a ``forward`` of its own on a
    module whose weights it keeps on disk or on another device. That one reads the weights in and then
    calls ``_old_forward``, and the pool's rows can only be cut from weights that have been read."""
    return "_old_forward" if hasattr(gate, "_hf_hook") and "_old_forward" in gate.__dict__ else "forward"


def _full_router(gate: torch.nn.Module) -> Callable:
    """The router's forward as it is now, for a caller that needs the full router while a pool is in front of it.
    Under accelerate the pool goes behind accelerate's ``forward``, so that one would route within the pool."""
    if _own_forward(gate) == "forward":
        return gate.forward
    own = gate._old_forward

    def route(x: torch.Tensor):
        pooled, gate._old_forward = gate._old_forward, own
        try:
            return gate.forward(x)
        finally:
            gate._old_forward = pooled

    return route


def _check_pools(model: torch.nn.Module, pools: Pools) -> list[torch.nn.Module]:
    """The gates of the MoE blocks, or a refusal of ``pools`` that they cannot route within."""
    gates = [block.gate for block in moe_blocks(model)]
    if len(pools) != len(gates):
        raise ValueError(f"{len(pools)} pools for {len(gates)} MoE blocks")
    for gate, pool in zip(gates, pools):
        if (any(type(e) is not int for e in pool) or list(pool) != sorted(set(pool))
                or not gate.top_k <= len(pool) or pool[0] < 0 or pool[-1] >= gate.num_experts):
            raise ValueError(
                f"a pool must be ascending ids (integers) of {gate.top_k} to {gate.num_experts} experts, got {pool}"
            )
    return gates


@contextlib.contextmanager
def restrict_routing(model: torch.nn.Module, pools: Pools) -> Generator[None]:
    """Route every MoE block within its pool, as an exported model with only those experts would.

    Run the backward pass inside the context too when the model uses gradient checkpointing. A deep copy
    made inside is a model of that budget for good: leaving the context frees the original only.
    """
    gates = _check_pools(model, pools)
    slots = [_own_forward(gate) for gate in gates]
    if any(hasattr(getattr(gate, slot), "nested_pool") for gate, slot in zip(gates, slots)):
        raise ValueError("the routing is already restricted")
    before = [(gate, slot, gate.__dict__.get(slot)) for gate, slot in zip(gates, slots)]
    try:
        for gate, slot, pool in zip(gates, slots, pools):
            setattr(gate, slot, _on_pool(gate, getattr(gate, slot), pool))
        yield
    finally:
        for gate, slot, forward in before:
            gate.__dict__.pop(slot, None)
            if forward is not None:
                setattr(gate, slot, forward)


def calibration_masks(input_ids: torch.Tensor, response: torch.Tensor, end_ids: Iterable[int], *,
                      attention_mask: torch.Tensor | None = None,
                      stride: int = 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(sampled, response, ending)`` masks ``[B, S]``: every ``stride``-th token, and its two subsets.

    ``response`` marks the assistant's tokens. A position is an ending when the *next* token is in ``end_ids``: give
    the ids of ``</think>`` and of the end-of-turn tokens (the paper: ``<|im_end|>`` and ``<|endoftext|>``). The
    paper samples endings on the same grid.
    """
    valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
    ends = torch.tensor(sorted(end_ids), dtype=torch.long, device=input_ids.device)
    # A mask of another shape would broadcast: a [B, 1] response marks every token of the row. A stride below 1
    # samples a grid nobody asked for, and without end ids no position is an ending, so the floor measures nothing.
    if type(stride) is not int or stride < 1:
        raise ValueError(f"stride must be a whole number of at least 1, got {stride!r}")
    if input_ids.ndim != 2 or response.shape != input_ids.shape or valid.shape != input_ids.shape:
        raise ValueError("input_ids, response and attention_mask must share one [B, S] shape")
    if not ends.numel():
        raise ValueError("end_ids is empty: give the ids of </think> and of the end-of-turn tokens")
    sampled = valid & ((valid.cumsum(-1) - 1) % stride == 0)
    ending = torch.zeros_like(valid)
    ending[:, :-1] = torch.isin(input_ids[:, 1:], ends) & valid[:, 1:]
    response = sampled & response.bool()
    return sampled, response, ending & response


@torch.no_grad()
def collect_stats(model: torch.nn.Module, batches: Iterable[tuple[Mapping, tuple[torch.Tensor, ...]]], pools: Pools, *,
                  chunk: int = 1024) -> list[LayerStats]:
    """Run ``(inputs, calibration_masks(...))`` batches through the budget ``pools`` and measure every layer.

    The layer inputs come from the restricted model. On them the full router picks the experts, so the statistics
    also hold the interactions with experts that are already removed. Shared experts are not part of the output.
    """
    if model.training:
        raise ValueError("call model.eval() first: dropout would change the statistics")
    blocks = moe_blocks(model)
    stats = [LayerStats(block.gate.num_experts) for block in blocks]
    masks: tuple[torch.Tensor, ...] = ()

    def observe(block: torch.nn.Module, layer: LayerStats):
        route = _full_router(block.gate)  # taken before restrict_routing replaces it

        def hook(_gate, args):
            sampled, response, ending = (m.reshape(-1).to(args[0].device) for m in masks)
            rows = args[0].reshape(-1, args[0].shape[-1])[sampled]
            for x, r, e in zip(rows.split(chunk), response[sampled].split(chunk), ending[sampled].split(chunk)):
                _, weights, ids = route(x)
                slots = [block.experts(x, ids[:, s:s + 1], weights[:, s:s + 1]) for s in range(ids.shape[1])]
                layer.add(torch.stack(slots, dim=1), ids, r, e)

        return hook

    seen = 0
    handles = [b.gate.register_forward_pre_hook(observe(b, s)) for b, s in zip(blocks, stats)]
    try:
        with restrict_routing(model, pools):
            for inputs, masks in batches:
                if len(masks) != 3:
                    raise ValueError("calibration masks must contain sampled, response and ending")
                _check_masks(masks)
                sampled, response, ending = masks
                tokens = inputs.get("input_ids")
                if tokens is None:
                    tokens = inputs.get("inputs_embeds")
                if (sampled.ndim != 2 or any(m.shape != sampled.shape or m.device != sampled.device for m in masks)
                        or (isinstance(tokens, torch.Tensor) and tokens.shape[:2] != sampled.shape)):
                    raise ValueError("calibration masks must share the input [B, S] grid and a device")
                if (response & ~sampled).any() or (ending & ~response).any():
                    raise ValueError("calibration masks must nest ending within response within sampled")
                seen += int(sampled.sum())
                model(**inputs)
    finally:
        for handle in handles:
            handle.remove()
    if not seen:
        raise ValueError("no calibration position; batches must be a list, not a generator that is used up")
    return stats


def order_model(model: torch.nn.Module, batches: Sequence, budgets: Iterable[int]) -> NestedOrder:
    """``order_experts`` on a model and a list of ``(inputs, calibration_masks(...))`` batches."""
    gates = [block.gate for block in moe_blocks(model)]
    if len({(g.num_experts, g.top_k) for g in gates}) != 1:
        raise ValueError("the MoE blocks differ in their number of experts or top_k")
    return order_experts(lambda pools: collect_stats(model, batches, pools), layers=len(gates),
                         experts=gates[0].num_experts, budgets=budgets, top_k=gates[0].top_k)


def _maskable(model: torch.nn.Module, small: Pools) -> list[tuple[torch.nn.Parameter, torch.Tensor]]:
    """Every trainable expert parameter with the rows of its layer's small pool, or a refusal."""
    _check_pools(model, small)
    found = []
    for block, pool in zip(moe_blocks(model), small, strict=True):
        for p in (p for p in block.experts.parameters() if p.requires_grad):
            if p.shape[0] != block.gate.num_experts:
                raise ValueError(f"expert parameter {tuple(p.shape)} has no row per expert (an adapter?)")
            found.append((p, torch.tensor(pool)))
    if not found:
        raise ValueError("no expert parameter is trainable, so there is nothing to mask")
    return found


@contextlib.contextmanager
def mask_shared_experts(model: torch.nn.Module, small: Pools) -> Generator[None]:
    """The "All" mask. Hold it only around the backward pass of the larger budget."""
    handles = []
    try:
        for p, rows in _maskable(model, small):
            handles.append(p.register_hook(lambda grad, ids=rows: grad.index_fill(0, ids.to(grad.device), 0)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def paired_backward(model: torch.nn.Module, small: Pools, large: Pools,
                    loss_fn: Callable[[torch.nn.Module], torch.Tensor]) -> tuple[float, float]:
    """Add the gradients of both budgets, at half weight each, with the "All" mask on the larger one.

    ``loss_fn(model)`` is the distillation loss on one batch; both budgets must see the same teacher response. The two
    backward passes are separate because the mask would also drop the smaller budget's gradient from a summed loss.
    """
    if any(not set(s) < set(b) for s, b in zip(small, large, strict=True)):
        raise ValueError("each small pool must be a strict subset of its large pool")
    # Both before the first backward: a refusal after it would leave half a gradient in .grad.
    _maskable(model, small)
    _check_pools(model, large)
    losses, begun = [], False
    for pools, mask in ((small, contextlib.nullcontext()), (large, mask_shared_experts(model, small))):
        with restrict_routing(model, pools), mask:
            try:
                loss = loss_fn(model)
                finite = bool(torch.isfinite(loss))
                if finite:
                    begun = True
                    (loss / 2).backward()
            except Exception as error:  # out of memory, say; a caller may skip the batch and go on
                if begun:
                    error.add_note("a part of the pair's gradient may be in .grad, so call zero_grad() before going on")
                raise
            if not finite:
                raise ValueError(f"the loss is not finite: {loss.item()}" + (
                    "; the smaller budget's half gradient is already in .grad, so call zero_grad() before going on"
                    if losses else ""))
        losses.append(loss.item())
    return losses[0], losses[1]
