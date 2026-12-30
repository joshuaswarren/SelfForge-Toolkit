#!/usr/bin/env python3
"""WSP edits: training-free weight-space patches from activation directions.

WSP = Weight-Space Patch. Several terms here have no earlier definition in
this repo; this docstring is the definition (flagged to the coordinator on
claim, like QAD before it):

- ``closing direction`` of a looped model (scripts/lt2.py): the mean
  block-output difference between the FINAL loop and the FIRST loop over a
  calibration set — what the weight-tied block adds when a task consolidates
  (loop exit) versus while it is still iterating.
- ``loop direction``: the mean per-loop residual increment — the recurrent
  movement the shared block applies every pass.
- ``Concept Country`` control: a concept is a region (country) of activation
  space. The placebo arm for any direction is an ORTHOGONAL vector, seed-fixed,
  whose weight change is SIZE-MATCHED: in every target it has the Frobenius
  norm of the edit's own change (``placebo_lora_patch``). An edit that does
  not beat its placebo is geometry, not mechanism.
- ``Closed 5k+ deep-coding slice``: closed-book long-context coding fixtures
  (>= 5,000 tokens): one contract in the first eighth of the context, asked
  for by the last token. Same fixture convention as loopres_recall_gate
  (Gen-6 LoopRes/LT2, Workbook #71).
- ``stratified accuracy`` of that slice: the solve rate per DEPTH STRATUM.
  The range a contract may sit in is cut into ``CLOSED_SLICE_STRATA`` equal
  quarters, stratum 0 the farthest from the question, and tasks fill them
  round-robin. The gate holds in every stratum, not only on the total. The
  scorer finds a task's stratum from its tokens, not from its label.
- ``weight-outlier ratio`` of a tensor: ``max|w| / median|w|``. The dispatch
  names it the Coreglass max/median weight-outlier metric; Coreglass itself
  defines no such ratio, so this is the definition. The largest weight sets
  the range a max-scaled uniform grid must cover and the median is the
  typical weight, so a ratio that doubles costs the typical weight one bit.
  An edit may not raise the ratio of a tensor it touches past
  ``OUTLIER_GROWTH_LIMIT`` times its base value. The limit is this module's
  choice, not a measured threshold.

The edits are training-free:

1. Directions -> rank-1 PEFT LoRA deltas, FP16, budget-gated to
   ``DEFAULT_BUDGET_BYTES`` (100 KB) for the whole adapter, NEVER merged into
   base weights: a delta this size washes out inside a merged 4-bit quant, so
   at runtime the adapter rides on the FP16/dequantized base through peft.
   The injection is first-order. For a Linear ``L`` and a block-width
   direction ``d``:
     ``in_features == d:  delta = scale * outer(L.weight @ d, d / |d|)``
     ``out_features == d: delta = scale * outer(d, L.weight^T @ d / |d|)``
   the layer's own first-order response to the direction, gated by the
   residual's alignment with it. Targets matching neither side are refused.
2. Bounded GDN ``dt_bias`` sweeps: a uniform offset on every decay-bias
   parameter, searched on a bounded lattice, gated by monotonicity, exported
   as a JSON config patch for the loader — never as weights.

All gates are synthetic fixtures. Nothing here trains and nothing touches the
network. ``bench_wsp_gates.py`` proves each gate on a model with known
answers. Real looped-model and Qwen4-GDN checkpoints are the follow-up lane.
"""
from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import json
import math
import random
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import torch

SCHEMA = "wsp-edit/1"
DEFAULT_BUDGET_BYTES = 100 * 1024
DEFAULT_DT_MAX_OFFSET = 0.25
DEFAULT_DT_POINTS = 5
CLOSED_SLICE_MIN_CONTEXT = 5120
CLOSED_SLICE_FLOOR = 5000  # below this a slice is not "Closed 5k+"
CLOSED_SLICE_STRATA = 4
NIAH_FLOOR = 4096  # the needle fixture's own length, loopres_recall_gate.NTK_4K_CTX
OUTLIER_GROWTH_LIMIT = 2.0  # one bit of dynamic range
MERGE_TOLERANCE = 0.01  # share of a delta that the weight's dtype may round away
CLOSED_SLICE_MARKER = 205
HOLDOUT_SEED_BASE = 326_000
DEFAULT_TARGETS = ("looped.block.mlp.0", "looped.block.mlp.2")

Refused = ValueError  # a refusal is a ValueError with an actionable message


# ---------------------------------------------------------------------------
# directions


def model_digest(model: torch.nn.Module) -> str:
    """A short content hash of every parameter, for provenance."""
    digest = hashlib.sha256()
    for name, param in sorted(model.named_parameters()):
        digest.update(name.encode())
        digest.update(param.detach().cpu().to(torch.float32).numpy().tobytes())
    return digest.hexdigest()[:16]


@dataclass
class DirectionSet:
    """Closing and loop directions captured at the looped block, FP32."""

    closing: torch.Tensor
    loop: torch.Tensor
    provenance: dict

    @property
    def width(self) -> int:
        return int(self.closing.shape[0])

    def digest(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.closing.detach().numpy().tobytes())
        digest.update(self.loop.detach().numpy().tobytes())
        digest.update(json.dumps(self.provenance, sort_keys=True).encode())
        return digest.hexdigest()[:16]


def _looped_pair(model: torch.nn.Module) -> tuple[torch.nn.Module, torch.nn.Module]:
    """(looped_layer, block) of an LT2-style model."""
    looped = getattr(model, "looped", None)
    block = getattr(looped, "block", None)
    if block is None:
        raise Refused("WSP direction extraction expects an LT2-style model with "
                      "model.looped.block (scripts/lt2.py); nothing else is wired")
    return looped, block


def _keeps_training_mode(fn):
    """Scoring switches the model to eval; hand every module back in the mode
    it came in, so a gate run in the middle of training does not end dropout."""
    @functools.wraps(fn)
    def wrapped(model: torch.nn.Module, *args, **kwargs):
        modes = [(module, module.training) for module in model.modules()]
        try:
            return fn(model, *args, **kwargs)
        finally:
            for module, mode in modes:
                module.training = mode

    return wrapped


@_keeps_training_mode
def extract_loop_directions(
    model: torch.nn.Module,
    batches: Sequence[torch.Tensor],
    *,
    seed: int = 0,
) -> DirectionSet:
    """Capture the block's output at every loop iteration on calibration
    batches and reduce them to the closing and loop directions.

    A forward hook on the block counts calls (one call = one loop iteration);
    a pre-hook on the looped layer resets the counter per pass. The model is
    evaluated, never trained and never modified.
    """
    if not batches:
        raise Refused("no calibration batches")
    seq_len = int(batches[0].shape[1])
    if any(int(batch.shape[1]) != seq_len for batch in batches):
        raise Refused("calibration batches must share one sequence length")

    rows = sum(int(batch.shape[0]) for batch in batches)
    positions = rows * seq_len
    if not positions:
        raise Refused("the calibration batches are empty")

    looped, block = _looped_pair(model)
    residual = getattr(looped, "residual", True)
    moved = 0.0  # what the loop adds to the residual stream, summed over every pass
    open_pass: list[torch.Tensor] = []
    completed: list[list[torch.Tensor]] = []
    calls = {"n": 0}

    def hook(_module, inputs, output):
        nonlocal moved
        step = output if residual else output - inputs[0]
        moved = moved + step.detach().sum(dim=(0, 1)).double()
        index = calls["n"]
        calls["n"] += 1
        if index == len(open_pass):
            open_pass.append(torch.zeros(output.shape[-1], dtype=torch.float64))
        open_pass[index] += output.detach().sum(dim=(0, 1)).double()

    def reset(_module, _inputs):
        # a new pass begins: the previous one, if any, must agree on its count
        if calls["n"]:
            completed.append(open_pass[:calls["n"]])
            open_pass.clear()
            calls["n"] = 0

    handle_out = block.register_forward_hook(hook)
    handle_reset = looped.register_forward_pre_hook(reset)
    model.eval()
    try:
        with torch.no_grad():
            for _batch in batches:
                model(_batch)
            if calls["n"]:
                completed.append(open_pass[:calls["n"]])
    finally:
        handle_out.remove()
        handle_reset.remove()

    if not completed:
        raise Refused("the looped block never ran; nothing to extract from")
    counts = {len(pass_) for pass_ in completed}
    if len(counts) != 1:
        raise Refused("the looped block ran a different loop count across "
                      "calibration passes; extraction needs one fixed count")
    n_loops = counts.pop()
    if n_loops < 2:
        raise Refused("the looped block ran fewer than 2 loops; closing and "
                      "loop directions need n_loops >= 2")
    if any(len(pass_) != n_loops for pass_ in completed):
        raise Refused("hook captured a different number of iterations than the "
                      "loop count reports; the model is not a clean looped stack")
    per_loop_sums = [torch.zeros_like(completed[0][k]).copy_(completed[0][k])
                     for k in range(n_loops)]
    for pass_ in completed[1:]:
        for k, part in enumerate(pass_):
            per_loop_sums[k] += part
    closing = (per_loop_sums[-1] - per_loop_sums[0]) / positions
    loop = moved / (positions * n_loops)
    return DirectionSet(closing.float(), loop.float(), {
        "seed": seed,
        "n_batches": len(batches),
        "rows": rows,
        "seq_len": seq_len,
        "n_loops": n_loops,
        "model_digest": model_digest(model),
    })


def placebo_directions(directions: DirectionSet, seed: int) -> DirectionSet:
    """Norm-matched orthogonal placebos — the Concept Country control arm."""
    generator = torch.Generator().manual_seed(seed)
    parts = []
    for vec in (directions.closing, directions.loop):
        norm = float(vec.norm())
        if not math.isfinite(norm):
            raise Refused("a direction is not finite: there is nothing to placebo against")
        if vec.shape[0] < 2:
            raise Refused("a direction of width 1 has no orthogonal placebo")
        if not norm > 0.0:
            raise Refused("a direction is identically zero: the extraction saw "
                          "no loop contrast, so there is nothing to placebo against")
        z = torch.randn(vec.shape[0], generator=generator, dtype=torch.float64)
        for _ in range(2):  # two Gram-Schmidt passes for numerical stability
            z -= (z @ vec.double()) / (norm * norm) * vec.double()
        if abs(float(z @ vec.double())) > 1e-4 * norm * float(z.norm()):
            raise Refused("placebo failed to orthogonalize")
        parts.append((z / z.norm() * norm).float())
    return DirectionSet(parts[0], parts[1],
                        {**directions.provenance, "placebo_seed": seed})


# ---------------------------------------------------------------------------
# LoRA packaging


def _budget_bytes(plan: Sequence[tuple[str, int]]) -> int:
    return sum(numel * 2 + 768 for _name, numel in plan)  # fp16 + header estimate


def _patch_targets(patch: Mapping) -> list[str]:
    return sorted(key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
                  for key in patch["tensors"] if key.endswith("lora_A.weight"))


def build_lora_patch(
    model: torch.nn.Module,
    directions: DirectionSet,
    *,
    scale: float = 1.0,
    targets: Sequence[str] = DEFAULT_TARGETS,
    budget_bytes: int = DEFAULT_BUDGET_BYTES,
) -> dict:
    """Build the rank-1 PEFT LoRA delta for each target Linear (first-order
    injection, see the module docstring). Refuses over budget with the needed
    size. The returned dict is the in-memory patch, already rounded to FP16 so
    the gates score exactly the values ``save_lora_patch`` ships.
    """
    modules = dict(model.named_modules())
    d = directions.width
    unit = directions.closing / directions.closing.norm()
    tensors: dict[str, torch.Tensor] = {}
    plan: list[tuple[str, int]] = []
    for name in targets:
        linear = modules.get(name)
        if not isinstance(linear, torch.nn.Linear):
            raise Refused(f"target {name!r} is not an nn.Linear in this model")
        if isinstance(modules.get(name.rpartition(".")[0]), torch.nn.MultiheadAttention):
            raise Refused(f"target {name!r} belongs to nn.MultiheadAttention, which reads "
                          "the weight directly and skips the LoRA forward: the shipped "
                          "adapter would do nothing there")
        weight = linear.weight.detach().to(torch.float32)
        if linear.in_features == d:
            a, b = unit, scale * (weight @ directions.closing)
        elif linear.out_features == d:
            a, b = weight.T @ unit, scale * directions.closing
        else:
            raise Refused(f"target {name!r} is {linear.in_features}->{linear.out_features} "
                          f"but the direction width is {d}: neither side matches, so "
                          "the first-order injection is undefined here")
        a, b = (v.to(torch.float16).to(torch.float32) for v in (a, b))
        if not (a.isfinite().all() and b.isfinite().all()):
            raise Refused(f"the delta for {name!r} is not finite in FP16: the direction "
                          "is zero or not finite, or the scale overflows")
        tensors[f"base_model.model.{name}.lora_A.weight"] = a.unsqueeze(0)
        tensors[f"base_model.model.{name}.lora_B.weight"] = b.unsqueeze(1)
        plan.append((name, a.numel() + b.numel()))
    used = _budget_bytes(plan)
    if used > budget_bytes:
        raise Refused(f"the patch needs {used} bytes, over the {budget_bytes} "
                      "budget: drop a target. The whole point is a patch small "
                      "enough to never merge into a 4-bit build")
    return {
        "schema": SCHEMA,
        "scale": scale,
        "budget_bytes": budget_bytes,
        "used_bytes": used,
        "directions_digest": directions.digest(),
        "directions_provenance": dict(directions.provenance),
        "tensors": tensors,
        "targets": sorted(name for name, _ in plan),
    }


def save_lora_patch(patch: dict, out: Path) -> Path:
    """Write the PEFT adapter directory: FP16 safetensors, config, and the WSP
    metadata that records the never-merge rule. ``lora_B`` already carries the
    scale, so ``lora_alpha`` equals ``r``: PEFT multiplies by their ratio."""
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    payload = {key: value.to(torch.float16).contiguous()
               for key, value in patch["tensors"].items()}
    save_file(payload, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    (out / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": 1, "lora_alpha": 1, "lora_dropout": 0.0,
        "target_modules": patch["targets"], "bias": "none", "task_type": None,
    }, indent=2) + "\n")
    (out / "wsp_metadata.json").write_text(json.dumps({
        "schema": SCHEMA,
        "training_free": True,
        "merged": False,
        "note": "runtime applies this on the FP16/dequantized base through "
                "peft; never merge into 4-bit base weights (washout)",
        "scale": patch["scale"],
        "used_bytes": patch["used_bytes"],
        "budget_bytes": patch["budget_bytes"],
        "directions_digest": patch["directions_digest"],
        "directions_provenance": patch["directions_provenance"],
    }, indent=2) + "\n")
    return out


def load_lora_patch(adapter_dir: Path) -> dict:
    """Read back what ``save_lora_patch`` wrote, as an in-memory patch."""
    from safetensors.torch import load_file

    payload = load_file(str(adapter_dir / "adapter_model.safetensors"))
    metadata = json.loads((adapter_dir / "wsp_metadata.json").read_text())
    _check_adapter_config(json.loads((adapter_dir / "adapter_config.json").read_text()), payload)
    return {
        "schema": metadata["schema"],
        "scale": metadata["scale"],
        "budget_bytes": metadata["budget_bytes"],
        "used_bytes": metadata["used_bytes"],
        "directions_digest": metadata["directions_digest"],
        "directions_provenance": metadata["directions_provenance"],
        "tensors": {key: value.to(torch.float32) for key, value in payload.items()},
        "targets": _patch_targets({"tensors": payload}),
    }


def _check_adapter_config(config: Mapping, payload: Mapping[str, torch.Tensor]) -> None:
    """PEFT reads ``adapter_config.json``, the gates read the tensors. Refuse a
    config under which PEFT would run something else than the tensors say."""
    targets = _patch_targets({"tensors": payload})
    ranks = {int(value.shape[0]) for key, value in payload.items()
             if key.endswith("lora_A.weight")}
    if len(ranks) != 1:
        raise Refused(f"the adapter's targets have ranks {sorted(ranks)}; the gates and "
                      "adapter_config.json both assume one")
    rank = ranks.pop()
    want = {"peft_type": "LORA", "target_modules": targets, "bias": "none",
            "r": rank, "lora_alpha": rank}
    seen = dict(config)
    if isinstance(seen.get("target_modules"), list):
        seen["target_modules"] = sorted(seen["target_modules"])
    wrong = [f"{key} is {seen.get(key)!r}, the gates assume {value!r}"
             for key, value in want.items() if seen.get(key) != value]
    wrong += [f"{key} is {config[key]!r}" for key in
              ("lora_dropout", "use_rslora", "use_dora", "fan_in_fan_out", "rank_pattern",
               "alpha_pattern", "modules_to_save", "layers_to_transform",
               # a target PEFT then skips, and an adapter that waits for a token to switch on
               "exclude_modules", "alora_invocation_tokens")
              if config.get(key)]
    if wrong:
        raise Refused("adapter_config.json makes PEFT apply this adapter differently from "
                      "the patch the gates would score: " + "; ".join(wrong))


def apply_lora_patch(model: torch.nn.Module, patch: Mapping) -> list[str]:
    """Add the delta to the live weights, in memory, for measurement.

    Only for evaluation on a copy — the saved artifact stays unmerged, and the
    caller must not save the resulting model as base weights. Every target is
    checked before the first weight changes: a refusal leaves the model as is.
    A target gets a weight of its own: PEFT changes only the named layer, so a
    head tied to the embedding must not change the embedding with it.
    """
    modules, tensors = dict(model.named_modules()), patch["tensors"]
    names = sorted({key.removeprefix("base_model.model.").removesuffix(".weight")
                    .removesuffix(".lora_A").removesuffix(".lora_B") for key in tensors})
    deltas = []
    for name in names:
        a = tensors.get(f"base_model.model.{name}.lora_A.weight")
        b = tensors.get(f"base_model.model.{name}.lora_B.weight")
        if a is None or b is None:
            raise Refused(f"patch target {name!r} does not have both LoRA factors")
        linear = modules.get(name)
        if not isinstance(linear, torch.nn.Linear):
            raise Refused(f"patch target {name!r} is not in this model")
        if (b.shape[0], a.shape[1]) != linear.weight.shape or b.shape[1] != a.shape[0]:
            raise Refused(f"patch target {name!r} is {b.shape[0]}x{a.shape[1]} but the "
                          f"layer is {'x'.join(map(str, linear.weight.shape))}")
        exact = b.to(a.dtype) @ a
        delta = exact.to(linear.weight.dtype)
        if not delta.isfinite().all():
            raise Refused(f"the delta for {name!r} is not finite")
        # PEFT adds the adapter's output and never merges. The gates merge, so the
        # weight's own precision must hold the change.
        weight = linear.weight.detach()
        landed = ((weight + delta) - weight).to(exact.dtype)
        lost = float((landed - exact).norm() / exact.norm()) if float(exact.norm()) else 0.0
        if not lost <= MERGE_TOLERANCE:
            raise Refused(f"{name!r} is {weight.dtype}: adding the delta to it rounds away "
                          f"{lost:.1%} of the change, which the shipped adapter keeps. "
                          "Gate a float32 copy of the model (model.float())")
        deltas.append((linear, delta))
    with torch.no_grad():
        for linear, delta in deltas:
            linear.weight = torch.nn.Parameter(linear.weight + delta,
                                               requires_grad=linear.weight.requires_grad)
    return names


def patch_digest(patch: Mapping) -> str:
    """A short content hash of the adapter's weights; the same before and
    after ``save_lora_patch`` / ``load_lora_patch``."""
    digest = hashlib.sha256()
    for key, value in sorted(patch["tensors"].items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().to(torch.float16).contiguous().numpy().tobytes())
    return digest.hexdigest()[:16]


# ---------------------------------------------------------------------------
# GDN dt_bias sweeps


def _is_dt_bias(name: str) -> bool:
    return (name.endswith("dt_bias") or name.endswith(".dt.bias")
            or ("ssm_dt" in name and name.endswith(".bias")))


def gdn_dt_params(model: torch.nn.Module) -> list[str]:
    """Every decay-bias parameter: names ending ``dt_bias`` or carrying an
    ``ssm_dt``/``dt`` bias inside a GDN/linear-attention block."""
    names = [name for name, _param in model.named_parameters() if _is_dt_bias(name)]
    if not names:
        raise Refused("no GDN dt_bias parameter found: this sweep is for "
                      "gated-delta-net blocks, and this model exposes none")
    return sorted(names)


def monotonic_effort_gate(quality: Sequence[float], chosen: int,
                          effort: Sequence[float] | None = None) -> dict:
    """The sweep's monotonicity checks, stated plainly:

    - the curve must have a single peak, at the chosen offset: it must not
      decrease on the way up to it, nor increase again after it (a second
      bump on either side is noise, not mechanism);
    - the chosen offset must not be either boundary of the searched range (a
      maximum at a bound means the bound is doing the work);
    - with an effort curve (for the dt sweep, the deviation |offset|), no
      point with strictly MORE deviation may outscore the chosen one: extra
      effort must pay, or the choice is the bound in disguise.
    """
    if not 0 <= chosen < len(quality):
        raise Refused("chosen index outside the sweep")
    if not all(math.isfinite(q) for q in quality):
        raise Refused("the quality curve has a non-finite point: a failed "
                      "evaluation is not a score")
    rising = all(quality[i + 1] >= quality[i] - 1e-12 for i in range(chosen))
    falling = all(quality[i + 1] <= quality[i] + 1e-12
                  for i in range(chosen, len(quality) - 1))
    boundary = chosen in (0, len(quality) - 1)
    effort_ok = True
    if effort is not None:
        effort_ok = not any(q > quality[chosen] + 1e-12
                            for q, e in zip(quality, effort, strict=True)
                            if e > effort[chosen] + 1e-12)
    return {"monotone_rise": rising, "monotone_fall": falling, "at_boundary": boundary,
            "effort_dominates": effort_ok,
            "pass": rising and falling and not boundary and effort_ok}


def judge_dt_curve(curve: Sequence[Mapping[str, float]]) -> tuple[int, dict]:
    """(chosen index, monotonic gate) of a sweep curve. Best recall wins; a
    tie goes to the smallest offset, so a flat curve chooses no edit.

    The gate reads the bounds and the rise from the row order, so the rows must
    run from the lowest offset to the highest, with 0 (no edit) among them."""
    if any("recall" not in row for row in curve):
        raise Refused("every point of a sweep needs a 'recall' score")
    offsets = [row["offset"] for row in curve]
    if 0.0 not in offsets or not all(a < b for a, b in zip(offsets, offsets[1:])):
        raise Refused(f"a sweep curve runs from its lowest offset to its highest "
                      f"through 0, got {offsets}")
    recall = [row["recall"] for row in curve]
    effort = [abs(offset) for offset in offsets]
    chosen = max(range(len(curve)), key=lambda i: (recall[i], -effort[i]))
    return chosen, monotonic_effort_gate(recall, chosen, effort)


def gdn_dt_sweep(
    model: torch.nn.Module,
    score_fn: Callable[[torch.nn.Module, float], Mapping[str, float]],
    *,
    max_offset: float = DEFAULT_DT_MAX_OFFSET,
    points: int = DEFAULT_DT_POINTS,
) -> dict:
    """Bounded sweep over a uniform dt_bias offset, on a deep copy.

    ``score_fn(work_model, offset)`` returns ``{"recall": ..., "slice": ...,
    "effort": ...}``; recall is primary. The winner must pass the monotonic
    gate — in particular a maximum at the range boundary fails, because then
    the bound is doing the work. The model itself is never modified: offsets
    land on the copy and the export is a JSON config patch, not weights.
    """
    if not 0.0 < max_offset <= 1.0:
        raise Refused(f"max_offset must be in (0, 1], got {max_offset}")
    if points < 3 or points % 2 == 0:
        raise Refused("points must be odd and >= 3 so the lattice includes 0")
    names = gdn_dt_params(model)
    offsets = [max_offset * (2 * i / (points - 1) - 1) for i in range(points)]
    work = copy.deepcopy(model)
    original, named = dict(model.named_parameters()), dict(work.named_parameters())
    curve = []
    for offset in offsets:
        with torch.no_grad():
            for n in names:
                named[n].copy_(original[n] + offset)
        curve.append({**dict(score_fn(work, offset)), "offset": offset})
        if "recall" not in curve[-1]:
            raise Refused("score_fn must return a 'recall' score")
    chosen, gate = judge_dt_curve(curve)
    return {
        "schema": "wsp-dt-sweep/1",
        "params": names,
        "max_offset": max_offset,
        "points": points,
        "curve": curve,
        "chosen_index": chosen,
        "chosen_offset": offsets[chosen],
        "per_param_offsets": {n: offsets[chosen] for n in names},
        "monotonic_gate": gate,
        "model_digest": model_digest(model),
    }


def apply_dt_patch(model: torch.nn.Module, patch: Mapping) -> list[str]:
    """Apply the exported JSON config patch to a live model (loader-time).
    Every entry is checked before the first one lands: a refusal leaves the
    model as is."""
    named = dict(model.named_parameters())
    offsets = {name: float(offset) for name, offset in patch["per_param_offsets"].items()}
    for name, offset in offsets.items():
        if name not in named:
            raise Refused(f"dt patch names {name!r}, which this model does not have")
        if not _is_dt_bias(name):
            raise Refused(f"dt patch names {name!r}, which is not a dt_bias parameter")
        if not math.isfinite(offset):
            raise Refused(f"dt patch offset for {name!r} is not finite")
    with torch.no_grad():
        for name, offset in offsets.items():
            named[name].add_(offset)
    return sorted(offsets)


# ---------------------------------------------------------------------------
# fixtures and gates


def _contract_range(ctx_len: int) -> tuple[int, int]:
    """(first position, width) of the range a contract may start in."""
    return ctx_len // 64, ctx_len // 8 - ctx_len // 64


def contract_stratum(task: Mapping) -> int:
    """The depth stratum a contract really sits in, read from the tokens: a
    wrong label would let one depth stand in for all four."""
    tokens, answer = task["tokens"], task["answer"]
    lo, span = _contract_range(len(tokens))
    offset = tokens.index(answer) - 1 - lo if tokens.count(answer) == 1 else -1
    if not 0 <= offset < span or tokens[lo + offset] != CLOSED_SLICE_MARKER:
        raise Refused(f"task {task.get('task_id')!r} does not state its answer exactly once, "
                      "after the marker, in the first eighth of its context")
    if tokens[:-1].count(CLOSED_SLICE_MARKER) != 1:
        raise Refused(f"task {task.get('task_id')!r} has a second contract, so its question "
                      "has two answers")
    return max(k for k in range(CLOSED_SLICE_STRATA)
               if k * span // CLOSED_SLICE_STRATA <= offset)


def build_closed_slice(
    n_tasks: int = 24,
    *,
    min_context: int = CLOSED_SLICE_MIN_CONTEXT,
    seed: int = 10815,
) -> list[dict]:
    """Closed 5k+ deep-coding slice: closed-book long-context fixtures.

    Each task hides one contract (a marker token, then its value) in the first
    eighth of ``min_context`` tokens of filler code. The last token repeats
    the marker: that is the question, and the value is the answer. The value
    appears nowhere else in the context. Task ``i`` draws its position from
    depth stratum ``i % CLOSED_SLICE_STRATA``, so four or more tasks fill
    every stratum.
    """
    if min_context < 512:
        raise Refused("this slice is defined as >= 512 tokens; use the "
                      "loopres_recall_gate fixture for shorter contexts")
    if n_tasks < 1:
        raise Refused("n_tasks must be >= 1")
    rng = random.Random(seed)
    vocab_hi, value_base = 200, 210  # filler stays below the marker and the values
    lo, span = _contract_range(min_context)
    tasks = []
    for i in range(n_tasks):
        tokens = [rng.randrange(3, vocab_hi) for _ in range(min_context)]
        stratum = i % CLOSED_SLICE_STRATA
        pos = lo + rng.randrange(stratum * span // CLOSED_SLICE_STRATA,
                                 (stratum + 1) * span // CLOSED_SLICE_STRATA)
        value = value_base + rng.randrange(60)
        tokens[pos], tokens[pos + 1] = CLOSED_SLICE_MARKER, value
        tokens[-1] = CLOSED_SLICE_MARKER
        tasks.append({"task_id": f"closed5k-{i}", "tokens": tokens,
                      "answer": value, "ctx_len": min_context,
                      "contract_position": pos, "stratum": stratum})
    return tasks


def lt2_policy(model: torch.nn.Module, n_loops: int | None = None):
    """Next-token policy for LT2-style models: argmax of the head at the last
    position. Returns ``policy(tokens) -> int``."""
    model.eval()

    def policy(tokens: Sequence[int]) -> int:
        ids = torch.tensor([list(tokens)], dtype=torch.long)
        with torch.no_grad():
            hidden = model.forward_hidden(ids, n_loops=n_loops)
            return int(model.head(hidden)[0, -1].argmax())

    return policy


def score_closed_slice(policy: Callable[[Sequence[int]], int], tasks: Sequence[dict]) -> dict:
    """Solve fraction over the slice, the count per depth stratum, and ``hits``
    per task; effort = one answer token per task. ``slice_digest`` names the
    tasks."""
    depths = [contract_stratum(task) for task in tasks]
    hits = [policy(task["tokens"]) == task["answer"] for task in tasks]
    strata = [{"n": 0, "solved": 0} for _ in range(CLOSED_SLICE_STRATA)]
    for depth, hit in zip(depths, hits):
        strata[depth]["n"] += 1
        strata[depth]["solved"] += hit
    digest = hashlib.sha256(json.dumps(
        [[list(task["tokens"]), task["answer"]] for task in tasks]).encode()).hexdigest()[:16]
    return {"n": len(tasks), "solved": sum(hits), "slice_digest": digest,
            "solve_rate": sum(hits) / len(hits) if hits else 0.0,
            "effort": float(len(tasks)), "strata": strata, "hits": hits}


def closed_slice_gate(base: Mapping, edit: Mapping) -> dict:
    """Closed-slice non-regression on two scores of the SAME tasks, stratified
    by contract depth: the edit may not solve fewer tasks in any stratum. A
    total can hide far contracts lost for near ones gained. 0 against 0 is
    not a pass: in one stratum it is listed as unmeasured, which costs the
    battery its plain ``pass`` (``gate_verdict``), and over all it fails.
    ``lost_tasks`` has the index of every task that only the base solves: a
    trade inside one stratum still passes, but the report shows it."""
    if base["slice_digest"] != edit["slice_digest"]:
        raise Refused("base and edit were scored on different slices: a harder or easier "
                      "slice would look like a regression or hide one")
    pairs = list(zip(base["strata"], edit["strata"], strict=True))
    if any(b["n"] != e["n"] for b, e in pairs):
        raise Refused("base and edit were scored on different task counts: solving "
                      "4 of 8 is not a match for 4 of 4")
    if any(b["n"] == 0 for b, _e in pairs):
        raise Refused(f"the stratified check needs a task in each of the "
                      f"{CLOSED_SLICE_STRATA} depth strata: build the slice with "
                      f"n_tasks >= {CLOSED_SLICE_STRATA}")
    regressed = [k for k, (b, e) in enumerate(pairs) if e["solved"] < b["solved"]]
    return {
        "base": base["solve_rate"], "edit": edit["solve_rate"],
        "slice_digest": base["slice_digest"],
        "strata": [{"n": b["n"], "base": b["solved"] / b["n"], "edit": e["solved"] / b["n"]}
                   for b, e in pairs],
        "regressed_strata": regressed,
        "unmeasured_strata": [k for k, (b, e) in enumerate(pairs)
                              if b["solved"] == e["solved"] == 0],
        "lost_tasks": [i for i, (b, e) in enumerate(zip(base["hits"], edit["hits"], strict=True))
                       if b and not e],
        # shortcut: a trade inside one stratum still passes, fail on lost_tasks
        # (as NIAH does per key) when a real model shows one
        "pass": edit["solved"] >= 1 and not regressed,
    }


def _max_and_median(weight: torch.Tensor) -> tuple[float, float]:
    magnitude = weight.detach().abs().flatten().cpu().double()  # Metal has no float64
    if not magnitude.isfinite().all():
        raise Refused("a weight is not finite, so its tensor has no max/median ratio")
    return float(magnitude.max()), float(magnitude.median())


def _ratio(largest: float, median: float) -> float | None:
    return largest / median if median > 0.0 else None


def weight_outlier_ratio(weight: torch.Tensor) -> float | None:
    """``max|w| / median|w|`` of one tensor. None when the median is 0: at
    least half the tensor is exactly zero, so it has no typical weight."""
    return _ratio(*_max_and_median(weight))


def weight_outlier_gate(
    base: torch.nn.Module,
    edited: torch.nn.Module,
    tensors: Sequence[str],
    *,
    limit: float = OUTLIER_GROWTH_LIMIT,
) -> dict:
    """The edit may not raise a named parameter's weight-outlier ratio past
    ``limit`` times its base value. A tensor whose base has no ratio is
    reported as unmeasured (``base: None``) and does not fail; ``measured``
    counts the tensors the gate did judge and ``unmeasured`` names the rest,
    which costs the battery its plain ``pass`` (``gate_verdict``). Each row
    also has ``growth``, the edit's ratio over the base's, and the ``[base,
    edit]`` max and median: a ratio can grow from either one."""
    # a tied weight has two names, and both must be found
    base_params, edit_params = (dict(model.named_parameters(remove_duplicate=False))
                                for model in (base, edited))
    missing = [name for name in tensors if name not in base_params or name not in edit_params]
    if missing or not tensors:
        raise Refused(f"the outlier gate needs the names of weights both models have, "
                      f"got {missing or 'none'}")
    rows = {}
    for name in tensors:
        arms = _max_and_median(base_params[name]), _max_and_median(edit_params[name])
        b, e = (_ratio(*arm) for arm in arms)
        largest, median = zip(*arms)
        rows[name] = {"base": b, "edit": e,
                      "growth": None if b is None or e is None else e / b,
                      "max": list(largest), "median": list(median),
                      "pass": b is None or (e is not None and e <= limit * b)}
    return {"limit": limit, "per_tensor": rows,
            "measured": sum(row["base"] is not None for row in rows.values()),
            "unmeasured": [name for name, row in rows.items() if row["base"] is None],
            "pass": all(row["pass"] for row in rows.values())}


def score_niah_recall(model: torch.nn.Module, *, ctx_len: int = 4096,
                      n_loops: int | None = None, seed: int = 10815) -> dict:
    """4-key needle recall through loopres_recall_gate's own fixture, probe
    and scorer (Workbook #71/#239 lineage). Each needle is read at the
    position of its own key, so the key is part of the prompt. The values are
    shuffled, so a value cannot be worked out from its key. ``needle_distance``
    has the tokens between each needle and its question: the fixture draws the
    places at random, and a needle may sit a few hundred tokens away."""
    import loopres_recall_gate as lrg

    fixture = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(seed), ctx_len=ctx_len,
                                                   shuffle_values=True)
    model.eval()
    score = lrg.probe_lt2_model(
        lambda ids: model.head(model.forward_hidden(ids, n_loops=n_loops)), fixture, seed=seed)
    return {**score, "needle_distance": {
        needle.label: asked - needle.position
        for needle, asked in zip(fixture.needles, fixture.query_positions, strict=True)}}


def paired_seed_gate(
    effect_fn: Callable[[int], Mapping[str, float]],
    *,
    seeds: Sequence[int] = (0, 1),
) -> dict:
    """Paired-seed holdout replication: on every seed the edit must beat its
    size-matched orthogonal placebo on the SAME eval set, with a positive
    mean paired delta across seeds.

    A placebo can lose because it harms the model. So when ``effect_fn`` also
    returns ``base``, the score of the model without the edit, the edit must
    beat that too, on the mean over the seeds (``mean_gain``)."""
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise Refused(f"replication needs two or more distinct seeds, got {list(seeds)}")
    rows = []
    for seed in seeds:
        effect = dict(effect_fn(seed))
        if "edit" not in effect or "placebo" not in effect:
            raise Refused("effect_fn must return {'edit': ..., 'placebo': ...}")
        effect["delta"] = effect["edit"] - effect["placebo"]
        if "base" in effect:
            effect["gain"] = effect["edit"] - effect["base"]
        if not math.isfinite(effect["delta"] + effect.get("gain", 0.0)):
            raise Refused(f"seed {seed} has a non-finite score: a failed evaluation "
                          "is not a win")
        rows.append(effect)
    deltas = [row["delta"] for row in rows]
    gains = [row["gain"] for row in rows if "gain" in row]
    if gains and len(gains) != len(rows):
        raise Refused("effect_fn gave the unedited model's score for some seeds only")
    mean_gain = statistics.fmean(gains) if gains else None
    return {
        "seeds": list(seeds),
        "per_seed": rows,
        "mean_delta": statistics.fmean(deltas),
        "mean_gain": mean_gain,
        "all_seed_wins": all(delta > 0.0 for delta in deltas),
        "pass": (all(delta > 0.0 for delta in deltas) and statistics.fmean(deltas) > 0.0
                 and (mean_gain is None or mean_gain > 0.0)),
    }


def gate_verdict(gates: Mapping[str, Mapping | None], ctx_len: int) -> str:
    """``fail`` when an active gate fails. Otherwise ``pass``, with four
    exceptions. On a slice whose shortest task has fewer than
    ``CLOSED_SLICE_FLOOR`` tokens the Closed 5k+ gate never ran, and the word
    is ``pass-below-5k``. With needles in fewer than ``NIAH_FLOOR`` tokens the
    long-context recall gate never ran, and it is ``pass-short-niah``. With a
    depth stratum that neither model solves, no regression could show there,
    and it is ``pass-unmeasured-depth``. With a touched weight that has no
    outlier ratio, the outlier gate did not judge it, and it is
    ``pass-unmeasured-weights``. The first that applies is the word."""
    active = [gate for gate in gates.values() if gate is not None]
    if not all(gate["pass"] for gate in active):
        return "fail"
    if ctx_len < CLOSED_SLICE_FLOOR:
        return "pass-below-5k"
    niah = gates.get("niah_recall_nonregression")
    if niah is not None and niah["ctx_len"] < NIAH_FLOOR:
        return "pass-short-niah"
    if any(gate.get("unmeasured_strata") for gate in active):
        return "pass-unmeasured-depth"
    outlier = gates.get("weight_outlier")
    return "pass-unmeasured-weights" if outlier and outlier.get("unmeasured") else "pass"


def delta_norms(patch: Mapping) -> dict[str, float]:
    """Frobenius norm of the rank-1 weight change, per target."""
    tensors = patch["tensors"]
    halves = {name: [tensors.get(f"base_model.model.{name}.lora_{side}.weight") for side in "AB"]
              for name in _patch_targets(patch)}
    for name, (_a, b) in halves.items():
        if b is None:
            raise Refused(f"patch target {name!r} does not have both LoRA factors")
    return {name: float(a.norm() * b.norm()) for name, (a, b) in halves.items()}


def placebo_lora_patch(
    model: torch.nn.Module, directions: DirectionSet, patch: Mapping, seed: int
) -> dict:
    """The Concept Country control for ``patch``: the orthogonal direction's
    own first-order patch, resized to change every target weight by exactly as
    much as the edit does.

    Equal direction norms are not enough. The change is ``L.weight`` times the
    direction, so a layer that responds to the edit's direction and not to the
    placebo's gives a far smaller placebo, which is easy to beat.
    """
    placebo = build_lora_patch(model, placebo_directions(directions, seed),
                               scale=patch["scale"], targets=_patch_targets(patch),
                               budget_bytes=patch["budget_bytes"])
    size = delta_norms(placebo)
    for name, want in delta_norms(patch).items():
        if size[name] == 0.0 and want > 0.0:
            raise Refused(f"the placebo for seed {seed} does not change {name!r} at all, "
                          "so it cannot be made as large as the edit there")
        placebo["tensors"][f"base_model.model.{name}.lora_B.weight"] *= (
            want / size[name] if want > 0.0 else 0.0)
    return placebo


@_keeps_training_mode
def run_gates(
    model: torch.nn.Module,
    *,
    directions: DirectionSet | None = None,
    patch: dict | None = None,
    dt_patch: Mapping | None = None,
    seeds: Sequence[int] = (0, 1),
    slice_tasks: Sequence[dict] | None = None,
    niah_ctx: int = 4096,
    n_loops: int | None = None,
) -> dict:
    """The strict gate battery; every active gate must pass for a pass verdict.

    - paired seeds: the LoRA edit beats an orthogonal placebo that changes
      each weight as much as it does, at every seed, on a slice drawn for
      that seed alone (Concept Country control). A dt patch goes on both
      arms, so the LoRA edit is not credited with what the dt patch gains.
      The edit must also beat the model without it on those slices: a
      placebo that harms the model would make any harmless edit a winner;
    - closed slice: the edit does not regress the Closed 5k+ slice in any
      depth stratum. Only a slice of 5,000+ tokens earns ``pass``: a clean
      run on a shorter one is ``pass-below-5k``, and one with a stratum that
      neither model solves is ``pass-unmeasured-depth``. Needles in fewer than
      4,096 tokens are ``pass-short-niah``;
    - weight outliers: the LoRA edit does not raise the max/median ratio of
      a weight it touches past ``OUTLIER_GROWTH_LIMIT`` times its base. A
      touched weight without a ratio makes the run ``pass-unmeasured-weights``;
    - NIAH recall: the edit loses no key the base model recalls, and recalls
      two or more, because one constant answer always recalls one;
    - dt monotonicity: judged again here from the sweep's own curve.

    A retention gate also needs the edited model to solve something: 0 against
    0 cannot show a regression, so it is not a pass.
    """
    import loopres_recall_gate as lrg

    if patch is None and dt_patch is None:
        raise Refused("run_gates needs something to gate: pass a LoRA patch "
                      "and/or a dt patch")
    if patch is not None and (directions is None
                              or directions.digest() != patch["directions_digest"]):
        raise Refused("pass directions= with the DirectionSet this patch was built "
                      "from: its placebo must be orthogonal to that direction")
    if patch is not None and not any(delta_norms(patch).values()):
        raise Refused("run_gates needs something to gate: every delta in the patch is 0")
    dt_gate = None
    if dt_patch is not None:
        chosen, dt_gate = judge_dt_curve(dt_patch["curve"])
        offset = dt_patch["curve"][chosen]["offset"]
        if dt_patch["model_digest"] != model_digest(model):
            raise Refused("this dt patch was swept on a different model")
        if set(dt_patch["per_param_offsets"].values()) != {offset}:
            raise Refused(f"the dt patch does not apply {offset}, the best offset "
                          "on its own sweep curve")
        if offset == 0.0:
            raise Refused("run_gates needs something to gate: the sweep chose offset 0")
        if set(dt_patch["per_param_offsets"]) != set(gdn_dt_params(model)):
            raise Refused("the dt patch does not name every parameter its sweep moved, "
                          "so its curve does not describe it")

    work = copy.deepcopy(model)
    touched = []
    outlier = None
    if patch is not None:
        touched += apply_lora_patch(work, patch)
        outlier = weight_outlier_gate(model, work, [f"{name}.weight" for name in touched])
    without_lora = model  # what the LoRA edit must beat: the model with the dt patch alone
    if dt_patch is not None:
        touched += apply_dt_patch(work, dt_patch)
        if patch is not None:
            without_lora = copy.deepcopy(model)
            apply_dt_patch(without_lora, dt_patch)

    slice_tasks = slice_tasks if slice_tasks is not None else build_closed_slice(n_tasks=12)
    closed = closed_slice_gate(score_closed_slice(lt2_policy(model, n_loops), slice_tasks),
                               score_closed_slice(lt2_policy(work, n_loops), slice_tasks))
    # measured, not read from the task's own "ctx_len": the 5k verdict hangs on it
    ctx_len = min(len(task["tokens"]) for task in slice_tasks)
    # 2 keys: a model that gives one value for every key always recalls 1
    base_niah, edit_niah = (score_niah_recall(arm, ctx_len=niah_ctx, n_loops=n_loops)
                            for arm in (model, work))
    niah = lrg.recall_regression_gate(base_niah, edit_niah, min_keys=2)

    def effect(seed: int) -> dict:
        """Edit vs placebo on the same tasks, which no other seed and no
        calibration set shares. The placebo goes on its own copy of the base
        model."""
        tasks = build_closed_slice(len(slice_tasks), min_context=ctx_len,
                                   seed=HOLDOUT_SEED_BASE + seed)
        placebo_patch = placebo_lora_patch(model, directions, patch, seed)
        placebo_model = copy.deepcopy(model)
        apply_lora_patch(placebo_model, placebo_patch)
        if dt_patch is not None:
            apply_dt_patch(placebo_model, dt_patch)
        return {
            "edit": score_closed_slice(lt2_policy(work, n_loops), tasks)["solve_rate"],
            "placebo": score_closed_slice(lt2_policy(placebo_model, n_loops),
                                          tasks)["solve_rate"],
            "base": score_closed_slice(lt2_policy(without_lora, n_loops),
                                       tasks)["solve_rate"],
            "placebo_delta_ratio": (math.hypot(*delta_norms(placebo_patch).values())
                                    / math.hypot(*delta_norms(patch).values())),
        }

    paired = paired_seed_gate(effect, seeds=seeds) if patch is not None else None
    gates = {
        "paired_seed_placebo": paired,
        "closed_slice_nonregression": {**closed, "ctx_len": ctx_len},
        "niah_recall_nonregression": {
            "base": niah["baseline_hit_rate"], "edit": niah["candidate_hit_rate"],
            "ctx_len": niah_ctx, "lost_keys": [r["key"] for r in niah["regressions"]],
            "needle_distance": edit_niah.get("needle_distance"),
            "recalled_keys": sorted(key for key, hit in edit_niah["per_key"].items() if hit),
            "pass": niah["ok"]},
        "dt_monotonic": dt_gate,
        "weight_outlier": outlier,
    }
    return {
        "schema": "wsp-gate-report/1",
        "model_digest": model_digest(model),
        "adapter_digest": patch_digest(patch) if patch is not None else None,
        "directions_model_digest": (directions.provenance.get("model_digest")
                                    if directions is not None else None),
        "dt_offsets": dict(dt_patch["per_param_offsets"]) if dt_patch is not None else None,
        "touched": sorted(set(touched)),
        "directions_digest": directions.digest() if directions is not None else None,
        "gates": gates,
        "verdict": gate_verdict(gates, ctx_len),
    }


def directions_from_tasks(model: torch.nn.Module, tasks: Sequence[dict]) -> DirectionSet:
    """Calibration batches straight from fixture token lists (truncated to the
    shortest task so one batch tensor serves all)."""
    tokens = [task["tokens"] for task in tasks]
    seq_len = min(len(t) for t in tokens)
    ids = torch.tensor([t[:seq_len] for t in tokens], dtype=torch.long)
    return extract_loop_directions(model, [ids], seed=0)


# ---------------------------------------------------------------------------
# CLI


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("definitions", help="print the term definitions")
    parser.parse_args(argv)
    print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
