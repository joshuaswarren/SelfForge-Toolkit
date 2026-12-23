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
  space. The placebo arm for any direction is a NORM-MATCHED ORTHOGONAL
  vector — same L2 norm, orthogonal complement, seed-fixed. An edit that does
  not beat its placebo is geometry, not mechanism.
- ``Closed 5k+ deep-coding slice``: closed-book long-context coding fixtures
  (>= 5,000 tokens), synthetic and self-contained, in the fixture convention
  of loopres_recall_gate (Gen-6 LoopRes/LT2, Workbook #71).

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
network. Real looped-model and Qwen4-GDN checkpoints are the follow-up lane;
the tests run on LT2 and tiny stand-ins on CPU.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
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
DEFAULT_TARGETS = ("looped.block.mlp.0", "looped.block.attn.out_proj")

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

    looped, block = _looped_pair(model)
    open_pass: list[torch.Tensor] = []
    completed: list[list[torch.Tensor]] = []
    calls = {"n": 0}

    def hook(_module, _inputs, output):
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
    was_training = model.training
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
        model.train(was_training)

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
    positions = len(batches) * int(batches[0].shape[0]) * seq_len
    closing = (per_loop_sums[-1] - per_loop_sums[0]) / positions
    loop = sum((b - a) for a, b in zip(per_loop_sums, per_loop_sums[1:]))
    loop = loop / (positions * (n_loops - 1))
    return DirectionSet(closing.float(), loop.float(), {
        "seed": seed,
        "n_batches": len(batches),
        "batch_size": int(batches[0].shape[0]),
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
    size. The returned dict is the in-memory patch; ``save_lora_patch`` writes
    it as a PEFT-compatible directory.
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
        weight = linear.weight.detach().to(torch.float32)
        if linear.in_features == d:
            a, b = unit, scale * (weight @ directions.closing)
        elif linear.out_features == d:
            a, b = weight.T @ unit, scale * directions.closing
        else:
            raise Refused(f"target {name!r} is {linear.in_features}->{linear.out_features} "
                          f"but the direction width is {d}: neither side matches, so "
                          "the first-order injection is undefined here")
        tensors[f"base_model.model.{name}.lora_A.weight"] = a.unsqueeze(0)
        tensors[f"base_model.model.{name}.lora_B.weight"] = b.unsqueeze(1)
        plan.append((name, a.numel() + b.numel()))
    used = _budget_bytes(plan)
    if used > budget_bytes:
        raise Refused(f"the patch needs {used} bytes, over the {budget_bytes} "
                      "budget: raise --budget-bytes or drop a target. Do NOT "
                      "widen the budget to sneak past it — the whole point is a "
                      "patch small enough to never merge into a 4-bit build")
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
    """Write the PEFT-compatible adapter directory: FP16 safetensors, config,
    and the WSP metadata that records the never-merge rule."""
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    payload = {key: value.to(torch.float16).contiguous()
               for key, value in patch["tensors"].items()}
    save_file(payload, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    (out / "adapter_config.json").write_text(json.dumps({
        "r": 1, "lora_alpha": patch["scale"], "lora_dropout": 0.0,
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


def apply_lora_patch(model: torch.nn.Module, patch: Mapping) -> list[str]:
    """Add the delta to the live weights, in memory, for measurement.

    Only for evaluation on a copy — the saved artifact stays unmerged, and the
    caller must not save the resulting model as base weights.
    """
    modules = dict(model.named_modules())
    touched = []
    a_keys = [key for key in patch["tensors"] if key.endswith("lora_A.weight")]
    for key in a_keys:
        a = patch["tensors"][key]
        name = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
        b = patch["tensors"][f"base_model.model.{name}.lora_B.weight"]
        linear = modules.get(name)
        if not isinstance(linear, torch.nn.Linear):
            raise Refused(f"patch target {name!r} is not in this model")
        delta = (b.to(a.dtype) @ a).to(linear.weight.dtype)
        with torch.no_grad():
            linear.weight.add_(delta)
        touched.append(name)
    return sorted(touched)


# ---------------------------------------------------------------------------
# GDN dt_bias sweeps


def gdn_dt_params(model: torch.nn.Module) -> list[str]:
    """Every decay-bias parameter: names ending ``dt_bias`` or carrying an
    ``ssm_dt``/``dt`` bias inside a GDN/linear-attention block."""
    names = []
    for name, _param in model.named_parameters():
        if (name.endswith("dt_bias") or name.endswith(".dt.bias")
                or ("ssm_dt" in name and name.endswith(".bias"))):
            names.append(name)
    if not names:
        raise Refused("no GDN dt_bias parameter found: this sweep is for "
                      "gated-delta-net blocks, and this model exposes none")
    return sorted(names)


def monotonic_effort_gate(quality: Sequence[float], chosen: int,
                          effort: Sequence[float] | None = None) -> dict:
    """The sweep's monotonicity checks, stated plainly:

    - the quality curve must not decrease on the way up to the chosen offset
      (a chosen point behind a dip is noise, not mechanism);
    - the chosen offset must not be either boundary of the searched range (a
      maximum at a bound means the bound is doing the work);
    - with an effort curve (for the dt sweep, the deviation |offset|), no
      point with strictly MORE deviation may outscore the chosen one: extra
      effort must pay, or the choice is the bound in disguise.
    """
    if not 0 <= chosen < len(quality):
        raise Refused("chosen index outside the sweep")
    rising = all(quality[i + 1] >= quality[i] - 1e-12 for i in range(chosen))
    boundary = chosen in (0, len(quality) - 1)
    effort_ok = True
    if effort is not None:
        effort_ok = not any(quality[i] > quality[chosen] + 1e-12
                            for i in range(len(quality))
                            if effort[i] > effort[chosen] + 1e-12)
    return {"monotone_rise": rising, "at_boundary": boundary,
            "effort_dominates": effort_ok,
            "pass": rising and not boundary and effort_ok}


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
    named = dict(work.named_parameters())
    saved = {n: named[n].detach().clone() for n in names}
    curve = []
    try:
        for offset in offsets:
            # score the lattice point in isolation: add, score, subtract, so
            # points never accumulate on top of each other
            with torch.no_grad():
                for n in names:
                    named[n].add_(offset)
            curve.append({"offset": offset, **dict(score_fn(work, offset))})
            with torch.no_grad():
                for n in names:
                    named[n].sub_(offset)
    finally:
        with torch.no_grad():
            for n, value in saved.items():
                named[n].copy_(value)
    recall = [row["recall"] for row in curve]
    effort = [abs(row["offset"]) for row in curve]
    chosen = max(range(points), key=lambda i: (recall[i], -offsets[i]))
    return {
        "schema": "wsp-dt-sweep/1",
        "params": names,
        "max_offset": max_offset,
        "points": points,
        "curve": curve,
        "chosen_index": chosen,
        "chosen_offset": offsets[chosen],
        "per_param_offsets": {n: offsets[chosen] for n in names},
        "monotonic_gate": monotonic_effort_gate(recall, chosen, effort),
        "model_digest": model_digest(model),
    }


def apply_dt_patch(model: torch.nn.Module, patch: Mapping) -> list[str]:
    """Apply the exported JSON config patch to a live model (loader-time)."""
    named = dict(model.named_parameters())
    touched = []
    for name, offset in patch["per_param_offsets"].items():
        if name not in named:
            raise Refused(f"dt patch names {name!r}, which this model does not have")
        with torch.no_grad():
            named[name].add_(float(offset))
        touched.append(name)
    return sorted(touched)


# ---------------------------------------------------------------------------
# fixtures and gates


def build_closed_slice(
    n_tasks: int = 24,
    *,
    min_context: int = CLOSED_SLICE_MIN_CONTEXT,
    seed: int = 10815,
) -> list[dict]:
    """Closed 5k+ deep-coding slice: closed-book long-context fixtures.

    Each task hides one contract early (a constant named by a unique marker
    pair, never repeated) inside >= ``min_context`` tokens of filler code,
    and asks for it at the very end: answering requires having read the early
    contract, and nothing else in the context carries it.
    """
    if min_context < 512:
        raise Refused("this slice is defined as >= 512 tokens; use the "
                      "loopres_recall_gate fixture for shorter contexts")
    if n_tasks < 1:
        raise Refused("n_tasks must be >= 1")
    rng = random.Random(seed)
    vocab_hi, marker, value_base = 200, 205, 210
    tasks = []
    for i in range(n_tasks):
        tokens = [3 if t == marker else t
                  for t in (rng.randrange(3, vocab_hi) for _ in range(min_context))]
        pos = rng.randrange(64, min_context - 128)
        value = value_base + rng.randrange(60)
        tokens[pos], tokens[pos + 1] = marker, value  # the early contract
        tasks.append({"task_id": f"closed5k-{i}", "tokens": tokens,
                      "answer": value, "ctx_len": min_context,
                      "contract_position": pos})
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
    """Solve fraction over the slice; effort = one answer token per task."""
    hits = [policy(task["tokens"]) == task["answer"] for task in tasks]
    return {"n": len(tasks), "solved": sum(hits),
            "solve_rate": sum(hits) / len(hits) if hits else 0.0,
            "effort": float(len(tasks))}


def score_niah_recall(model: torch.nn.Module, *, ctx_len: int = 4096,
                      n_loops: int | None = None, seed: int = 10815) -> dict:
    """4-key needle recall through loopres_recall_gate's own fixture and
    scorer (Workbook #71/#239 lineage). Non-regression gate for any patch:
    each needle is asked at its own query depth, like the paired probe."""
    import loopres_recall_gate as lrg

    fixture = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(seed), ctx_len=ctx_len)
    policy = lt2_policy(model, n_loops=n_loops)
    predicted = {needle.label: policy(fixture.tokens[:query])
                 for needle, query in zip(fixture.needles, fixture.query_positions)}
    result = lrg.score_needle_hits(fixture, predicted, seed=seed)
    return {"recall": result["hit_rate"], "hits": result["hits"],
            "n_keys": result["n_keys"], "ctx_len": result["ctx_len"]}


def paired_seed_gate(
    effect_fn: Callable[[int], Mapping[str, float]],
    *,
    seeds: Sequence[int] = (0, 1),
) -> dict:
    """Paired-seed holdout replication: on every seed the edit must beat its
    norm-matched orthogonal placebo on the SAME eval set, with a positive
    mean paired delta across seeds."""
    rows = []
    for seed in seeds:
        effect = dict(effect_fn(seed))
        if "edit" not in effect or "placebo" not in effect:
            raise Refused("effect_fn must return {'edit': ..., 'placebo': ...}")
        effect["delta"] = effect["edit"] - effect["placebo"]
        rows.append(effect)
    deltas = [row["delta"] for row in rows]
    return {
        "seeds": list(seeds),
        "per_seed": rows,
        "mean_delta": statistics.fmean(deltas),
        "all_seed_wins": all(delta > 0.0 for delta in deltas),
        "pass": all(delta > 0.0 for delta in deltas) and statistics.fmean(deltas) > 0.0,
    }


def run_gates(
    model: torch.nn.Module,
    *,
    directions: DirectionSet | None = None,
    calibration: Sequence[dict] | None = None,
    patch: dict | None = None,
    dt_patch: Mapping | None = None,
    seeds: Sequence[int] = (0, 1),
    slice_tasks: Sequence[dict] | None = None,
    niah_ctx: int = 512,
    n_loops: int | None = None,
) -> dict:
    """The strict gate battery; every active gate must pass for a pass verdict.

    - paired seeds: the LoRA edit beats its norm-matched orthogonal placebo
      on the same eval slice at every seed (Concept Country control);
    - closed slice: the edit does not regress the Closed 5k+ slice;
    - NIAH recall: the edit does not regress the 4-key needle fixture;
    - dt monotonicity: the sweep's chosen offset passes the monotonic gate.
    """
    if patch is None and dt_patch is None:
        raise Refused("run_gates needs something to gate: pass a LoRA patch "
                      "and/or a dt patch")
    if directions is None:
        calibration = calibration if calibration is not None else (slice_tasks or [])
        if not calibration:
            raise Refused("no directions and no calibration fixtures: pass "
                          "directions= or calibration=")
        directions = directions_from_tasks(model, calibration)

    work = copy.deepcopy(model)
    touched = []
    if patch is not None:
        touched += apply_lora_patch(work, patch)
    if dt_patch is not None:
        touched += apply_dt_patch(work, dt_patch)

    slice_tasks = slice_tasks if slice_tasks is not None else build_closed_slice(n_tasks=12)
    base_slice = score_closed_slice(lt2_policy(model, n_loops), slice_tasks)
    edit_slice = score_closed_slice(lt2_policy(work, n_loops), slice_tasks)
    base_niah = score_niah_recall(model, ctx_len=niah_ctx, n_loops=n_loops)
    edit_niah = score_niah_recall(work, ctx_len=niah_ctx, n_loops=n_loops)

    def effect(seed: int) -> dict:
        """Edit vs placebo on the SAME slice tasks at this seed. The placebo
        patch is the norm-matched orthogonal direction's own first-order
        patch, applied to its own copy of the base model."""
        placebo_patch = build_lora_patch(model, placebo_directions(directions, seed),
                                         scale=patch["scale"] if patch else 1.0,
                                         targets=_patch_targets(patch) if patch else None
                                         or DEFAULT_TARGETS)
        placebo_model = copy.deepcopy(model)
        apply_lora_patch(placebo_model, placebo_patch)
        placebo = score_closed_slice(lt2_policy(placebo_model, n_loops), slice_tasks)
        return {"edit": edit_slice["solve_rate"], "placebo": placebo["solve_rate"]}

    paired = paired_seed_gate(effect, seeds=seeds) if patch is not None else None
    slice_gate = edit_slice["solve_rate"] >= base_slice["solve_rate"]
    niah_gate = edit_niah["recall"] >= base_niah["recall"]
    sweep_gate = bool(dt_patch["monotonic_gate"]["pass"]) if dt_patch is not None else None
    checks = [True if paired is None else paired["pass"], slice_gate, niah_gate,
              True if sweep_gate is None else sweep_gate]
    return {
        "schema": "wsp-gate-report/1",
        "touched": sorted(set(touched)),
        "directions_digest": directions.digest(),
        "gates": {
            "paired_seed_placebo": paired,
            "closed_slice_nonregression": {"base": base_slice["solve_rate"],
                                           "edit": edit_slice["solve_rate"],
                                           "pass": slice_gate},
            "niah_recall_nonregression": {"base": base_niah["recall"],
                                          "edit": edit_niah["recall"],
                                          "pass": niah_gate},
            "dt_monotonic": {"pass": sweep_gate},
        },
        "verdict": "pass" if all(checks) else "fail",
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
    gates = sub.add_parser("gates", help="run the strict gate battery on a tiny LT2")
    gates.add_argument("--out", type=Path, default=Path("receipts/wsp-gates.json"))
    gates.add_argument("--n-loops", type=int, default=4)
    gates.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    gates.add_argument("--slice-tasks", type=int, default=12)
    gates.add_argument("--niah-ctx", type=int, default=512)

    args = parser.parse_args(argv)
    if args.cmd == "definitions":
        print(__doc__)
        return 0
    if args.cmd == "gates":
        import lt2

        torch.manual_seed(0)
        model = lt2.LoopedTransformerHybrid(vocab_size=320, d_model=32, n_heads=4,
                                            n_loops=args.n_loops, max_len=6144)
        tasks = build_closed_slice(args.slice_tasks, seed=7)
        dirs = directions_from_tasks(model, tasks)
        patch = build_lora_patch(model, dirs)
        report = run_gates(model, directions=dirs, patch=patch, seeds=args.seeds,
                           slice_tasks=tasks, niah_ctx=args.niah_ctx,
                           n_loops=args.n_loops)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, default=str) + "\n")
        print(json.dumps({"verdict": report["verdict"], "out": str(args.out)}))
        return 0 if report["verdict"] == "pass" else 44
    parser.error(f"unknown command {args.cmd!r}")


if __name__ == "__main__":
    sys.exit(main())
