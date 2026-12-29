#!/usr/bin/env python3
"""Virtual-grafting mixed-bit sensitivity + 3-axis budget validation
(workbook #207, clean-room — zero AGPL-3.0 code copied).

The technique, written from scratch in pure torch:

  estimate  for each quantizable tensor, simulate an affine
    round-to-nearest quantize->dequantize pass per candidate bit width
    (a "virtual graft": the source weights never mutate, nothing is
    rebuilt or repacked), and score the reconstruction error. Weight-
    only mode uses relative Frobenius error; given calibration
    activations the error is measured on the layer OUTPUT (x@W' vs
    x@W), which is what actually costs quality. Emits a report plus a
    scores JSON in exactly the shape rco_recipe.py --scores consumes.

  validate  check a type assignment (e.g. an rco_recipe plan) against a
    3-axis budget — trunk (blk.* matrices), mtp (draft/next-token head
    tensors), aux (embeddings, norms, 1-D pinned tensors) — per-axis
    bpw floors/ceilings, an aux source-precision policy, plan holes,
    and the total quantizable budget. Exit 1 with a violations receipt
    on any breach.

    graft_sensitivity.py estimate --manifest tensors.json \\
        --weights merged-bf16.pt --bits 2,3 --scores-out scores.json
    graft_sensitivity.py validate --manifest tensors.json \\
        --plan gen9-plan.json --bpw 3.50 --axes axes.json

--weights accepts a torch.save() dict (.pt), a .safetensors file, or a
directory of .safetensors files. Tensors missing from the weights are
reported as unmeasured, never silently scored.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rco_recipe as rco  # noqa: E402  (manifest loading, PINNED_NAMES, MENUS)

SCHEMA = "selfforge-graft-sensitivity/1"

# Exact sixteenth-bits-per-weight costs (llama.cpp type_size*128/block_size)
# for the types a budget validator can meet — the rco_recipe menu plus the
# common K/legacy types and source-precision sentinels.
TYPE_COSTS16 = {
    "IQ2_XXS": 33, "IQ2_XS": 37, "IQ2_S": 41, "Q2_K": 42,
    "IQ3_XXS": 49, "IQ3_S": 55, "Q3_K": 55,
    "IQ4_XS": 68, "Q4_0": 72, "Q4_K": 72,
    "Q5_0": 86, "Q5_K": 88, "Q6_K": 105, "Q8_0": 136,
    "F16": 256, "BF16": 256, "F32": 512,
}
SOURCE_TYPES = {"F16", "BF16", "F32"}

# GGUF menu types whose quality a simulated bit width stands in for.
TIER_TYPES = {2: sorted(rco.TIER_2), 3: sorted(rco.TIER_3),
              4: ["IQ4_XS", "Q4_0", "Q4_K"]}

# MTP/draft head naming — matches gen_ad_tensor_types.py's mtp pattern
# convention plus the Qwen-style nextn head spelling.
DEFAULT_MTP_PATTERNS = ("mtp", "draft", "nextn", "eagle", "dflash")


# ---------------------------------------------------------------------------
# Virtual graft (pure torch simulated quantization)
# ---------------------------------------------------------------------------

def graft_rtn(w, bits: int, group: int = 128):
    """Simulated asymmetric affine RTN -> dequant at `bits`.

    Pure function over the last dimension: reshaped to [..., groups, g]
    when `group` divides the last dim, else one group per row. The input
    is never mutated — that is the "virtual" in virtual grafting.
    """
    import torch

    w = w.float()
    if w.ndim < 2:
        return w.clone()
    n_in = w.shape[-1]
    g = group if group > 0 and n_in % group == 0 else n_in
    flat = w.reshape(-1, n_in // g, g)
    lo = flat.amin(-1, keepdim=True)
    hi = flat.amax(-1, keepdim=True)
    qmax = float(2 ** bits - 1)
    scale = ((hi - lo) / qmax).clamp_min(1e-12)
    q = torch.round((flat - lo) / scale).clamp(0, qmax)
    return (q * scale + lo).reshape(w.shape)


def rel_error(wq, w) -> float:
    """||wq - w||_F / ||w||_F."""
    num = (wq - w).norm().item()
    den = max(w.norm().item(), 1e-12)
    return num / den


def output_error(x, wq, w) -> float:
    """||x @ (wq-w).T|| / ||x @ w.T|| — the activation-weighted error a
    layer output actually sees."""
    import torch.nn.functional as F

    num = F.linear(x.float(), (wq - w)).norm().item()
    den = max(F.linear(x.float(), w).norm().item(), 1e-12)
    return num / den


_TILE_ELEMENTS = 64 << 10  # 256 KiB of FP32 residual scratch touched per tile


def _measure_cpu_tiles(w, bits_list, group, acts):
    """Reuse the affine ranges, projection norm and one FP32 residual buffer."""
    import torch
    import torch.nn.functional as F

    w = w.detach()
    width = w.shape[-1]
    g = group if group > 0 and width % group == 0 else width
    flat = w.float().reshape(-1, g)
    lo = flat.amin(-1, keepdim=True)
    span = flat.amax(-1, keepdim=True).sub_(lo)
    workspace = torch.empty_like(flat)
    rows = max(1, _TILE_ELEMENTS // g)
    x = acts.detach().float() if acts is not None else None
    den = max((F.linear(x, w) if x is not None else w).norm().item(), 1e-12)
    out = {}
    for bits in bits_list:
        qmax = float(2 ** bits - 1)
        scale = (span / qmax).clamp_min_(1e-12)
        for start in range(0, flat.shape[0], rows):
            block = slice(start, start + rows)
            tile, source = workspace[block], flat[block]
            # Keep every FP32 operation and its rounding boundary. The
            # small tile lets the intermediate values stay in cache.
            torch.sub(source, lo[block], out=tile)
            tile.div_(scale[block]).round_().clamp_(0, qmax)
            tile.mul_(scale[block]).add_(lo[block]).sub_(source)
        delta = workspace.reshape(w.shape)
        # Keep the original BLAS shape and norm reduction order; summing
        # partial norms would change the raw sensitivities.
        out[bits] = (F.linear(x, delta) if x is not None else delta).norm().item() / den
    return out


def measure_tensor(w, bits_list, group: int = 128, acts=None) -> dict:
    """{bits: rel_err} for one weight tensor under each candidate graft."""
    import torch

    bits_list = tuple(bits_list)
    if not bits_list:
        return {}
    if (w.device.type == "cpu" and w.ndim >= 2 and w.numel() >= _TILE_ELEMENTS
            and w.is_contiguous() and w.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and (acts is None or (w.ndim == 2 and w.dtype == torch.float32 and acts.device == w.device))):
        return _measure_cpu_tiles(w, bits_list, group, acts)

    out = {}
    for b in bits_list:
        wq = graft_rtn(w, b, group)
        out[b] = output_error(acts, wq, w) if acts is not None \
            else rel_error(wq, w)
    return out


# ---------------------------------------------------------------------------
# Axis classification (trunk / mtp / aux)
# ---------------------------------------------------------------------------

def axis_of(name: str, shape: list | None = None, trunk_layers: int = 0,
            mtp_patterns=DEFAULT_MTP_PATTERNS) -> str:
    """trunk | mtp | aux. Aux is the source-precision axis: pinned names
    (embeddings, output head) and 1-D tensors (norms, biases). MTP is any
    block above the trunk layer count or a draft-head name pattern."""
    lname = name.lower()
    if name in rco.PINNED_NAMES or (shape is not None and len(shape) < 2):
        return "aux"
    blk = re.match(r"blk\.(\d+)\.", lname)
    if blk and trunk_layers and int(blk.group(1)) >= trunk_layers:
        return "mtp"
    if any(p in lname for p in mtp_patterns):
        return "mtp"
    return "trunk"


# ---------------------------------------------------------------------------
# estimate
# ---------------------------------------------------------------------------

def load_weights(path: Path) -> dict:
    """name -> tensor from a .pt dict, a .safetensors file, or a dir of
    .safetensors files."""
    import torch

    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    out = {}
    for f in files:
        if f.suffix == ".safetensors":
            from safetensors.torch import load_file
            out.update(load_file(str(f)))
        else:
            out.update(torch.load(f, map_location="cpu", weights_only=True))
    return out


def estimate(tensors: list[dict], weights: dict, bits: list[int],
             group: int = 128, trunk_layers: int = 0,
             activations: dict | None = None) -> dict:
    """Per-tensor graft errors. Missing weights are reported, not faked."""
    rows = [t for t in tensors
            if rco.quantizable(t["name"], t["shape"], t["numel"])]
    measured, missing = {}, []
    for t in rows:
        w = weights.get(t["name"])
        if w is None:
            missing.append(t["name"])
            continue
        acts = (activations or {}).get(t["name"])
        measured[t["name"]] = {
            "axis": axis_of(t["name"], t["shape"], trunk_layers),
            "errors": {str(b): round(e, 6)
                       for b, e in measure_tensor(w, bits, group, acts).items()},
        }
    return {"schema": SCHEMA, "bits": bits, "group": group,
            "activation_weighted": activations is not None,
            "measured": measured, "missing_weights": sorted(missing)}


def scores_for_rco(report: dict) -> dict:
    """{tensor: {gguf_type: score}} for rco_recipe --scores. RCO maximizes
    the sum; a graft's score is -log10(relative error), per-tier constant
    because the simulation does not distinguish types inside a tier."""
    scores = {}
    for name, row in report["measured"].items():
        per_type = {}
        for bits, types in TIER_TYPES.items():
            err = row["errors"].get(str(bits))
            if err is None:
                continue
            s = -math.log10(max(err, 1e-12))
            for typ in types:
                per_type[typ] = round(s, 6)
        if per_type:
            scores[name] = per_type
    return scores


# ---------------------------------------------------------------------------
# validate (3-axis budget)
# ---------------------------------------------------------------------------

def validate_budget(tensors: list[dict], assignment: dict, budget_bpw: float,
                    axes: dict, trunk_layers: int = 0) -> dict:
    """Validate {name: gguf_type} against per-axis + total bpw budgets.

    axes: {"trunk": {"min_bpw": .., "max_bpw": ..},
           "mtp": {"min_bpw": .., "max_bpw": .., "patterns": [...]},
           "aux": {"policy": "source" | "any"},
           "type_costs": {TYPE: sixteenth-bits} (optional overrides)}
    Returns {"pass": bool, "violations": [...], "axes": {axis: stats}}.
    """
    patterns = tuple(axes.get("mtp", {}).get("patterns",
                                           DEFAULT_MTP_PATTERNS))
    costs = {**TYPE_COSTS16, **axes.get("type_costs", {})}
    aux_policy = axes.get("aux", {}).get("policy", "source")

    by_name = {t["name"]: t for t in tensors}
    violations: list[str] = []
    for name in assignment:
        if name not in by_name:
            violations.append(f"{name}: not in the manifest")
    for t in tensors:
        if rco.quantizable(t["name"], t["shape"], t["numel"]) \
                and t["name"] not in assignment:
            violations.append(f"{t['name']}: quantizable but unassigned "
                              f"(plan hole)")

    stats = {a: {"bits16": 0, "numel": 0, "tensors": 0}
             for a in ("trunk", "mtp", "aux")}
    for t in tensors:
        axis = axis_of(t["name"], t["shape"], trunk_layers, patterns)
        typ = assignment.get(t["name"])
        if typ is None:
            typ = "F16" if axis == "aux" else None
            if typ is None:
                continue  # non-quantizable, non-aux float: untouched anyway
        cost = costs.get(typ)
        if cost is None:
            violations.append(f"{t['name']}: unknown type {typ!r} "
                              f"(no sixteenth-bit cost on record)")
            continue
        if axis == "aux" and aux_policy == "source" \
                and typ not in SOURCE_TYPES:
            violations.append(f"{t['name']}: aux axis must stay source "
                              f"precision, got {typ}")
        stats[axis]["bits16"] += t["numel"] * cost
        stats[axis]["numel"] += t["numel"]
        stats[axis]["tensors"] += 1

    out_axes = {}
    for axis, s in stats.items():
        if not s["numel"]:
            out_axes[axis] = {"tensors": 0}
            continue
        bpw = s["bits16"] / 16 / s["numel"]
        out_axes[axis] = {"tensors": s["tensors"],
                          "numel": s["numel"], "bpw": round(bpw, 4)}
        lo = axes.get(axis, {}).get("min_bpw")
        hi = axes.get(axis, {}).get("max_bpw")
        if lo is not None and bpw < lo:
            violations.append(f"{axis}: bpw {bpw:.4f} below floor {lo}")
        if hi is not None and bpw > hi:
            violations.append(f"{axis}: bpw {bpw:.4f} over ceiling {hi}")

    q = [t for t in tensors
         if rco.quantizable(t["name"], t["shape"], t["numel"])]
    q_numel = sum(t["numel"] for t in q)
    q_bits = sum(t["numel"] * costs[assignment[t["name"]]]
                 for t in q if t["name"] in assignment
                 and assignment[t["name"]] in costs)
    q_bpw = q_bits / 16 / q_numel if q_numel else 0.0
    if q_bpw > budget_bpw:
        violations.append(f"total: quantizable bpw {q_bpw:.4f} over "
                          f"budget {budget_bpw}")

    return {"schema": SCHEMA, "pass": not violations,
            "violations": violations, "axes": out_axes,
            "quantizable_bpw": round(q_bpw, 4),
            "budget_bpw": budget_bpw}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("estimate", help="virtual-graft sensitivity estimate")
    e.add_argument("--manifest", type=Path, required=True)
    e.add_argument("--weights", type=Path, required=True,
                   help=".pt dict, .safetensors file, or dir of them")
    e.add_argument("--activations", type=Path, default=None,
                   help="optional .pt {name: [tokens,in] calibration acts}")
    e.add_argument("--bits", default="2,3",
                   help="candidate bit widths to graft (default 2,3)")
    e.add_argument("--group", type=int, default=128,
                   help="affine group width (0 = one group per row)")
    e.add_argument("--trunk-layers", type=int, default=0,
                   help="blk.N with N >= this count is the MTP axis")
    e.add_argument("--scores-out", type=Path,
                   help="write rco_recipe --scores JSON here")
    e.add_argument("--report", type=Path)

    v = sub.add_parser("validate", help="3-axis budget validation")
    v.add_argument("--manifest", type=Path, required=True)
    v.add_argument("--plan", type=Path, required=True,
                   help="rco_recipe plan JSON (assignment + pinned)")
    v.add_argument("--bpw", type=float, required=True,
                   help="total bpw cap over quantizable elements")
    v.add_argument("--axes", type=Path,
                   help="axis budget JSON (trunk/mtp/aux constraints)")
    v.add_argument("--trunk-layers", type=int, default=0)
    v.add_argument("--receipt", type=Path)

    a = ap.parse_args(argv)

    tensors = rco.load_manifest(a.manifest)
    if a.cmd == "estimate":
        bits = sorted({int(b) for b in a.bits.split(",") if b.strip()})
        if not bits or min(bits) < 1 or max(bits) > 16:
            ap.error("--bits must be widths in [1, 16]")
        weights = load_weights(a.weights)
        acts = None
        if a.activations:
            import torch
            acts = torch.load(a.activations, map_location="cpu",
                              weights_only=True)
        report = estimate(tensors, weights, bits, a.group,
                          a.trunk_layers, acts)
        if a.scores_out:
            scores = scores_for_rco(report)
            a.scores_out.write_text(json.dumps(scores, indent=1) + "\n")
            report["scores_out"] = str(a.scores_out)
        if a.report:
            a.report.write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps({"measured": len(report["measured"]),
                          "missing": len(report["missing_weights"]),
                          "bits": bits}, indent=1))
        return 0

    plan = json.loads(a.plan.read_text())
    assignment = {**plan.get("pinned", {}), **plan.get("assignment", {})}
    axes = json.loads(a.axes.read_text()) if a.axes else {}
    verdict = validate_budget(tensors, assignment, a.bpw, axes,
                              a.trunk_layers)
    print(json.dumps(verdict, indent=1))
    if a.receipt:
        a.receipt.write_text(json.dumps(verdict, indent=1) + "\n")
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
