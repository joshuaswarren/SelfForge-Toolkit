#!/usr/bin/env python3
"""Clean RCO 2-bit/3-bit GGUF quantization recipe (workbook #124, arXiv:2605.00649).

quantize_gsq_rco.py transplants ISTA-DASLab's published allocation from a
donor build; this computes a fresh allocation on OUR merged model instead:
every quantizable matrix tensor gets one GGUF type from a 2-bit/3-bit menu,
chosen by the RCO exact-budget knapsack (scripts/rco.py) so the total comes
out at a requested average bits-per-weight to the bit.

Costs are exact sixteenth-bits per weight (GGUF block type sizes), so the
knapsack's integer budget is honest arithmetic, not rounded decimals.

    rco_recipe.py plan --manifest tensors.json --bpw 2.75 \\
        --plan-json gen9-q3-plan.json --tensor-type-file tensor-types.txt
    rco_recipe.py plan --gguf merged-bf16.gguf --gguf-py /path/to/gguf-py \\
        --bpw 3.50 --plan-json gen9-q3k.json --tensor-type-file tt.txt

--manifest accepts {"name": numel}, [{"name", "numel", "shape"}, ...], or
{"tensors": [...]}.  --scores (optional) gives measured per-type scores
{"tensor": {"IQ3_S": 12.0, ...}} — RCO maximizes them under the budget;
a tensor missing entries falls back to the name-based sensitivity prior.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loop_quant import FLOOR_TYPE, FLOOR_UNITS, LoopLayout, protection  # noqa: E402

SCHEMA = "selfforge-rco-recipe/1"

# GGUF destination types and their exact cost in sixteenth-bits per weight
# (llama.cpp type_size * 128 / block_size). The menu keeps unique costs —
# the knapsack keys on cost, so two types at one cost is unreachable code.
TIER_2 = {"IQ2_XXS": 33, "IQ2_XS": 37, "IQ2_S": 41, "Q2_K": 42}
# Real 3-bit block types only: IQ3_S shares Q3_K's 55 sixteenth-bits and the
# menu keeps unique costs — Q3_K wins the slot since a static IQ3_S (no
# imatrix) measures worse than Q3_K.
TIER_3 = {"IQ3_XXS": 49, "Q3_K": 55}
MENUS = {2: TIER_2, 3: TIER_3, 0: {**TIER_2, **TIER_3}}   # 0 = both tiers

BLOCK = 256
# llama.cpp refuses these destination types without an imatrix
# (tensor_requires_imatrix in src/llama-quant.cpp).
IMATRIX_TYPES = {"IQ3_XXS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_M", "IQ1_S"}
# Kept in source precision by convention: 1-D tensors, embeddings, the
# output head — llama-quantize's own defaults never sub-K-quant them either.
PINNED_NAMES = {"token_embd.weight", "per_layer_token_embd.weight", "output.weight"}

# Ordered sensitivity prior for the no-measurement case: the first pattern
# that matches wins. Scores are a prior — RCO spends the budget where the
# multiplier is largest.
SENSITIVITY = [
    (re.compile(r"(embd|lm_head|output)"), 4.0),
    (re.compile(r"norm"), 3.0),
    (re.compile(r"(attn|self_attn|in_proj|out_proj|conv1d|ssm)"), 2.0),
    (re.compile(r"(ffn|mlp|gate|up|down)"), 1.5),
    (re.compile(r"(exp|expert|shared_expert)"), 1.0),
]
DEFAULT_SENSITIVITY = 1.5


def sensitivity(name: str) -> float:
    """Name-based sensitivity: the budget spends on the patterns that hurt
    most when clipped — embeddings/output first, routed experts last."""
    for pattern, weight in SENSITIVITY:
        if pattern.search(name):
            return weight
    return DEFAULT_SENSITIVITY


def quantizable(name: str, shape: list[int] | None, numel: int) -> bool:
    """A K-quant block needs a whole number of 256-element blocks and the
    tensor must not be a pinned name. 1-D tensors (norms, biases) stay in
    source precision — they are not matrix weights. llama-quantize never
    quantizes conv1d weights, whatever type a plan gives them."""
    if name in PINNED_NAMES or "conv1d" in name:
        return False
    if shape is not None and len(shape) < 2:
        return False
    return numel > 0 and numel % BLOCK == 0


def load_manifest(path: Path) -> list[dict]:
    """[{"name": ..., "numel": N, "shape": [...]?}, ...] in file order."""
    data = json.loads(path.read_text())
    items = data.get("tensors", data) if isinstance(data, dict) else data
    if isinstance(items, dict):
        items = [{"name": n, "numel": v} for n, v in items.items()]
    if not isinstance(items, list) or not items:
        raise ValueError("the manifest must name at least one tensor")
    out = []
    for i, t in enumerate(items):
        if not isinstance(t, dict) or type(t.get("name")) is not str:
            raise ValueError(f"tensor {i} needs a string name")
        numel = t.get("numel")
        shape = t.get("shape")
        if shape is not None:
            if not (isinstance(shape, list) and all(type(d) is int and d > 0 for d in shape)):
                raise ValueError(f"{t['name']}: shape must be positive integers")
            numel = numel if numel is not None else math.prod(shape)
        if type(numel) is not int or numel <= 0:
            raise ValueError(f"{t['name']}: numel must be a positive integer")
        out.append({"name": t["name"], "numel": numel, "shape": shape})
    if len({t["name"] for t in out}) != len(out):
        raise ValueError("duplicate tensor names in the manifest")
    return out


def manifest_from_gguf(gguf_path: Path, gguf_py: str | None) -> list[dict]:
    from quantize_gsq_rco import import_gguf, read_tensors
    gguf = import_gguf(gguf_py)
    tensors = read_tensors(gguf, gguf_path)
    return [{"name": n, "numel": info.n_elements, "shape": list(info.shape)}
            for n, (info, _) in tensors.items()]


def budget_units(tensors: list[dict], bpw: float, reserved: Sequence[dict] = ()) -> int:
    """Sixteenth-bit budget snapped onto the lattice the sizes can reach —
    every cost is size * bits16 and every quantizable size is a multiple of
    BLOCK, so a budget not divisible by gcd(sizes) is unreachable.

    ``reserved`` tensors are already fixed at the loop floor: they count
    towards ``bpw``, and what they cost is taken off the budget."""
    q = [t["numel"] for t in tensors]
    held = sum(t["numel"] for t in reserved)
    total = sum(q)
    raw = bpw * 16 * (total + held) - held * FLOOR_UNITS
    g = math.gcd(*q)
    budget = int(round(raw / g)) * g
    if reserved and budget <= 0:
        raise ValueError(f"{len(reserved)} loop tensors at {FLOOR_TYPE} alone exceed bpw {bpw}")
    if budget <= 0 or abs(budget - raw) > g:
        raise ValueError(f"bpw {bpw} snaps to an unreachable budget")
    return budget


def make_plan(tensors: list[dict], bpw: float, tier: int = 0,
              scores: dict | None = None, layout: LoopLayout | None = None) -> dict:
    """RCO assignment over the 2-bit/3-bit menu at an exact bpw budget.
    Returns the recipe dict; raises ValueError on infeasible budgets.

    With ``layout`` (a looped model) the tensors ``loop_quant.protection``
    names are fixed at the 8-bit floor first and the rest pay for it, so the
    file stays the same size."""
    menu = MENUS[tier]
    types = sorted(menu, key=menu.get)
    bits = [menu[t] for t in types]
    rows = [t for t in tensors if quantizable(t["name"], t["shape"], t["numel"])]
    row_ids = {id(t) for t in rows}
    pinned = {t["name"]: "F16" for t in tensors if id(t) not in row_ids}
    if not rows:
        raise ValueError("the manifest has no quantizable tensors")
    roles = {t["name"]: protection(t["name"], layout) for t in rows} if layout else {}
    reserved = [t for t in rows if roles.get(t["name"])]
    if layout and not reserved:
        raise ValueError("no loop tensors matched; check the layout and the tensor names")
    rows = [t for t in rows if not roles.get(t["name"])]
    if not rows:
        raise ValueError("every quantizable tensor is protected; nothing is left to plan")
    budget = budget_units(rows, bpw, reserved)
    q_elems = sum(t["numel"] for t in rows)
    lo, hi = min(bits) * q_elems, max(bits) * q_elems
    if not lo < budget < hi:
        held = sum(t["numel"] for t in reserved)
        reach = [(units + held * FLOOR_UNITS) / 16 / (q_elems + held) for units in (lo, hi)]
        fixed = f" with {len(reserved)} loop tensors at {FLOOR_TYPE}" if reserved else ""
        raise ValueError(f"bpw {bpw} is outside the menu's reach{fixed} "
                         f"({reach[0]:.4f}–{reach[1]:.4f} bpw)")

    import torch
    from rco import RCO
    rco = RCO([t["numel"] for t in rows], bits, budget)
    score_rows = []
    for t in rows:
        s = sensitivity(t["name"])
        measured = (scores or {}).get(t["name"], {})
        score_rows.append([measured.get(typ, s * b) for typ, b in zip(types, bits)])
    with torch.no_grad():
        rco.logits.copy_(torch.tensor(score_rows, dtype=torch.float64))
    costs = rco.assignment()
    assignment = {t["name"]: types[bits.index(c)] for t, c in zip(rows, costs)}
    spent = sum(t["numel"] * menu[assignment[t["name"]]] for t in rows)
    if spent != budget:  # the knapsack contract — louder than a silent slip
        raise ArithmeticError(f"RCO spent {spent}, budget was {budget}")
    for t in reserved:
        assignment[t["name"]] = FLOOR_TYPE
        spent += t["numel"] * FLOOR_UNITS
        q_elems += t["numel"]

    counts: dict[str, int] = {}
    for typ in assignment.values():
        counts[typ] = counts.get(typ, 0) + 1
    return {
        "schema": SCHEMA,
        "arxiv": "2605.00649",
        "bpw_target": bpw,
        "bpw_actual": round(spent / 16 / q_elems, 4),
        "quantizable_elements": q_elems,
        "quantizable_tensors": len(rows) + len(reserved),
        "counts": dict(sorted(counts.items())),
        "assignment": assignment,
        "pinned": pinned,
        "imatrix_required": sorted({t["name"] for t in rows
                                    if assignment[t["name"]] in IMATRIX_TYPES
                                    and t["name"] not in PINNED_NAMES}),
        "estimated_tensor_bytes": spent // 128,
        **({"loop_protected": {t["name"]: roles[t["name"]] for t in reserved}} if layout else {}),
    }


def tensor_type_lines(plan: dict) -> list[str]:
    """llama-quantize --tensor-type-file lines: regex=type, one per tensor.
    Same format as quantize_gsq_rco.tensor_type_lines."""
    merged = {**plan["assignment"], **plan["pinned"]}
    return [f"^{re.escape(name)}$={typ.lower()}"
            for name, typ in sorted(merged.items())]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="compute the RCO allocation and emit the recipe")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=Path)
    src.add_argument("--gguf", type=Path)
    p.add_argument("--gguf-py", help="path to llama.cpp's gguf-py (with --gguf)")
    p.add_argument("--bpw", type=float, required=True,
                   help="average bits-per-weight over quantizable matrix weights")
    p.add_argument("--tier", type=int, choices=[2, 3], default=0,
                   help="restrict the menu to one bit tier (default: both)")
    p.add_argument("--scores", type=Path,
                   help="optional measured per-type scores JSON")
    p.add_argument("--loop-config", type=Path,
                   help="a looped model's config.json: keep its loop-critical tensors at "
                        f"{FLOOR_TYPE} within the same --bpw")
    p.add_argument("--plan-json", type=Path)
    p.add_argument("--tensor-type-file", type=Path)
    args = ap.parse_args(argv)

    tensors = (manifest_from_gguf(args.gguf, args.gguf_py) if args.gguf
               else load_manifest(args.manifest))
    scores = json.loads(args.scores.read_text()) if args.scores else None
    layout = (LoopLayout.from_config(json.loads(args.loop_config.read_text()))
              if args.loop_config else None)
    plan = make_plan(tensors, args.bpw, tier=args.tier, scores=scores, layout=layout)
    text = json.dumps(plan, indent=2)
    if args.plan_json:
        args.plan_json.write_text(text + "\n")
    if args.tensor_type_file:
        args.tensor_type_file.write_text(
            "\n".join(tensor_type_lines(plan)) + "\n")
    print(text if not args.plan_json else
          f"{args.plan_json}: {plan['quantizable_tensors']} tensors, "
          f"bpw {plan['bpw_actual']}, {len(plan['imatrix_required'])} imatrix tensor(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
