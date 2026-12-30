#!/usr/bin/env python3
"""Module-wise MoE soup diagnostics for Gen-8 post-training (#15594).

``adapter_soup_lab.py`` merges SFT/RL adapters with SLERP, TIES, DARE,
Breadcrumbs, layer-typed alphas, curvature-DWM and SWUDI — but its receipts
report only *global* merge statistics (mean sign agreement, active fraction).
This script answers the question those globals hide: **which transformer
layers and module types is the RL delta actually moving, and do SFT and RL
agree there?**

For every shared floating-point tensor in an SFT adapter and an RL adapter
dir it computes, per module group (``full_attn_q/k/v/o``, ``linear_attn``,
``moe_router``, ``moe_expert``, ``moe_shared_expert``, ``mlp``,
``embed_head``, ``other`` — plus optional per-layer-index rows):

* ``delta_fro`` / ``delta_share`` — ||RL - SFT||_F and its share of the total
  merge delta, i.e. where the soup actually changes weights.
* ``cosine`` — cosine similarity between the SFT and RL tensors; ~1 means the
  RL update amplifies SFT, ~0/-1 means it fights it.
* ``sign_agree_rate`` — fraction of union-nonzero elements where
  ``sign(SFT) == sign(RL)`` (both nonzero).
* ``trim_mass_retention`` — fraction of the RL delta's L1 mass surviving a
  top-``density`` TIES magnitude trim; low values mean the delta is diffuse
  noise TIES will mostly discard.
* ``zero_frac_*`` — sparsity of each side.

Diagnostics only — nothing is merged or written back to the adapters.

Usage:
    python3 scripts/soup_module_diagnostics.py \
        --sft /path/to/gen7_sft/adapter --rl /path/to/rl-a \
        --extra-rl /path/to/rl-b --out-json diag.json --out-md diag.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_soup_lab import (  # noqa: E402
    classify_tensor_key,
    extract_layer_index,
    load_adapter_dir,
)

SCHEMA = "selfforge-soup-module-diagnostics/1"


def _classify_module(key: str) -> str:
    """Layer type with MoE shared/routed expert granularity added."""
    low = key.lower()
    if "shared_expert" in low:
        return "moe_shared_expert"
    if "experts." in low or ".experts" in low:
        return "moe_routed_expert"
    return classify_tensor_key(key)


def _load_state_dict(source: Path) -> dict[str, torch.Tensor]:
    """Load an adapter dir (adapter_model.safetensors) or a .safetensors file."""
    if source.is_dir():
        sd, _cfg = load_adapter_dir(source)
        return dict(sd)
    if source.suffix == ".safetensors":
        from safetensors.torch import load_file

        return dict(load_file(str(source)))
    raise FileNotFoundError(
        f"expected an adapter directory or .safetensors file: {source}"
    )


def _tensor_pair_stats(
    a: torch.Tensor, b: torch.Tensor, density: float
) -> dict[str, Any] | None:
    """Per-tensor comparison stats in float64; None for non-float tensors."""
    if not (a.is_floating_point() and b.is_floating_point()):
        return None
    a64 = a.detach().to(torch.float64).reshape(-1)
    b64 = b.detach().to(torch.float64).reshape(-1)
    if a64.numel() != b64.numel():
        return None
    d = b64 - a64
    numel = float(a64.numel())
    if numel == 0:
        return None

    na = float(a64.norm())
    nb = float(b64.norm())
    nd = float(d.norm())
    dot = float(torch.dot(a64, b64))
    total_l1 = float(d.abs().sum())
    if not all(math.isfinite(v) for v in (na, nb, nd, dot, total_l1)):
        # NaN/inf adapter weights must not flow into confident-wrong stats:
        # the norm guard below would report cosine 0.0 ("fights the SFT"),
        # sign agreement 0.0, TIES retention 1.0 ("perfect retention") and
        # an NaN l1/delta_fro row. Exclude the tensor instead and let the
        # caller count it as nonfinite_tensors in the report.
        return {"nonfinite": True, "numel": numel}
    cosine = dot / (na * nb) if na > 0 and nb > 0 else 0.0

    a_nz = a64 != 0
    b_nz = b64 != 0
    union_nz = a_nz | b_nz
    union_count = float(union_nz.sum())
    both = a_nz & b_nz
    both_count = float(both.sum())
    sign_agree = (
        float(((torch.sign(a64) == torch.sign(b64)) & both).sum()) / both_count
        if both_count > 0
        else None
    )
    exact_match = (
        float(((a64 == b64) & union_nz).sum()) / union_count
        if union_count > 0
        else None
    )
    zero_union_frac = 1.0 - union_count / numel

    if total_l1 > 0:
        k = max(1, int(math.ceil(numel * density)))
        if k < numel:
            kept = float(d.abs().topk(k).values.sum())
        else:
            kept = total_l1
        trim_retention = kept / total_l1
    else:
        trim_retention = 1.0

    return {
        "numel": numel,
        "norm_a": na,
        "norm_b": nb,
        "norm_delta": nd,
        "delta_sq": nd * nd,
        "cosine": cosine,
        "sign_agree_rate": sign_agree,
        "exact_match_rate": exact_match,
        "zero_frac_a": float((~a_nz).float().mean()),
        "zero_frac_b": float((~b_nz).float().mean()),
        "union_zero_frac": zero_union_frac,
        "trim_mass_retention": trim_retention,
        "l1_delta": total_l1,
    }


def _new_group() -> dict[str, float]:
    return {
        "tensors": 0.0,
        "numel": 0.0,
        "delta_sq": 0.0,
        "cos_num": 0.0,  # cosine weighted by min(numel, 1) -> use numel weights
        "sign_num": 0.0,
        "sign_den": 0.0,
        "exact_num": 0.0,
        "exact_den": 0.0,
        "trim_num": 0.0,
        "trim_den": 0.0,
        "zero_a_num": 0.0,
        "zero_b_num": 0.0,
        "l1_delta": 0.0,
    }


def _accumulate(group: dict[str, float], st: Mapping[str, Any]) -> None:
    n = st["numel"]
    group["tensors"] += 1
    group["numel"] += n
    group["delta_sq"] += st["delta_sq"]
    group["cos_num"] += st["cosine"] * n
    if st["sign_agree_rate"] is not None:
        group["sign_num"] += st["sign_agree_rate"] * n
        group["sign_den"] += n
    if st["exact_match_rate"] is not None:
        group["exact_num"] += st["exact_match_rate"] * n
        group["exact_den"] += n
    group["trim_num"] += st["trim_mass_retention"] * n
    group["trim_den"] += n
    group["zero_a_num"] += st["zero_frac_a"] * n
    group["zero_b_num"] += st["zero_frac_b"] * n
    group["l1_delta"] += st["l1_delta"]


def _finalize(group: Mapping[str, float], total_delta_sq: float) -> dict[str, Any]:
    n = group["numel"] or 1.0
    return {
        "tensors": int(group["tensors"]),
        "numel": int(group["numel"]),
        "delta_fro": round(math.sqrt(group["delta_sq"]), 6),
        "delta_share": (
            round(group["delta_sq"] / total_delta_sq, 6) if total_delta_sq > 0 else 0.0
        ),
        "cosine": round(group["cos_num"] / n, 4),
        "sign_agree_rate": round(group["sign_num"] / group["sign_den"], 4)
        if group["sign_den"]
        else None,
        "exact_match_rate": round(group["exact_num"] / group["exact_den"], 4)
        if group["exact_den"]
        else None,
        "trim_mass_retention": round(group["trim_num"] / group["trim_den"], 4)
        if group["trim_den"]
        else None,
        "zero_frac_sft": round(group["zero_a_num"] / n, 4),
        "zero_frac_rl": round(group["zero_b_num"] / n, 4),
        "l1_delta": round(group["l1_delta"], 6),
    }


def analyze_pair(
    sft_sd: Mapping[str, torch.Tensor],
    rl_sd: Mapping[str, torch.Tensor],
    *,
    density: float = 0.35,
    per_layer: bool = False,
) -> dict[str, Any]:
    """Compare an SFT adapter state dict against one RL adapter state dict."""
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density!r}")
    shared = sorted(k for k in sft_sd.keys() & rl_sd.keys())
    sft_only = sorted(k for k in sft_sd.keys() - rl_sd.keys())
    rl_only = sorted(k for k in rl_sd.keys() - sft_sd.keys())

    by_type: dict[str, dict[str, float]] = {}
    by_layer: dict[tuple[str, int | None], dict[str, float]] = {}
    skipped = 0
    nonfinite = 0
    total_delta_sq = 0.0

    for key in shared:
        st = _tensor_pair_stats(sft_sd[key], rl_sd[key], density)
        if st is None:
            skipped += 1
            continue
        if st.get("nonfinite"):
            nonfinite += 1
            continue
        total_delta_sq += st["delta_sq"]
        ltype = _classify_module(key)
        lidx = extract_layer_index(key)
        g = by_type.setdefault(ltype, _new_group())
        _accumulate(g, st)
        if per_layer:
            lg = by_layer.setdefault((ltype, lidx), _new_group())
            _accumulate(lg, st)

    types_out = {
        ltype: _finalize(g, total_delta_sq) for ltype, g in sorted(by_type.items())
    }
    report: dict[str, Any] = {
        "density": float(density),
        "shared_tensors": len(shared) - skipped - nonfinite,
        "skipped_tensors": skipped,
        "nonfinite_tensors": nonfinite,
        "sft_only_tensors": len(sft_only),
        "rl_only_tensors": len(rl_only),
        "total_delta_fro": round(math.sqrt(total_delta_sq), 6),
        "by_type": types_out,
    }
    if sft_only:
        report["sft_only_sample"] = sft_only[:8]
    if rl_only:
        report["rl_only_sample"] = rl_only[:8]
    if per_layer:
        report["by_layer"] = [
            {"layer_type": lt, "layer": idx, **_finalize(g, total_delta_sq)}
            for (lt, idx), g in sorted(
                by_layer.items(),
                key=lambda kv: (kv[0][1] if kv[0][1] is not None else -1, kv[0][0]),
            )
        ]
    return report


def analyze_soup(
    sft_path: Path,
    rl_paths: Sequence[Path],
    *,
    density: float = 0.35,
    per_layer: bool = False,
) -> dict[str, Any]:
    """Load adapters and run ``analyze_pair`` for each RL checkpoint."""
    sft_sd = _load_state_dict(sft_path)
    pairs = []
    for rl_path in rl_paths:
        rl_sd = _load_state_dict(rl_path)
        pairs.append(
            {
                "rl": str(rl_path),
                **analyze_pair(sft_sd, rl_sd, density=density, per_layer=per_layer),
            }
        )
    return {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sft": str(sft_path),
        "density": float(density),
        "pairs": pairs,
    }


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:,.{digits}f}"
    return f"{v:,}"


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# Soup module diagnostics — SFT vs RL delta anatomy",
        "",
        f"Generated {report.get('generated_at', '—')} by "
        f"`scripts/soup_module_diagnostics.py` (schema `{SCHEMA}`).",
        f"SFT anchor: `{report.get('sft', '—')}`; TIES density "
        f"{report.get('density', '—')}.",
        "",
    ]
    for pair in report.get("pairs") or []:
        lines += [
            f"## RL: `{pair.get('rl', '—')}`",
            "",
            f"Shared tensors: {pair.get('shared_tensors', '—')} "
            f"(skipped {pair.get('skipped_tensors', 0)}; "
            f"non-finite {pair.get('nonfinite_tensors', 0)}; "
            f"schema-only SFT {pair.get('sft_only_tensors', 0)} / "
            f"RL {pair.get('rl_only_tensors', 0)}) — "
            f"total ||Δ||_F = {_fmt(pair.get('total_delta_fro'), 3)}",
            "",
            "| Module type | tensors | params | delta share | cosine | "
            "sign agree | TIES retention | zero SFT | zero RL |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for ltype, g in (pair.get("by_type") or {}).items():
            lines.append(
                f"| {ltype} | {g['tensors']} | {_fmt(g['numel'], 0)} "
                f"| {_fmt(g['delta_share'])} | {_fmt(g['cosine'])} "
                f"| {_fmt(g['sign_agree_rate'])} "
                f"| {_fmt(g['trim_mass_retention'])} "
                f"| {_fmt(g['zero_frac_sft'])} | {_fmt(g['zero_frac_rl'])} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--sft",
        type=Path,
        required=True,
        help="Stage-1 SFT adapter directory (or .safetensors).",
    )
    ap.add_argument(
        "--rl",
        type=Path,
        required=True,
        help="First RL adapter directory (or .safetensors).",
    )
    ap.add_argument(
        "--extra-rl",
        type=Path,
        action="append",
        default=[],
        help="Additional RL adapter dirs to diagnose vs the same SFT.",
    )
    ap.add_argument(
        "--density",
        type=float,
        default=0.35,
        help="TIES trim density for mass-retention stats (default 0.35).",
    )
    ap.add_argument(
        "--per-layer",
        action="store_true",
        help="Also emit per-(layer_type, layer_index) breakdown in JSON.",
    )
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args(argv)

    rl_paths = [args.rl, *args.extra_rl]
    try:
        report = analyze_soup(
            args.sft, rl_paths, density=args.density, per_layer=args.per_layer
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    md = render_markdown(report)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
