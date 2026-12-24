#!/usr/bin/env python3
"""Diagnostics-driven, module-scoped adapter souping lever harness (Gen-8 #15594).

``adapter_soup_lab`` merges whole state dicts (optionally scoped by integer
``layer_indices``). This harness adds the missing axis: scope a merge to a set of
*module types* (``moe_routed_expert``, ``full_attn_q``, ... as classified by
``soup_module_diagnostics``) and/or an explicit layer set, so nonlinear levers
(SLERP, TIES, DARE-TIES, SWUDI/ASWUDI, Breadcrumbs, Layer-Typed) can be applied
only where the SFT-vs-RL diagnostics say the delta mass lives, while every
out-of-scope tensor keeps the SFT anchor verbatim.

Mechanics: in LoRA mode the adapters are converted to exact effective deltas
``Delta W = (alpha/r) B @ A`` (same as ``build_soup_candidate``), partitioned by
key, merged per scope, then re-factorized via truncated SVD. Because every merge
in ``adapter_soup_lab`` is elementwise/per-tensor independent, merging the
in-scope subset is mathematically identical to a module-scoped full merge.

Outputs a ``sweep_manifest.json`` (same shape as ``adapter_soup_lab
--build-grid-only``) so ``soup_grid_eval`` and ``gen_candidate_pareto`` can
consume the candidates directly.

Example:
    python3 scripts/soup_lever_harness.py \
        --sft runs/sft-adapter --rl runs/rl-adapter \
        --diagnostics runs/soup-diag.json --top-share 0.6 \
        --methods ties,dare_ties,slerp,swudi,linear \
        --out-dir runs/lever-grid
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_soup_lab import (  # noqa: E402
    StateDict,
    effective_deltas_to_lora,
    extract_layer_index,
    is_lora_state_dict,
    load_adapter_dir,
    lora_to_effective_deltas,
    merge_breadcrumbs,
    merge_dare_ties,
    merge_layer_typed,
    merge_linear,
    merge_slerp,
    merge_swudi,
    merge_ties,
    save_adapter_dir,
)
from soup_module_diagnostics import _classify_module  # noqa: E402

SCHEMA = "selfforge-soup-lever-harness/1"

DEFAULT_METHODS = ("linear", "ties", "dare_ties", "slerp", "swudi", "breadcrumbs")

# Per-method parameter defaults mirroring build_soup_candidate's spec params.
METHOD_PARAM_DEFAULTS: dict[str, dict[str, Any]] = {
    "linear": {"w_sft": 0.80},
    "ties": {"w_sft": 0.80, "density": 0.35, "scale": 1.0},
    "dare_ties": {
        "w_sft": 0.80,
        "drop_rate": 0.50,
        "density": 0.40,
        "seed": 42,
        "scale": 1.0,
    },
    "slerp": {"t": 0.20},
    "breadcrumbs": {"alpha": 0.20, "beta": 0.20, "gamma": 0.02},
    "layer_typed": {},
    "swudi": {"exp_time": 1300.0, "rank_ratio": 0.65, "scaling_factor": 1.0},
    "aswudi": {"scaling_factor": 1.0},
}


def _merge_method(
    method: str,
    params: Mapping[str, Any],
    work_sft: StateDict,
    work_rl: StateDict,
    extra_sds: Sequence[StateDict],
    *,
    lora_mode: bool,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Dispatch one merge on (already scope-filtered) effective/raw dicts."""
    p = dict(METHOD_PARAM_DEFAULTS.get(method, {}))
    p.update(params)
    all_sds = [work_sft, work_rl, *extra_sds]
    n_rl = 1 + len(extra_sds)
    w_sft = float(p.get("w_sft", 0.80))
    weights = [w_sft] + [(1.0 - w_sft) / n_rl] * n_rl

    if method == "linear":
        return merge_linear(all_sds, weights)
    if method == "ties":
        return merge_ties(
            all_sds,
            weights,
            density=float(p.get("density", 0.35)),
            base_sd=None if lora_mode else work_sft,
            scale=float(p.get("scale", 1.0 if lora_mode else 1.0 - w_sft)),
        )
    if method == "dare_ties":
        return merge_dare_ties(
            all_sds,
            weights,
            drop_rate=float(p.get("drop_rate", 0.50)),
            density=float(p.get("density", 0.40)),
            base_sd=None if lora_mode else work_sft,
            seed=int(p.get("seed", 42)),
            scale=float(p.get("scale", 1.0 if lora_mode else 1.0 - w_sft)),
        )
    if method == "slerp":
        return merge_slerp(work_sft, work_rl, t=float(p.get("t", 0.20)))
    if method == "breadcrumbs":
        return merge_breadcrumbs(
            work_sft,
            work_rl,
            alpha=float(p.get("alpha", 0.20)),
            beta=float(p.get("beta", 0.20)),
            gamma=float(p.get("gamma", 0.02)),
        )
    if method == "layer_typed":
        return merge_layer_typed(
            work_sft,
            work_rl,
            rl_weights_by_type=p.get("rl_weights_by_type"),
            layer_alpha_overrides=p.get("layer_alpha_overrides"),
            use_ties_trim=bool(p.get("use_ties_trim", False)),
            ties_density=float(p.get("ties_density", 0.50)),
        )
    if method in ("swudi", "aswudi"):
        raw_exp = p.get("exp_time")
        raw_rank = p.get("rank_ratio")
        return merge_swudi(
            all_sds,
            exp_time=None if raw_exp is None else float(raw_exp),
            rank_ratio=None if raw_rank is None else float(raw_rank),
            scaling_factor=float(p.get("scaling_factor", 1.0)),
            base_sd=None if lora_mode else work_sft,
        )
    raise ValueError(f"Unsupported lever method: {method!r}")


def _scope_predicate(
    focus_types: frozenset[str] | None,
    scope_layers: frozenset[int] | None,
) -> Any:
    """Return ``key -> bool`` for in-scope effective-delta keys."""

    def in_scope(key: str) -> bool:
        if scope_layers is not None:
            lidx = extract_layer_index(key)
            if lidx is None or lidx not in scope_layers:
                return False
        if focus_types is not None:
            return _classify_module(key) in focus_types
        return True

    return in_scope


def merge_scoped(
    method: str,
    params: Mapping[str, Any],
    work_sft: StateDict,
    work_rl: StateDict,
    extra_sds: Sequence[StateDict],
    *,
    lora_mode: bool,
    in_scope: Any,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Merge only in-scope keys; out-of-scope keys keep the SFT anchor."""
    keys = sorted(work_sft.keys())
    sub_sft = {k: work_sft[k] for k in keys if in_scope(k)}
    sub_rl = {k: work_rl[k] for k in sub_sft if k in work_rl}
    sub_extras = [{k: sd[k] for k in sub_sft if k in sd} for sd in extra_sds]
    if not sub_sft:
        return {k: work_sft[k].clone() for k in keys}, {
            "method": method,
            "merged_keys": 0,
            "total_keys": len(keys),
        }
    merged_sub, info = _merge_method(
        method,
        params,
        sub_sft,
        sub_rl,
        sub_extras,
        lora_mode=lora_mode,
    )
    out = {k: work_sft[k].clone() for k in keys}
    for k, v in merged_sub.items():
        out[k] = v
    info["scope_merged_keys"] = len(merged_sub)
    info["scope_total_keys"] = len(keys)
    return out, info


def _select_focus_types(
    diagnostics: Mapping[str, Any] | None,
    focus_types: Sequence[str] | None,
    top_share: float | None,
) -> frozenset[str] | None:
    """Resolve the focus-type set from explicit flags or diagnostics."""
    if focus_types:
        return frozenset(focus_types)
    if diagnostics is None or top_share is None:
        return None
    by_type = diagnostics.get("by_type") or {}
    ranked = sorted(
        ((t, float(m.get("delta_share", 0.0))) for t, m in by_type.items()),
        key=lambda kv: -kv[1],
    )
    chosen: list[str] = []
    acc = 0.0
    for t, share in ranked:
        if acc >= top_share and chosen:
            break
        chosen.append(t)
        acc += share
    return frozenset(chosen) if chosen else None


def _load_diagnostics(path: Path) -> dict[str, Any]:
    """Accept analyze_pair output (``by_type``) or analyze_soup (``pairs``)."""
    doc = json.loads(path.read_text())
    if "by_type" in doc:
        return doc
    pairs = doc.get("pairs") or []
    if pairs and "by_type" in pairs[0]:
        return {"by_type": pairs[0]["by_type"], "rl": pairs[0].get("rl")}
    raise ValueError(
        f"{path}: expected soup_module_diagnostics output (by_type or pairs[0].by_type)"
    )


def _parse_params(raw: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Parse ``--param method.key=value`` into per-method overrides."""
    out: dict[str, dict[str, Any]] = {}
    for item in raw:
        if "=" not in item or "." not in item.split("=", 1)[0]:
            raise ValueError(f"--param must be METHOD.KEY=VALUE, got {item!r}")
        mkey, _, val = item.partition("=")
        method, _, key = mkey.partition(".")
        try:
            parsed: Any = json.loads(val)
        except json.JSONDecodeError:
            parsed = val
        out.setdefault(method, {})[key] = parsed
    return out


def build_lever_grid(
    sft_dir: Path,
    rl_dir: Path,
    *,
    extra_rl_dirs: Sequence[Path] = (),
    methods: Sequence[str] = DEFAULT_METHODS,
    focus_types: frozenset[str] | None = None,
    scope_layers: frozenset[int] | None = None,
    method_params: Mapping[str, Mapping[str, Any]] | None = None,
    template_dir: Path | None = None,
    out_dir: Path,
) -> dict[str, Any]:
    """Build every (method x scope) candidate adapter dir; return manifest."""
    sft_sd, sft_cfg = load_adapter_dir(sft_dir)
    rl_sd, _ = load_adapter_dir(rl_dir)
    extra_sds = [load_adapter_dir(p)[0] for p in extra_rl_dirs]
    lora_mode = is_lora_state_dict(sft_sd)
    lora_alpha = float(sft_cfg.get("lora_alpha", 64.0))
    rank = int(sft_cfg.get("r", 32))

    if lora_mode:
        work_sft, meta = lora_to_effective_deltas(sft_sd, lora_alpha=lora_alpha)
        work_rl, _ = lora_to_effective_deltas(rl_sd, lora_alpha=lora_alpha)
        work_extras = [
            lora_to_effective_deltas(e, lora_alpha=lora_alpha)[0] for e in extra_sds
        ]
        target_rank = rank
    else:
        work_sft, work_rl, work_extras = (
            dict(sft_sd),
            dict(rl_sd),
            [dict(e) for e in extra_sds],
        )
        meta, target_rank = {}, 0

    in_scope = _scope_predicate(focus_types, scope_layers)
    params_by_method = {m: dict((method_params or {}).get(m, {})) for m in methods}

    manifest: list[dict[str, Any]] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    # Build every (method x scope) candidate into a staging dir and promote
    # only after all of them succeeded, then write the manifest/receipt: a
    # failure on one lever must never leave orphan candidate dirs that a
    # manifest-less grid consumer could mistake for a complete grid.
    staging = Path(tempfile.mkdtemp(prefix=".lever-staging-", dir=out_dir))
    try:
        for method in methods:
            cand_sd, info = merge_scoped(
                method,
                params_by_method.get(method, {}),
                work_sft,
                work_rl,
                work_extras,
                lora_mode=lora_mode,
                in_scope=in_scope,
            )
            if lora_mode:
                cand_sd, svd_err = effective_deltas_to_lora(
                    cand_sd,
                    meta,
                    target_rank=target_rank,
                    lora_alpha=lora_alpha,
                )
                info["svd_max_fro_error_pct"] = max(svd_err.values()) if svd_err else 0.0
            dest = save_adapter_dir(
                cand_sd,
                staging / method,
                template_dir=template_dir or sft_dir,
                cfg_override={"r": rank, "lora_alpha": int(lora_alpha)}
                if lora_mode
                else None,
            )
            row = {
                "name": method,
                "method": method,
                "adapter_dir": str(dest),
                "params": params_by_method.get(method, {}),
                "scope": {
                    "focus_types": sorted(focus_types) if focus_types else None,
                    "layers": sorted(scope_layers) if scope_layers else None,
                },
                "lora_mode": lora_mode,
                **{k: v for k, v in info.items() if k != "method"},
            }
            manifest.append(row)
        for row in manifest:
            src = Path(row["adapter_dir"])
            final_dir = out_dir / src.name
            if final_dir.is_dir():
                shutil.rmtree(final_dir)
            elif final_dir.exists():
                final_dir.unlink()
            os.replace(src, final_dir)
            row["adapter_dir"] = str(final_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    shutil.rmtree(staging, ignore_errors=True)

    receipt = {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sft": str(sft_dir),
        "rl": str(rl_dir),
        "extra_rl": [str(p) for p in extra_rl_dirs],
        "lora_mode": lora_mode,
        "candidates": len(manifest),
    }
    (out_dir / "sweep_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out_dir / "lever_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sft", type=Path, required=True, help="Stage-1 SFT adapter dir")
    ap.add_argument("--rl", type=Path, required=True, help="Stage-2 RL adapter dir")
    ap.add_argument(
        "--extra-rl",
        type=Path,
        action="append",
        default=[],
        help="Optional extra RL checkpoints for multi-way merges",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output dir for candidate adapters + manifest",
    )
    ap.add_argument(
        "--methods",
        type=str,
        default=",".join(DEFAULT_METHODS),
        help="Comma-separated levers (default: %(default)s)",
    )
    ap.add_argument(
        "--focus-types",
        type=str,
        default=None,
        help="Comma-separated module types to scope merges to "
        "(e.g. moe_routed_expert,full_attn_q)",
    )
    ap.add_argument(
        "--top-share",
        type=float,
        default=None,
        help="With --diagnostics: auto-pick module types covering "
        "this cumulative delta_share",
    )
    ap.add_argument(
        "--scope-layers",
        type=str,
        default=None,
        help="Comma-separated layer indices to intersect with scope",
    )
    ap.add_argument(
        "--diagnostics",
        type=Path,
        default=None,
        help="soup_module_diagnostics JSON (by_type delta shares)",
    )
    ap.add_argument(
        "--param",
        action="append",
        default=[],
        help="Per-method override METHOD.KEY=VALUE (repeatable)",
    )
    args = ap.parse_args(argv)

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    bad = [m for m in methods if m not in METHOD_PARAM_DEFAULTS]
    if bad:
        ap.error(f"unknown methods {bad}; choose from {sorted(METHOD_PARAM_DEFAULTS)}")

    diagnostics = _load_diagnostics(args.diagnostics) if args.diagnostics else None
    focus = _select_focus_types(
        diagnostics,
        [t.strip() for t in args.focus_types.split(",")] if args.focus_types else None,
        args.top_share,
    )
    layers = (
        frozenset(int(x) for x in args.scope_layers.split(",") if x.strip())
        if args.scope_layers
        else None
    )
    if focus is None and layers is None:
        print(
            "note: no module/layer scope selected; candidates equal unscoped merges",
            file=sys.stderr,
        )

    receipt = build_lever_grid(
        args.sft,
        args.rl,
        extra_rl_dirs=args.extra_rl,
        methods=methods,
        focus_types=focus,
        scope_layers=layers,
        method_params=_parse_params(args.param),
        out_dir=args.out_dir,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
