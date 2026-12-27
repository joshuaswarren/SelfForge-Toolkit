#!/usr/bin/env python3
"""Exact double-dual factor-space CalibFlow for LoRA specialists (zero-SVD).

Merges 4–16 PEFT LoRA specialist adapters sharing a frozen base directly in
factor space, without loading base weights or materializing dense ``[out, in]``
matrices:

1. Left QR basis compression projects all specialist deltas ``scale_i * B_i @ A_i``
   into the shared orthonormal column basis ``Q_B`` of ``[scale_0 B_0, ..., scale_{K-1} B_{K-1}]``
   (dimension ``q = min(out, sum r_i)``) and compresses each weight-proxy Gram
   ``Delta_i^T Delta_i = W_i^T W_i`` to ``min(q, r_i)`` rows.
2. Right metric row-space duality solves both CalibFlow spectral-flow passes
   and residual reweighting inside the ``m × m`` Gram ``F F^T`` whenever
   ``m = sum(r_i + rows_i) + rows_gen < in_features``, reusing ``F F^T`` across
   both passes and avoiding Pass-1 ``[q, in_features]`` materialization.
3. Outputs an exact zero-SVD LoRA pair ``(A_merged, B_merged)`` of rank ``q``
   with ``scale = 1.0`` whose effective delta ``B_merged @ A_merged`` matches
   dense ``calibflow_merge(base, [base + scale_i * B_i @ A_i], ...) - base``
   to floating-point precision.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch

if __package__:
    from .adapter_soup_lab import _lora_pairs, load_adapter_dir, save_adapter_dir
    from .calibflow_merge import _activation_factor, _spectral_step, open_tensor_bundle
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from adapter_soup_lab import _lora_pairs, load_adapter_dir, save_adapter_dir
    from calibflow_merge import _activation_factor, _spectral_step, open_tensor_bundle

_UNSUPPORTED_PEFT_FIELDS = (
    "use_dora",
    "fan_in_fan_out",
    "modules_to_save",
    "layer_replication",
    "lora_bias",
    "trainable_token_indices",
    "alora_invocation_tokens",
)
_PEFT_PREFIX = "base_model.model."


def _match_pattern(patterns: Mapping[str, Any] | None, module: str, default: Any) -> Any:
    for key, value in (patterns or {}).items():
        if re.match(rf"(.*\.)?({key})$", module):
            return value
    return default


def _module_scale(config: Mapping[str, Any], module: str, rank: int) -> float:
    peft_type = config.get("peft_type", "LORA")
    if str(peft_type).upper() != "LORA":
        raise ValueError(f"{module}: unsupported peft_type {peft_type!r}")
    unsupported = [k for k in _UNSUPPORTED_PEFT_FIELDS if config.get(k)]
    if unsupported or config.get("bias", "none") != "none":
        raise ValueError(f"{module}: unsupported PEFT LoRA fields {unsupported or ['bias']}")
    cfg_r = _match_pattern(config.get("rank_pattern"), module, config.get("r", rank))
    if type(cfg_r) is not int or cfg_r != rank:
        raise ValueError(f"{module}: config rank {cfg_r!r} does not match tensor rank {rank}")
    alpha = _match_pattern(config.get("alpha_pattern"), module, config.get("lora_alpha", rank))
    if type(alpha) not in (int, float) or not (0.0 < float(alpha) < math.inf):
        raise ValueError(f"{module}: lora_alpha must be finite and positive, got {alpha!r}")
    denom = math.sqrt(rank) if bool(config.get("use_rslora", False)) else float(rank)
    return float(alpha) / denom


def _resolve_activation(
    prefix: str,
    keys: set[str],
    reader,
) -> torch.Tensor | None:
    stripped = prefix.removeprefix(_PEFT_PREFIX)
    candidates = [
        prefix,
        f"{prefix}.weight",
        stripped,
        f"{stripped}.weight",
        stripped.replace("model.language_model.", "model.", 1),
        f"{stripped.replace('model.language_model.', 'model.', 1)}.weight",
        stripped.replace("model.", "model.language_model.", 1),
        f"{stripped.replace('model.', 'model.language_model.', 1)}.weight",
    ]
    for name in candidates:
        if name in keys:
            return reader(name)
    return None


def _scaled_vector(
    block_sizes: Sequence[int],
    weights: Sequence[float],
    anchor_size: int,
    lam: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    parts = [
        torch.full((size,), math.sqrt(w), device=device, dtype=dtype)
        for size, w in zip(block_sizes, weights)
    ]
    if anchor_size:
        parts.append(torch.full((anchor_size,), math.sqrt(lam), device=device, dtype=dtype))
    return torch.cat(parts)


@torch.no_grad()
def calibflow_merge_lora(
    lora_a: Sequence[torch.Tensor],
    lora_b: Sequence[torch.Tensor],
    activations: Sequence[torch.Tensor] | None = None,
    *,
    scales: Sequence[float] | None = None,
    general: torch.Tensor | None = None,
    lambda_gen: float | None = None,
    time_horizon: float = 2.5,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge 4–16 LoRA specialists in exact factor space without dense ``[out, in]`` matrices.

    Each specialist ``i`` contributes ``Delta_i = scale_i * B_i @ A_i`` with
    ``A_i: [r_i, in_features]`` and ``B_i: [out_features, r_i]`` (ranks may differ).
    Returns ``(merged_a, merged_b)`` of shapes ``[q, in_features]`` and
    ``[out_features, q]`` with ``q = min(out_features, sum(r_i))`` and effective
    scale ``1.0``, matching dense ``calibflow_merge`` to floating-point precision.
    """
    count = len(lora_a)
    if (
        not 4 <= count <= 16
        or len(lora_b) != count
        or (activations is not None and len(activations) != count)
        or (scales is not None and len(scales) != count)
    ):
        raise ValueError(
            "expected 4–16 LoRA (A, B) pairs and, if provided, matching scales and activations"
        )
    return _merge_factors(lora_a, lora_b, activations, scales, general, lambda_gen, time_horizon, out_dtype)


@torch.no_grad()
def calibflow_pair(champion, raw):
    """Weight-only two-parent flow on (B, A, alpha/r) triples, not a specialist grid."""
    b, a, scales = zip(champion, raw, strict=True)
    return _merge_factors(a, b, None, scales, None, None, 2.5, None)


def _merge_factors(lora_a, lora_b, activations, scales, general, lambda_gen, time_horizon, out_dtype):
    count = len(lora_a)
    scale_vals = [1.0] * count if scales is None else [float(s) for s in scales]
    if any(not math.isfinite(s) for s in scale_vals):
        raise ValueError("scales must be finite")

    out_dim = int(lora_b[0].shape[0]) if lora_b[0].ndim == 2 else 0
    width = int(lora_a[0].shape[1]) if lora_a[0].ndim == 2 else 0
    if out_dim < 1 or width < 1:
        raise ValueError("LoRA factors must be nonempty 2-D floating-point matrices")
    for a, b in zip(lora_a, lora_b):
        if (
            a.ndim != 2
            or b.ndim != 2
            or not (a.is_floating_point() and b.is_floating_point())
            or a.shape[0] < 1
            or a.shape[1] != width
            or b.shape[0] != out_dim
            or b.shape[1] != a.shape[0]
        ):
            raise ValueError("each (A, B) pair must have shapes ([r, in_features], [out_features, r])")

    lam = float(general is not None) if lambda_gen is None else float(lambda_gen)
    if not (math.isfinite(lam) and lam >= 0.0 and math.isfinite(time_horizon) and time_horizon >= 0.0):
        raise ValueError("lambda_gen and time_horizon must be finite and nonnegative")
    if lam and general is None:
        raise ValueError("positive lambda_gen requires general activations")

    device = lora_a[0].device
    target_dtype = lora_a[0].dtype if out_dtype is None else out_dtype
    work_dtype = (
        torch.float64
        if target_dtype == torch.float64
        or any(t.dtype == torch.float64 for t in (*lora_a, *lora_b))
        else torch.float32
    )

    a_list = [a.to(device=device, dtype=work_dtype) for a in lora_a]
    b_list = [b.to(device=device, dtype=work_dtype) * s for b, s in zip(lora_b, scale_vals)]
    ranks = [int(a.shape[0]) for a in a_list]

    # Step 1: Left QR basis compression (out_dim -> q = min(out_dim, sum(r_i))).
    b_cat = torch.cat(b_list, dim=1)
    a_cat = torch.cat(a_list, dim=0)
    q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")
    q_dim = int(q_b.shape[1])
    r_blocks = list(r_b.split(ranks, dim=1))

    # Per-specialist weight-proxy factors W_i = R_Bi @ A_i with W_i^T W_i == Delta_i^T Delta_i.
    w_list: list[torch.Tensor] = []
    norms: list[float] = []
    for r_blk, a_i in zip(r_blocks, a_list):
        _, r_bi = torch.linalg.qr(r_blk, mode="r")
        w_i = r_bi @ a_i
        w_list.append(w_i)
        norms.append(w_i.square().sum().item())

    if not any(norms):
        return (
            torch.zeros((q_dim, width), device=device, dtype=target_dtype),
            torch.zeros((out_dim, q_dim), device=device, dtype=target_dtype),
        )

    # Step 2: Frozen-base activation factors (reusing calibflow_merge._activation_factor).
    ref_2d = a_list[0]
    rows = (
        [_activation_factor(x, ref_2d) for x in activations]
        if activations is not None
        else [ref_2d.new_empty((0, width))] * count
    )
    anchor = _activation_factor(general, ref_2d) if lam and general is not None else rows[0][:0]
    if not anchor.numel():
        lam = 0.0

    factor_count = anchor.shape[0] + sum(
        (w.shape[0] if n else 0) + x.shape[0] for w, x, n in zip(w_list, rows, norms)
    )
    dual = factor_count < width

    # Step 3: Frobenius alignment <D^T D, X^T X> / (||D^T D|| ||X^T X||) using compact factors.
    alignments: list[float] = []
    for w_i, x_i, norm in zip(w_list, rows, norms):
        if norm and x_i.numel():
            if w_i.shape[0] < width and x_i.shape[0] < width:
                alignment = (w_i @ x_i.mT).norm().square() / (
                    (w_i @ w_i.mT).norm() * (x_i @ x_i.mT).norm()
                )
            else:
                proxy, act = w_i.mT @ w_i, x_i.mT @ x_i
                alignment = (proxy * act).sum() / (proxy.norm() * act.norm())
                del proxy, act
            alignments.append(alignment.item())
        else:
            alignments.append(0.0)

    contributing = [i for i, (n, x) in enumerate(zip(norms, rows)) if n or x.numel()]
    mean_alignment = sum(alignments[i] for i in contributing) / len(contributing)
    alphas = [
        min(0.62, max(0.24, 0.42 + 0.75 * (mean_alignment - a) / mean_alignment))
        if mean_alignment > 1e-8
        else 0.42
        for a in alignments
    ]
    active = [i for i in contributing if norms[i]]
    time = time_horizon * width / (len(contributing) + lam)

    # Initial sum in Q_B coordinates: C_0 = sum_i R_i @ A_i = R_B @ A_cat.
    c_0 = r_b @ a_cat

    if dual:
        # Step 4a: Double-dual solve completely inside [q_dim, m] and [m, m].
        f_parts: list[torch.Tensor] = []
        block_sizes: list[int] = []
        for i in contributing:
            x_i, w_i, norm = rows[i], w_list[i], norms[i]
            if not x_i.numel():
                f_i = w_i / math.sqrt(norm)
            elif not norm:
                f_i = x_i
            else:
                a_wt = alphas[i]
                f_i = torch.cat([x_i * math.sqrt(a_wt), w_i * math.sqrt((1.0 - a_wt) / norm)])
            f_parts.append(f_i)
            block_sizes.append(int(f_i.shape[0]))
        anchor_size = int(anchor.shape[0]) if lam else 0
        if anchor_size:
            f_parts.append(anchor)

        f_base = torch.cat(f_parts, dim=0)
        g_base = f_base @ f_base.mT
        a_f = a_cat @ f_base.mT
        c0_f = r_b @ a_f

        rank_starts: list[int] = []
        off = 0
        for r in ranks:
            rank_starts.append(off)
            off += r

        projected_parts: list[torch.Tensor] = []
        cf_by_idx: dict[int, tuple[int, int, torch.Tensor]] = {}
        col_off = 0
        for i, bsz in zip(contributing, block_sizes):
            col_end = col_off + bsz
            rs = rank_starts[i]
            cf_i = r_blocks[i] @ a_f[rs : rs + ranks[i], col_off:col_end]
            cf_by_idx[i] = (col_off, col_end, cf_i)
            projected_parts.append(cf_i - c0_f[:, col_off:col_end])
            col_off = col_end
        if anchor_size:
            projected_parts.append(-c0_f[:, col_off:])
        projected_base = torch.cat(projected_parts, dim=1)

        # Pass 1 has unit specialist weights; only a nonunit anchor needs scaling.
        if lam in (0.0, 1.0):
            step1 = _spectral_step(g_base, projected_base, time)
        else:
            s1 = _scaled_vector(
                block_sizes, [1.0] * len(contributing), anchor_size, lam, device=device, dtype=work_dtype
            )
            g1 = g_base * (s1[:, None] * s1[None, :])
            step1 = _spectral_step(g1, projected_base * s1, time) * s1
        pilot_f = c0_f + step1 @ g_base

        # MAD-tanh residual reweighting directly in projected factor space.
        log_residuals = []
        for i in active:
            col_s, col_e, cf_i = cf_by_idx[i]
            error_energy = (pilot_f[:, col_s:col_e] - cf_i).square().sum()
            delta_energy = cf_i.square().sum()
            log_residuals.append((error_energy / delta_energy.clamp_min(1e-12)).clamp_min(1e-12).log())
        log_r = torch.stack(log_residuals)
        centered = log_r - torch.quantile(log_r, 0.5)
        spread = (1.4826 * torch.quantile(centered.abs(), 0.5)).clamp_min(0.25)
        calibrated = (math.log(1.26) * (centered / (2.0 * spread)).tanh()).softmax(0) * len(active)

        weights = [1.0] * count
        for i, wt in zip(active, calibrated.tolist()):
            weights[i] = wt

        # Pass 2 (calibrated weights): reuse g_base and projected_base; one final [q_dim, width] GEMM.
        s2 = _scaled_vector(
            block_sizes,
            [weights[i] for i in contributing],
            anchor_size,
            lam,
            device=device,
            dtype=work_dtype,
        )
        g2 = g_base * (s2[:, None] * s2[None, :])
        step2 = _spectral_step(g2, projected_base * s2[None, :], time)
        c_merged = c_0 + (step2 * s2[None, :]) @ f_base
    else:
        # Step 4b: Q_B-compressed dense Hessian fallback when factor_count >= width.
        c_list = [r_blk @ a_i for r_blk, a_i in zip(r_blocks, a_list)]

        def metric(i: int) -> torch.Tensor:
            x_i, w_i, norm = rows[i], w_list[i], norms[i]
            if not x_i.numel():
                return (w_i.mT @ w_i).div_(norm)
            gram = x_i.mT @ x_i
            if norm:
                a_wt = alphas[i]
                gram.mul_(a_wt).addmm_(w_i.mT, w_i, alpha=(1.0 - a_wt) / norm)
            return gram

        def flow(weights_vec: Sequence[float]) -> torch.Tensor:
            hessian = c_0.new_zeros((width, width))
            gradient = torch.zeros_like(c_0)
            if lam:
                hessian.addmm_(anchor.mT, anchor, alpha=lam)
                gradient.addmm_(c_0, hessian, alpha=-1.0)
            for i in contributing:
                gram = metric(i)
                hessian.add_(gram, alpha=weights_vec[i])
                gradient.addmm_(c_list[i] - c_0, gram, alpha=weights_vec[i])
            return c_0 + _spectral_step(hessian, gradient, time)

        weights = [1.0] * count
        pilot = flow(weights)
        log_residuals = []
        for i in active:
            gram = metric(i)
            c_i = c_list[i]
            err = pilot - c_i
            error_energy = ((err @ gram) * err).sum()
            delta_energy = ((c_i @ gram) * c_i).sum()
            log_residuals.append((error_energy / delta_energy.clamp_min(1e-12)).clamp_min(1e-12).log())
        log_r = torch.stack(log_residuals)
        centered = log_r - torch.quantile(log_r, 0.5)
        spread = (1.4826 * torch.quantile(centered.abs(), 0.5)).clamp_min(0.25)
        calibrated = (math.log(1.26) * (centered / (2.0 * spread)).tanh()).softmax(0) * len(active)
        for i, wt in zip(active, calibrated.tolist()):
            weights[i] = wt
        c_merged = flow(weights)

    return c_merged.to(target_dtype), q_b.to(target_dtype)


def merge_lora_adapters(
    specialist_dirs: Sequence[Path | str],
    out_dir: Path | str,
    *,
    activation_bundles: Sequence[Path | str] | None = None,
    general_bundle: Path | str | None = None,
    lambda_gen: float | None = None,
    time_horizon: float = 2.5,
) -> dict[str, Any]:
    """Merge 4–16 PEFT LoRA adapter directories directly in factor space without loading base weights."""
    dirs = [Path(p) for p in specialist_dirs]
    count = len(dirs)
    if not 4 <= count <= 16:
        raise ValueError(f"expected 4–16 specialist adapter directories, got {count}")
    if activation_bundles is not None and len(activation_bundles) != count:
        raise ValueError("activation_bundles must match specialist_dirs length")

    out = Path(out_dir)
    input_resolved = {d.resolve() for d in dirs}
    if activation_bundles:
        input_resolved.update(Path(p).resolve() for p in activation_bundles)
    if general_bundle is not None:
        input_resolved.add(Path(general_bundle).resolve())
    if out.resolve() in input_resolved:
        raise ValueError("--out must be separate from input adapter/activation paths")

    loaded = [load_adapter_dir(d) for d in dirs]
    parsed_pairs = [_lora_pairs(sd) for sd, _ in loaded]
    prefix_sets = [{p for p, _, _ in pairs} for pairs in parsed_pairs]
    if any(ps != prefix_sets[0] for ps in prefix_sets[1:]):
        raise ValueError("all specialist LoRA adapters must target the exact same module set")

    pair_maps = [{p: (ka, kb) for p, ka, kb in pairs} for pairs in parsed_pairs]
    merged_sd: dict[str, torch.Tensor] = {}
    ranks_by_module: dict[str, int] = {}

    with ExitStack() as stack:
        act_readers = []
        if activation_bundles:
            for bundle_path in activation_bundles:
                keys, reader = stack.enter_context(open_tensor_bundle(Path(bundle_path)))
                act_readers.append((set(keys), reader))
        gen_reader = None
        if general_bundle is not None:
            g_keys, g_read = stack.enter_context(open_tensor_bundle(Path(general_bundle)))
            gen_reader = (set(g_keys), g_read)

        for prefix, key_a0, key_b0 in parsed_pairs[0]:
            module_name = prefix.removeprefix(_PEFT_PREFIX)
            lora_a_list: list[torch.Tensor] = []
            lora_b_list: list[torch.Tensor] = []
            scales_list: list[float] = []
            for (sd, cfg), pmap in zip(loaded, pair_maps):
                ka, kb = pmap[prefix]
                a_t, b_t = sd[ka], sd[kb]
                lora_a_list.append(a_t)
                lora_b_list.append(b_t)
                scales_list.append(_module_scale(cfg, module_name, int(a_t.shape[0])))

            acts = None
            if act_readers:
                resolved = [_resolve_activation(prefix, ks, rdr) for ks, rdr in act_readers]
                if any(t is not None for t in resolved):
                    if any(t is None for t in resolved):
                        raise ValueError(f"{prefix}: activation tensor missing from some specialist bundles")
                    acts = resolved

            gen = _resolve_activation(prefix, gen_reader[0], gen_reader[1]) if gen_reader is not None else None

            merged_a, merged_b = calibflow_merge_lora(
                lora_a_list,
                lora_b_list,
                acts,
                scales=scales_list,
                general=gen,
                lambda_gen=lambda_gen,
                time_horizon=time_horizon,
                out_dtype=lora_a_list[0].dtype,
            )
            merged_sd[key_a0] = merged_a.contiguous()
            merged_sd[key_b0] = merged_b.contiguous()
            ranks_by_module[module_name] = int(merged_a.shape[0])

    common_rank = Counter(ranks_by_module.values()).most_common(1)[0][0]
    rank_pattern = {m: r for m, r in sorted(ranks_by_module.items()) if r != common_rank}
    cfg_override: dict[str, Any] = {
        "peft_type": "LORA",
        "r": common_rank,
        "lora_alpha": common_rank,
        "use_rslora": False,
        "rank_pattern": rank_pattern,
        "alpha_pattern": dict(rank_pattern),
    }
    save_adapter_dir(merged_sd, out, template_dir=dirs[0], cfg_override=cfg_override)
    return {
        "specialists": count,
        "modules": len(ranks_by_module),
        "r": common_rank,
        "rank_pattern": rank_pattern,
        "out_dir": str(out),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--specialists", type=Path, nargs="+", required=True, help="4–16 PEFT LoRA adapter dirs")
    parser.add_argument("--activations", type=Path, nargs="+", help="optional frozen-base activation bundles")
    parser.add_argument("--general-activations", type=Path, help="optional general-domain activation bundle")
    parser.add_argument("--lambda-gen", type=float, help="anchor strength (default 1 with general inputs)")
    parser.add_argument("--time-horizon", type=float, default=2.5, help="width-normalized flow horizon")
    parser.add_argument("--out", type=Path, required=True, help="output PEFT LoRA adapter directory")
    args = parser.parse_args(argv)
    if not 4 <= len(args.specialists) <= 16 or (args.activations and len(args.activations) != len(args.specialists)):
        parser.error("pass 4–16 specialist adapter dirs and, optionally, matching activation bundles")
    merge_lora_adapters(
        args.specialists,
        args.out,
        activation_bundles=args.activations,
        general_bundle=args.general_activations,
        lambda_gen=args.lambda_gen,
        time_horizon=args.time_horizon,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
