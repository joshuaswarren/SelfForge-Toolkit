#!/usr/bin/env python3
"""Two-pass CalibFlow for local 2-D weights ([out_features, in_features]).

Method: https://arxiv.org/abs/2612.38977. Save frozen-base layer inputs under
matching tensor names; no model loading or activation collection is performed.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _activation_factor(rows: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Return a factor X for the unit-trace activation Gram X.T @ X."""
    if rows.ndim not in (2, 3) or rows.shape[-1] != weight.shape[1]:
        raise ValueError("activations must be [rows, in_features] or [prompts, tokens, in_features]")
    blocks = rows.to(weight)
    if rows.ndim == 2:
        blocks = blocks.unsqueeze(0)
    elif rows.shape[1] > 32:
        positions = torch.arange(32, device=weight.device) * rows.shape[1] // 32
        blocks = blocks.index_select(1, positions)
    norms = torch.linalg.vector_norm(blocks, dim=(-2, -1))
    nonempty = norms > 0
    blocks = blocks[nonempty] / norms[nonempty, None, None]
    return blocks.reshape(-1, weight.shape[1]) / math.sqrt(max(1, blocks.shape[0]))


def _spectral_step(hessian: torch.Tensor, gradient: torch.Tensor, time: float) -> torch.Tensor:
    """Apply the finite-time response, including the continuous limit at zero."""
    eigenvalues, modes = torch.linalg.eigh(hessian)
    z = time * eigenvalues.clamp_min_(0)
    phi = torch.where(z > 0, -torch.expm1(-z) / z, 1.0)
    return ((gradient @ modes) * (time * phi)) @ modes.mT


def _weighted_row_step(gram: torch.Tensor, projected: torch.Tensor, sizes: list[int],
                       weights: Sequence[float], time: float) -> torch.Tensor:
    """Rescale cached row-space matrices; return coefficients on unweighted rows."""
    scale = gram.new_tensor([math.sqrt(w) for w, size in zip(weights, sizes, strict=True) for _ in range(size)])
    return _spectral_step(gram * scale[:, None] * scale, projected * scale, time) * scale


@torch.no_grad()
def calibflow_merge(
    base: torch.Tensor,
    specialists: Sequence[torch.Tensor],
    activations: Sequence[torch.Tensor] | None = None,
    *,
    general: torch.Tensor | None = None,
    lambda_gen: float | None = None,
    time_horizon: float = 2.5,
) -> torch.Tensor:
    """Merge 4–16 direct descendants of a common base, returning the base dtype.

    Activations are frozen-base inputs in specialist order. If a metric is
    missing or zero, use the other metric alone. With neither, that specialist
    has no curvature. A zero delta with observed inputs still targets the base.
    An observed general domain targets the base with strength 1 by default.
    """
    count = len(specialists)
    if not 4 <= count <= 16 or (activations is not None and len(activations) != count):
        raise ValueError("expected 4–16 specialists and, if provided, one activation tensor per specialist")
    if base.ndim != 2 or not all(base.shape) or not base.is_floating_point() or any(
        x.shape != base.shape or not x.is_floating_point() for x in specialists
    ):
        raise ValueError("base and specialists must be nonempty floating-point matrices of the same shape")
    lam = float(general is not None) if lambda_gen is None else lambda_gen
    if not (math.isfinite(lam) and lam >= 0 and math.isfinite(time_horizon) and time_horizon >= 0):
        raise ValueError("lambda_gen and time_horizon must be finite and nonnegative")
    if lam and general is None:
        raise ValueError("positive lambda_gen requires general activations")

    base_work = base.to(torch.float64 if base.dtype == torch.float64 else torch.float32)
    deltas = [expert.to(base_work) - base_work for expert in specialists]
    norms = [d.square().sum().item() for d in deltas]
    if not any(norms):
        return base.clone()

    width = base.shape[1]
    rows = ([_activation_factor(x, base_work) for x in activations] if activations is not None
            else [base_work.new_empty((0, width))] * count)
    anchor = _activation_factor(general, base_work) if lam and general is not None else rows[0][:0]
    if not anchor.numel():
        lam = 0.0

    factor_count = anchor.shape[0] + sum(
        (d.shape[0] if n else 0) + x.shape[0] for d, x, n in zip(deltas, rows, norms)
    )
    dual = factor_count < width

    # <D.T D, X.T X> = ||D X.T||_F²; ||D.T D||_F = ||D D.T||_F.
    alignments = []
    for delta, x, norm in zip(deltas, rows, norms):
        if norm and x.numel():
            if dual:
                alignment = (delta @ x.mT).norm().square() / ((delta @ delta.mT).norm() * (x @ x.mT).norm())
            else:
                proxy, act = delta.mT @ delta, x.mT @ x
                alignment = (proxy * act).sum() / (proxy.norm() * act.norm())
                del proxy, act
            alignments.append(alignment.item())
        else:
            alignments.append(0.0)
    contributing = [i for i, (n, x) in enumerate(zip(norms, rows)) if n or x.numel()]
    mean_alignment = sum(alignments[i] for i in contributing) / len(contributing)
    alphas = [min(0.62, max(0.24, 0.42 + 0.75 * (mean_alignment - a) / mean_alignment))
              if mean_alignment > 1e-8 else 0.42 for a in alignments]
    active = [i for i in contributing if norms[i]]
    initial = sum(deltas[1:], deltas[0])
    time = time_horizon * width / (len(contributing) + lam)

    def metric(i: int) -> torch.Tensor:
        x, d, norm = rows[i], deltas[i], norms[i]
        if not x.numel():
            return (d.mT @ d).div_(norm)
        gram = x.mT @ x
        if norm:
            a = alphas[i]
            gram.mul_(a).addmm_(d.mT, d, alpha=(1 - a) / norm)
        return gram

    def metric_factor(i: int) -> torch.Tensor:
        x, d, norm = rows[i], deltas[i], norms[i]
        if not x.numel():
            return d / math.sqrt(norm)
        if not norm:
            return x
        a = alphas[i]
        return torch.cat([x * math.sqrt(a), d * math.sqrt((1 - a) / norm)])

    def dense_flow(weights: Sequence[float]) -> torch.Tensor:
        # Recompute per-domain Grams instead of keeping K dense width² matrices.
        hessian = base_work.new_zeros((width, width))
        gradient = torch.zeros_like(initial)
        if lam:
            hessian.addmm_(anchor.mT, anchor, alpha=lam)
            gradient.addmm_(initial, hessian, alpha=-1.0)
        for i in contributing:
            gram = metric(i)
            hessian.add_(gram, alpha=weights[i])
            gradient.addmm_(deltas[i] - initial, gram, alpha=weights[i])
        return initial + _spectral_step(hessian, gradient, time)

    weights = [1.0] * count
    if dual:
        factors = {i: metric_factor(i) for i in contributing}
        blocks = list(factors.values())
        residuals = [(deltas[i] - initial) @ f.mT for i, f in factors.items()]
        if lam:
            blocks.append(anchor)
            residuals.append((-initial) @ anchor.mT)
        sizes = [f.shape[0] for f in blocks]
        joined = torch.cat(blocks)
        gram = joined @ joined.mT
        projected = torch.cat(residuals, dim=1)
        anchor_weight = [lam] if lam else []
        coefficients = _weighted_row_step(gram, projected, sizes, [1.0] * len(factors) + anchor_weight, time)
        # (pilot - delta) @ F.T = coefficients @ (F @ F.T) - projected residual.
        pilot_errors = dict(zip(contributing, (coefficients @ gram - projected).split(sizes, dim=1)))
    else:
        pilot = dense_flow(weights)

    log_residuals = []
    for i in active:
        delta = deltas[i]
        if dual:
            error_energy = pilot_errors[i].square().sum()
            delta_energy = (delta @ factors[i].mT).square().sum()
        else:
            error = pilot - delta
            g = metric(i)
            error_energy = ((error @ g) * error).sum()
            delta_energy = ((delta @ g) * delta).sum()
        log_residuals.append((error_energy / delta_energy.clamp_min(1e-12)).clamp_min(1e-12).log())
    log_r = torch.stack(log_residuals)
    centered = log_r - torch.quantile(log_r, 0.5)
    spread = (1.4826 * torch.quantile(centered.abs(), 0.5)).clamp_min(0.25)
    calibrated = (math.log(1.26) * (centered / (2.0 * spread)).tanh()).softmax(0) * len(active)
    for i, weight in zip(active, calibrated.tolist()):
        weights[i] = weight
    if dual:
        row_weights = [weights[i] for i in contributing] + anchor_weight
        coefficients = _weighted_row_step(gram, projected, sizes, row_weights, time)
        return (base_work + (initial + coefficients @ joined)).to(base.dtype)
    return (base_work + dense_flow(weights)).to(base.dtype)


@contextmanager
def open_tensor_bundle(path: Path):
    """Yield (keys, tensor reader) for local .safetensors, .npz or .npy files."""
    if path.suffix == ".safetensors":
        with safe_open(path, framework="pt", device="cpu") as bundle:
            yield bundle.keys(), bundle.get_tensor
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as bundle:
            yield bundle.files, lambda key: torch.from_numpy(bundle[key])
    elif path.suffix == ".npy":
        bundle = {"weight": torch.from_numpy(np.load(path, allow_pickle=False))}
        yield bundle.keys(), bundle.__getitem__
    else:
        raise ValueError(f"unsupported tensor bundle: {path}")


def _save_bundle(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    if path.suffix == ".safetensors":
        save_file({key: value.contiguous() for key, value in tensors.items()}, path)
    elif path.suffix in (".npz", ".npy"):
        arrays = {key: (value.float() if value.dtype == torch.bfloat16 else value).numpy()
                  for key, value in tensors.items()}
        if path.suffix == ".npz":
            np.savez(path, **arrays)
        elif len(arrays) == 1:
            np.save(path, next(iter(arrays.values())), allow_pickle=False)
        else:
            raise ValueError(".npy output requires exactly one tensor")
    else:
        raise ValueError(f"unsupported output bundle: {path}")


def add_calibflow_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base", type=Path, required=True, help="local base tensor bundle")
    parser.add_argument("--specialists", type=Path, nargs="+", required=True, help="4–16 local tensor bundles")
    parser.add_argument("--activations", type=Path, nargs="+", help="frozen-base inputs in specialist order")
    parser.add_argument("--general-activations", type=Path, help="frozen-base inputs for the general anchor")
    parser.add_argument("--lambda-gen", type=float, help="anchor strength (1 with general inputs, otherwise 0)")
    parser.add_argument("--time-horizon", type=float, default=2.5, help="width-normalized flow horizon")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_calibflow_options(parser)
    parser.add_argument("--tensor", action="append", help="merge only this tensor (repeatable); copy other keys")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    paths = [args.base, *args.specialists, *(args.activations or [])]
    if args.general_activations is not None:
        paths.append(args.general_activations)
    if not 4 <= len(args.specialists) <= 16 or (args.activations and len(args.activations) != len(args.specialists)):
        parser.error("pass 4–16 specialists and, optionally, the same number of activation bundles")
    if args.out.resolve() in {path.resolve() for path in paths}:
        parser.error("--out must be separate from the input bundles")
    with ExitStack() as stack:
        keys, base = stack.enter_context(open_tensor_bundle(args.base))
        specialists = [stack.enter_context(open_tensor_bundle(p))[1] for p in args.specialists]
        activations = [stack.enter_context(open_tensor_bundle(p))[1] for p in args.activations or []]
        general = (stack.enter_context(open_tensor_bundle(args.general_activations))[1]
                   if args.general_activations is not None else None)
        if args.tensor and (missing := set(args.tensor).difference(keys)):
            parser.error(f"unknown base tensors: {', '.join(sorted(missing))}")
        merged = {}
        for key in keys:
            value = base(key)
            if (args.tensor is None and value.ndim == 2 and value.is_floating_point()) or (
                args.tensor is not None and key in args.tensor
            ):
                value = calibflow_merge(
                    value, [read(key) for read in specialists], [read(key) for read in activations] or None,
                    general=general(key) if general is not None else None,
                    lambda_gen=args.lambda_gen, time_horizon=args.time_horizon,
                )
            merged[key] = value
        _save_bundle(args.out, merged)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
