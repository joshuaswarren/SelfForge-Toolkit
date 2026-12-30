#!/usr/bin/env python3
"""Compare calibrated and weight-only CalibFlow, TIES, and Linear-50 on held-out layer inputs."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch

from adapter_soup_lab import merge_linear, merge_ties
from calibflow_merge import add_calibflow_options, calibflow_merge, open_tensor_bundle


@dataclass
class MergeCase:
    base: torch.Tensor
    specialists: list[torch.Tensor]
    activations: list[torch.Tensor] | None
    heldout: list[torch.Tensor]
    general: torch.Tensor | None
    general_heldout: torch.Tensor | None


def synthetic_case(count: int, seed: int) -> MergeCase:
    """Overlapping shared directions and private skills at unequal update norms."""
    rng = torch.Generator().manual_seed(seed)
    out, width = 64, 128

    def normal(*shape):
        return torch.randn(shape, generator=rng)

    basis = torch.linalg.qr(normal(width, width)).Q.mT
    shared = basis[:3]
    base = normal(out, width) / width**0.5

    def inputs(n, primary, overlap):
        return normal(n, len(primary)) @ primary + overlap * (normal(n, len(shared)) @ shared) + 0.04 * normal(n, width)

    experts, calibration, heldout = [], [], []
    for i, strength in enumerate(torch.logspace(-0.4, 0.4, count)):
        private = basis[3 + 3 * i:6 + 3 * i]
        delta = (normal(out, 3) @ private + 0.7 * normal(out, 3) @ shared) / out**0.5
        experts.append(base + strength * (delta + 0.012 * normal(out, width)))
        calibration.append(inputs(96, private, 0.7))
        heldout.append(inputs(256, private, 0.7))
    general_axes = basis[-8:]
    return MergeCase(base, experts, calibration, heldout, inputs(96, general_axes, 0.9),
                     inputs(256, general_axes, 0.9))


def _metrics(merged: torch.Tensor, case: MergeCase) -> dict[str, float | None]:
    """Evaluate only on held-out rows, relative to the unmerged base/expert."""
    base = case.base.double()
    delta = merged.double() - base
    retention, interference = [], []
    for specialist, inputs in zip(case.specialists, case.heldout):
        rows = inputs.double().reshape(-1, base.shape[1])
        target = ((specialist.double() - base) @ rows.mT).flatten()
        predicted = (delta @ rows.mT).flatten()
        if target.norm() == 0:
            # There is no specialist gain over base to normalize against.
            continue
        retention.append((1 - (predicted - target).square().sum() / target.square().sum()).item())
        interference.append(1 - torch.nn.functional.cosine_similarity(predicted, target, dim=0).item())
    base_spectrum = torch.linalg.svdvals(base)
    spectral_drift = ((torch.linalg.svdvals(merged.double()) - base_spectrum).norm()
                      / base_spectrum.norm().clamp_min(1e-12)).item()
    general_drift = None
    if case.general_heldout is not None:
        rows = case.general_heldout.double().reshape(-1, base.shape[1])
        general_drift = ((delta @ rows.mT).norm() / (base @ rows.mT).norm().clamp_min(1e-12)).item()
    return {
        "task_retention": statistics.mean(retention) if retention else None,
        "worst_task_retention": min(retention, default=None),
        "spectral_drift": spectral_drift,
        "cosine_interference": statistics.mean(interference) if interference else None,
        "general_drift": general_drift,
    }


@torch.no_grad()
def benchmark_case(
    case: MergeCase, *, repeats: int = 5, density: float = 0.35,
    lambda_gen: float | None = None, time_horizon: float = 2.5,
) -> dict[str, dict[str, float | None]]:
    """Time warmed merges in alternating order and score all arms on the same held-out rows."""
    count = len(case.specialists)
    if len(case.heldout) != count:
        raise ValueError("provide one held-out input tensor per specialist")
    base = {"weight": case.base}
    experts = [{"weight": w} for w in case.specialists]
    def flow(activations):
        return calibflow_merge(case.base, case.specialists, activations, general=case.general,
                               lambda_gen=lambda_gen, time_horizon=time_horizon)

    methods = {"calibflow": lambda: flow(case.activations)}
    if case.activations is not None:
        # Keep the general anchor fixed to isolate the specialist activation metric.
        methods["calibflow-weight-only"] = lambda: flow(None)
    methods.update({
        "ties": lambda: merge_ties(experts, [1.0] * count, base_sd=base, density=density)[0]["weight"],
        "linear-50": lambda: merge_linear([base, *experts], [0.5] + [0.5 / count] * count)[0]["weight"],
    })
    results = {name: _metrics(merge(), case) for name, merge in methods.items()}
    timings = {name: [] for name in methods}
    for repeat in range(repeats):
        for name in (reversed(methods) if repeat % 2 else methods):
            start = perf_counter()
            weight = methods[name]()
            timings[name].append((perf_counter() - start) * 1e3)
            del weight
    for name, result in results.items():
        result["merge_ms"] = statistics.median(timings[name])
    return results


def _local_case(args: argparse.Namespace) -> MergeCase:
    def read(path: Path) -> torch.Tensor:
        with open_tensor_bundle(path) as (_, get):
            return get(args.tensor)

    return MergeCase(read(args.base), [read(p) for p in args.specialists],
                     [read(p) for p in args.activations] if args.activations else None,
                     [read(p) for p in args.heldout],
                     read(args.general_activations) if args.general_activations else None,
                     read(args.general_heldout) if args.general_heldout else None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    synthetic = modes.add_parser("synthetic", help="run generated multi-specialist tasks")
    synthetic.add_argument("--counts", nargs="+", type=int, choices=range(4, 17), default=[4, 8, 16])
    synthetic.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    synthetic.add_argument("--lambda-gen", type=float, default=1.0)
    synthetic.add_argument("--time-horizon", type=float, default=2.5)
    local = modes.add_parser("local", help="score a layer from existing local bundles")
    add_calibflow_options(local)
    local.add_argument("--tensor", default="weight", help="key shared by all bundles")
    local.add_argument("--heldout", nargs="+", type=Path, required=True, help="unseen specialist inputs, in order")
    local.add_argument("--general-heldout", type=Path, help="unseen general-domain inputs")
    for mode in (synthetic, local):
        mode.add_argument("--repeats", type=int, default=7)
        mode.add_argument("--threads", type=int, default=1)
        mode.add_argument("--ties-density", type=float, default=0.35)
    args = parser.parse_args(argv)
    if min(args.repeats, args.threads) < 1:
        parser.error("--repeats and --threads must be positive")
    torch.set_num_threads(args.threads)
    cases = ((seed, synthetic_case(count, seed)) for count in args.counts for seed in args.seeds) if (
        args.mode == "synthetic"
    ) else [(None, _local_case(args))]
    runs = [{
        "seed": seed, "specialists": len(case.specialists), "shape": list(case.base.shape),
        "methods": benchmark_case(case, repeats=args.repeats, density=args.ties_density,
                                  lambda_gen=args.lambda_gen, time_horizon=args.time_horizon),
    } for seed, case in cases]
    print(json.dumps({"mode": args.mode, "torch": torch.__version__, "platform": platform.platform(),
                      "threads": args.threads, "repeats": args.repeats, "ties_density": args.ties_density,
                      "lambda_gen": args.lambda_gen, "time_horizon": args.time_horizon, "runs": runs}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
