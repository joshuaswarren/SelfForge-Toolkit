#!/usr/bin/env python3
"""Matched CPU ABBA benchmark for CalibFlow optimizations vs a baseline commit."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

if __package__:
    from . import bench_calibflow_merge as bcm
    from . import calibflow_merge as cm_after
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import bench_calibflow_merge as bcm
    import calibflow_merge as cm_after


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_baseline(baseline_path: Path | None, base_ref: str):
    if baseline_path is not None:
        return _load_module("calibflow_merge_before", baseline_path)
    repo_root = Path(__file__).resolve().parents[1]
    src = subprocess.check_output(
        ["git", "show", f"{base_ref}:scripts/calibflow_merge.py"],
        cwd=repo_root,
        text=True,
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(src)
        tmp_path = Path(tmp.name)
    try:
        return _load_module("calibflow_merge_before", tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _abba(fn_before, fn_after, blocks: int) -> dict[str, float]:
    fn_before()
    fn_after()
    cpu_a, cpu_b, wall_a, wall_b = [], [], [], []
    for _ in range(blocks):
        for arm in (0, 1, 1, 0):
            c0, w0 = time.process_time(), time.perf_counter()
            if arm == 0:
                fn_before()
            else:
                fn_after()
            dc = (time.process_time() - c0) * 1e3
            dw = (time.perf_counter() - w0) * 1e3
            if arm == 0:
                cpu_a.append(dc)
                wall_a.append(dw)
            else:
                cpu_b.append(dc)
                wall_b.append(dw)
    mc_a, mc_b = statistics.median(cpu_a), statistics.median(cpu_b)
    mw_a, mw_b = statistics.median(wall_a), statistics.median(wall_b)
    return {
        "before_cpu_ms": mc_a,
        "after_cpu_ms": mc_b,
        "cpu_speedup": mc_a / mc_b,
        "before_wall_ms": mw_a,
        "after_wall_ms": mw_b,
        "wall_speedup": mw_a / mw_b,
    }


def _make_case(kind: str, out_dim: int, width: int, count: int, act_rows: int, seed: int):
    if kind == "synthetic":
        case = bcm.synthetic_case(count, seed)
        return case.base, case.specialists, case.activations, case.general
    rng = torch.Generator().manual_seed(seed)
    base = torch.randn((out_dim, width), generator=rng) / width**0.5
    specialists = [
        base + (0.05 + 0.02 * i) * torch.randn((out_dim, width), generator=rng) / out_dim**0.5
        for i in range(count)
    ]
    acts = [torch.randn((act_rows, width), generator=rng) for _ in range(count)]
    general = torch.randn((act_rows, width), generator=rng)
    return base, specialists, acts, general


DEFAULT_WORKLOADS = (
    ("synth K=4  64x128  n=96", "synthetic", 64, 128, 4, 96),
    ("synth K=8  64x128  n=96", "synthetic", 64, 128, 8, 96),
    ("synth K=16 64x128  n=96", "synthetic", 64, 128, 16, 96),
    ("dual  K=4  48x768  n=24", "random", 48, 768, 4, 24),
    ("dual  K=4  64x1024 n=24", "random", 64, 1024, 4, 24),
    ("dual  K=4  64x2048 n=24", "random", 64, 2048, 4, 24),
    ("dual  K=8  64x1024 n=24", "random", 64, 1024, 8, 24),
    ("sq    K=4 256x256  n=24", "random", 256, 256, 4, 24),
    ("sq    K=4 512x512  n=24", "random", 512, 512, 4, 24),
    ("tall  K=4 512x256  n=24", "random", 512, 256, 4, 24),
    ("tall  K=4 1024x256 n=24", "random", 1024, 256, 4, 24),
    ("wide  K=4 256x1024 n=24", "random", 256, 1024, 4, 24),
    ("wide  K=8 128x1024 n=24", "random", 128, 1024, 8, 24),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="path to baseline calibflow_merge.py")
    parser.add_argument("--base-ref", default="origin/main", help="git ref if --baseline is omitted")
    parser.add_argument("--blocks", type=int, default=5, help="ABBA blocks per workload (2*blocks samples/arm)")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--json", action="store_true", help="emit JSON instead of Markdown")
    args = parser.parse_args(argv)
    if min(args.blocks, args.threads) < 1:
        parser.error("--blocks and --threads must be positive")

    torch.set_num_threads(args.threads)
    cm_before = _load_baseline(args.baseline, args.base_ref)
    rows_out = []

    if not args.json:
        print(
            f"Python {platform.python_version()}, PyTorch {torch.__version__}, "
            f"{args.threads} CPU thread, {args.blocks} ABBA blocks ({2 * args.blocks} samples/arm)"
        )
        print(
            "| Workload | Path | Before CPU ms | After CPU ms | CPU speedup | Wall speedup | Max FP32 diff | Max FP64 diff |"
        )
        print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")

    for name, kind, out_d, width, k, act_rows in DEFAULT_WORKLOADS:
        base, specs, acts, gen = _make_case(kind, out_d, width, k, act_rows, args.seed)
        fc = act_rows + k * (out_d + act_rows)
        path_kind = "dual" if fc < width else "dense"

        out_a = cm_before.calibflow_merge(base, specs, acts, general=gen)
        out_b = cm_after.calibflow_merge(base, specs, acts, general=gen)
        diff32 = (out_a - out_b).abs().max().item()
        assert diff32 < 1e-4, f"{name}: FP32 diff {diff32} too large"

        diff64: float | None = None
        if width <= 1024 and out_d <= 512:
            out_a64 = cm_before.calibflow_merge(
                base.double(), [s.double() for s in specs], [x.double() for x in acts], general=gen.double()
            )
            out_b64 = cm_after.calibflow_merge(
                base.double(), [s.double() for s in specs], [x.double() for x in acts], general=gen.double()
            )
            diff64 = (out_a64 - out_b64).abs().max().item()
            assert diff64 < 1e-11, f"{name}: FP64 diff {diff64} too large"

        stats = _abba(
            lambda: cm_before.calibflow_merge(base, specs, acts, general=gen),
            lambda: cm_after.calibflow_merge(base, specs, acts, general=gen),
            args.blocks,
        )
        row = {
            "workload": name,
            "path": path_kind,
            "max_fp32_diff": diff32,
            "max_fp64_diff": diff64,
            **stats,
        }
        rows_out.append(row)
        if not args.json:
            d64_s = f"{diff64:.2e}" if diff64 is not None else "n/a"
            print(
                f"| {name} | {path_kind} | {stats['before_cpu_ms']:.2f} | {stats['after_cpu_ms']:.2f} | "
                f"{stats['cpu_speedup']:.2f}x | {stats['wall_speedup']:.2f}x | {diff32:.2e} | {d64_s} |",
                flush=True,
            )

    if args.json:
        print(
            json.dumps(
                {
                    "platform": platform.platform(),
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "threads": args.threads,
                    "blocks": args.blocks,
                    "base_ref": str(args.baseline) if args.baseline else args.base_ref,
                    "workloads": rows_out,
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
