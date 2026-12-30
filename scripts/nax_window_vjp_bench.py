#!/usr/bin/env python3
"""Time MLX's fused attention backward, with a window or an array mask, against the unfused graph (WB #335).

ml-explore/mlx#5214 added the fused backward for these calls and refuses it on GPUs with Neural Accelerators
(M5 family). A PR that drops the refusal has to show that the kernels are right, and also where they are the faster
path. That is not a given: on an M4 Max #5214 found array masks at head dim 256 a little slower than unfused. The
default grid is the one of its table (batch 1, 8 heads, window 512, bfloat16) plus head dim 512, which only NAX has:

    python3 scripts/nax_window_vjp_bench.py --json out/nax-window-bench.json

It needs an MLX built without the refusal, a GPU with nothing else on it, and default backward tiles: it does not
start with an ``MLX_SDPA_VJP_*`` variable set. "causal" has no window and is fused on NAX already, for comparison.

The baseline is not ``MLX_SDPA_VJP_FALLBACK=1``. That takes only the backward off the fused path. The forward
can still run fused (at head dim 64 and 128 it does), and the backward then computes an unfused forward of its own, so
the call pays for two. A refused call runs one unfused graph for both passes. ``unfused`` is that graph, written
out. Every run first compares it with the graph that the installed MLX builds, and stops when they differ.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import re
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx

MODES = ("causal", "causal_window", "window", "bool", "additive")
DTYPES = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}
WARMUP = 2


def unfused(q, k, v, *, scale: float, causal: bool, window: int, mask):
    """MLX's fallback (``mlx/fast.cpp``) for one KV head per query head and qL = kL, op for op."""
    scores = (mx.array(scale, q.dtype) * q) @ k.swapaxes(-1, -2)
    seen = None
    if causal or window > 0:
        at = mx.arange(q.shape[2])
        rows, columns = at[:, None], mx.arange(k.shape[2])[None]
        if window > 0:
            seen = mx.abs(rows - columns) < window
            if causal:
                seen = mx.logical_and(seen, rows >= columns)
        else:
            seen = rows >= columns
    else:
        seen = mx.broadcast_to(mask, scores.shape)
    some = None
    if seen.dtype == mx.bool_:
        some = mx.any(seen, axis=-1, keepdims=True)
        scores = mx.where(seen, scores, mx.array(mx.finfo(q.dtype).min, q.dtype))
    else:
        scores = scores + seen
    weights = mx.softmax(scores, axis=-1, precise=True)
    weights = mx.where(mx.isnan(weights), mx.array(0, q.dtype), weights)
    if some is not None:
        weights = mx.where(some, weights, mx.array(0, q.dtype))
    return weights @ v


def arms(mode: str, *, dim: int, length: int, window: int, dtype: str, fused: bool = True) -> tuple[Callable, Callable]:
    """(MLX's call, the unfused graph) for one mode, both as functions of q, k and v."""
    causal, window = mode.startswith("causal"), window if mode.endswith("window") else -1
    mask = None
    if mode in ("bool", "additive"):
        # Each query keeps its own key, so no row is empty.
        mask = mx.logical_or(mx.random.uniform(shape=(length, length)) < 0.5, mx.eye(length, dtype=mx.bool_))
        if mode == "additive":
            mask = mx.where(mask, mx.random.normal(mask.shape), -float("inf")).astype(DTYPES[dtype])
        mx.eval(mask)
    scale = dim ** -0.5
    forced = {"force_fused": True} if fused else {}

    def call(q, k, v):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, window_size=window,
                                                    mask="causal" if causal else mask, **forced)

    return call, lambda q, k, v: unfused(q, k, v, scale=scale, causal=causal, window=window, mask=mask)


def tensors(heads: int, length: int, dim: int, dtype: str) -> list[mx.array]:
    """q, k, v and the cotangent."""
    out = [mx.random.normal((1, heads, length, dim)).astype(DTYPES[dtype]) for _ in range(4)]
    mx.eval(out)
    return out


def step(attend: Callable, q, k, v, cotangent) -> list[mx.array]:
    """One forward and backward pass."""
    outs, grads = mx.vjp(attend, [q, k, v], [cotangent])
    return [*outs, *grads]


def graph(arrays: list[mx.array]) -> str:
    """The graph as text, with its node addresses numbered in order."""
    text = io.StringIO()
    mx.export_to_dot(text, *arrays)
    seen: dict[str, str] = {}
    return re.sub(r"\d{6,}", lambda m: seen.setdefault(m.group(), f"n{len(seen)}"), text.getvalue())


def drift(dtype: str) -> list[str]:
    """The modes for which ``unfused`` is not the graph, or not the values, of the installed MLX.

    It asks the CPU, which has no fused kernel, so MLX builds there what it builds for a call it refuses.
    """
    out = []
    with mx.stream(mx.cpu):
        for mode in MODES:
            inputs = tensors(2, 12, 8, dtype)
            theirs, ours = (step(f, *inputs) for f in arms(mode, dim=8, length=12, window=4, dtype=dtype, fused=False))
            if graph(theirs) != graph(ours) or not all(mx.array_equal(a, b).item() for a, b in zip(theirs, ours)):
                out.append(mode)
    return out


def measure(functions: dict[str, Callable], inputs: list[mx.array], reps: int) -> dict[str, dict]:
    """Times and peak memory of each function. They take turns, so a clock that drops hits all of them."""
    out: dict[str, dict] = {}
    for name, f in functions.items():
        for _ in range(WARMUP):
            mx.eval(step(f, *inputs))
        mx.reset_peak_memory()
        mx.eval(step(f, *inputs))
        out[name] = {"peak_gb": mx.get_peak_memory() / 1e9, "ms": []}
    for _ in range(reps):
        for name, f in functions.items():
            start = time.perf_counter()
            mx.eval(step(f, *inputs))
            out[name]["ms"].append(1e3 * (time.perf_counter() - start))
    return out


def row(mode: str, *, dim: int, length: int, window: int, heads: int, dtype: str, reps: int, fused: bool = True) -> dict:
    out = {"mode": mode, "dim": dim, "length": length}
    call, plain = arms(mode, dim=dim, length=length, window=window, dtype=dtype, fused=fused)
    try:
        out.update(measure({"fused": call, "unfused": plain}, tensors(heads, length, dim, dtype), reps))
    except ValueError as error:  # force_fused: MLX says why it has no fused kernel
        return {**out, "refused": str(error)}
    return {**out, "speedup": statistics.median(out["unfused"]["ms"]) / statistics.median(out["fused"]["ms"])}


def verdict(fused: list[float], unfused: list[float]) -> str:
    """Empty when fused is faster. A difference counts only when the middle halves of the times do not overlap."""
    (f1, _, f3), (u1, _, u3) = (statistics.quantiles(ms, n=4, method="inclusive") for ms in (fused, unfused))
    return "" if f3 < u1 else "fused is slower" if f1 > u3 else "too close to call"


def show(r: dict) -> str:
    head = f"{r['mode']:<14}{r['dim']:>4}{r['length']:>7}"
    if "refused" in r:
        return f"{head}  {r['refused']}"
    cells = "".join(f"{statistics.median(r[a]['ms']):>10.2f}{r[a]['peak_gb']:>7.2f}" for a in ("fused", "unfused"))
    return f"{head}{cells}{r['speedup']:>8.2f}x  {verdict(r['fused']['ms'], r['unfused']['ms'])}".rstrip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dims", type=int, nargs="+", default=[64, 128, 256, 512])
    parser.add_argument("--lengths", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dtype", choices=DTYPES, default="bfloat16")
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--fallback", action="store_true", help="do not force the fused kernels: tests this script only")
    parser.add_argument("--json", type=Path, help="write a receipt with every time here")
    args = parser.parse_args(argv)
    if min(*args.dims, *args.lengths, args.window, args.heads) < 1 or args.reps < 5:  # from 5 on, one slow run is
        parser.error("dims, lengths, window and heads must be at least 1, and reps at least 5")  # outside the quartiles

    tiles = sorted(name for name in os.environ if name.startswith("MLX_SDPA_VJP_"))
    if tiles:
        print(f"unset {', '.join(tiles)}: the times are for the default backward")
        return 2
    if not args.fallback and not mx.metal.is_available():
        print("no Metal GPU, so no fused kernel can run; --fallback tests the script only")
        return 2
    wrong = drift(args.dtype)
    if wrong:
        print(f"unfused() is not the graph of MLX {mx.__version__} for {', '.join(wrong)}: "
              "read the fallback in mlx/fast.cpp again")
        return 3

    nax = mx.metal.is_available() and mx.metal.is_nax_available()
    print(f"MLX {mx.__version__}, NAX {nax}, {args.dtype}, {args.heads} heads, window {args.window}, median of {args.reps}"
          + (" (fallback path: this says nothing about the kernels)" if args.fallback else ""))
    print(f"{'mode':<14}{'dim':>4}{'length':>7}{'fused ms':>10}{'GB':>7}{'unfused':>10}{'GB':>7}{'speedup':>9}")
    mx.random.seed(335)
    rows = []
    for mode in args.modes:
        for dim in args.dims:
            for length in args.lengths:
                rows.append(row(mode, dim=dim, length=length, window=args.window, heads=args.heads, dtype=args.dtype,
                                reps=args.reps, fused=not args.fallback))
                print(show(rows[-1]), flush=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "mlx": mx.__version__, "machine": platform.platform(), "device": mx.device_info(), "nax": nax,
            "fused": not args.fallback, "dtype": args.dtype, "heads": args.heads, "window": args.window,
            "env": {k: v for k, v in os.environ.items() if k.startswith("MLX_")}, "rows": rows}, indent=2) + "\n")
    return int(any("refused" in r for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
