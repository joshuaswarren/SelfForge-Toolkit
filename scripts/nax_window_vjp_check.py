#!/usr/bin/env python3
"""Check MLX's fused attention with a window or an array mask on a real GPU, forward and backward (WB #335).

ml-explore/mlx#5214 added a fused backward for these calls and left it off on GPUs with Neural
Accelerators (M5 family) "until their separate forward path is validated". This is that validation, to be
run on an M5 Max with an MLX built from `main` plus `docs/wb335-nax-ungate.patch`:

    python3 scripts/nax_window_vjp_check.py --json out/nax-window.json

The shapes are those of `steel_attention_nax_harness.py --cover nax`: they run every windowed branch
combination of the kernels. Each one gets two checks per head dim, dtype and mask:

* **Probe.** With q = 0 every visible key has the same weight, so a one-hot V reads the kernel's mask back
  key by key, and a one-hot cotangent reads it back from the backward pass. There the weight is
  exp(0 - logsumexp), so a wrong logsumexp shows as a weight other than 1 / (number of visible keys). One wrong
  key in one row is a miss here. In a relative error over a whole gradient it can stay under the 5e-2 that
  a bfloat16 test has to allow.
* **Random values.** Output and gradients against a float32 reference with the mask written out, with the
  tolerances of MLX's own `test_sdpa_grad_window_and_mask`.

float32 runs twice. With `MLX_ENABLE_TF32` on, MLX's default, it takes the NAX kernel and keeps about 10 mantissa
bits, so it gets float16's tolerance. With it off it takes the steel kernel, also on an M5. MLX's own tests turn
it off (`python/tests/conftest.py`), so they never run float32 through the NAX kernel.

`force_fused=True` makes MLX raise instead of falling back, so a pass means that the fused path ran.
`--fallback` drops it: that checks this script and its reference on any machine, not the kernels.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

# Small tiles, so that the backward skips whole tiles at these lengths. Read when MLX first asks.
os.environ.setdefault("MLX_SDPA_VJP_BQ", "32")
os.environ.setdefault("MLX_SDPA_VJP_BK", "16")
os.environ["MLX_SDPA_VJP_FALLBACK"] = "0"
os.environ["MLX_ENABLE_TF32"] = "0"  # the reference stays exact; `_tf32` turns it on around a call

import mlx.core as mx  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import steel_attention_nax_harness as harness  # noqa: E402

DTYPES = {"float32": mx.float32, "float32_tf32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}
TOLERANCE = {"float32": 1e-4, "float32_tf32": 1e-2, "float16": 1e-2, "bfloat16": 5e-2}
MASKS = ("none", "bool", "additive")
HEADS, KV_HEADS, BATCH = 4, 2, 2


def _tf32(dtype: str):
    """MLX is lazy: evaluate inside this, or the kernel is picked after it ends."""
    return mx.config.scoped_update(MLX_ENABLE_TF32=int(dtype == "float32_tf32"))


def visible_keys(case: harness.Case, mask: str) -> tuple[mx.array, mx.array | None]:
    """(which keys each query sees ``[qL, kL]``, the array mask to pass). Each query keeps its own key."""
    rows = harness.reference_visible(case.qL, case.kL, do_causal=case.do_causal, window_size=case.window_size)
    window = mx.array([[bool(row >> c & 1) for c in range(case.kL)] for row in rows])
    if mask == "none":
        return window, None
    own = mx.arange(case.kL)[None] == (mx.arange(case.qL) + case.kL - case.qL)[:, None]
    keep = (mx.random.uniform(shape=(case.qL, case.kL)) < 0.5) | own
    return window & keep, keep


def attention(q, k, v, *, scale: float, case: harness.Case, array_mask, fused: bool):
    return mx.fast.scaled_dot_product_attention(
        q, k, v, scale=scale, window_size=case.window_size,
        mask="causal" if case.do_causal else array_mask, **({"force_fused": True} if fused else {}))


def reference(q, k, v, *, scale: float, visible, bias=None):
    k, v = (mx.repeat(x, q.shape[1] // x.shape[1], axis=1) for x in (k, v))
    scores = (q @ k.swapaxes(-1, -2)) * scale
    if bias is not None:
        scores = scores + bias
    return mx.softmax(mx.where(visible, scores, -float("inf")), axis=-1) @ v


def _misses(weights, visible, tolerance: float) -> str | None:
    """What is wrong with ``[qL, kL]`` weights that should be 1/n on the n visible keys and 0 elsewhere."""
    seen = weights != 0
    wrong = mx.argmax((seen != visible).reshape(-1)).item()
    row, key = divmod(wrong, visible.shape[1])
    if (seen[row, key] != visible[row, key]).item():
        return f"query {row} {'sees' if seen[row, key].item() else 'misses'} key {key}"
    off = mx.abs(weights * visible.sum(-1, keepdims=True) - visible).max().item()
    return None if off <= tolerance else f"a weight is off by {off:.2g} of itself"  # NaN is off as well


def probe(case: harness.Case, dim: int, dtype: str, array_mask, visible, *, fused: bool) -> list[str]:
    """Read the mask back from the output and from dV."""
    def one_hot(length: int, start: int):
        return (mx.arange(length)[:, None] == mx.arange(start, start + dim)[None]).astype(DTYPES[dtype])[None, None]

    zero = {n: mx.zeros((1, 1, n, dim), DTYPES[dtype]) for n in (case.qL, case.kL)}
    if array_mask is not None and array_mask.dtype != mx.bool_:
        array_mask = mx.where(array_mask == -float("inf"), array_mask, mx.zeros_like(array_mask))

    def run(v):
        return attention(zero[case.qL], zero[case.kL], v, scale=1.0, case=case, array_mask=array_mask, fused=fused)

    with _tf32(dtype):
        forward = mx.concatenate([run(one_hot(case.kL, at))[0, 0] for at in range(0, case.kL, dim)], axis=-1)
        backward = mx.concatenate([mx.vjp(run, [zero[case.kL]], [one_hot(case.qL, at)])[1][0][0, 0]
                                   for at in range(0, case.qL, dim)], axis=-1).T
        mx.eval(forward, backward)
    out = []
    for name, weights, shape in (("output", forward, case.kL), ("dv", backward, case.qL)):
        weights = weights[:, :shape] if name == "output" else weights[:shape]
        miss = _misses(weights.astype(mx.float32), visible, 1e-3 if dtype == "float32" else 1e-2)
        if miss:
            out.append(f"probe {name}: {miss}")
    return out


def random_values(case: harness.Case, dim: int, dtype: str, array_mask, visible, *, fused: bool) -> list[str]:
    def draw(heads: int, length: int):
        return mx.random.normal((BATCH, heads, length, dim)).astype(DTYPES[dtype])

    q, k, v, cotangent = draw(HEADS, case.qL), draw(KV_HEADS, case.kL), draw(KV_HEADS, case.kL), draw(HEADS, case.qL)
    scale = dim ** -0.5
    additive = array_mask is not None and array_mask.dtype != mx.bool_
    bias = array_mask.astype(mx.float32) if additive else None
    with _tf32(dtype):
        plain = attention(q, k, v, scale=scale, case=case, array_mask=array_mask, fused=fused)  # the inference path
        outs, grads = mx.vjp(lambda *x: attention(*x, scale=scale, case=case, array_mask=array_mask, fused=fused),
                             [q, k, v], [cotangent])
        mx.eval(plain, outs, grads)
    want_outs, want = mx.vjp(lambda *x: reference(*x, scale=scale, visible=visible, bias=bias),
                             [x.astype(mx.float32) for x in (q, k, v)], [cotangent.astype(mx.float32)])
    one_key = bool((visible.sum(-1) == 1).all().item())
    out = []
    for name, got, ref in zip(("inference output", "output", "dq", "dk", "dv"),
                              (plain, outs[0], *grads), (want_outs[0], want_outs[0], *want)):
        # With one visible key per query dq and dk are zero, so rounding noise is measured against dv.
        size = mx.linalg.norm(want[2] if one_key and name in ("dq", "dk") else ref)
        error = (mx.linalg.norm(got.astype(mx.float32) - ref) / size).item()
        if not error <= TOLERANCE[dtype]:  # not `>`: a NaN has to fail
            out.append(f"{name}: relative error {error:.2g} over {TOLERANCE[dtype]:g}")
    return out


def check(case: harness.Case, dim: int, dtype: str, mask: str, *, fused: bool = True,
          told: harness.Case | None = None) -> list[str]:
    """Every problem of one call. ``told`` hands MLX another case than the reference gets, for the tests."""
    if case.do_causal and mask != "none":
        raise ValueError("MLX takes a causal mask or an array mask, not both")
    visible, keep = visible_keys(case, mask)
    array_mask = keep
    if mask == "additive":
        array_mask = mx.where(keep, mx.random.normal(keep.shape), -float("inf")).astype(DTYPES[dtype])
    told = told or case
    return (probe(told, dim, dtype, array_mask, visible, fused=fused)
            + random_values(told, dim, dtype, array_mask, visible, fused=fused))


def plan() -> list[tuple[harness.Case, int, str, str]]:
    """The covering shapes, at every head dim that reaches the NAX kernel with their block size."""
    dims = {harness.BLOCK_SIZES[name]: served for name, _, served in harness.BACKENDS["nax"]}
    return [(case, dim, dtype, mask)
            for case in harness.minimal_cover(harness.edge_cases("nax"))
            for dim in dims[case.bq, case.bk] for dtype in DTYPES
            for mask in (MASKS[:1] if case.do_causal else MASKS)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fallback", action="store_true", help="do not force the fused kernels: tests this script only")
    parser.add_argument("--limit", type=int, help="run only the first N checks")
    parser.add_argument("--json", type=Path, help="write a receipt here")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:  # 0 checks would pass, and -1 would leave out the last one
        parser.error(f"--limit must be at least 1, got {args.limit}")

    nax = mx.metal.is_available() and mx.metal.is_nax_available()
    if not args.fallback and not nax:
        print("this GPU has no Neural Accelerators, so the NAX kernels cannot run; --fallback tests the script only")
        return 2
    mx.random.seed(335)
    failed, todo = [], plan()[:args.limit]
    for case, dim, dtype, mask in todo:
        try:
            problems = check(case, dim, dtype, mask, fused=not args.fallback)
        except ValueError as error:  # force_fused: MLX says why it has no fused kernel
            problems = [str(error)]
        if problems:
            failed.append({"qL": case.qL, "kL": case.kL, "window": case.window_size, "causal": case.do_causal,
                           "dim": dim, "dtype": dtype, "mask": mask, "problems": problems})
            print("FAIL", json.dumps(failed[-1]))
    receipt = {"mlx": mx.__version__, "machine": platform.platform(), "nax": nax, "fused": not args.fallback,
               "read_against": harness.REVISIONS["main"], "checks": len(todo), "failed": failed}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"{len(todo) - len(failed)} of {len(todo)} checks passed on MLX {mx.__version__}"
          + (" (fallback path: this says nothing about the kernels)" if args.fallback else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
