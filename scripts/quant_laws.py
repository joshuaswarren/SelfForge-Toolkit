#!/usr/bin/env python3
"""Quant-physics-lab laws, enforced at plan time (workbook #206).

Pure stdlib — no torch, no modelopt. One place for the release-quant
rules every caller must satisfy; policy stays with the callers (same
split as scripts/winners_curse.py).

Law 2 — rotation gate: a Walsh-Hadamard-family transform is only sound
on MXFP4 (block 32, E8M0 block scales). On NVFP4 (block 16, E4M3
micro-scales) the rotation must be refused: NVFP4's two-level E4M3
scaling is designed to track per-block outlier structure, which the
rotation deliberately destroys — and scale-quantization error on the
E4M3 factor multiplies every element of the rotated block. MXFP4's
E8M0 scale is a bare power of two, so the transform composes with it
without a representable-precision term on the scale itself.

Scale default: affine quant scales default to FP16 over BF16 where the
backend supports both — ten mantissa bits versus seven keeps sub-normal
block amax ratios exact; BF16's extra exponent range is wasted on a
per-block scale.

CLI (plan-time lint, exit 1 on a Law 2 violation):

    python3 scripts/quant_laws.py check \
        --format nvfp4 --block-size 16 --scale-dtype e4m3 \
        --transform hadamard
"""
from __future__ import annotations

import argparse
import json
import sys

SCHEMA = "quant-laws/1"

# Format contracts: (block size, block-scale dtype, rotation_ok).
FORMATS = {
    "nvfp4": {"block_size": 16, "scale_dtype": "e4m3", "rotation_ok": False},
    "mxfp4": {"block_size": 32, "scale_dtype": "e8m0", "rotation_ok": True},
}

# Walsh-Hadamard-family transform names the gate recognizes. Aliases cover
# the spellings recipes and upstream configs use; matching is
# case/underscore/space-insensitive.
ROTATION_TRANSFORMS = frozenset({
    "hadamard", "walsh-hadamard", "fwht", "random-hadamard",
    "randomized-hadamard", "rht", "quarot", "spinquant", "had128",
})


class QuantLawError(ValueError):
    """A declared quant plan violates a quant-physics-lab law."""


def _norm(name: str | None) -> str | None:
    if name is None:
        return None
    return name.strip().lower().replace("_", "-").replace(" ", "-")


def is_rotation(transform: str | None) -> bool:
    """True when `transform` names a Walsh-Hadamard-family rotation."""
    n = _norm(transform)
    return bool(n) and n != "none" and n in ROTATION_TRANSFORMS


def enforce_law2(fmt: str, transform: str | None = None,
                 block_size: int | None = None,
                 scale_dtype: str | None = None) -> dict:
    """Validate a quant plan against Law 2; return the resolved format spec.

    With no rotation transform the plan always passes; the returned spec
    echoes the format's contract. With a Walsh-Hadamard-family transform
    the plan must be exactly MXFP4 block-32 E8M0 — anything else (NVFP4
    B16/E4M3, an unknown format, or a format/block/scale mismatch) raises
    QuantLawError naming the law.
    """
    f = _norm(fmt)
    spec = FORMATS.get(f)
    if spec is None:
        # Fail closed on unknown formats only when a rotation is
        # requested — we cannot prove the rotation is sound on a format
        # we do not know. Without a transform there is nothing to gate.
        if is_rotation(transform):
            raise QuantLawError(
                f"quant-physics-lab Law 2: refusing {_norm(transform)!r} "
                f"on unknown format {fmt!r} — rotations are allowed on "
                f"MXFP4 B32/E8M0 only (known: {sorted(FORMATS)})")
        return {"format": f}
    resolved = {"format": f, **spec}
    if not is_rotation(transform):
        return resolved
    if (block_size is not None and block_size != spec["block_size"]) or (
            scale_dtype is not None
            and _norm(scale_dtype) != spec["scale_dtype"]):
        raise QuantLawError(
            f"quant-physics-lab Law 2: {f} contract is "
            f"B{spec['block_size']}/{spec['scale_dtype'].upper()}, got "
            f"B{block_size}/{scale_dtype}")
    if not spec["rotation_ok"]:
        raise QuantLawError(
            f"quant-physics-lab Law 2: refusing {_norm(transform)!r} on "
            f"{f.upper()} B{spec['block_size']}/"
            f"{spec['scale_dtype'].upper()} — Walsh-Hadamard rotations are "
            f"allowed on MXFP4 B32/E8M0 only")
    return resolved


def default_scale_dtype(requested: str | None = None,
                        supported=("fp16", "bf16")) -> str:
    """Resolve an affine-quant scale dtype: FP16 preferred, BF16 fallback.

    `requested` wins when the caller pinned a dtype (validated against
    `supported`). Otherwise FP16 where supported — 10 mantissa bits vs
    BF16's 7 — else BF16, else QuantLawError when neither is available.
    """
    avail = {_norm(s) for s in supported}
    if requested is not None and _norm(requested) not in (None, "auto"):
        r = _norm(requested)
        if r not in avail:
            raise QuantLawError(
                f"affine scale dtype {requested!r} not supported "
                f"(supported: {sorted(avail)})")
        return r
    for pick in ("fp16", "bf16"):
        if pick in avail:
            return pick
    raise QuantLawError(
        f"no usable affine scale dtype in supported set {sorted(avail)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="law-check one quant plan")
    c.add_argument("--format", required=True, help="nvfp4 | mxfp4")
    c.add_argument("--block-size", type=int, default=None)
    c.add_argument("--scale-dtype", default=None,
                   help="block micro-scale dtype (e4m3 | e8m0)")
    c.add_argument("--transform", default=None,
                   help="rotation transform, e.g. hadamard; omit/none = off")
    c.add_argument("--affine-scale-dtype", default=None,
                   help="requested affine scale dtype; auto resolves "
                        "fp16 over bf16")
    c.add_argument("--scale-dtype-supported", default="fp16,bf16",
                   help="comma list the backend supports")
    a = ap.parse_args(argv)

    try:
        resolved = enforce_law2(a.format, a.transform, a.block_size,
                                a.scale_dtype)
        affine = default_scale_dtype(
            a.affine_scale_dtype,
            supported=tuple(s for s in a.scale_dtype_supported.split(",")
                            if s.strip()))
    except QuantLawError as exc:
        print(json.dumps({"schema": SCHEMA, "ok": False,
                          "error": str(exc)}, indent=1))
        return 1
    print(json.dumps({"schema": SCHEMA, "ok": True, "resolved": resolved,
                      "affine_scale_dtype": affine}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
