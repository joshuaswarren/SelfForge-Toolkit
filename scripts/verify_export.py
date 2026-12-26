#!/usr/bin/env python3
"""Pre-upload export-integrity gate (Joshua #12673).

Verifies every NON-floating-point tensor in the source checkpoint reached
the export artifact bit-exact — dtype, shape, and values. A bf16 cast on
load/save rounds integer PLE hash buffers (qwen4exp.ple.* primes > 2**24)
and corrupts them; this gate makes that failure unshippable.

    verify_export.py --base /path/to/base --export /path/to/merged
    verify_export.py --base /path/to/base --export /path/to/model.gguf
    verify_export.py --export /path/to/model.gguf  (base-less bf16-grid audit)

Exits 1 (FAIL) on any missing/mismatched/rounded integer tensor. Safetensors
exports are compared tensor-for-tensor. GGUF exports are checked by
searching GGUF integer metadata for the source's exact integer values —
the converter must carry them through, not quantize them away.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def bf16_round_i64(x: int) -> int:
    """IEEE bf16 round-to-nearest-even of an integer, as int.

    int64 -> bf16 -> int64 is the COS-878 corruption mechanism: PLE hash
    constants that survived a blanket bf16 cast land exactly on the bf16
    value grid, while the true constants are odd primes, which bf16 can
    never represent above 2**8.
    """
    if x == 0:
        return 0
    sign = -1 if x < 0 else 1
    a = abs(x)
    e = a.bit_length() - 1
    if e <= 7:
        return x
    shift = e - 7
    q, r = divmod(a, 1 << shift)
    half = 1 << (shift - 1)
    if r > half or (r == half and q & 1):
        q += 1
    if q == 1 << 8:
        q >>= 1
        shift += 1
    return sign * (q << shift)


def iter_safetensors_ints(d: Path):
    """Yield (name, tensor) for every non-float tensor in dir's shards."""
    from safetensors import safe_open

    for shard in sorted(Path(d).glob("*.safetensors")):
        with safe_open(str(shard), framework="pt") as fp:
            for k in fp.keys():
                t = fp.get_tensor(k)
                if not t.is_floating_point():
                    yield k, t


def check_safetensors(base: Path, export: Path) -> list[str]:
    import torch

    errs = []
    exported = {}
    for shard in sorted(export.glob("*.safetensors")):
        from safetensors import safe_open
        with safe_open(str(shard), framework="pt") as fp:
            for k in fp.keys():
                exported[k] = fp.get_tensor(k)

    n = 0
    for name, src in iter_safetensors_ints(base):
        n += 1
        dst = exported.get(name)
        if dst is None:
            errs.append(f"MISSING integer tensor: {name}")
        elif dst.dtype != src.dtype:
            errs.append(f"DTYPE {name}: {src.dtype} -> {dst.dtype}")
        elif dst.shape != src.shape:
            errs.append(f"SHAPE {name}: {tuple(src.shape)} -> {tuple(dst.shape)}")
        elif not torch.equal(dst, src):
            n_diff = int((dst != src).sum())
            errs.append(f"VALUES {name}: {n_diff} element(s) differ "
                        f"(e.g. {src.flatten()[0].item()} vs "
                        f"{dst.flatten()[0].item()})")
    print(f"compared {n} integer tensors, {len(exported)} total in export")
    return errs


def check_gguf(base: Path, export: Path) -> list[str]:
    """Every distinct integer value stored in the base's integer tensors
    must appear verbatim in the GGUF's integer metadata."""
    from gguf import GGUFReader

    need = set()
    for _, t in iter_safetensors_ints(base):
        need.update(int(v) for v in t.flatten().tolist())
    if not need:
        print("base has no integer tensors; GGUF check vacuous")
        return []

    reader = GGUFReader(str(export))
    have = set()
    for f in reader.fields.values():
        for v in f.parts:
            try:
                ints = v.tolist()
            except AttributeError:
                continue
            if isinstance(ints, list):
                have.update(i for i in ints if isinstance(i, int))
            elif isinstance(ints, int):
                have.add(ints)

    missing = need - have
    if missing:
        sample = sorted(missing)[:8]
        return [f"GGUF metadata missing {len(missing)} integer value(s) "
                f"from base integer tensors (e.g. {sample}) — likely "
                f"rounded to bf16 or dropped upstream"]
    print(f"verified {len(need)} distinct integer values present "
          f"in GGUF metadata")
    return []


def audit_gguf(export: Path) -> list[str]:
    """Base-less audit for the COS-878 bf16-grid signature.

    Every qwen4exp.ple.* integer constant above 256 that is exactly
    bf16-representable means the buffer round-tripped through bf16: the
    true constants are odd primes (per-head vocab sizes, 45-bit hash
    multipliers), and bf16 cannot represent an odd integer above 2**8.
    Catches artifacts exported before the integrity gate existed without
    needing the base checkpoint on disk.
    """
    from gguf import GGUFReader

    reader = GGUFReader(str(export))
    arch = ""
    ple: dict[str, list[int]] = {}
    ple_keys = ("qwen4exp.ple.layer_multipliers",
                "qwen4exp.ple.head_offsets",
                "qwen4exp.ple.head_vocab_sizes")
    for k, f in reader.fields.items():
        if k == "general.architecture":
            arch = f.parts[-1].tobytes().decode("utf-8", "replace")
        if k in ple_keys:
            vals = []
            kinds = set()
            for p in f.parts:
                kind = getattr(getattr(p, "dtype", None), "kind", None)
                kinds.add(kind if kind is not None else type(p).__name__)
                if kind not in ("i", "u"):
                    continue
                for raw in p.reshape(-1).tolist():
                    v = int(raw)
                    if v > 256:
                        vals.append(v)
            ple[k] = (vals, kinds)
    if arch != "qwen4exp" or not ple:
        return []
    errs = []
    for k, (vals, kinds) in ple.items():
        if not vals or kinds - {"i", "u"}:
            # The field is present but nothing readable survived the int
            # filter (float-typed PLE metadata, packed non-scalar parts, or
            # all values <= 256). Reporting PASS here would claim "no
            # bf16-grid corruption" on constants the audit never read —
            # an unreadable PLE field is itself corruption evidence.
            errs.append(
                f"PLE-UNREADABLE {k}: field is present but no integer "
                f"constants above 256 were readable (part kinds "
                f"{sorted(kinds)}); a qwen4exp PLE metadata field must be "
                f"integer-typed — unreadable metadata is itself evidence "
                f"of corruption, not a clean audit")
        elif all(bf16_round_i64(v) == v for v in vals):
            errs.append(
                f"BF16-GRID {k}: all {len(vals)} stored values are exactly "
                f"bf16-representable (e.g. {vals[0]}) — PLE hash constants "
                f"were round-tripped through bf16; re-export from a "
                f"post-fix merged checkpoint")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None,
                    help="source checkpoint dir (safetensors); omit to "
                         "audit a .gguf against the bf16-grid signature "
                         "alone (COS-878)")
    ap.add_argument("--export", required=True,
                    help="merged safetensors dir or .gguf file")
    args = ap.parse_args()

    export = Path(args.export)
    if args.base is None:
        if export.suffix != ".gguf" or not export.is_file():
            print("FAIL: --base omitted requires an existing .gguf export")
            return 1
        errs = audit_gguf(export)
        if errs:
            print("EXPORT AUDIT: FAIL")
            for e in errs:
                print(f"  {e}")
            return 1
        print("EXPORT AUDIT: PASS (no bf16-grid corruption in PLE metadata)")
        return 0

    base = Path(args.base)
    if not base.is_dir():
        print(f"FAIL: base dir not found: {base}")
        return 1

    if export.is_dir():
        errs = check_safetensors(base, export)
    elif export.suffix == ".gguf":
        errs = check_gguf(base, export)
    else:
        print(f"FAIL: export must be a safetensors dir or .gguf: {export}")
        return 1

    if errs:
        print("EXPORT INTEGRITY: FAIL")
        for e in errs:
            print(f"  {e}")
        return 1
    print("EXPORT INTEGRITY: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
