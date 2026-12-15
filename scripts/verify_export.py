#!/usr/bin/env python3
"""Pre-upload export-integrity gate (Joshua #12673).

Verifies every NON-floating-point tensor in the source checkpoint reached
the export artifact bit-exact — dtype, shape, and values. A bf16 cast on
load/save rounds integer PLE hash buffers (qwen4exp.ple.* primes > 2**24)
and corrupts them; this gate makes that failure unshippable.

    verify_export.py --base /path/to/base --export /path/to/merged
    verify_export.py --base /path/to/base --export /path/to/model.gguf

Exits 1 (FAIL) on any missing/mismatched/rounded integer tensor. Safetensors
exports are compared tensor-for-tensor. GGUF exports are checked by
searching GGUF integer metadata for the source's exact integer values —
the converter must carry them through, not quantize them away.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True,
                    help="source checkpoint dir (safetensors)")
    ap.add_argument("--export", required=True,
                    help="merged safetensors dir or .gguf file")
    args = ap.parse_args()

    base, export = Path(args.base), Path(args.export)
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
