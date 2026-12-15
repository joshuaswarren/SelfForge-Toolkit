"""Integer-tensor integrity helpers shared by the merge/export scripts.

Joshua #12673: a blanket dtype cast on load/save rounds integer PLE
hash buffers (qwen4exp.ple.* primes > 2**24) — e.g. 10000019 ->
10027008 as bf16. Only floating-point tensors may ever be cast;
integer buffers must pass through bit-exact.
"""
from __future__ import annotations

from pathlib import Path


def cast_floats_only(model, dtype) -> int:
    """Cast every floating-point parameter/buffer to `dtype` in place.

    Returns the number of tensors cast. Integer tensors are untouched.
    """
    n = 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.is_floating_point() and t.dtype != dtype:
            t.data = t.data.to(dtype)
            n += 1
    return n


def restore_integer_tensors(model, base_dir: Path) -> int:
    """Re-copy every non-floating-point tensor from the source
    safetensors into `model` bit-exact. Repairs any upstream code path
    that applied a dtype cast indiscriminately. Returns tensors fixed.
    """
    from safetensors import safe_open

    live = dict(model.named_parameters()) | dict(model.named_buffers())
    fixed = 0
    for shard in sorted(Path(base_dir).glob("*.safetensors")):
        with safe_open(str(shard), framework="pt") as fp:
            for k in fp.keys():
                t = fp.get_tensor(k)
                if not t.is_floating_point() and k in live:
                    live[k].data = t.to(live[k].device)
                    fixed += 1
    return fixed
