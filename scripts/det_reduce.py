"""Batch-invariant, fixed-order row reductions (torch reference + Triton kernel).

The property Invariant-kernel (github.com/bytedance/Invariant-kernel, MIT)
builds its ``Prefill == Decode == Train`` guarantee on is: a reduction's
association order is a function of the row's length only, never of how many
rows are in the call, how they are tiled across the grid, or which engine ran
it. This module is a small portable statement of that property, written from
the algorithm (no upstream code), that runs on CPU and any CUDA part:

* ``fixed_tree_sum`` (torch reference): each row is cut into ``tile`` wide
  blocks from column 0; a block is summed with a pairwise tree over adjacent
  elements (zero padded to a power of two, adding +0.0 never changes a sum);
  the block partials are folded left to right. Every output element depends
  only on its own row.
* ``triton_fixed_tree_sum``: the same order in one Triton program per row, so
  the grid size never enters the arithmetic. Needs ``triton``; on CPU run it
  with ``TRITON_INTERPRET=1``.

Honest scope: this fixes the order of one reduction. It does not make a model
forward batch-invariant (matmul, attention and norm kernels carry their own
orders; that is the upstream plugin's job on SM100) and it does not claim the
Triton and torch outputs match a vendor library's ``sum``.
"""
import torch

try:  # triton is optional: the torch reference and the gate never need it
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised where triton is absent
    triton = None
    tl = None

DEFAULT_TILE = 256


def _check_tile(tile: int) -> int:
    if tile < 2 or tile & (tile - 1):
        raise ValueError(f"tile must be a power of two >= 2, got {tile}")
    return tile


def _tree_sum_block(block: torch.Tensor) -> torch.Tensor:
    """Pairwise tree over adjacent elements of the last dim (a power of two)."""
    while block.shape[-1] > 1:
        block = block[..., 0::2] + block[..., 1::2]
    return block[..., 0]


def fixed_tree_sum(x: torch.Tensor, tile: int = DEFAULT_TILE) -> torch.Tensor:
    """Row sums of a 2-D tensor in the fixed order described above.

    Arithmetic runs in ``x.dtype`` (no hidden upcast) so the result is exactly
    what an in-dtype kernel following the same tree would produce.
    """
    _check_tile(tile)
    if x.dim() != 2:
        raise ValueError("fixed_tree_sum expects a 2-D [rows, cols] tensor")
    rows, cols = x.shape
    acc = torch.zeros(rows, dtype=x.dtype, device=x.device)
    for start in range(0, cols, tile):
        block = x[:, start:start + tile]
        pad = tile - block.shape[1]
        if pad:
            block = torch.nn.functional.pad(block, (0, pad))
        acc = acc + _tree_sum_block(block)
    return acc


if triton is not None:

    @triton.jit
    def _fixed_tree_sum_kernel(x_ptr, out_ptr, cols, stride_row,
                               TILE: tl.constexpr, LEVELS: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, TILE)
        acc = 0.0
        for start in range(0, cols, TILE):
            idx = start + offs
            vals = tl.load(x_ptr + row * stride_row + idx, mask=idx < cols,
                           other=0.0)
            for lvl in tl.static_range(LEVELS):
                half = TILE >> (lvl + 1)
                pair = tl.reshape(vals, (half, 2))
                vals = tl.sum(pair, axis=1)
            acc = acc + tl.sum(vals, axis=0)
        tl.store(out_ptr + row, acc)

    def triton_fixed_tree_sum(x: torch.Tensor, tile: int = DEFAULT_TILE) -> torch.Tensor:
        """Same order as ``fixed_tree_sum`` in a Triton program per row.

        float32 only (the kernel accumulates in the load dtype, which is what
        the reference does); the final ``tl.sum`` over a one-element vector is
        an identity.
        """
        _check_tile(tile)
        if x.dim() != 2 or x.dtype != torch.float32:
            raise ValueError("triton_fixed_tree_sum expects a 2-D float32 tensor")
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty(rows, dtype=x.dtype, device=x.device)
        _fixed_tree_sum_kernel[(rows,)](
            x, out, cols, x.stride(0), TILE=tile, LEVELS=tile.bit_length() - 1)
        return out

else:  # pragma: no cover

    def triton_fixed_tree_sum(x: torch.Tensor, tile: int = DEFAULT_TILE) -> torch.Tensor:
        raise RuntimeError("triton is not installed; use fixed_tree_sum")


def _bit_mismatches(a: torch.Tensor, b: torch.Tensor) -> int:
    ints = {torch.float32: torch.int32, torch.float64: torch.int64}
    if a.dtype in ints:
        a, b = a.view(ints[a.dtype]), b.view(ints[b.dtype])
    return int((a != b).sum())


def batch_invariant(fn, x: torch.Tensor, splits=(2, 3)) -> dict:
    """Check ``fn`` (rows -> one value per row) returns the same bits for a row
    alone, for the rows cut into ``splits`` chunks, and for the full batch."""
    full = fn(x)
    mismatched = 0
    for n in splits:
        chunks = [c for c in torch.tensor_split(x, n, dim=0) if c.shape[0]]
        mismatched += _bit_mismatches(torch.cat([fn(c) for c in chunks]), full)
    singles = torch.cat([fn(x[i:i + 1]) for i in range(x.shape[0])])
    mismatched += _bit_mismatches(singles, full)
    return {"bitwise": mismatched == 0, "mismatched": mismatched}
