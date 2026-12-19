"""Tests for scripts/det_reduce.py: fixed-order, batch-invariant row sums.

The Triton kernel is run through Triton's CPU interpreter in a subprocess
(``TRITON_INTERPRET=1`` must be set before triton is imported), so no GPU is
needed; the test is skipped where triton is not installed.
"""
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

SCRIPTS = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import det_reduce as dr  # noqa: E402

HAS_TRITON = importlib.util.find_spec("triton") is not None
# CI sets DET_REDUCE_REQUIRE_TRITON=1 so a missing triton install fails
# the kernel tests instead of silently skipping them (see ci.yml).
REQUIRE_TRITON = os.environ.get("DET_REDUCE_REQUIRE_TRITON") == "1"

needs_triton = pytest.mark.skipif(
    not HAS_TRITON and not REQUIRE_TRITON, reason="triton is not installed"
)


def _f32(*vals):
    return torch.tensor(vals, dtype=torch.float32)


def test_tree_order_is_the_documented_one():
    """tile 4: (a + b) + (c + d), then the blocks fold left to right."""
    a, b, c, d = 1e8, 1.0, -1e8, 1.0
    x = _f32(a, b, c, d).view(1, 4)
    expect = (_f32(a) + _f32(b)) + (_f32(c) + _f32(d))
    assert dr.fixed_tree_sum(x, tile=4).item() == expect.item()
    # a different association gives a different float32 sum, so the check bites
    left_fold = ((_f32(a) + _f32(b)) + _f32(c)) + _f32(d)
    assert left_fold.item() != expect.item()

    blocks = _f32(1e8, 1.0, -1e8, 1.0, 5.0, 6.0, 7.0, 8.0).view(1, 8)
    first = (_f32(1e8) + _f32(1.0)) + (_f32(-1e8) + _f32(1.0))
    second = (_f32(5.0) + _f32(6.0)) + (_f32(7.0) + _f32(8.0))
    assert dr.fixed_tree_sum(blocks, tile=4).item() == (_f32(0.0) + first + second).item()


def test_ragged_tail_is_zero_padded_not_reassociated():
    x = torch.randn(3, 11, generator=torch.Generator().manual_seed(1))
    padded = torch.nn.functional.pad(x, (0, 5))
    assert torch.equal(dr.fixed_tree_sum(x, tile=8), dr.fixed_tree_sum(padded, tile=8))


def test_sum_is_close_to_the_exact_sum():
    x = torch.randn(4, 1000, generator=torch.Generator().manual_seed(2))
    got = dr.fixed_tree_sum(x, tile=64)
    assert torch.allclose(got, x.double().sum(1).float(), atol=1e-4)


@pytest.mark.parametrize("rows,cols,tile", [(1, 1, 2), (5, 64, 64), (9, 500, 64), (4, 513, 256)])
def test_batch_invariance_alone_split_and_full(rows, cols, tile):
    x = torch.randn(rows, cols, generator=torch.Generator().manual_seed(3)) * 10
    res = dr.batch_invariant(lambda t: dr.fixed_tree_sum(t, tile), x)
    assert res == {"bitwise": True, "mismatched": 0}


def test_batch_invariant_catches_a_row_count_dependent_order():
    """Negative control: pick the tile from the batch size, the way a tiled
    kernel does, and the same row reduces differently depending on company."""
    x = torch.randn(8, 300, generator=torch.Generator().manual_seed(4)) * 100

    def varying(t):
        return dr.fixed_tree_sum(t, tile=2 if t.shape[0] == 1 else 128)

    res = dr.batch_invariant(varying, x)
    assert res["bitwise"] is False and res["mismatched"] > 0


@pytest.mark.parametrize("tile", [0, 1, 3, 100])
def test_bad_tile_is_rejected(tile):
    with pytest.raises(ValueError, match="power of two"):
        dr.fixed_tree_sum(torch.ones(2, 8), tile=tile)


def test_non_2d_input_is_rejected():
    with pytest.raises(ValueError, match="2-D"):
        dr.fixed_tree_sum(torch.ones(8))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_accumulates_in_the_input_dtype(dtype):
    x = torch.randn(2, 40, generator=torch.Generator().manual_seed(6)).to(dtype)
    out = dr.fixed_tree_sum(x, tile=16)
    assert out.dtype == dtype


def test_float64_arithmetic_stays_float64():
    x = torch.randn(2, 40, dtype=torch.float64)
    out = dr.fixed_tree_sum(x, tile=16)
    assert out.dtype == torch.float64
    assert dr.batch_invariant(lambda t: dr.fixed_tree_sum(t, 16), x)["bitwise"]


_TRITON_CHILD = textwrap.dedent("""
    import json, sys
    sys.path.insert(0, {scripts!r})
    import torch
    import det_reduce as dr
    out = []
    for rows, cols, tile, seed in [(5, 1, 2, 0), (7, 300, 256, 1), (4, 1000, 64, 2),
                                   (3, 513, 256, 3), (2, 8, 8, 4), (6, 4096, 128, 5)]:
        x = torch.randn(rows, cols, generator=torch.Generator().manual_seed(seed)) * 10
        ref = dr.fixed_tree_sum(x, tile)
        got = dr.triton_fixed_tree_sum(x, tile)
        out.append({{"shape": [rows, cols, tile], "equal": bool(torch.equal(ref, got)),
                    "bits_equal": bool((ref.view(torch.int32) == got.view(torch.int32)).all())}})
    bi = dr.batch_invariant(lambda t: dr.triton_fixed_tree_sum(t, 64),
                            torch.randn(7, 333, generator=torch.Generator().manual_seed(9)))
    print(json.dumps({{"cases": out, "batch_invariant": bi}}))
""")


@needs_triton
def test_triton_kernel_matches_the_reference_bit_for_bit_in_the_interpreter():
    env = dict(os.environ, TRITON_INTERPRET="1")
    proc = subprocess.run(
        [sys.executable, "-c", _TRITON_CHILD.format(scripts=str(SCRIPTS))],
        capture_output=True, text=True, env=env, timeout=240, check=False)
    assert proc.returncode == 0, proc.stderr[-2000:]
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert all(c["equal"] and c["bits_equal"] for c in res["cases"]), res
    assert res["batch_invariant"] == {"bitwise": True, "mismatched": 0}


@needs_triton
def test_triton_wrapper_rejects_non_float32_and_bad_tile():
    with pytest.raises(ValueError, match="float32"):
        dr.triton_fixed_tree_sum(torch.ones(2, 8, dtype=torch.float64))
    with pytest.raises(ValueError, match="power of two"):
        dr.triton_fixed_tree_sum(torch.ones(2, 8), tile=6)
