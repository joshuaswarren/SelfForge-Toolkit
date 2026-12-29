"""NumPy reference codecs for MXFP8, tiled E4M3FN, MXFP4 and GGML Q4_K.

Fresh encodes use deterministic min/max scaling, not a reproduction of the
GGML optimizer. Re-encodes keep the original lattice (scale and offset bytes)
and prefer the original code on a tie. The 4-bit re-encoders optionally choose
between adjacent codes using output and input subspace residuals.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BLOCK = 32
QK_K = 256
Q4K_BYTES = 144
E4M3_MAX = 448.0
E2M1_VALUES = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float64)
_codes = np.arange(127)
_exp, _mant = _codes >> 3, _codes & 7
_E4M3 = np.where(_exp == 0, _mant * 2.0**-9, (1 + _mant / 8) * np.exp2(_exp - 7))


class CodecError(ValueError):
    """Unsupported values or malformed native blocks."""


@dataclass(frozen=True)
class Blocks:
    """Raw native payloads: uint8 codes, plus UE8M0 bytes or FP32 tile scales."""

    shape: tuple[int, ...]
    codes: np.ndarray
    scales: np.ndarray


def _input(x: np.ndarray, block: int) -> np.ndarray:
    src = np.asarray(x)
    if src.ndim not in (1, 2) or not src.size or src.shape[-1] % block:
        raise CodecError(f"expected nonempty vector or matrix with row width divisible by {block}")
    if src.dtype.kind not in "fiu" or not np.isfinite(src).all():
        raise CodecError("expected finite real weights")
    out = src.astype(np.float64)
    if not np.isfinite(out).all():
        raise CodecError("weight outside reference FP64 range")
    return out


def _signed_grid(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sign = len(grid) if len(grid) == 8 else 128
    return np.r_[-grid[:0:-1], grid], np.r_[np.arange(len(grid)-1, 0, -1) | sign, np.arange(len(grid))]


def _mx_scales(groups: np.ndarray, exponent: int) -> np.ndarray:
    _, e = np.frexp(np.max(np.abs(groups), axis=-1))
    return np.clip(e - 1 - exponent + 127, 0, 254).astype(np.uint8)


def _read_mx(blocks: Blocks, *, fp4: bool) -> tuple[np.ndarray, np.ndarray]:
    width = BLOCK // 2 if fp4 else BLOCK
    codes, scales = blocks.codes, blocks.scales
    if (codes.dtype != np.uint8 or scales.dtype != np.uint8 or codes.ndim != 2
            or codes.shape != (scales.size, width) or scales.ndim != 1 or not scales.size
            or not blocks.shape or blocks.shape[-1] % BLOCK
            or np.prod(blocks.shape) != scales.size * BLOCK or np.any(scales == 255)):
        raise CodecError("invalid MX block payload or UE8M0 scale")
    if fp4:
        codes = np.stack((codes & 15, codes >> 4), axis=-1).reshape(-1, BLOCK)
    elif np.any((codes & 127) == 127):
        raise CodecError("non-finite E4M3FN code")
    return codes, np.exp2(scales.astype(np.float64) - 127)[:, None]


def _e4m3_encode(x: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Round scaled FP64 magnitudes directly to E4M3FN, ties to even."""
    with np.errstate(over="ignore"):
        mag = x / scale
    np.abs(mag, out=mag)
    np.minimum(mag, E4M3_MAX, out=mag)

    # Subnormals use a fixed step of 2**-9, including the round up to code 8.
    tiny = mag < 2.0**-6
    subnormal = np.rint(mag[tiny] * 512).astype(np.uint8)

    # For normals, round away the 49 excess fraction bits, then rebase the
    # exponent. Half minus one plus the retained low bit breaks ties to even.
    shift = 52 - 3
    words = mag.view(np.uint64)
    words += (words >> shift) & 1
    words += (1 << (shift - 1)) - 1
    words >>= shift
    words -= (1023 - 7) << 3
    codes = words.astype(np.uint8)
    codes[tiny] = subnormal
    return codes | (np.signbit(x).astype(np.uint8) << 7)


def mxfp8_encode(x: np.ndarray, *, original: Blocks | None = None) -> Blocks:
    arr = _input(x, BLOCK)
    groups = arr.reshape(-1, BLOCK)
    scales = _mx_scales(groups, 8) if original is None else original.scales
    old = None
    if original is not None:
        old, scale = _read_mx(original, fp4=False)
        if original.shape != arr.shape:
            raise CodecError("shape changed during MXFP8 re-encode")
    else:
        scale = np.exp2(scales.astype(np.float64) - 127)[:, None]
    codes = _e4m3_encode(groups, scale)
    if old is not None:
        old_x = _decode_codes(old, _E4M3, 128) * scale
        new_x = _decode_codes(codes, _E4M3, 128) * scale
        codes = np.where(np.abs(old_x - groups) <= np.abs(new_x - groups), old, codes)
    return Blocks(arr.shape, codes, scales.copy())


def _decode_codes(codes: np.ndarray, grid: np.ndarray, sign: int) -> np.ndarray:
    return np.copysign(grid[codes & (sign - 1)], np.where(codes & sign, -1., 1.))


def mxfp8_decode(container: Blocks) -> np.ndarray:
    codes, scale = _read_mx(container, fp4=False)
    return (_decode_codes(codes, _E4M3, 128) * scale).reshape(container.shape)


def _tiles(a: np.ndarray) -> np.ndarray:
    m, n = a.shape
    return a.reshape(m // BLOCK, BLOCK, n // BLOCK, BLOCK).transpose(0, 2, 1, 3)


def _fp8_scale(blocks: Blocks) -> np.ndarray:
    if (blocks.codes.dtype != np.uint8 or blocks.codes.ndim != 2 or blocks.codes.shape != blocks.shape
            or not blocks.codes.size or any(n % BLOCK for n in blocks.shape)
            or blocks.scales.dtype != np.float32
            or blocks.scales.shape != tuple(n // BLOCK for n in blocks.shape)
            or not np.isfinite(blocks.scales).all() or np.any(blocks.scales < 0)
            or np.any((blocks.codes & 127) == 127)):
        raise CodecError("invalid block FP8 payload or scale")
    return blocks.scales.astype(np.float64)[..., None, None]


def block_fp8_encode(x: np.ndarray, *, original: Blocks | None = None) -> Blocks:
    """E4M3FN with one FP32 scale per 32×32 tile; preserve supplied scale bytes."""
    arr = _input(x, BLOCK)
    if arr.ndim != 2 or arr.shape[0] % BLOCK:
        raise CodecError("block FP8 needs a matrix with complete 32×32 tiles")
    tiles = _tiles(arr)
    if original is None:
        with np.errstate(over="ignore"):
            scales = (np.max(np.abs(tiles), axis=(-2, -1)) / E4M3_MAX).astype(np.float32)
        if not np.isfinite(scales).all():
            raise CodecError("FP8 tile scale overflows FP32")
        scale = scales.astype(np.float64)[..., None, None]
    else:
        scale = _fp8_scale(original)
        if original.shape != arr.shape:
            raise CodecError("shape changed during FP8 re-encode")
        scales = original.scales
    codes = _e4m3_encode(tiles, np.where(scale == 0, 1, scale))
    if original is not None:
        old = _tiles(original.codes)
        old_err = np.abs(_decode_codes(old, _E4M3, 128) * scale - tiles)
        new_err = np.abs(_decode_codes(codes, _E4M3, 128) * scale - tiles)
        codes = np.where(old_err <= new_err, old, codes)
    return Blocks(arr.shape, codes.transpose(0, 2, 1, 3).reshape(arr.shape), scales.copy())


def block_fp8_decode(container: Blocks) -> np.ndarray:
    scale = _fp8_scale(container)
    tiles = _tiles(_decode_codes(container.codes, _E4M3, 128)) * scale
    return tiles.transpose(0, 2, 1, 3).reshape(container.shape)


def _pack_fp4(codes: np.ndarray) -> np.ndarray:
    return codes[:, 0::2] | (codes[:, 1::2] << 4)


def mxfp4_encode(x: np.ndarray) -> Blocks:
    arr = _input(x, BLOCK)
    groups = arr.reshape(-1, BLOCK)
    scales = _mx_scales(groups, 2)
    scale = np.exp2(scales.astype(np.float64) - 127)[:, None]
    with np.errstate(over="ignore"):
        mag = np.minimum(np.abs(groups / scale), E2M1_VALUES[-1])
    right = np.clip(np.searchsorted(E2M1_VALUES, mag), 1, len(E2M1_VALUES) - 1)
    left = right - 1
    dlo, dhi = mag - E2M1_VALUES[left], E2M1_VALUES[right] - mag
    codes = np.where((dhi < dlo) | ((dhi == dlo) & (right % 2 == 0)), right, left).astype(np.uint8)
    codes |= np.signbit(groups).astype(np.uint8) * 8
    return Blocks(arr.shape, _pack_fp4(codes), scales)


def mxfp4_decode(container: Blocks) -> np.ndarray:
    codes, scale = _read_mx(container, fp4=True)
    return (_decode_codes(codes, E2M1_VALUES, 8) * scale).reshape(container.shape)


def _k_decode(data: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not data or len(data) % Q4K_BYTES:
        raise CodecError("Q4_K needs complete 144-byte superblocks")
    raw = np.frombuffer(data, dtype=np.uint8).reshape(-1, Q4K_BYTES)
    d, dm = raw[:, :4].copy().view('<f2').astype(np.float64).T
    if not np.isfinite(d).all() or not np.isfinite(dm).all():
        raise CodecError("non-finite Q4_K scale")
    a, b, c = np.split(raw[:, 4:16], 3, axis=1)
    sc = np.concatenate((a & 63, (a >> 6) * 16 + (c & 15)), axis=1)
    mn = np.concatenate((b & 63, (b >> 6) * 16 + (c >> 4)), axis=1)
    payload = raw[:, 16:].reshape(-1, 4, 32)
    codes = np.stack((payload & 15, payload >> 4), axis=2).reshape(-1, 8, 32)
    return raw[:, :16], codes, (d[:, None] * sc)[..., None], (-dm[:, None] * mn)[..., None]


def _k_pack(headers: np.ndarray, codes: np.ndarray) -> bytes:
    pairs = codes.reshape(-1, 4, 2, 32)
    packed = pairs[:, :, 0] | (pairs[:, :, 1] << 4)
    return np.concatenate((headers, packed.reshape(-1, 128)), axis=1).tobytes()


def q4_k_encode(x: np.ndarray) -> bytes:
    arr = _input(x, QK_K)
    groups = arr.reshape(-1, 8, 32)
    low = np.minimum(groups.min(axis=-1), 0)
    high = np.maximum(groups.max(axis=-1), 0)
    with np.errstate(over="ignore"):
        local = high / 15 - low / 15
        scales = np.stack((local.max(axis=1) / 63, -low.min(axis=1) / 63), axis=1).astype('<f2')
    if not np.isfinite(scales).all():
        raise CodecError("Q4_K super scale overflows FP16")
    d, dm = scales.astype(np.float64).T[..., None]
    sc = np.clip(np.rint(local / np.where(d, d, 1)), 0, 63).astype(np.uint8)
    mn = np.clip(np.rint(-low / np.where(dm, dm, 1)), 0, 63).astype(np.uint8)
    headers = np.concatenate((scales.view(np.uint8), sc[:, :4] | ((sc[:, 4:] >> 4) << 6),
                              mn[:, :4] | ((mn[:, 4:] >> 4) << 6),
                              (sc[:, 4:] & 15) | ((mn[:, 4:] & 15) << 4)), axis=1)
    step = d * sc
    q = np.rint((groups + (dm * mn)[..., None]) / np.where(step, step, 1)[..., None])
    return _k_pack(headers, np.clip(q, 0, 15).astype(np.uint8))


def q4_k_decode(data: bytes) -> np.ndarray:
    _, codes, scale, offset = _k_decode(data)
    return (scale * codes + offset).reshape(-1)


def _coordinate_batches(n_rows, n_cols, use_u, use_v):
    if not use_v:  # Only columns share state: all columns of a row can go together.
        for i in range(n_rows):
            yield slice(i, i + 1), slice(None)
    elif not use_u:  # Only rows share state.
        for j in range(n_cols):
            yield slice(None), slice(j, j + 1)
    else:
        for level in range(n_rows + n_cols - 1):
            first = max(0, level - n_cols + 1)
            stop = min(n_rows, level + 1)
            last_col = level - stop + 1
            yield slice(first, stop), slice(level - first, last_col - 1 if last_col else None, -1)


def _row_dot(a, b):
    # Batch independent vector dots, keeping each vector's original stride
    # and matmul's dot reduction instead of replacing it with an einsum/sum.
    return (a[:, None, :] @ b[:, :, None])[:, 0, 0]


def _scalar_flips(err, delta, immutable, u, v, penalty):
    """Keep the original sparse traversal for tiny or mostly fixed edits."""
    ru = u.T @ err if u is not None else None
    rv = err @ v if v is not None else None
    switched = np.zeros(err.shape, dtype=bool)
    coordinates = np.where(~immutable)
    for _ in range(3):
        improved = False
        for i, j in zip(*coordinates):
            d = delta[i, j] * (-1 if switched[i, j] else 1)
            gain = d * (2 * err[i, j] + d)
            if ru is not None:
                col = u[i]
                gain += penalty * d * (2 * (ru[:, j] @ col) + d * (col @ col))
            if rv is not None:
                row = v[j]
                gain += penalty * d * (2 * (rv[i] @ row) + d * (row @ row))
            if gain < 0:
                improved = True
                switched[i, j] = not switched[i, j]
                err[i, j] += d
                if ru is not None:
                    ru[:, j] += d * u[i]
                if rv is not None:
                    rv[i] += d * v[j]
        if not improved:
            break
    return switched


def _wavefront_flips(err, delta, immutable, u, v, penalty):
    """Coordinate descent with the same per-row and per-column update order."""
    ru = u.T @ err if u is not None else None
    rv = err @ v if v is not None else None
    u2 = _row_dot(u, u) if u is not None else None
    v2 = _row_dot(v, v) if v is not None else None
    switched = np.zeros(err.shape, dtype=bool)
    rows, cols = (np.arange(size) for size in err.shape)
    batches = list(_coordinate_batches(*err.shape, u is not None, v is not None))

    # A coordinate only reads/writes its row residual RV and column
    # residual UᵀR. Anti-diagonals have no repeated rows or columns, and
    # still visit every row left-to-right and every column top-to-bottom.
    for _ in range(3):
        improved = False
        for rs, cs in batches:
            i, j = np.broadcast_arrays(rows[rs], cols[cs])
            active = ~immutable[i, j]
            if not active.any():
                continue
            d = delta[i, j] * np.where(switched[i, j], -1, 1)
            gain = d * (2 * err[i, j] + d)
            if ru is not None:
                gain += penalty * d * (2 * _row_dot(ru[:, cs].T, u[rs]) + d * u2[rs])
            if rv is not None:
                gain += penalty * d * (2 * _row_dot(rv[rs], v[cs]) + d * v2[cs])
            flip = active & (gain < 0)
            if not flip.any():
                continue
            improved = True
            i, j, d = i[flip], j[flip], d[flip]
            switched[i, j] = ~switched[i, j]
            err[i, j] += d
            if ru is not None:
                ru[:, j] += d * u[i].T
            if rv is not None:
                rv[i] += d[:, None] * v[j]
        if not improved:
            break
    return switched


def _coordinate_flips(err, delta, immutable, u, v, penalty):
    n_rows, n_cols = err.shape
    n_batches = n_rows if v is None else n_cols if u is None else n_rows + n_cols - 1
    movable = err.size - np.count_nonzero(immutable)
    # Below an average of eight movable cells per batch, gathering sparse
    # coordinates costs less than staging a full set of batched dot products.
    solve = _scalar_flips if movable <= 8 * n_batches else _wavefront_flips
    return solve(err, delta, immutable, u, v, penalty)


def _bilateral(target, old, scale, offset, lattice, codebook, u, v, penalty):
    """Adjacent bracketing codes; accept a flip only if the joint objective strictly drops."""
    x = np.atleast_2d(target)
    scale, offset, old = (np.broadcast_to(a, target.shape).reshape(x.shape) for a in (scale, offset, old))
    if not np.isfinite(penalty) or penalty < 0:
        raise CodecError("bilateral penalty must be finite and nonnegative")
    bases = []
    for basis, size in ((u, x.shape[0]), (v, x.shape[1])):
        if basis is not None:
            basis = np.asarray(basis, dtype=np.float64)
            if basis.ndim != 2 or basis.shape[0] != size or not np.isfinite(basis).all():
                raise CodecError("invalid bilateral basis")
        bases.append(basis)
    u, v = bases
    # Q4_K permits negative stored d; normalize in the original code order.
    with np.errstate(over="ignore"):
        z = np.clip((x - offset) / np.where(scale != 0, scale, 1), lattice[0], lattice[-1])
    hi = np.clip(np.searchsorted(lattice, z), 1, len(lattice) - 1)
    lo = hi - 1
    dlo, dhi = np.abs(z - lattice[lo]), np.abs(z - lattice[hi])
    take_hi = (dhi < dlo) | ((dhi == dlo) & (codebook[hi] == old))
    near, other = np.where(take_hi, hi, lo), np.where(take_hi, lo, hi)
    first, second = codebook[near], codebook[other]
    old_values = np.zeros(int(codebook.max()) + 1)
    old_values[codebook] = lattice
    # Check in decoded space, not after dividing by an affine scale: the
    # inverse can land an ulp off even when the target is the original value.
    preserve = (scale == 0) | (x == scale * old_values[old] + offset)
    immutable = preserve | (z == lattice[near])
    first = np.where(preserve, old, first)
    if (u is None and v is None) or penalty == 0 or immutable.all():
        return first.reshape(target.shape)
    err = scale * old_values[first] + offset - x
    delta = scale * (lattice[other] - lattice[near])
    switched = _coordinate_flips(err, delta, immutable, u, v, penalty)
    return np.where(switched, second, first).reshape(target.shape)


def mxfp4_reencode(target, original: Blocks, *, u=None, v=None, penalty: float = 40) -> Blocks:
    """Absorb an edit on the original lattice, optionally with UᵀR and RV penalties."""
    x = _input(target, BLOCK)
    if x.shape != original.shape:
        raise CodecError("shape changed during MXFP4 re-encode")
    old, scale = _read_mx(original, fp4=True)
    grid, codes = _signed_grid(E2M1_VALUES)
    out = _bilateral(x, old.reshape(x.shape), np.broadcast_to(scale, old.shape).reshape(x.shape),
                     0., grid, codes, u, v, penalty)
    return Blocks(x.shape, _pack_fp4(out.astype(np.uint8).reshape(-1, BLOCK)), original.scales.copy())


def q4_k_reencode(target, original: bytes, *, u=None, v=None, penalty: float = 40) -> bytes:
    """Absorb an edit without changing any Q4_K scale or minimum bits."""
    x = _input(target, QK_K)
    headers, old, scale, offset = _k_decode(original)
    if x.size != old.size:
        raise CodecError("size changed during Q4_K re-encode")
    step = np.broadcast_to(scale, old.shape).reshape(x.shape)
    bias = np.broadcast_to(offset, old.shape).reshape(x.shape)
    out = _bilateral(x, old.reshape(x.shape), step, bias, np.arange(16), np.arange(16), u, v, penalty)
    return _k_pack(headers, out.astype(np.uint8).reshape(old.shape))
