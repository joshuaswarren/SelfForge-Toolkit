"""Offline parity against independently constructed native-format vectors."""
import struct
from dataclasses import replace

import numpy as np
import pytest

from scripts import quant_bilateral_codecs as qc


def test_mxfp8_ieee_style_grid_known_codes():
    raw = np.zeros((1, 32), dtype=np.uint8)
    raw[0, :8] = [0x01, 0x07, 0x08, 0x38, 0x7E, 0xFE, 0x80, 0xB8]
    block = qc.Blocks((32,), raw, np.array([127], dtype=np.uint8))
    dec = qc.mxfp8_decode(block)
    np.testing.assert_equal(dec[:8], [2**-9, 7 * 2**-9, 2**-6, 1, 448, -448, -0., -1])
    assert np.signbit(dec[6])
    np.testing.assert_equal(qc.mxfp8_encode(dec, original=block).codes, raw)
    with pytest.raises(qc.CodecError, match="E4M3FN"):
        qc.mxfp8_decode(replace(block, codes=np.full_like(raw, 0x7f)))
    with pytest.raises(qc.CodecError, match="UE8M0"):
        qc.mxfp8_decode(replace(block, scales=np.array([255], dtype=np.uint8)))


@pytest.mark.parametrize("tiled", [False, True])
def test_fp8_every_rounding_boundary_and_adjacent_float64_values(tiled):
    lower = np.arange(126)
    exponent = lower >> 3
    mantissa = lower & 7
    grid = np.r_[np.ldexp(np.where(exponent, 8 + mantissa, mantissa),
                          np.maximum(exponent, 1) - 10), 448.]
    midpoint = (grid[:-1] + grid[1:]) / 2
    magnitude = np.r_[grid, np.column_stack((
        np.nextafter(midpoint, 0), midpoint, np.nextafter(midpoint, np.inf),
    )).ravel(), 2.0**20]
    rounded = np.r_[np.arange(127), np.column_stack((
        lower, lower + (lower & 1), lower + 1,
    )).ravel(), 126]
    shape = (32, 32)
    target = np.resize(np.r_[magnitude, -magnitude], shape)[:, ::-1]
    expected = np.resize(np.r_[rounded, rounded | 128], shape)[:, ::-1]
    if tiled:
        original = qc.Blocks(shape, np.full(shape, 126, np.uint8), np.ones((1, 1), np.float32))
        result = qc.block_fp8_encode(target, original=original)
    else:
        original = qc.Blocks(shape, np.full(shape, 126, np.uint8), np.full(32, 127, np.uint8))
        result = qc.mxfp8_encode(target, original=original)
    np.testing.assert_array_equal(result.codes, expected)
    np.testing.assert_array_equal(result.scales, original.scales)


def test_mxfp8_reencode_keeps_original_on_ties_and_preserves_underflow_sign():
    old = np.tile(np.array([0x01, 0x02, 0x00, 0x80], dtype=np.uint8), (1, 8))
    original = qc.Blocks((32,), old, np.array([127], dtype=np.uint8))
    target = np.tile([3 * 2.0**-10, 3 * 2.0**-10, -0., 0.], 8)
    np.testing.assert_array_equal(qc.mxfp8_encode(target, original=original).codes, old)
    tiny = np.tile([-np.nextafter(0., 1.), np.nextafter(0., 1.), -0., 0.], 8)
    large_scale = replace(original, codes=np.full_like(old, 126), scales=np.array([254], dtype=np.uint8))
    result = qc.mxfp8_encode(tiny, original=large_scale)
    np.testing.assert_array_equal(result.codes, np.tile([[0x80, 0x00, 0x80, 0x00]], (1, 8)))


def test_mxfp8_scale_is_shared_and_error_handles_saturation():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(11, 64)) * np.repeat(np.exp2(np.arange(-11, 11)), 32).reshape(11, 64)
    block = qc.mxfp8_encode(x)
    scale = np.exp2(block.scales.astype(float) - 127)
    dec = qc.mxfp8_decode(block)
    assert dec.shape == x.shape
    scaled = np.abs(x.reshape(-1, 32) / scale[:, None])
    err = np.abs(dec - x).reshape(-1, 32) / scale[:, None]
    np.testing.assert_array_less(err, np.maximum(np.minimum(scaled, 448) / 16, 2**-10)
                                   + np.maximum(scaled - 448, 0) + 1e-10)


def test_fp8_tiled_scales_do_not_cross_tile_boundaries():
    x = np.repeat(np.repeat([[448., -224.], [112., 0.]], 32, axis=0), 32, axis=1)
    block = qc.block_fp8_encode(x)
    np.testing.assert_equal(block.scales, [[1., .5], [.25, 0.]])
    np.testing.assert_equal(qc.block_fp8_decode(block), x)
    raw = block.codes.copy()
    raw[32:, 32:] = 0xfe  # arbitrary finite codes under a zero scale
    zero_tile = replace(block, codes=raw)
    reencoded = qc.block_fp8_encode(qc.block_fp8_decode(zero_tile), original=zero_tile)
    np.testing.assert_equal(reencoded.codes, raw)
    np.testing.assert_equal(reencoded.scales, block.scales)


def test_fp8_tiled_random_error_against_representable_resolution():
    x = np.random.default_rng(5).normal(size=(32, 64))
    data = qc.block_fp8_encode(x)
    scale = np.repeat(np.repeat(data.scales, 32, axis=0), 32, axis=1)
    dec = qc.block_fp8_decode(data)
    np.testing.assert_array_less(np.abs(dec - x), np.maximum(np.abs(x) / 16, scale * 2**-10) + 1e-8)


def test_mxfp4_known_nibbles_and_tie_round_even():
    x = np.tile([0, -.5, 1, -1.5, 2, 3, -4, 6], 4)
    block = qc.mxfp4_encode(x)
    np.testing.assert_equal(block.scales, [127])
    np.testing.assert_equal(block.codes[0], [0x90, 0xB2, 0x54, 0x7E] * 4)
    np.testing.assert_equal(qc.mxfp4_decode(block), x)
    x[0:2] = [.75, 1.25]
    np.testing.assert_equal(qc.mxfp4_decode(qc.mxfp4_encode(x))[0:2], [1, 1])


def test_q4_k_external_layout_fixture():
    # GGML's first four scale/min integers use the low six bits of bytes 0..7.
    # Last four use those bytes' top bits and the last four bytes' low/high nibbles.
    header = struct.pack('<ee', .5, .25) + bytes.fromhex('c102834445c6870891a2b3c4')
    raw = header + b''.join(bytes([payload]) * 32 for payload in (0xe3, 0xd4, 0xc5, 0xb6))
    sc = np.array([1, 2, 3, 4, 49, 2, 35, 20])
    minimum = np.array([5, 6, 7, 8, 25, 58, 43, 12])
    q = np.array([3, 14, 4, 13, 5, 12, 6, 11])
    expected = np.repeat(.5 * sc * q - .25 * minimum, 32)
    np.testing.assert_equal(qc.q4_k_decode(raw), expected)
    assert qc.q4_k_reencode(expected, raw) == raw


@pytest.mark.parametrize("constant", [0., -3.25, 3.25])
def test_q4_k_preserves_constant_to_fp16_scale_accuracy(constant):
    raw = qc.q4_k_encode(np.full(256, constant))
    assert len(raw) == 144
    np.testing.assert_allclose(qc.q4_k_decode(raw), constant, atol=.003)


def test_q4_k_heterogeneous_subblock_roundtrip():
    rng = np.random.default_rng(4)
    x = (rng.uniform(-1, 1, size=(16, 32)) * np.linspace(.5, 2.5, 16)[:, None]).reshape(2, 256)
    raw = qc.q4_k_encode(x)
    assert len(raw) == 288
    dec = qc.q4_k_decode(raw).reshape(x.shape)
    assert np.max(np.abs(dec - x)) < .19
    assert qc.q4_k_reencode(dec, raw) == raw


@pytest.mark.parametrize("name", ["mxfp4", "q4_k"])
def test_bilateral_changes_codes_and_reduces_both_subspace_objectives_jointly(name):
    if name == 'mxfp4':
        original = qc.mxfp4_encode(np.ones((2, 32)))
        x = np.full((2, 32), 1.24)
        encode, decode = qc.mxfp4_reencode, qc.mxfp4_decode
    else:
        header = struct.pack('<ee', 1, 0) + b'\x01' * 4 + bytes(4) + b'\x01' * 4
        original = (header + b'\x11' * 128) * 2
        x = np.full((2, 256), 1.49)
        encode, decode = qc.q4_k_reencode, qc.q4_k_decode
    u = np.ones((2, 1)) / np.sqrt(2)
    v = np.ones((x.shape[1], 1)) / np.sqrt(x.shape[1])

    def loss(c):
        r = decode(c).reshape(x.shape) - x
        return (r*r).sum() + 40 * (((u.T @ r)**2).sum() + ((r @ v)**2).sum())

    nearest = encode(x, original)
    better = encode(x, original, u=u, v=v)
    assert loss(better) < loss(nearest)
    if name == 'mxfp4':
        np.testing.assert_equal(better.scales, original.scales)
        np.testing.assert_equal(encode(x, original, u=u, v=v).codes, better.codes)
    else:
        assert better[:16] == original[:16] and better[144:160] == original[144:160]
        assert encode(x, original, u=u, v=v) == better


@pytest.mark.parametrize("shape,bases", [
    ((3, 19), "both"), ((19, 3), "both"), ((1, 19), "both"),
    ((19, 1), "both"), ((7, 19), "left"), ((19, 7), "right"),
])
def test_batched_coordinates_match_scalar_order_and_residual_bits(shape, bases):
    rng = np.random.default_rng(35)
    err = rng.standard_normal(shape)
    d = rng.uniform(-2, 2, size=shape)
    immutable = rng.random(shape) < 0.2
    # Strided bases exercise the same vector-dot reduction as the scalar path.
    u = rng.standard_normal((shape[0], 16))[:, ::2] if bases != "right" else None
    v = rng.standard_normal((shape[1], 16))[:, ::-2] if bases != "left" else None
    ref_err, batch_err = err.copy(), err.copy()
    expected = qc._scalar_flips(ref_err, d, immutable, u, v, 2.0)
    actual = qc._wavefront_flips(batch_err, d, immutable, u, v, 2.0)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(batch_err.view(np.uint64), ref_err.view(np.uint64))


def test_batched_gain_keeps_exact_ties_and_flips_only_negative_gain():
    err = np.array([[np.nextafter(-0.5, -np.inf), -0.5, np.nextafter(-0.5, np.inf)]])
    bases = np.zeros((1, 3)), np.zeros((3, 3))
    d = np.ones_like(err)
    flip = qc._wavefront_flips(err, d, np.zeros_like(err, dtype=bool), *bases, 40.0)
    np.testing.assert_array_equal(flip, [[True, False, False]])


@pytest.mark.parametrize("fmt", ["q4_k", "mxfp4"])
def test_wavefront_reencode_is_packed_and_float_bit_identical(monkeypatch, fmt):
    rng = np.random.default_rng(42)
    encode = getattr(qc, f"{fmt}_encode")
    decode = getattr(qc, f"{fmt}_decode")
    reencode = getattr(qc, f"{fmt}_reencode")
    original = encode(rng.standard_normal((37, 256)))
    base = decode(original).reshape(37, 256)
    target = base + 0.13 * rng.standard_normal(base.shape)
    target[::5, ::3] = base[::5, ::3]  # immutable coordinates in shared rows and columns
    u = rng.standard_normal((37, 7)) / np.sqrt(37)
    v = rng.standard_normal((256, 7)) / np.sqrt(256)

    monkeypatch.setattr(qc, "_coordinate_flips", qc._wavefront_flips)
    batch = reencode(target, original, u=u, v=v)
    monkeypatch.setattr(qc, "_coordinate_flips", qc._scalar_flips)
    scalar = reencode(target, original, u=u, v=v)
    if fmt == "q4_k":
        assert batch == scalar
    else:
        np.testing.assert_array_equal(batch.codes, scalar.codes)
        np.testing.assert_array_equal(batch.scales, scalar.scales)
    np.testing.assert_array_equal(decode(batch).view(np.uint64), decode(scalar).view(np.uint64))


def test_q4_k_zero_scale_nonzero_codes_are_byte_exact():
    raw = bytes(16) + b'\xcd' * 128
    assert qc.q4_k_reencode(np.zeros(256), raw, v=np.ones((256, 1))) == raw


@pytest.mark.parametrize("encode,shape", [(qc.mxfp8_encode, (32,)), (qc.block_fp8_encode, (32, 32)),
                                          (qc.mxfp4_encode, (32,)), (qc.q4_k_encode, (256,))])
def test_codecs_reject_nonfinite_or_partial_blocks(encode, shape):
    with pytest.raises(qc.CodecError):
        encode(np.full(shape, np.nan))
    with pytest.raises(qc.CodecError):
        encode(np.zeros(7))
