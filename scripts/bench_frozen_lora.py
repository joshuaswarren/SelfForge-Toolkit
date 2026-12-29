#!/usr/bin/env python3
"""Freeze Q3_K/Q4_K scales and fold Gemma-4 attention LoRA into native weight codes.

  python3 scripts/bench_frozen_lora.py demo --seed 42
  python3 scripts/bench_frozen_lora.py merge MODEL.gguf LORA.gguf --seed 42

Use a llama.cpp-converted LoRA GGUF containing only q_proj, k_proj and/or o_proj.
Merge replaces MODEL.gguf atomically (one model-sized temporary file); use a
local copy, not a hub-cache symlink. Do not reapply to an already merged model
or also load the adapter at inference. Non-Q3_K/Q4_K targets are refused.

Nearest minimizes *full-matrix* L2 on the frozen lattice. A dense sub-half-ULP
update cannot be recovered there. Seeded stochastic proposals followed by
bilateral refinement instead trade full-matrix error for fidelity on the input
and output LoRA spans. Receipts report both, including the joint projection.
Zero decode overhead is structural (stock type/shape/byte count and no adapter
at inference), not a wall-clock timing claim.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
from pathlib import Path

import gguf
import numpy as np

if __package__:
    from . import gguf_delta_graft as graft
    from . import quant_bilateral_codecs as qc
else:
    import gguf_delta_graft as graft
    import quant_bilateral_codecs as qc

ATTENTION = re.compile(r'blk\.\d+\.attn_(q|k|output)\.weight')


def _q3_unpack(data):
    if not data or len(data) % 110:
        raise qc.CodecError('Q3_K needs complete 110-byte superblocks')
    raw = np.frombuffer(data, dtype=np.uint8).reshape(-1, 110)
    low = (raw[:, 32:96].reshape(-1, 2, 1, 32) >> np.arange(0, 8, 2, dtype=np.uint8)[None, None, :, None]) & 3
    high = (raw[:, None, :32] >> np.arange(8, dtype=np.uint8)[None, :, None]) & 1
    codes = (low.reshape(-1, 256) | (high.reshape(-1, 256) << 2)).reshape(-1, 16, 16)
    packed_scales = raw[:, 96:108]
    lo = np.concatenate((packed_scales[:, :8] & 15, packed_scales[:, :8] >> 4), axis=1)
    hi = (packed_scales[:, None, 8:] >> np.arange(0, 8, 2, dtype=np.uint8)[None, :, None]) & 3
    d = raw[:, 108:].copy().view('<f2').astype(np.float64)
    if not np.isfinite(d).all():
        raise qc.CodecError('non-finite Q3_K scale')
    scale = d * ((lo | (hi.reshape(-1, 16) << 4)).astype(np.int8) - 32)
    return raw[:, 96:], codes, scale[..., None], -4 * scale[..., None]


def _q3_pack(headers, codes):
    low = (codes & 3).reshape(-1, 2, 4, 32) << np.arange(0, 8, 2, dtype=np.uint8)[None, None, :, None]
    high = (codes >> 2).reshape(-1, 8, 32) << np.arange(8, dtype=np.uint8)[None, :, None]
    return np.concatenate((np.bitwise_or.reduce(high, axis=1),
                           np.bitwise_or.reduce(low, axis=2).reshape(-1, 64), headers), axis=1).tobytes()


CODECS = {'Q4_K': (qc._k_decode, qc._k_pack, 15), 'Q3_K': (_q3_unpack, _q3_pack, 7)}


def _factors(a, b, scale):
    a, b = (np.asarray(factor, dtype=np.float64) for factor in (a, b))
    if a.ndim != 2 or b.ndim != 2 or not a.size or not b.size or a.shape[0] != b.shape[1]:
        raise qc.CodecError('expected LoRA factors A[rank, cols] and B[rows, rank]')
    if a.shape[1] % qc.QK_K or not np.isfinite(scale) or not all(np.isfinite(x).all() for x in (a, b)):
        raise qc.CodecError('expected finite LoRA factors and scale, and complete 256-weight blocks per row')
    return a, b


def _basis(x):
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, s > s[0] * (np.finfo(s.dtype).eps * max(x.shape))]


def _round(old, delta, step, limit, u, v, seed):
    with np.errstate(over='ignore'):
        z = np.divide(delta, step, out=np.zeros_like(delta), where=step != 0)
    z = np.clip(z, -old, limit - old)
    nearest = old + (np.sign(z) * np.ceil(np.abs(z) - .5)).astype(np.int16)
    probability = np.minimum(np.abs(z), 1.)
    move = np.sign(z).astype(np.int16)
    ulp = move * step
    picked = np.random.default_rng(seed).random(z.shape) < probability
    # On wide matrices a single code has little leverage on an orthonormal
    # span, so scale the bilateral penalty with the matrix width/height.
    switched = qc._coordinate_flips(picked * ulp - delta, np.where(picked, -ulp, ulp),
                                    (probability == 0) | (probability == 1), u, v, 8 * max(z.shape))
    return nearest, old + (picked ^ switched) * move


def _metrics(target, applied):
    target_l2 = float(np.linalg.norm(target))
    applied_l2 = float(np.linalg.norm(applied))
    error_l2 = float(np.linalg.norm(applied - target))
    cosine = float(np.vdot(target / target_l2, applied / applied_l2)) if target_l2 and applied_l2 else None
    return {'target_l2': target_l2, 'applied_l2': applied_l2, 'error_l2': error_l2,
            'relative_error_l2': error_l2 / target_l2 if target_l2 else None,
            'l2_ratio': applied_l2 / target_l2 if target_l2 else None,
            'cosine': float(np.clip(cosine, -1, 1)) if cosine is not None else None}


def _receipt(target, applied, u, v):
    return {space: _metrics(t, a) for space, t, a in (
        ('full', target, applied), ('left', u.T @ target, u.T @ applied),
        ('right', target @ v, applied @ v), ('joint', u.T @ (target @ v), u.T @ (applied @ v)))}


def merge_tensor(payload, qtype, a, b, *, scale=1., seed=0):
    """Return native packed bytes and FP64 preservation metrics for scale * B @ A."""
    if qtype not in CODECS:
        raise qc.CodecError(f'unsupported tensor type {qtype}; expected Q3_K or Q4_K')
    unpack, pack, limit = CODECS[qtype]
    headers, codes, step, bias = unpack(payload)
    a, b = _factors(a, b, scale)
    shape = (b.shape[0], a.shape[1])
    if shape[0] * shape[1] != codes.size:
        raise qc.CodecError('LoRA factors do not match the packed tensor size')
    delta = scale * (b @ a)
    if not np.isfinite(delta).all():
        raise qc.CodecError('non-finite LoRA delta')
    u, v = _basis(b), _basis(a.T)
    steps = np.broadcast_to(step, codes.shape).reshape(shape)
    nearest, bilateral = _round(codes.reshape(shape).astype(np.int16), delta, steps, limit, u, v, seed)
    packed = pack(headers, bilateral.reshape(codes.shape).astype(np.uint8))
    base = step * codes + bias
    _, emitted, _, _ = unpack(packed)
    return packed, {
        'qtype': qtype, 'shape': list(shape), 'decode_overhead_pct': 0,
        'nearest': _receipt(delta, (step * nearest.reshape(codes.shape) + bias - base).reshape(shape), u, v),
        'bilateral': _receipt(delta, (step * emitted + bias - base).reshape(shape), u, v),
    }


def _field(reader, key):
    field = reader.get_field(key)
    return field.contents() if field is not None else None


def _adapter_alpha(reader):
    if reader.endianess != gguf.GGUFEndian.LITTLE or (
            _field(reader, 'general.architecture'), _field(reader, 'general.type'),
            _field(reader, 'adapter.type')) != ('gemma4', 'adapter', 'lora'):
        raise qc.CodecError('expected a little-endian Gemma-4 LoRA GGUF adapter')
    field = reader.get_field('adapter.lora.alpha')
    if field is None or field.types != [gguf.GGUFValueType.FLOAT32] or not np.isfinite(alpha := field.contents()):
        raise qc.CodecError('expected a finite FLOAT32 adapter.lora.alpha')
    return alpha


def _adapter_plan(adapter):
    reader = graft._open_reader(adapter)
    alpha = _adapter_alpha(reader)
    factors = {t.name: t for t in reader.tensors}
    names = sorted({name.rsplit('.', 1)[0] for name in factors})
    if not names or len(factors) != len(reader.tensors) or set(factors) != {
            f'{name}.lora_{side}' for name in names for side in 'ab'}:
        raise qc.CodecError('adapter must contain unique .lora_a / .lora_b pairs')
    for name in names:
        if not ATTENTION.fullmatch(name):
            raise qc.CodecError(f'unsupported attention adapter target {name}')
    return alpha, {name: (factors[name + '.lora_a'], factors[name + '.lora_b']) for name in names}


def _merge_target(file, tensor, factors, alpha, seed):
    if not all(f.data.ndim == 2 and f.tensor_type.name in {'F32', 'F16', 'BF16'} for f in factors):
        raise qc.CodecError('expected 2D F32, F16 or BF16 LoRA factors')
    a, b = (gguf.dequantize(f.data, f.tensor_type) for f in factors)
    if tensor['shape'] != [a.shape[1], b.shape[0]] or not a.shape[0]:
        raise qc.CodecError('adapter and base shapes do not match')
    file.seek(tensor['offset'])
    packed, receipt = merge_tensor(file.read(tensor['n_bytes']), tensor['type'], a, b,
                                  scale=alpha / a.shape[0] if alpha else 1., seed=seed)
    file.seek(tensor['offset'])
    file.write(packed)
    return receipt


def _merge_file(file, base, plan, alpha, seed):
    if base.arch != 'gemma4' or file.read(8)[4:8] not in (b'\x02\x00\x00\x00', b'\x03\x00\x00\x00'):
        raise qc.CodecError('expected a little-endian Gemma-4 base GGUF')
    tensors = {t['name']: t for t in base.tensors}
    results = {}
    for (name, factors), child_seed in zip(plan.items(), np.random.SeedSequence(seed).spawn(len(plan))):
        if name not in tensors:
            raise qc.CodecError(f'base is missing tensor {name}')
        try:
            results[name] = _merge_target(file, tensors[name], factors, alpha, child_seed)
        except qc.CodecError as exc:
            raise qc.CodecError(f'{name}: {exc}') from exc
    return results


def merge_gguf(model: Path, adapter: Path, seed: int):
    alpha, plan = _adapter_plan(adapter)
    with graft._locked(model.parent), graft._stage_output(model) as staged:
        if model.is_symlink() or not model.is_file() or model.samefile(adapter):
            raise qc.CodecError('use a regular local base GGUF distinct from the adapter')
        generation = graft._target_generation(model)
        shutil.copyfile(model, staged)
        base = graft.read_gguf(staged)
        with staged.open('r+b') as file:
            tensors = _merge_file(file, base, plan, alpha, seed)
            file.flush()
            shutil.copymode(model, staged)
            graft._fsync(file.fileno())
        graft._require_same_target(model, generation)
        os.replace(staged, model)
        graft._fsync_dir(model.parent)
    return {'seed': seed, 'mean_target_frobenius_l2': np.mean([t['bilateral']['full']['target_l2']
                                                             for t in tensors.values()]), 'tensors': tensors}


def demo(seed):
    # About five signed code moves per column, or eighty per row.
    header = struct.pack('<ee', .002, .25) + bytes([1] * 12)
    a = np.tile([1., -1.], 128)[None, :] / 16
    b = (np.tile([1., -1.], 8) * .01)[:, None]
    _, receipt = merge_tensor((header + b'\x77' * 128) * len(b), 'Q4_K', a, b, seed=seed)
    return {'seed': seed, **receipt}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('demo', help='synthetic 0.04-Frobenius Q4_K receipt')
    apply = commands.add_parser('merge', help='atomically replace a base GGUF with the merged model')
    apply.add_argument('model', type=Path)
    apply.add_argument('adapter', type=Path)
    for command in commands.choices.values():
        command.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error('--seed must be nonnegative')
    try:
        receipt = demo(args.seed) if args.command == 'demo' else merge_gguf(args.model, args.adapter, args.seed)
    except (graft.BadInput, graft.Refused, OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps({'schema': 'selfforge-frozen-lora/1', **receipt}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
