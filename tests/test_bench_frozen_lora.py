import json
import struct
import subprocess
import sys
from pathlib import Path

import gguf
import numpy as np
import pytest

from scripts import bench_frozen_lora as merge
from scripts import quant_bilateral_codecs as qc

SCRIPT = Path(merge.__file__).resolve()


def q4_block(step=2**-9):
    return struct.pack('<ee', step, .25) + bytes([1] * 12) + b'\x77' * 128


def rank_one(rows=16):
    # Alternating directions on both axes, Frobenius norm of exactly 0.04.
    a = np.tile([1., -1.], 128)[None, :] / 16
    b = (np.tile([1., -1.], rows // 2) * (.04 / np.sqrt(rows)))[:, None]
    return a, b


def test_q4_stock_decode_receipt_and_bilateral_subspaces():
    a, b = rank_one()
    original = q4_block() * len(b)
    packed, receipt = merge.merge_tensor(original, 'Q4_K', a, b, seed=42)
    assert merge.merge_tensor(original, 'Q4_K', a, b, seed=42) == (packed, receipt)
    assert merge.merge_tensor(original, 'Q4_K', a, b, seed=43)[0] != packed
    assert len(packed) == len(original)
    assert all(original[i:i+16] == packed[i:i+16] for i in range(0, len(packed), 144))
    base = qc.q4_k_decode(original).reshape(len(b), -1)
    changed = qc.q4_k_decode(packed).reshape(base.shape) - base
    target = b @ a
    assert qc.q4_k_reencode(base + target, original) == original
    assert receipt['nearest']['full']['relative_error_l2'] > .8
    assert receipt['nearest']['full']['cosine'] is None
    assert receipt['bilateral']['full']['target_l2'] == pytest.approx(.04)
    assert receipt['bilateral']['full']['applied_l2'] == pytest.approx(np.linalg.norm(changed))
    assert receipt['bilateral']['full']['error_l2'] == pytest.approx(np.linalg.norm(changed - target))
    assert receipt['bilateral']['full']['cosine'] == pytest.approx(
        np.vdot(changed, target) / (np.linalg.norm(changed) * np.linalg.norm(target)))
    np.testing.assert_array_equal(changed, gguf.dequantize(
        np.frombuffer(packed, dtype=np.uint8).reshape(-1, 144), gguf.GGMLQuantizationType.Q4_K) - base)
    assert set(np.unique(changed / 2**-9)) == {-1., 0., 1.}
    assert np.all(changed * target >= 0)
    for space in ('left', 'right', 'joint'):
        assert receipt['bilateral'][space]['cosine'] > .98
        assert receipt['bilateral'][space]['l2_ratio'] == pytest.approx(1, abs=.07)
    assert receipt['decode_overhead_pct'] == 0


def test_q4_signed_step_saturation_and_zero_scale():
    rows = [
        q4_block(-2**-9), q4_block(0.),
        q4_block()[:16] + bytes(128), q4_block()[:16] + b'\xff' * 128,
    ]
    payload = b''.join(rows)
    a = np.full((1, 256), 2**-9)
    b = np.array([[2.], [2.], [-2.], [2.]])
    packed, receipt = merge.merge_tensor(payload, 'Q4_K', a, b, seed=12)
    assert packed == rows[0][:16] + b'\x66' * 128 + b''.join(rows[1:])
    assert receipt['nearest']['full']['applied_l2'] == pytest.approx(2**-4)
    assert receipt['nearest']['full']['cosine'] == pytest.approx(.5)


def test_q3_signed_scales_and_saturation_match_stock_decoder():
    # First eight groups have subscale +1, last eight have -1. Code 0 is -4;
    # code 7 is +3. All other code values also appear in native ordering.
    low = bytes([0xE4] * 64)
    high = bytes([0xAA, 0x55] * 16)
    scales = bytes([0xF1] * 8 + [0x5A] * 4)
    payload = high + low + scales + struct.pack('<e', 2**-9)
    raw = np.frombuffer(payload, dtype=np.uint8).reshape(1, -1)
    qtype = gguf.GGMLQuantizationType.Q3_K
    base = gguf.dequantize(raw, qtype)
    steps = np.repeat([1, -1], 128)[None, :] * 2**-9
    codes = base / steps
    assert set(np.unique(codes)) == set(range(-4, 4))
    a = (np.where(codes == 3, 1., -1.) * steps) * 4
    packed, receipt = merge.merge_tensor(payload, 'Q3_K', a, np.ones((1, 1)), seed=6)
    applied = gguf.dequantize(np.frombuffer(packed, dtype=np.uint8).reshape(1, -1), qtype) - base
    expected = np.where((codes == 3) | (codes == -4), 0, -steps)
    np.testing.assert_array_equal(applied, expected)
    assert packed[96:] == payload[96:]
    assert receipt['bilateral']['full']['applied_l2'] == pytest.approx(np.linalg.norm(expected))
    unchanged, receipt = merge.merge_tensor(payload, 'Q3_K', a, np.zeros((1, 1)), seed=6)
    assert unchanged == payload
    assert receipt['bilateral']['full']['l2_ratio'] is None


@pytest.mark.parametrize('a,b', [(np.ones((1, 128)), np.ones((2, 1))),
                                (np.ones((1, 256)), np.ones((2, 2))),
                                (np.ones((1, 256)), np.full((2, 1), np.nan))])
def test_reject_bad_factors(a, b):
    with pytest.raises(qc.CodecError):
        merge.merge_tensor(q4_block() * 2, 'Q4_K', a, b, seed=0)


def write_gguf(path, tensors, *, adapter=False, arch='gemma4', alpha=2.):
    writer = gguf.GGUFWriter(path, arch)
    if adapter:
        writer.add_type('adapter')
        writer.add_string('adapter.type', 'lora')
        if alpha is not None:
            writer.add_float32('adapter.lora.alpha', alpha)
    for name, data, qtype in tensors:
        writer.add_tensor(name, data, raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_merge_cli_keeps_layout_and_refuses_a_partial_write(tmp_path):
    model, adapter = tmp_path / 'model.gguf', tmp_path / 'adapter.gguf'
    qtype = gguf.GGMLQuantizationType.Q4_K
    a, b = rank_one()
    q3_type = gguf.GGMLQuantizationType.Q3_K
    raw = np.frombuffer(q4_block() * len(b), dtype=np.uint8).reshape(-1, 144)
    q3_block = b'\xff' * 32 + bytes(64) + bytes([0x11] * 8 + [0xAA] * 4) + struct.pack('<e', .002)
    raw_q3 = np.frombuffer(q3_block * len(b), dtype=np.uint8).reshape(-1, 110)
    names = [f'blk.0.attn_{proj}.weight' for proj in ('q', 'k', 'output')]
    write_gguf(model, [(names[0], raw, qtype), (names[1], raw_q3, q3_type),
                       (names[2], raw, qtype), ('untouched', a.astype('f4'), None)])
    before = model.read_bytes()
    tensors = [(name + suffix, factor.astype('f4'), None) for name in names
               for suffix, factor in (('.lora_a', a), ('.lora_b', b / 2))]
    write_gguf(adapter, tensors[:-1], adapter=True)
    cmd = [sys.executable, str(SCRIPT), 'merge', str(model), str(adapter), '--seed', '42']
    failed = subprocess.run(cmd, capture_output=True, text=True)
    assert failed.returncode != 0
    assert 'pair' in failed.stderr
    assert model.read_bytes() == before
    write_gguf(adapter, tensors, adapter=True)
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    receipt = json.loads(result.stdout)
    assert sorted(receipt['tensors']) == sorted(names)
    assert receipt['schema'] == 'selfforge-frozen-lora/1'
    assert receipt['seed'] == 42
    assert receipt['mean_target_frobenius_l2'] == pytest.approx(.04)
    after = model.read_bytes()
    expected = bytearray(before)
    for tensor in gguf.GGUFReader(model).tensors:
        if tensor.name in names:
            assert tensor.tensor_type == (q3_type if tensor.name == names[1] else qtype)
            assert tensor.shape.tolist() == [256, len(b)]
            offset = tensor.data_offset
            payload_start, payload_end, block_size = (0, 96, 110) if tensor.name == names[1] else (16, 144, 144)
            for pos in range(offset, offset + tensor.n_bytes, block_size):
                sl = slice(pos + payload_start, pos + payload_end)
                expected[sl] = after[sl]
            assert before[offset:offset + tensor.n_bytes] != after[offset:offset + tensor.n_bytes]
    assert after != before
    assert after == expected


def test_reject_unsupported_tensor_after_staging_a_valid_one(tmp_path):
    model, adapter = tmp_path / 'model.gguf', tmp_path / 'adapter.gguf'
    a, b = (factor.astype('f4') for factor in rank_one())
    k, q = 'blk.0.attn_k.weight', 'blk.0.attn_q.weight'
    raw = np.frombuffer(q4_block() * len(b), dtype=np.uint8).reshape(-1, 144)
    write_gguf(model, [(k, raw, gguf.GGMLQuantizationType.Q4_K), (q, b @ a, None)])
    write_gguf(adapter, [(name + suffix, factor, None) for name in (k, q)
                         for suffix, factor in (('.lora_a', a), ('.lora_b', b))], adapter=True)
    before = model.read_bytes()
    with pytest.raises(qc.CodecError, match='attn_q.*unsupported tensor type F32'):
        merge.merge_gguf(model, adapter, seed=42)
    assert model.read_bytes() == before
    assert sorted(tmp_path.iterdir()) == [adapter, model]


@pytest.mark.parametrize('base_arch,adapter_arch,target,alpha,message', [
    ('llama', 'gemma4', 'attn_q', 2., 'Gemma-4 base'),
    ('gemma4', 'llama', 'attn_q', 2., 'Gemma-4 LoRA'),
    ('gemma4', 'gemma4', 'attn_q', None, 'adapter.lora.alpha'),
    ('gemma4', 'gemma4', 'attn_v', 2., 'unsupported attention adapter target'),
    ('gemma4', 'gemma4', 'attn_k', 2., 'base is missing tensor'),
    ('gemma4', 'gemma4', 'attn_q', 2., 'base shapes do not match'),
])
def test_reject_incompatible_files(tmp_path, base_arch, adapter_arch, target, alpha, message):
    model, adapter = tmp_path / 'model.gguf', tmp_path / 'adapter.gguf'
    a, b = (factor.astype('f4') for factor in rank_one())
    base_weight = (b @ a)[:-1] if message == 'base shapes do not match' else b @ a
    write_gguf(model, [('blk.0.attn_q.weight', base_weight, None)], arch=base_arch)
    write_gguf(adapter, [(f'blk.0.{target}.weight.lora_a', a, None), (f'blk.0.{target}.weight.lora_b', b, None)],
               adapter=True, arch=adapter_arch, alpha=alpha)
    before = model.read_bytes()
    with pytest.raises(qc.CodecError, match=message):
        merge.merge_gguf(model, adapter, seed=42)
    assert model.read_bytes() == before


def test_cli_rejects_negative_seed(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), 'demo', '--seed', '-1'])
    with pytest.raises(SystemExit) as error:
        merge.main()
    assert error.value.code == 2
    assert 'nonnegative' in capsys.readouterr().err


def test_demo_cli(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), 'demo', '--seed', '42'])
    merge.main()
    receipt = json.loads(capsys.readouterr().out)
    assert receipt['nearest']['full']['relative_error_l2'] == 1.
    assert receipt['bilateral']['joint']['l2_ratio'] == pytest.approx(1, abs=.02)
