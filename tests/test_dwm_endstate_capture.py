import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import dwm_endstate_capture as capture


class FakeTensor:
    """Mock the MLX lazy byte-view interface without converting logical dtype."""

    def __init__(self, bits, calls):
        self.bits, self.calls = bits, calls
        self.dtype, self.shape = 'bfloat16', bits.shape

    def reshape(self, size):
        return FakeTensor(self.bits.reshape(size), self.calls)

    def view(self, dtype):
        self.calls.append(('view', dtype))
        return self.bits.view(np.uint8)


def test_mlx_hook_materializes_native_byte_view():
    bits = np.array([0x8000, 0x7fc1, 0x3f80], dtype=np.uint16)
    calls = []
    mlx = SimpleNamespace(uint8='u8', contiguous=lambda x: x, eval=lambda raw: calls.append(('eval', raw.size)))
    result = capture.capture_end_state({'layer.writer': FakeTensor(bits, calls)}, mlx_core=mlx)
    assert calls == [('view', 'u8'), ('eval', 6)]
    assert result['tensors']['layer.writer'] == {
        'dtype': 'bfloat16', 'shape': [3], 'nbytes': 6,
        'sha256': hashlib.sha256(bits.tobytes()).hexdigest(),
    }


def test_packed_expert_and_mtp_bytes_remain_identical(tmp_path):
    initial = {'expert.packed': np.array([1, 2], dtype=np.uint32),
               'mtp.scale': np.array([1.], dtype=np.float32), 'writer': np.ones((2, 2))}
    before = capture.capture_end_state(initial)
    path = tmp_path / 'capture.json'
    capture.save_end_state(before, path)
    initial['writer'][0] = 2
    after = capture.capture_end_state(initial)
    assert capture.assert_preserved(json.loads(path.read_text()), after, ['expert.packed', 'mtp.scale']) == {'verified': 2}
    assert before['tensors']['writer'] != after['tensors']['writer']
    initial['expert.packed'][0] = 0
    del initial['mtp.scale']
    with pytest.raises(ValueError, match=r"missing=\['mtp.scale'\], drifted=\['expert.packed'\]"):
        capture.assert_preserved(before, capture.capture_end_state(initial), ['expert.packed', 'mtp.scale'])


def test_equal_payload_in_a_different_shape_is_not_preserved():
    a = np.arange(4, dtype=np.int16)
    before = capture.capture_end_state({'a': a})
    after = capture.capture_end_state({'a': a.reshape(2, 2)})
    assert before['tensors']['a']['sha256'] == after['tensors']['a']['sha256']
    with pytest.raises(ValueError, match='drifted'):
        capture.assert_preserved(before, after, ['a'])


def test_numpy_handles_noncontiguous_data_and_scalars():
    a = np.arange(8, dtype=np.int16)[::2]
    assert capture.capture_end_state({'a': a}) == capture.capture_end_state({'a': a.copy()})
    assert capture.capture_end_state({'a': np.array(7)})['tensors']['a']['shape'] == []
    with pytest.raises(ValueError, match='dtype'):
        capture.capture_end_state({'a': np.array([object()])})
