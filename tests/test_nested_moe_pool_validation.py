"""Nested-MoE pool validation without loading a model or Transformers."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nested_moe as nm  # noqa: E402


@pytest.mark.parametrize("bad_id", [True, 1.0, 1.5])
def test_paired_backward_rejects_noninteger_expert_ids_before_running_either_loss(bad_id):
    block = torch.nn.Module()
    block.gate = torch.nn.Linear(1, 4)
    block.gate.num_experts = 4
    block.gate.top_k = 2
    block.experts = torch.nn.Linear(1, 4)

    def loss(_model):
        pytest.fail("the small budget ran before validating the large pool")

    with pytest.raises(ValueError, match="a pool must be ascending ids"):
        nm.paired_backward(block, [[0, 2]], [[0, bad_id, 2]], loss)
