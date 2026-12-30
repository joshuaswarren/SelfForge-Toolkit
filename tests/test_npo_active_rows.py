"""Check active-row NPO against the original dense vocabulary path."""

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
torch = pytest.importorskip("torch")

import npo_rlvr  # noqa: E402


def dense_loss(policy, anchor, labels, ids, sampler, advantage, mask, valid, dtype):
    effective = mask.bool() & (labels != npo_rlvr.IGNORE_INDEX)
    if valid is None:
        valid = (ids >= 0) & (ids < policy.shape[-1]) & torch.isfinite(sampler)
    safe_labels = torch.where(effective, labels, 0)
    safe_ids = torch.where(valid, ids, 0)
    p, q = (torch.log_softmax(x.to(dtype), dim=-1) for x in (policy, anchor.detach()))
    return npo_rlvr.npo_token_loss(
        p.gather(-1, safe_labels[..., None]).squeeze(-1),
        q.gather(-1, safe_labels[..., None]).squeeze(-1),
        p.gather(-1, safe_ids), q.gather(-1, safe_ids),
        sampler, advantage, effective, top_valid_mask=valid, compute_dtype=dtype,
    )


def same_bits(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.detach().reshape(-1).view(torch.uint8),
                       b.detach().reshape(-1).view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("layout", ["all", "masked", "masked_transposed"])
def test_npo_active_rows_preserve_exact_loss_metrics_and_gradients(dtype, layout):
    gen = torch.Generator().manual_seed(1007)
    shape = (3, 2, 37) if layout == "masked_transposed" else (2, 3, 37)
    p, q = [torch.randn(shape, generator=gen, dtype=torch.bfloat16) for _ in range(2)]
    if layout == "masked_transposed":
        p, q = p.transpose(0, 1), q.transpose(0, 1)
    p.requires_grad_(True)
    q.requires_grad_(True)

    # Head IDs deliberately include the sampled token and a duplicate.
    ids = torch.tensor([2, 3, 3, 5, -1]).expand(2, 3, 5)
    sampler = torch.tensor([-0.8, -2.3, -3.1, -4.5, -torch.inf], dtype=dtype).expand_as(ids)
    labels = torch.tensor([[2, 3, 5], [3, 2, 5]])
    mask = torch.ones_like(labels, dtype=torch.bool)
    if layout != "all":
        mask[1, 0] = False
        labels[0, 1] = npo_rlvr.IGNORE_INDEX
    advantage = torch.randn(labels.shape, generator=gen, dtype=dtype)
    valid = None if layout == "masked_transposed" else ids != -1

    expected, old_metrics = dense_loss(p, q, labels, ids, sampler, advantage, mask, valid, dtype)
    actual, new_metrics = npo_rlvr.npo_loss_from_logits(
        p, q, labels, ids, sampler, advantage, mask, top_valid_mask=valid, compute_dtype=dtype,
    )
    same_bits(actual, expected)
    assert old_metrics.keys() == new_metrics.keys()
    assert all(struct.pack("<d", old_metrics[k]) == struct.pack("<d", new_metrics[k]) for k in old_metrics)
    old_grad, = torch.autograd.grad(expected, p)
    new_grad, anchor_grad = torch.autograd.grad(actual, (p, q), allow_unused=True)
    assert anchor_grad is None
    same_bits(new_grad, old_grad)
    assert new_grad[~(mask & (labels != npo_rlvr.IGNORE_INDEX))].count_nonzero() == 0
