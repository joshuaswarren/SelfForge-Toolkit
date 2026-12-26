"""Completion scoring must match the full-row criterion exactly."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
torch = pytest.importorskip("torch")

import gen81_train  # noqa: E402


def assert_same_bits(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.detach().reshape(-1).contiguous().view(torch.uint8),
                       b.detach().reshape(-1).contiguous().view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("prompt,completion", [(0, 6), (1, 5), (4, 2), (5, 1)])
def test_completion_logprobs_loss_and_logits_gradient_are_bit_exact(dtype, prompt, completion):
    rng = torch.Generator().manual_seed(13039)
    seq, vocab = prompt + completion, 97
    ids = torch.randint(vocab, (1, seq), generator=rng)
    logits = torch.randn((1, seq, vocab), dtype=dtype, generator=rng).requires_grad_(True)
    example = {"tensors": {"ids": ids, "start": prompt, "count": completion},
               "weight": 0.625, "contrast_coeff": -0.125}

    def model(input_ids):
        assert input_ids is ids
        return SimpleNamespace(logits=logits)

    loss, score = gen81_train.make_loss_fns("cpu")
    old = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    old = old.gather(-1, ids[:, 1:, None]).squeeze(-1)
    expected = old[:, torch.arange(seq - 1) >= prompt - 1]
    actual, count = score(model, example)
    assert count == completion
    assert_same_bits(actual, expected)

    nll = -expected.mean()
    reference = example["weight"] * nll + example["contrast_coeff"] * nll
    value, weighted_count = loss(model, example)
    assert weighted_count == completion * example["weight"]
    assert_same_bits(value, reference)
    expected_grad, = torch.autograd.grad(reference, logits)
    actual_grad, = torch.autograd.grad(value, logits)
    assert_same_bits(actual_grad, expected_grad)
    assert actual_grad[:, :max(prompt - 1, 0)].count_nonzero() == 0
    assert actual_grad[:, -1].count_nonzero() == 0
