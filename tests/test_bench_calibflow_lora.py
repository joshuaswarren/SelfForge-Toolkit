"""Contract checks for the factor-space LoRA benchmark receipt."""

import pytest
import torch

from scripts import bench_calibflow_lora as bench


def test_rank_concat_checks_scaled_mean_with_unequal_ranks(monkeypatch):
    ranks = (1, 2, 3, 4)
    lora_a = [torch.full((r, 3), 0.25 * r) for r in ranks]
    lora_b = [torch.ones(2, r) for r in ranks]
    scales = (0.5, 2.0, 0.25, 1.25)
    rank, error = bench._verify_rank_concat(lora_a, lora_b, scales)
    assert rank == 10 and error < 1e-7

    original = bench.concat_lora_soup

    def broken(*args, **kwargs):
        factors = original(*args, **kwargs)
        return {name: tensor.zero_() if '.lora_B.' in name else tensor for name, tensor in factors.items()}

    monkeypatch.setattr(bench, 'concat_lora_soup', broken)
    with pytest.raises(AssertionError, match='rank-concat'):
        bench._verify_rank_concat(lora_a, lora_b, scales)


def test_abba_speedups_use_paired_ratios(monkeypatch):
    calls = []
    times = zip(
        (4, 1, 1, 4, 12, 6, 6, 12, 8, 8, 8, 8),
        (6, 1, 1, 6, 9, 3, 3, 9, 4, 4, 4, 4),
    )

    def timed(merge):
        merge()
        return next(times)

    monkeypatch.setattr(bench, '_timed', timed)
    assert bench._abba(lambda: calls.append('A'), lambda: calls.append('B'), 3) == (8, 6, 2, 3)
    assert ''.join(calls) == 'AB' + 'ABBA' * 3
