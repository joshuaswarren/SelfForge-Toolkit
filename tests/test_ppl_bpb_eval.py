"""Parity tests for scripts/ppl_bpb_eval.py: the vectorized chunked evaluator
must agree with a scalar reference exactly where it claims to, chunking must
be invisible, and the memmap path must be zero-copy."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ppl_bpb_eval as pbe  # noqa: E402

VOCAB = 97


def write_fixture(tmp_path, tokens, vocab=VOCAB, seed=7):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, vocab, size=tokens).astype(np.int64)
    logits = rng.normal(0.0, 2.0, size=(tokens, vocab)).astype(np.float32)
    ids_path = tmp_path / "ids.bin"
    logits_path = tmp_path / "logits.bin"
    ids.tofile(ids_path)
    logits.tofile(logits_path)
    return ids_path, logits_path, ids, logits


def scalar_reference(ids, logits, ignore_index=-100):
    """Independent scalar walk of the definition (not naive_evaluate)."""
    nll_sum = 0.0
    counted = 0
    for row in range(ids.shape[0]):
        target = int(ids[row])
        if target == ignore_index:
            continue
        block = logits[row].astype(np.float64)
        shift = block.max()
        lse = shift + math.log(np.exp(block - shift).sum())
        nll_sum += lse - block[target]
        counted += 1
    mean_nll = nll_sum / counted
    return mean_nll, math.exp(mean_nll), mean_nll / math.log(2.0)


def test_receipt_matches_scalar_definition(tmp_path):
    ids_path, logits_path, ids, logits = write_fixture(tmp_path, 511)
    receipt = pbe.evaluate(ids_path, logits_path, chunk_tokens=64)
    nll, ppl, bpb = scalar_reference(ids, logits)
    assert receipt["counted"] == 511
    assert receipt["mean_nll"] == pytest.approx(nll, rel=1e-6)
    assert receipt["perplexity"] == pytest.approx(ppl, rel=1e-6)
    assert receipt["bpb"] == pytest.approx(bpb, rel=1e-6)
    assert receipt["bytes"] == 511
    assert receipt["chunk_count"] == math.ceil(511 / 64)


def test_chunking_is_invisible_in_the_receipt(tmp_path):
    ids_path, logits_path, _, _ = write_fixture(tmp_path, 1000, seed=11)
    base = pbe.evaluate(ids_path, logits_path, chunk_tokens=512)
    for chunk in (1, 7, 128, 999, 5000):
        other = pbe.evaluate(ids_path, logits_path, chunk_tokens=chunk)
        assert other["mean_nll"] == pytest.approx(base["mean_nll"], rel=1e-6)
        assert other["counted"] == base["counted"]


def test_ignore_index_excludes_rows(tmp_path):
    ids_path, logits_path, ids, logits = write_fixture(tmp_path, 300, seed=3)
    ids[:50] = -100
    ids.tofile(ids_path)
    receipt = pbe.evaluate(ids_path, logits_path, chunk_tokens=32)
    assert receipt["counted"] == 250
    nll, _, _ = scalar_reference(ids, logits)
    assert receipt["mean_nll"] == pytest.approx(nll, rel=1e-6)


def test_byte_lens_drive_bpb(tmp_path):
    ids_path, logits_path, _, _ = write_fixture(tmp_path, 200, seed=5)
    lens = np.full(200, 3, dtype=np.int64)
    lens_path = tmp_path / "lens.bin"
    lens.tofile(lens_path)
    receipt = pbe.evaluate(ids_path, logits_path, chunk_tokens=50,
                           byte_lens_path=lens_path)
    assert receipt["bytes"] == 600
    assert receipt["bytes_per_token"] == 3.0
    assert receipt["bpb"] == pytest.approx(receipt["mean_nll"] / (math.log(2.0) * 3.0))


def test_all_ignored_refused(tmp_path):
    ids_path, logits_path, ids, _ = write_fixture(tmp_path, 40, seed=2)
    ids[:] = -100
    ids.tofile(ids_path)
    with pytest.raises(ValueError, match="no counted tokens"):
        pbe.evaluate(ids_path, logits_path)


def test_length_mismatch_refused(tmp_path):
    ids_path, logits_path, ids, _ = write_fixture(tmp_path, 100, seed=4)
    short = tmp_path / "short.bin"
    ids[:99].tofile(short)
    with pytest.raises(ValueError, match="byte-length shard has 99 entries"):
        pbe.evaluate(ids_path, logits_path, byte_lens_path=short)


def test_logits_not_row_multiple_refused(tmp_path):
    ids_path, logits_path, ids, _ = write_fixture(tmp_path, 100, seed=8)
    ragged = tmp_path / "ragged.bin"
    np.empty(100 * VOCAB - 1, dtype=np.float32).tofile(ragged)
    with pytest.raises(ValueError, match="not a multiple of 100 token rows"):
        pbe.evaluate(ids_path, ragged)


def test_logits_byte_multiple_is_not_an_element_multiple(tmp_path):
    ids_path, logits_path, _, _ = write_fixture(tmp_path, 4)
    np.zeros(7, dtype=np.float32).tofile(logits_path)  # 28 bytes but 7 logits
    with pytest.raises(ValueError, match="7 elements; not a multiple of 4 token rows"):
        pbe.evaluate(ids_path, logits_path)


def test_empty_ids_shard_refused_before_mapping(tmp_path):
    ids_path, logits_path, _, _ = write_fixture(tmp_path, 0)
    with pytest.raises(ValueError, match="ids shard is empty"):
        pbe.evaluate(ids_path, logits_path)


@pytest.mark.parametrize("lengths", [(0, 0, 16), (-3, 2, 16)])
def test_nonpositive_counted_byte_total_refused(tmp_path, lengths):
    ids_path, logits_path, ids, _ = write_fixture(tmp_path, 3)
    ids[-1] = -100
    ids.tofile(ids_path)
    lens_path = tmp_path / "lens.bin"
    np.array(lengths, dtype=np.int64).tofile(lens_path)
    with pytest.raises(ValueError, match="positive byte total"):
        pbe.evaluate(ids_path, logits_path, byte_lens_path=lens_path)


def test_shard_loader_is_zero_copy_memmap(tmp_path):
    ids_path, logits_path, _, logits = write_fixture(tmp_path, 16, seed=6)
    view = pbe.load_shard(logits_path, shape=(16, VOCAB))
    assert isinstance(view, np.memmap)
    assert np.array_equal(view, logits)      # reinterpretation, not a copy
    row_view = view[:8]                      # still a view into the mapping
    assert row_view.base is not None         # numpy kept the file mapping
