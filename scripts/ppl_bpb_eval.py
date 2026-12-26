#!/usr/bin/env python3
"""Vectorized chunked perplexity/BPB evaluator over zero-copy mmap shards.

The autoresearch eval path pays for every token twice: the scorer materializes
the whole logits array into RAM, then a Python loop walks it token by token
(math.exp per vocabulary entry). This module replaces both halves:

- shards load as ``numpy.memmap`` views - the OS pages logits in lazily and
  the evaluator never copies them (``load_shard`` returns the memmap itself,
  and every slice below is a view into it);
- the per-token loss is computed in vectorized blocks of ``chunk_tokens``:
  logsumexp over the block's vocabulary axis (max-shift for stability), a
  fancy-indexed gather of the target logits, one subtraction per token.
  Python only sees one array per chunk, not one scalar per vocabulary entry.

``evaluate`` returns a receipt: token count, counted tokens (after
``ignore_index``), mean NLL, perplexity (``exp(mean_nll)``), the byte total
from an optional per-token byte-length shard (defaults to the token count),
and ``bpb = mean_nll / (ln2 * bytes_per_token)``. Chunk boundaries change
neither value - that is pinned by tests and checked live in the ABBA bench
(scripts/bench_ppl_bpb_eval.py), which verifies the vectorized receipt equals
the token-loop baseline's before any timing.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

LN2 = math.log(2.0)


def load_shard(path, dtype=np.float32, mode="r", shape=None):
    """Zero-copy view of a shard: numpy.memmap, nothing read up front.
    ``shape`` only reinterprets the mapping - it never copies."""
    view = np.memmap(str(path), dtype=dtype, mode=mode)
    return view if shape is None else view.reshape(shape)


def _block_nll(block: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Per-token NLL of ``targets`` under ``block`` logits: logsumexp - picked.
    Stays in the shard dtype (max-shift keeps exp in range); only the block
    sums and the running total widen to float64, so no block-sized copy is
    ever made and the memmap pages are the only memory the pass touches."""
    shift = block.max(axis=1)
    exp = np.exp(block - shift[:, None])
    lse = shift.astype(np.float64) + np.log(exp.sum(axis=1, dtype=np.float64))
    picked = block[np.arange(block.shape[0]), targets].astype(np.float64)
    return lse - picked


def evaluate(ids_path, logits_path, *, chunk_tokens: int = 4096,
             ignore_index: int = -100, byte_lens_path=None,
             logits_dtype=np.float32, ids_dtype=np.int64) -> dict:
    """One receipt over the whole shard; chunking is invisible in the result."""
    # NumPy cannot mmap an empty file, so reject that input before loading.
    if Path(ids_path).stat().st_size == 0:
        raise ValueError("no counted tokens (ids shard is empty)")
    ids = load_shard(ids_path, dtype=ids_dtype)
    tokens = int(ids.shape[0])
    raw_logits = load_shard(logits_path, dtype=logits_dtype)
    if raw_logits.size % tokens != 0:
        raise ValueError(
            f"logits file has {raw_logits.size} elements; not a multiple of {tokens} token rows")
    logits = raw_logits.reshape(tokens, -1)

    byte_lens = None
    if byte_lens_path is not None:
        byte_lens = load_shard(byte_lens_path, dtype=np.int64)
        if byte_lens.shape[0] != tokens:
            raise ValueError(
                f"byte-length shard has {byte_lens.shape[0]} entries; ids has {tokens}")

    nll_sum = 0.0
    counted = 0
    chunk_count = 0
    for start in range(0, ids.shape[0], chunk_tokens):
        stop = min(start + chunk_tokens, ids.shape[0])
        targets = np.asarray(ids[start:stop])
        keep = targets != ignore_index
        if not keep.any():
            chunk_count += 1
            continue
        block = np.asarray(logits[start:stop][keep])
        nll = _block_nll(block, targets[keep])
        nll_sum += float(nll.sum())
        counted += int(keep.sum())
        chunk_count += 1

    if counted == 0:
        raise ValueError("no counted tokens (every id is ignore_index)")
    mean_nll = nll_sum / counted
    bytes_total = int(byte_lens[ids != ignore_index].sum()) if byte_lens is not None else counted
    if bytes_total <= 0:
        raise ValueError(f"counted tokens must have a positive byte total; got {bytes_total}")
    return {
        "tokens": int(ids.shape[0]),
        "counted": counted,
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "bytes": bytes_total,
        "bytes_per_token": bytes_total / counted,
        "bpb": mean_nll / (LN2 * (bytes_total / counted)),
        "chunk_tokens": chunk_tokens,
        "chunk_count": chunk_count,
    }


def naive_evaluate(ids_path, logits_path, *, ignore_index: int = -100,
                   logits_dtype=np.float32, ids_dtype=np.int64) -> dict:
    """The pre-vectorization path, verbatim shape: whole array in RAM, one
    Python loop per token, math.exp per vocabulary entry. Baseline for the
    ABBA bench; kept exact so parity is a real claim."""
    ids = np.fromfile(ids_path, dtype=ids_dtype)
    logits = np.fromfile(logits_path, dtype=logits_dtype).reshape(ids.shape[0], -1)
    nll_sum = 0.0
    counted = 0
    for row in range(ids.shape[0]):
        target = int(ids[row])
        if target == ignore_index:
            continue
        block = logits[row]
        shift = float(block.max())
        acc = 0.0
        for value in block:
            acc += math.exp(float(value) - shift)
        picked = float(block[target])
        nll_sum += (shift + math.log(acc)) - picked
        counted += 1
    mean_nll = nll_sum / counted
    return {
        "tokens": int(ids.shape[0]),
        "counted": counted,
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "bytes": counted,
        "bytes_per_token": 1.0,
        "bpb": mean_nll / LN2,
    }


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids")
    parser.add_argument("logits")
    parser.add_argument("--chunk-tokens", type=int, default=4096)
    parser.add_argument("--ignore-index", type=int, default=-100)
    parser.add_argument("--byte-lens")
    args = parser.parse_args(argv)
    receipt = evaluate(args.ids, args.logits, chunk_tokens=args.chunk_tokens,
                       ignore_index=args.ignore_index, byte_lens_path=args.byte_lens)
    print(f"tokens {receipt['tokens']} counted {receipt['counted']} "
          f"nll {receipt['mean_nll']:.6f} ppl {receipt['perplexity']:.4f} "
          f"bytes {receipt['bytes']} bpb {receipt['bpb']:.6f} "
          f"({receipt['chunk_count']} chunks of {receipt['chunk_tokens']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
