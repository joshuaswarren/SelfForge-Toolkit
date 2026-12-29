#!/usr/bin/env python3
"""Matched armed-GGUF staging benchmark: rewrite-per-arm vs content-keyed reuse.

A sealed sf_self_rewrite session arms the same ``edit.after`` several times:
the safety-gate candidate arm, every paired GENERATE turn, and the reserved
holdout evaluation -- interleaved with distinct placebo arms. Every non-empty
arm used to rewrite the whole GGUF. This benchmark replays that session shape
on a synthetic checkpoint and measures staged bytes and wall time both ways:

  naive  -- the old behavior: one ``_stage`` rewrite per arm;
  cached -- ``_staged_path``: one rewrite per distinct replacement payload.

The staged GGUF bytes are compared for parity, so the receipt measures only
the avoided rewrites, never a changed artifact.

    python3 scripts/bench_sf_arm_cache.py --mb 256 --out receipts/arm-cache.json
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

import sf_rewrite_backends as backends

SCHEMA = "sf-arm-cache-bench/1"


def write_base(root: Path, mb: int, width: int = 1024):
    import gguf

    path = root / "base.gguf"
    rng = np.random.default_rng(7)
    writer = gguf.GGUFWriter(str(path), "toy")
    tensors = {}
    tensor_bytes = width * width * 4
    for i in range(max(1, mb * 1024 * 1024 // tensor_bytes)):
        name = f"blk.{i}.ffn_down.weight"
        w = rng.normal(0.0, 0.05, (width, width)).astype(np.float32)
        tensors[name] = w
        writer.add_tensor(name, w)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path, tensors


def make_backend(path: Path, scratch: Path):
    """No llama_cpp needed: staging and reuse are file-level, not inference."""
    import gguf

    b = backends.LlamaCppBackend.__new__(backends.LlamaCppBackend)
    b.gguf = gguf
    b.llama = lambda **_: None
    b.path, b.gpu_layers, b.scratch = path, 0, scratch
    b.reader = gguf.GGUFReader(str(path))
    b.rows = {row.name: row for row in b.reader.tensors}
    b.arch = "toy"
    b.context = 2048
    b.runtime = None
    b._armed = OrderedDict()
    return b


def session_sequences(tensors):
    """Arm patterns of accepted sessions on this checkpoint."""
    name = next(iter(tensors))

    def edit(v):
        return {name: torch.from_numpy(np.full(tensors[name].shape, v, np.float32))}

    return {
        # gates' candidate arm, three single-use placebo arms, then the
        # holdout and one paired GENERATE turn: six arms, four distinct.
        "standard": [edit(0.5), edit(0.11), edit(0.23), edit(0.37), edit(0.5), edit(0.5)],
        # A chatty editor: two GENERATE turns and one READ EDIT before the
        # holdout, each arming the same candidate again: ten arms, four
        # distinct payloads.
        "chatty": [edit(0.5), edit(0.11), edit(0.5), edit(0.23), edit(0.5),
                   edit(0.37), edit(0.5), edit(0.5), edit(0.5), edit(0.5)],
    }


def run_naive(b, sequence):
    """The old behavior: every arm pays a full rewrite."""
    bytes_written = 0
    start = time.perf_counter()
    for i, repl in enumerate(sequence):
        with tempfile.TemporaryDirectory(dir=b.scratch) as d:
            staged = Path(d) / f"arm-{i}.gguf"
            b._stage(staged, repl)
            bytes_written += staged.stat().st_size
    return {"wall_s": time.perf_counter() - start, "staged_bytes": bytes_written}


def run_cached(b, sequence):
    stage_calls = 0
    real_stage = b._stage

    def counted(path, repl):
        nonlocal stage_calls
        stage_calls += 1
        return real_stage(path, repl)

    b._stage = counted
    staged_paths = []
    start = time.perf_counter()
    for repl in sequence:
        staged_paths.append(b._staged_path(repl))
    return {"wall_s": time.perf_counter() - start,
            "staged_bytes": sum(p.stat().st_size for p in set(staged_paths)),
            "stage_calls": stage_calls,
            "unique_files": len(set(staged_paths))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mb", type=int, default=256, help="synthetic checkpoint size")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if not 8 <= args.mb <= 65536:
        parser.exit(2, "refused: --mb must be 8..65536\n")

    with tempfile.TemporaryDirectory(prefix="sf-arm-bench-") as tmp:
        root = Path(tmp)
        path, tensors = write_base(root, args.mb)
        rows = {}
        parity = True
        for label, sequence in session_sequences(tensors).items():
            naive_backend = make_backend(path, root / f"naive-{label}")
            (root / f"naive-{label}").mkdir()
            naive = run_naive(naive_backend, sequence)

            cached_backend = make_backend(path, root / f"cached-{label}")
            (root / f"cached-{label}").mkdir()
            cached = run_cached(cached_backend, sequence)

            # Parity: each cached artifact is byte-identical to a fresh
            # staging of the same replacements -- the cache changes cost,
            # never content.
            distinct = {backends.arm_key(path, r): r for r in sequence}
            for key, repl in distinct.items():
                fresh = root / f"naive-{label}" / f"fresh-{key[:8]}.gguf"
                naive_backend._stage(fresh, repl)
                parity = parity and (
                    cached_backend._armed[key][1].read_bytes() == fresh.read_bytes())

            rows[label] = {
                "arms": len(sequence), "distinct_edits": len(distinct),
                "naive": naive, "cached": cached,
                "staged_bytes_ratio": naive["staged_bytes"] / max(1, cached["staged_bytes"]),
                "wall_ratio": naive["wall_s"] / max(cached["wall_s"], 1e-9),
            }

        receipt = {"schema": SCHEMA, "base_bytes": path.stat().st_size,
                   "rows": rows, "parity": parity}
    text = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if parity else 44


if __name__ == "__main__":
    raise SystemExit(main())
