#!/usr/bin/env python3
"""Self-generated hidden-state spec head exporter for the MemoraX writer
(Workbook #355, SoloSpec head).

The writer model gets a low-rank speculative head for draft-token
generation: ``W = W_up @ W_down`` where ``W_down: rank x hidden`` reads the
writer's hidden state and ``W_up: vocab x rank`` projects to logits. The
head is SELF-GENERATED — a deterministic seeded scaffold emitted by this
script with no external weights; the training pipeline refits it on the
writer's own harvested hidden states (spec_decode_style training is a
later step — this is the artifact + manifest the recipe pins).

Default dims target ~130 MB at bf16 for the 4B writer
(hidden=2560, vocab=151936, rank=416):

    2 bytes * rank * (hidden + vocab) = 128,540,672 bytes

``--selftest`` verifies size math and manifest fields without writing the
~130 MB blob; ``--out`` writes the artifact (takes a minute — it serializes
~64M seeded values).

Usage:
    python3 spec_head_export.py --selftest
    python3 spec_head_export.py --out spec_head.bin --manifest spec_head.json
"""
from __future__ import annotations

import argparse
import array
import hashlib
import itertools
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import memorax_cli

SCHEMA = "selfforge-spec-head/1"

DEFAULT_HIDDEN = 2560      # Qwen3-4B-class hidden size
DEFAULT_VOCAB = 151936
DEFAULT_RANK = 416
DEFAULT_SEED = 20261222
BYTES_FP16 = 2


def artifact_bytes(hidden: int, rank: int, vocab: int, dtype_bytes: int = BYTES_FP16) -> int:
    """Serialized size of the two low-rank factors."""
    if min(hidden, rank, vocab) <= 0:
        raise ValueError("hidden/rank/vocab must be positive")
    return dtype_bytes * rank * (hidden + vocab)


def init_scale(hidden: int) -> float:
    """Fan-in init scale for the scaffold factors."""
    return 1.0 / math.sqrt(hidden)


def write_artifact(
    path: str, hidden: int, rank: int, vocab: int, seed: int
) -> str:
    """Write bf16 factors deterministically; return the file's sha256."""
    # Before the file is opened: `--rank 0` emptied an artifact that was there,
    # and `--vocab -5` wrote 2 MB over it, each before the error.
    artifact_bytes(hidden, rank, vocab)
    rng = random.Random(seed)
    scale = init_scale(hidden)
    n = rank * hidden + vocab * rank
    sha = hashlib.sha256()
    chunk = 1 << 20
    target = Path(path)
    with tempfile.TemporaryDirectory(prefix=f".{target.name}.", dir=target.parent) as stage:
        staged = Path(stage) / "head.bin"
        with staged.open("wb") as fh:
            produced = 0
            while produced < n:
                take = min(chunk, n - produced)
                vals = array.array(
                    "f", ((rng.random() * 2.0 - 1.0) * scale for _ in range(take))
                )
                buf = vals.tobytes()
                # bf16 = the high 16 bits of each little-endian fp32 word:
                # bytes [2] and [3] of every 4-byte group, interleaved.
                bf16 = bytes(
                    itertools.chain.from_iterable(zip(buf[2::4], buf[3::4]))
                )
                sha.update(bf16)
                fh.write(bf16)
                produced += take
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(staged, target)
    return sha.hexdigest()


def manifest(
    hidden: int, rank: int, vocab: int, seed: int, sha256: str | None
) -> dict[str, object]:
    return {
        "schema": SCHEMA,
        "arch": "lowrank-head",
        "factors": ["W_down: rank x hidden", "W_up: vocab x rank"],
        "dtype": "bf16",
        "hidden": hidden,
        "rank": rank,
        "vocab": vocab,
        "seed": seed,
        "bytes": artifact_bytes(hidden, rank, vocab),
        "sha256": sha256,
    }


def _selftest() -> None:
    b = artifact_bytes(DEFAULT_HIDDEN, DEFAULT_RANK, DEFAULT_VOCAB)
    assert abs(b - 128_540_672) == 0, b
    m = manifest(DEFAULT_HIDDEN, DEFAULT_RANK, DEFAULT_VOCAB, DEFAULT_SEED, None)
    assert m["bytes"] == b and m["arch"] == "lowrank-head"
    # determinism of the generator on a tiny artifact
    with tempfile.TemporaryDirectory() as td:
        p1, p2 = os.path.join(td, "a.bin"), os.path.join(td, "b.bin")
        s1 = write_artifact(p1, 8, 4, 16, seed=7)
        s2 = write_artifact(p2, 8, 4, 16, seed=7)
        assert s1 == s2 and os.path.getsize(p1) == artifact_bytes(8, 4, 16)
    print("selftest ok", {"default_bytes": b})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hidden", type=int, default=DEFAULT_HIDDEN)
    ap.add_argument("--rank", type=int, default=DEFAULT_RANK)
    ap.add_argument("--vocab", type=int, default=DEFAULT_VOCAB)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", help="artifact path (bf16 factors)")
    ap.add_argument("--manifest", help="manifest JSON path")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        _selftest()
        return 0
    if not args.out:
        ap.error("--out is required")
    try:
        artifact_bytes(args.hidden, args.rank, args.vocab)
    except ValueError as e:
        ap.error(str(e))
    if args.manifest and os.path.abspath(args.manifest) == os.path.abspath(args.out):
        ap.error("--manifest is --out: the manifest would replace the artifact it describes")
    t0 = time.time()
    sha = write_artifact(args.out, args.hidden, args.rank, args.vocab, args.seed)
    m = manifest(args.hidden, args.rank, args.vocab, args.seed, sha)
    text = json.dumps(m, indent=2)
    if args.manifest:
        with open(args.manifest, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    print(text)
    print(f"wrote {args.out} in {time.time() - t0:.1f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(memorax_cli.run(main))
