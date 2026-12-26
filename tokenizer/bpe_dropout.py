#!/usr/bin/env python3
"""bpe_dropout.py -- #14864 BPE-Dropout (Provilkov et al. 2020).

Stochastic subword segmentation: candidate merges are popped from a
min-heap in (rank, position) order; each pop is applied with
probability 1-p. A dropped candidate is postponed to a skip list and
re-queued on the next non-dropped pop, so the dropout die is rolled
once per queued occurrence and a merge that later recreates a dropped
pair can still apply. This is the semantics of HF
``tokenizers.models.BPE(dropout=p)`` (``Word::merge_all``) — the same
model family export_tokenizer.py/ftok consumes — so a dropout encode
here matches what a dropout-enabled HF encode produces for the same
merges.

p=0 reproduces the deterministic BPE segmentation; p=1 bans every merge
and returns characters. Used to regularize SFT corpora at token level and
to probe how brittle a tokenizer's canonical split is.

Usage:
    python3 tokenizer/bpe_dropout.py --tokenizer tok.json --dropout 0.1
    python3 tokenizer/bpe_dropout.py --merges merges.txt -p 0.1 --seed 7
    echo hello world | python3 tokenizer/bpe_dropout.py --merges merges.txt -p 0.1

Input lines are split on any whitespace (spaces, tabs, CRLF) into
pretokens (apply_bpe convention); each pretoken is encoded independently
and printed as space-separated subwords. With --vocab vocab.json, --ids
emits id lines instead.
"""
from __future__ import annotations

import argparse
import heapq
import json
import random
import sys
from pathlib import Path


def load_merges(path: Path) -> list[tuple[str, str]]:
    """GPT-2 style merges.txt in rank order."""
    merges = []
    at_start = True
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.rstrip("\n")
        if not ln:
            continue
        # GPT-2 merges.txt opens with a single "#version: ..." header line;
        # only that line is a comment. Other lines starting with '#' are
        # real merge pairs (e.g. "# #"), so they must not be skipped.
        if at_start and ln.startswith("#version:"):
            at_start = False
            continue
        at_start = False
        parts = ln.split(" ")
        if len(parts) != 2:
            raise ValueError(f"{path}: bad merge line {ln!r}")
        merges.append((parts[0], parts[1]))
    return merges


def load_merges_from_tokenizer_json(path: Path) -> list[tuple[str, str]]:
    """HF tokenizer.json BPE model merges, in rank order."""
    model = json.loads(path.read_text(encoding="utf-8")).get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        raise ValueError(f"{path}: model.type is not BPE")
    merges = []
    for m in model.get("merges") or []:
        if isinstance(m, str):
            a, _, b = m.partition(" ")
        elif isinstance(m, (list, tuple)) and len(m) == 2:
            a, b = m
        else:
            raise ValueError(f"{path}: unparseable merge {m!r}")
        merges.append((a, b))
    return merges


def load_vocab(path: Path) -> dict[str, int]:
    return {str(k): int(v) for k, v in
            json.loads(path.read_text(encoding="utf-8")).items()}


def merge_index(merges: list[tuple[str, str]]) -> tuple[dict[tuple[str, str], int],
                                                        dict[tuple[str, str], str]]:
    """Rank and merged-string lookups for a merges table, built once.

    The maps are constant across the words of one corpus pass; rebuilding
    them inside ``encode_symbols`` cost O(merges) per word, which on a
    production table dwarfs the merge loop itself. Build once here and pass
    ``index=`` down; ``encode_symbols`` still builds its own when no index
    is given, so the per-call contract is unchanged.
    """
    rank_of: dict[tuple[str, str], int] = {}
    new_id_of: dict[tuple[str, str], str] = {}
    for i, (a, b) in enumerate(merges):
        rank_of[(a, b)] = i
        new_id_of[(a, b)] = a + b
    return rank_of, new_id_of


def encode_symbols(symbols: list[str], merges: list[tuple[str, str]],
                   dropout: float, rng: random.Random,
                   index: tuple[dict[tuple[str, str], int],
                                dict[tuple[str, str], str]] | None = None) -> list[str]:
    """Per-occurrence merge loop matching HF ``Word::merge_all``.

    A candidate is a (rank, pos, new_id) heap entry for one adjacent
    pair occurrence. Each pop rolls the dropout die; a drop postpones
    the entry to ``skip``, and the first non-dropped pop drains ``skip``
    back into the queue before validity checks — so a dropped pair is
    retried (with a fresh die roll) whenever a later merge re-queues it.
    Stale entries (tombstoned left symbol, last symbol, or a pair that
    no longer maps to the queued ``new_id``) are discarded, matching
    the Rust implementation."""
    if not 0.0 <= dropout <= 1.0:
        raise ValueError(f"dropout {dropout} outside [0, 1]")
    rank_of, new_id_of = index if index is not None else merge_index(merges)

    # Linked-list symbols: c = current string, prev/next = live-neighbor
    # indices (-1 at the ends), dead = tombstoned as a merge's right side.
    n = len(symbols)
    sym = [{"c": s,
            "prev": i - 1 if i > 0 else -1,
            "next": i + 1 if i + 1 < n else -1,
            "dead": False} for i, s in enumerate(symbols)]

    queue: list[tuple[int, int, str]] = []
    for i in range(n - 1):
        pair = (symbols[i], symbols[i + 1])
        if pair in rank_of:
            queue.append((rank_of[pair], i, new_id_of[pair]))
    heapq.heapify(queue)
    skip: list[tuple[int, int, str]] = []

    while queue:
        rank, pos, new_id = heapq.heappop(queue)
        if rng.random() < dropout:
            skip.append((rank, pos, new_id))
            continue
        # First non-dropped pop re-queues every postponed candidate.
        if skip:
            queue.extend(skip)
            skip.clear()
            heapq.heapify(queue)
        s = sym[pos]
        if s["dead"]:
            continue
        nxt = s["next"]
        if nxt == -1:
            continue
        right = sym[nxt]
        pair = (s["c"], right["c"])
        if pair not in rank_of or new_id_of[pair] != new_id:
            continue
        # Merge: left absorbs right, right is tombstoned.
        s["c"] = new_id
        s["next"] = right["next"]
        right["dead"] = True
        if right["next"] > -1:
            sym[right["next"]]["prev"] = pos
        prev = s["prev"]
        if prev >= 0:
            pp = (sym[prev]["c"], s["c"])
            if pp in rank_of:
                heapq.heappush(queue, (rank_of[pp], prev, new_id_of[pp]))
        if s["next"] != -1:
            np_ = (s["c"], sym[s["next"]]["c"])
            if np_ in rank_of:
                heapq.heappush(queue, (rank_of[np_], pos, new_id_of[np_]))

    return [s["c"] for s in sym if not s["dead"]]


def encode_word(word: str, merges: list[tuple[str, str]],
                dropout: float, rng: random.Random,
                index: tuple[dict[tuple[str, str], int],
                             dict[tuple[str, str], str]] | None = None) -> list[str]:
    return encode_symbols(list(word), merges, dropout, rng, index)


def main() -> int:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--tokenizer", type=Path,
                     help="HF tokenizer.json with a BPE model")
    src.add_argument("--merges", type=Path, help="GPT-2 style merges.txt")
    ap.add_argument("--vocab", type=Path,
                    help="vocab.json; required by --ids")
    ap.add_argument("-p", "--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--ids", action="store_true",
                    help="emit token ids instead of subword strings")
    args = ap.parse_args()

    merges = (load_merges_from_tokenizer_json(args.tokenizer)
              if args.tokenizer else load_merges(args.merges))
    index = merge_index(merges)
    vocab = load_vocab(args.vocab) if args.vocab else None
    if args.ids and vocab is None:
        raise SystemExit("--ids requires --vocab")
    rng = random.Random(args.seed)

    for line in sys.stdin:
        # Split on any whitespace run (space, tab, CRLF), matching the
        # docstring's "split on whitespace" contract (wB1 review).
        for w in line.split():
            subwords = encode_word(w, merges, args.dropout, rng, index)
            if args.ids:
                missing = [s for s in subwords if s not in vocab]
                if missing:
                    raise SystemExit(
                        f"subwords missing from vocab: {missing[:5]!r}")
                print(" ".join(str(vocab[s]) for s in subwords))
            else:
                print(" ".join(subwords))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
