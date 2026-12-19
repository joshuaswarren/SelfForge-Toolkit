#!/usr/bin/env python3
"""bpe_dropout.py -- #14864 BPE-Dropout (Provilkov et al. 2020).

Stochastic subword segmentation: at each encoding step the lowest-rank
available merge is applied with probability 1-p; on a drop that merge is
banned for the rest of the word and the next-best merge is tried. This is
the semantics of HF ``tokenizers.models.BPE(dropout=p)`` — the same model
family export_tokenizer.py/ftok consumes — so a dropout encode here
matches what a dropout-enabled HF encode produces for the same merges.

p=0 reproduces the deterministic BPE segmentation; p=1 bans every merge
and returns characters. Used to regularize SFT corpora at token level and
to probe how brittle a tokenizer's canonical split is.

Usage:
    python3 tokenizer/bpe_dropout.py --tokenizer tok.json --dropout 0.1
    python3 tokenizer/bpe_dropout.py --merges merges.txt -p 0.1 --seed 7
    echo hello world | python3 tokenizer/bpe_dropout.py --merges merges.txt -p 0.1

Input lines are split on whitespace into pretokens (apply_bpe
convention); each pretoken is encoded independently and printed as
space-separated subwords. With --vocab vocab.json, --ids emits id lines
instead.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


def load_merges(path: Path) -> list[tuple[str, str]]:
    """GPT-2 style merges.txt in rank order."""
    merges = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.rstrip("\n")
        if not ln or ln.startswith("#"):
            continue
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


def encode_symbols(symbols: list[str], merges: list[tuple[str, str]],
                   dropout: float, rng: random.Random) -> list[str]:
    """Greedy min-rank merge loop. The best available pair is applied to
    all its occurrences with probability 1-dropout; a dropped pair is
    banned for the rest of this word (HF tokenizers semantics)."""
    if not 0.0 <= dropout <= 1.0:
        raise ValueError(f"dropout {dropout} outside [0, 1]")
    ranks = {pair: i for i, pair in enumerate(merges)}
    banned: set[tuple[str, str]] = set()
    while len(symbols) >= 2:
        best: tuple[str, str] | None = None
        best_rank = len(merges)
        for i in range(len(symbols) - 1):
            pair = (symbols[i], symbols[i + 1])
            r = ranks.get(pair)
            if r is not None and r < best_rank and pair not in banned:
                best, best_rank = pair, r
        if best is None:
            break
        if rng.random() < dropout:
            banned.add(best)
            continue
        merged = []
        i = 0
        while i < len(symbols):
            if (i + 1 < len(symbols)
                    and (symbols[i], symbols[i + 1]) == best):
                merged.append(best[0] + best[1])
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        symbols = merged
    return symbols


def encode_word(word: str, merges: list[tuple[str, str]],
                dropout: float, rng: random.Random) -> list[str]:
    return encode_symbols(list(word), merges, dropout, rng)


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
    vocab = load_vocab(args.vocab) if args.vocab else None
    if args.ids and vocab is None:
        raise SystemExit("--ids requires --vocab")
    rng = random.Random(args.seed)

    for line in sys.stdin:
        for w in line.rstrip("\n").split(" "):
            if not w:
                continue
            subwords = encode_word(w, merges, args.dropout, rng)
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
