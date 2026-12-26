"""Equivalence: a hoisted merge index encodes exactly like the per-call build.

The index (``rank_of``/``new_id_of``) is pure constant state for a merges
table; building it once and passing ``index=`` down must not move a single
output word. Pinned across dropout values, seeds, and words that exercise
cascades, repeat runs and unicode.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tokenizer"))
import bpe_dropout as bd

# Same table family as test_bpe_dropout.py, plus a cascade pair and unicode:
# ("a", "a") -> "aa" then ("aa", "aa") -> "aaaa", so merge results re-queue
# pairs the index must resolve exactly as the inline build did.
MERGES = [
    ("a", "a"),      # rank 0
    ("aa", "aa"),    # rank 1
    ("l", "o"),      # rank 2
    ("lo", "lo"),    # rank 3
    ("hel", "lo"),   # rank 4
    ("h", "e"),      # rank 5
    ("he", "l"),     # rank 6
    ("é", "s"),      # rank 7  (unicode symbols)
    ("aaaa", "a"),   # rank 8  (cascade candidate off rank 1's output)
]

WORDS = ["", "a", "hello", "aaaa", "aaloaa", "aaaa" * 8, "ababab",
         "héllös", "level", "aaaa" + "hello" + "aaaa"]


def test_index_matches_the_inline_build():
    rank_of, new_id_of = bd.merge_index(MERGES)
    for i, (a, b) in enumerate(MERGES):
        assert rank_of[(a, b)] == i
        assert new_id_of[(a, b)] == a + b


def test_indexed_encoding_equals_per_call_build():
    idx = bd.merge_index(MERGES)
    for word in WORDS:
        for p in (0.0, 0.1, 0.4, 1.0):
            for seed in range(32):
                old = bd.encode_word(word, MERGES, p, random.Random(seed))
                new = bd.encode_word(word, MERGES, p, random.Random(seed), idx)
                assert new == old, (word, p, seed, old, new)


def test_one_shared_index_across_a_corpus():
    # One index reused for every word of a pass: each word still gets the
    # segmentation its own per-call build would give it.
    idx = bd.merge_index(MERGES)
    corpus = [WORDS[s % len(WORDS)] * (1 + s % 3) for s in range(64)]
    old = [bd.encode_word(w, MERGES, 0.4, random.Random(s))
           for s, w in enumerate(corpus)]
    new = [bd.encode_word(w, MERGES, 0.4, random.Random(s), idx)
           for s, w in enumerate(corpus)]
    assert new == old


def test_p_zero_is_deterministic_bpe_with_and_without_index():
    idx = bd.merge_index(MERGES)
    assert bd.encode_word("aaaa", MERGES, 0.0, random.Random(0)) == ["aaaa"]
    assert bd.encode_word("aaaa", MERGES, 0.0, random.Random(0), idx) == ["aaaa"]
    assert bd.encode_word("hello", MERGES, 0.0, random.Random(0)) == ["hello"]
    assert bd.encode_word("hello", MERGES, 0.0, random.Random(0), idx) == ["hello"]
