"""Tests for tokenizer/bpe_dropout.py (#14864)."""
import json
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tokenizer"))
import bpe_dropout as bd

ROOT = Path(__file__).resolve().parent.parent

# Small merge table exercising rank order, multi-occurrence merges and a
# banned-merge fallback: "aaaa" -> "aa aa" -> "AAAA" under p=0.
MERGES = [
    ("a", "a"),      # rank 0
    ("aa", "aa"),    # rank 1
    ("l", "o"),      # rank 2
    ("lo", "lo"),    # rank 3
    ("hel", "lo"),   # rank 4
    ("h", "e"),      # rank 5
    ("he", "l"),     # rank 6
]


def test_zero_dropout_matches_deterministic_bpe():
    rng = random.Random(0)
    # p=0 must equal classic greedy BPE: merges applied in rank order.
    assert bd.encode_word("aaaa", MERGES, 0.0, rng) == ["aaaa"]
    assert bd.encode_word("hello", MERGES, 0.0, rng) == ["hello"]
    out = bd.encode_word("aaloaa", MERGES, 0.0, random.Random(0))
    assert out == ["aa", "lo", "aa"]


def test_full_dropout_returns_characters():
    rng = random.Random(0)
    assert bd.encode_word("aaaa", MERGES, 1.0, rng) == list("aaaa")
    assert bd.encode_word("hello", MERGES, 1.0, rng) == list("hello")


def test_seeded_dropout_is_reproducible_and_varies():
    word = "aaaa" * 3
    outs = {tuple(bd.encode_word(word, MERGES, 0.4, random.Random(s)))
            for s in range(64)}
    assert len(outs) > 1  # stochastic, but pinned to merge order
    for s in (1, 2, 3):
        a = bd.encode_word(word, MERGES, 0.4, random.Random(s))
        b = bd.encode_word(word, MERGES, 0.4, random.Random(s))
        assert a == b  # same seed -> same segmentation
    # every sampled segmentation rejoins to the word
    for o in outs:
        assert "".join(o) == word


def test_dropped_merge_is_banned_and_lower_ranks_still_apply():
    # Force the rank-0 ("a","a") merge to drop: monkeypatching rng so the
    # first draw is < p (drop) and later draws never drop.
    class DropFirst:
        def __init__(self):
            self.calls = 0

        def random(self):
            self.calls += 1
            return 0.0 if self.calls == 1 else 1.0

    out = bd.encode_word("aaloaa", MERGES, 0.5, DropFirst())
    # ("a","a") banned entirely for this word, but ("l","o") still merges.
    assert out == ["a", "a", "lo", "a", "a"]


def test_no_merge_pairs_returns_chars():
    assert bd.encode_word("zz", MERGES, 0.0, random.Random(0)) == ["z", "z"]


def test_dropout_out_of_range_rejected():
    import pytest
    with pytest.raises(ValueError):
        bd.encode_word("aa", MERGES, 1.5, random.Random(0))
    with pytest.raises(ValueError):
        bd.encode_word("aa", MERGES, -0.1, random.Random(0))


def test_load_merges_roundtrip(tmp_path):
    f = tmp_path / "merges.txt"
    f.write_text("#version: 0.2\na b\nab c\n", encoding="utf-8")
    assert bd.load_merges(f) == [("a", "b"), ("ab", "c")]


def test_load_merges_from_tokenizer_json(tmp_path):
    f = tmp_path / "tok.json"
    f.write_text(json.dumps({"model": {"type": "BPE", "merges": [
        "a b", ["ab", "c"]]}}), encoding="utf-8")
    assert bd.load_merges_from_tokenizer_json(f) == [("a", "b"), ("ab", "c")]
    f.write_text(json.dumps({"model": {"type": "Unigram", "merges": []}}))
    import pytest
    with pytest.raises(ValueError):
        bd.load_merges_from_tokenizer_json(f)


def _write_merges(tmp_path):
    f = tmp_path / "merges.txt"
    f.write_text("\n".join(f"{a} {b}" for a, b in MERGES) + "\n",
                 encoding="utf-8")
    return f


def test_cli_p0_deterministic_and_p1_chars(tmp_path):
    merges = _write_merges(tmp_path)
    script = ROOT / "tokenizer" / "bpe_dropout.py"
    r = subprocess.run(
        [sys.executable, str(script), "--merges", str(merges), "-p", "0"],
        input="hello\n", capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "hello"
    r = subprocess.run(
        [sys.executable, str(script), "--merges", str(merges), "-p", "1"],
        input="hello\n", capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "h e l l o"


def test_cli_seed_reproducible(tmp_path):
    merges = _write_merges(tmp_path)
    script = ROOT / "tokenizer" / "bpe_dropout.py"
    cmd = [sys.executable, str(script), "--merges", str(merges),
           "-p", "0.4", "--seed", "7"]
    a = subprocess.run(cmd, input="aaaa aaaa aaaa\n",
                       capture_output=True, text=True, check=True).stdout
    b = subprocess.run(cmd, input="aaaa aaaa aaaa\n",
                       capture_output=True, text=True, check=True).stdout
    assert a == b


def test_cli_ids(tmp_path):
    merges = _write_merges(tmp_path)
    vocab = tmp_path / "vocab.json"
    toks = {"hello": 0, "h": 1, "e": 2, "l": 3, "o": 4}
    vocab.write_text(json.dumps(toks), encoding="utf-8")
    script = ROOT / "tokenizer" / "bpe_dropout.py"
    r = subprocess.run(
        [sys.executable, str(script), "--merges", str(merges),
         "--vocab", str(vocab), "-p", "0", "--ids"],
        input="hello\n", capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "0"
    r = subprocess.run(
        [sys.executable, str(script), "--merges", str(merges),
         "--vocab", str(vocab), "-p", "1", "--ids"],
        input="hello\n", capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "1 2 3 3 4"
