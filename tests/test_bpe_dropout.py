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


def test_dropped_merge_is_postponed_and_requeued():
    # HF Word::merge_all semantics: a dropped candidate goes to a skip
    # list and is re-queued on the next non-dropped pop, rolling the die
    # per occurrence — it is NOT banned for the rest of the word.
    # Force only the first die to drop: the first ("a","a") occurrence
    # is postponed, the second applies, the first is re-queued and then
    # applies too -> same segmentation as p=0.
    class DropFirst:
        def __init__(self):
            self.calls = 0

        def random(self):
            self.calls += 1
            return 0.0 if self.calls == 1 else 1.0

    out = bd.encode_word("aaloaa", MERGES, 0.5, DropFirst())
    assert out == ["aa", "lo", "aa"]
    # The postponed merge was retried, not banned: both "aa" tokens exist.
    assert out.count("aa") == 2


def test_dropped_merge_can_be_dropped_again_on_requeue():
    # Drop the first two pops: both ("a","a") occurrences are postponed,
    # ("l","o") applies and drains the skip list; the re-queued ("a","a")
    # entries then roll fresh dice and apply.
    class DropFirstTwo:
        def __init__(self):
            self.calls = 0

        def random(self):
            self.calls += 1
            return 0.0 if self.calls <= 2 else 1.0

    out = bd.encode_word("aaloaa", MERGES, 0.5, DropFirstTwo())
    # ("l","o") merged while both ("a","a") candidates waited; on
    # re-queue both applied -> still the deterministic segmentation.
    assert out == ["aa", "lo", "aa"]


def test_perpetual_dropout_never_merges():
    # p=1 drops every pop: the queue drains into skip and nothing merges.
    class AlwaysDrop:
        def random(self):
            return 0.0

    assert bd.encode_word("aaaa", MERGES, 1.0, AlwaysDrop()) == list("aaaa")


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


def test_load_merges_keeps_hash_pairs_and_matches_tokenizer_json(tmp_path):
    f = tmp_path / "merges.txt"
    f.write_text("#version: 0.2\n# #\n# ##\na b\n", encoding="utf-8")
    j = tmp_path / "tok.json"
    j.write_text(json.dumps({"model": {"type": "BPE", "merges": [
        ["#", "#"], ["#", "##"], "a b"]}}), encoding="utf-8")
    want = [("#", "#"), ("#", "##"), ("a", "b")]
    assert bd.load_merges(f) == want
    assert bd.load_merges(f) == bd.load_merges_from_tokenizer_json(j)
    # Only a leading "#version:" line is skipped: a later '#'-led non-pair
    # line is rejected as malformed instead of silently dropped.
    f.write_text("# #\n# not a merge\n", encoding="utf-8")
    import pytest
    with pytest.raises(ValueError):
        bd.load_merges(f)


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


def test_cli_splits_on_tabs_and_crlf(tmp_path):
    merges = _write_merges(tmp_path)
    script = ROOT / "tokenizer" / "bpe_dropout.py"
    r = subprocess.run(
        [sys.executable, str(script), "--merges", str(merges), "-p", "0"],
        input="hello\tlo lo\r\n", capture_output=True, text=True, check=True)
    # tab and CRLF are pretoken separators; neither can glue two words into
    # one mergeable word (wB1 review).
    assert r.stdout == "hello\nlo\nlo\n"


def test_hoisted_index_matches_per_call_index():
    # The corpus path passes a shared index; it must produce the same
    # segmentation (and the same postponed-dropout outcome, same rng stream)
    # as letting encode_symbols build the index itself.
    merges = [("a", "b"), ("ab", "c"), ("b", "c"), ("a", "bc"), ("x", "y")]
    index = bd.build_index(merges)
    for p in (0.0, 0.4, 1.0):
        want = bd.encode_word("abcabcx", merges, p, random.Random(11))
        got = bd.encode_word("abcabcx", merges, p, random.Random(11), index=index)
        assert got == want


def test_build_index_last_duplicate_wins():
    merges = [("a", "b"), ("c", "d"), ("a", "b")]
    assert bd.build_index(merges)[("a", "b")] == (2, "ab")
