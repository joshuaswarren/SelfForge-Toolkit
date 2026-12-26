"""Tokenize/row memoization in selfforge.efficiency_lab.traces.

The token layer is stdlib-only, so these run without torch: parity is against
the verbatim uncached derivations the runner used before the PR.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from selfforge.efficiency_lab import traces  # noqa: E402


def _trace(i: int, completion: str = "alpha beta gamma", **kw) -> traces.VerifiedTrace:
    return traces.VerifiedTrace(
        id=f"t-{i}", task_id="task", op="op", family="fam", backend="cuda",
        reward=1.0, speedup=None, prompt="", completion=completion, tokens=3, **kw)


def _raw_tokenize(text: str, vocab: int) -> list[int]:
    return [int(hashlib.sha256(tok.encode()).hexdigest(), 16) % vocab
            for tok in text.split()]


def test_tokenize_matches_raw_digest_per_token():
    for vocab in (2, 32, 50257):
        assert traces.tokenize("a b b c d a", vocab) == _raw_tokenize("a b b c d a", vocab)


def test_tokenize_reuses_digest_cache(monkeypatch):
    traces._TOKEN_DIGESTS.clear()
    calls = []
    real = hashlib.sha256

    def counting(data=b"", *a, **kw):
        calls.append(data)
        return real(data, *a, **kw)

    monkeypatch.setattr(traces.hashlib, "sha256", counting)
    traces.tokenize("one two one", 32)
    traces.tokenize("one two three", 32)
    assert sorted(set(calls)) == sorted({b"one", b"two", b"three"})
    assert len(calls) == 3          # each distinct token hashed exactly once


def test_tokenize_cache_overflow_stays_deterministic(monkeypatch):
    traces._TOKEN_DIGESTS.clear()
    monkeypatch.setattr(traces, "_TOKEN_DIGEST_LIMIT", 4)
    before = [traces.tokenize(f"w{i} w{i}", 32) for i in range(9)]
    after = [traces.tokenize(f"w{i} w{i}", 32) for i in range(9)]
    assert before == after
    for i, row in enumerate(after):
        assert row == _raw_tokenize(f"w{i} w{i}", 32)


def test_token_row_matches_legacy_shape():
    t = _trace(0, completion="a b c")
    ids = traces.tokenize("a b c", 16)
    while len(ids) < 8:
        ids = ids + ids[: 8 - len(ids)]
    assert traces.token_row(t, 16, 8) == ids[:8]


def test_token_row_short_ids_fallback():
    t = _trace(0, completion="only")
    h = int(hashlib.sha256(b"t-0").hexdigest(), 16)
    assert traces.token_row(t, 16, 8) == [h % 16, (h + 1) % 16] * 4


def test_token_row_prefers_baked_token_ids():
    t = _trace(0, completion="ignored text", token_ids=(3, 1, 4))
    assert traces.token_row(t, 16, 5) == [3, 1, 4, 3, 1]


def test_token_rows_cached_by_content():
    cache: dict = {}
    pool = [_trace(0), _trace(1, completion="delta epsilon")]
    first = traces.token_rows(pool, 16, 8, cache)
    # same traces again, plus a distinct object with identical content
    again = [_trace(0), _trace(1, completion="delta epsilon")]
    second = traces.token_rows(again, 16, 8, cache)
    assert second == first
    assert second[0] is first[0]       # memoized row object, not a re-derivation
    assert len(cache) == 2


def test_token_rows_cache_distinguishes_vocab_and_seq_len():
    cache: dict = {}
    pool = [_trace(0)]
    a = traces.token_rows(pool, 16, 8, cache)
    b = traces.token_rows(pool, 32, 8, cache)
    c = traces.token_rows(pool, 16, 4, cache)
    assert a != b and a != c
    assert len(cache) == 3
    assert all(len(row) == 4 for row in c)


def test_token_rows_no_cache_recomputes():
    pool = [_trace(0)]
    first = traces.token_rows(pool, 16, 8)
    second = traces.token_rows(pool, 16, 8)
    assert first == second and first[0] is not second[0]


def test_trace_vector_embedding_passthrough():
    t = _trace(0, embedding=(0.25, 0.5, 0.25))
    assert traces.trace_vector(t, 8) == [0.25, 0.5, 0.25]


def test_trace_vector_matches_raw_bag():
    t = _trace(0, completion="x y x z")
    v = [0.0] * 4
    for tok in _raw_tokenize("x y x z", 4):
        v[tok] += 1.0
    assert traces.trace_vector(t, 4) == v


def test_trace_vectors_cached_by_content():
    cache: dict = {}
    pool = [_trace(0, completion="x y"), _trace(1, completion="z")]
    first = traces.trace_vectors(pool, 8, cache)
    second = traces.trace_vectors([_trace(0, completion="x y"), _trace(1, completion="z")], 8, cache)
    assert second == first and second[0] is first[0]
    assert len(cache) == 2


def test_trace_vectors_cache_distinguishes_dim():
    cache: dict = {}
    pool = [_trace(0)]
    assert traces.trace_vectors(pool, 8, cache) != traces.trace_vectors(pool, 4, cache)
    assert len(cache) == 2
