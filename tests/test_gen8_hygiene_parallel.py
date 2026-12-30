"""Parity tests for the parallel near-dedup path in gen8_dataset_hygiene /
prepare_corpus: fork-pool signatures and chunked pair verification must
produce identical drops, identical verified counts, and identical reports as
the original serial computation."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gen8_dataset_hygiene as hy  # noqa: E402
import prepare_corpus as pc  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _benches(tmp_path: Path) -> dict:
    p = _write_jsonl(tmp_path / "bench.jsonl", [
        {"task_id": "v5-pub-001", "prompt": "this phrase must not appear in any row",
         "ref_impl": "def forward(x): return x"},
    ])
    return {"bench": hy.load_bench(p)}


def _corpus(n: int) -> list[dict]:
    """Docs with near-duplicate clusters so LSH candidates + verifies run."""
    vocab = [f"tok{i}" for i in range(300)]
    rows = []
    for i in range(n):
        body = " ".join(vocab[(i * 5 + j) % len(vocab)] for j in range(90))
        rows.append({"task_id": f"r-{i}", "prompt": body})
    for base in range(0, n, 8):
        clone = dict(rows[base])
        clone["task_id"] = f"r-{base}-retry"
        clone["prompt"] = clone["prompt"] + " extra tail"
        rows.append(clone)
    return rows


# Verbatim pre-change MinHash signature (multiply + full modulo per perm).
def _ref_minhash_sig(shingles: frozenset) -> list:
    if not shingles:
        return []
    sig = [pc._MH_PRIME] * pc._MH_PERMS
    for s in shingles:
        h1, h2 = pc._shingle_hash(s)
        for i in range(pc._MH_PERMS):
            v = (h1 + i * h2) % pc._MH_PRIME
            if v < sig[i]:
                sig[i] = v
    return sig


def test_minhash_sig_matches_reference_implementation():
    docs = [
        " ".join(f"w{i}_{j}" for j in range(k)) for i, k in enumerate([3, 20, 120, 400])
    ]
    for doc in docs:
        shingles = pc.word_ngrams(doc, 5)
        assert pc.minhash_sig(shingles) == _ref_minhash_sig(shingles)
    assert pc.minhash_sig(frozenset()) == []


def test_minhash_reduces_exact_multiples_and_max_hashes(monkeypatch):
    p = pc._MH_PRIME
    hashes = {
        ("exact multiples",): (p, 3 * p),
        ("wrap at permutation one",): (p - 1, 1),
        ("max hash",): ((1 << 64) - 1, (1 << 64) - 1),
        ("largest residues",): (p - 1, p - 1),
    }
    monkeypatch.setattr(pc, "_shingle_hash", hashes.__getitem__)
    for shingles in [*(frozenset([key]) for key in hashes), frozenset(hashes)]:
        assert pc.minhash_sig(shingles) == _ref_minhash_sig(shingles)


def test_minhash_sigs_parallel_matches_serial():
    sets = [pc.word_ngrams(" ".join(f"t{i}_{j}" for j in range(60)), 5) for i in range(150)]
    serial = pc.minhash_sigs(sets, workers=1)
    assert pc.minhash_sigs(sets, workers=4) == serial
    # Below the parallel threshold the map is serial regardless of workers.
    small = sets[:10]
    assert pc.minhash_sigs(small, workers=4) == [pc.minhash_sig(s) for s in small]


def test_near_dup_drop_parallel_matches_serial():
    sets = [
        pc.word_ngrams(" ".join(f"t{i}_{j}" for j in range(50)) + (" tail" if i % 5 == 0 else ""), 5)
        for i in range(200)
    ]
    drop_serial, verified_serial = pc.near_dup_drop(sets, 0.85, workers=1)
    drop_par, verified_par = pc.near_dup_drop(sets, 0.85, workers=4)
    assert drop_par == drop_serial
    assert verified_par == verified_serial


def test_near_dup_drop_preserves_union_find_semantics():
    """Transitive near-dup chain: all but the earliest drop, serial or pool."""
    base = " ".join(f"tok{i}" for i in range(60))
    a = pc.word_ngrams(base, 5)
    b = pc.word_ngrams(base + " x", 5)          # near-dup of a
    c = pc.word_ngrams(base + " x y", 5)        # near-dup of a and b
    d = pc.word_ngrams(" ".join(f"other{i}" for i in range(60)), 5)
    for workers in (1, 4):
        drop, verified = pc.near_dup_drop([a, b, c, d], 0.85, workers=workers)
        assert drop == {1, 2}
        assert verified >= 2


def _fork_unavailable(method):
    assert method == "fork"
    raise ValueError("fork is not available")


def test_spawn_only_falls_back_and_clears_fork_state(monkeypatch):
    monkeypatch.setattr(pc.multiprocessing, "get_context", _fork_unavailable)

    rows = [{"task_id": "r-0", "prompt": "a short corpus row"}]
    expected = [hy._prep_row((row, 3, False)) for row in rows]
    assert hy._prep_rows(rows, 3, 4, False) == expected
    assert (hy._FORK_PREP_ROWS, hy._FORK_PREP_NGRAM, hy._FORK_PREP_NEAR) == (None, 0, True)

    shingles = pc.word_ngrams("a short corpus row", 3)
    sets = [shingles] * 64  # reach the signature pool threshold
    sigs = pc.minhash_sigs(sets, workers=1)
    assert pc.minhash_sigs(sets, workers=4) == sigs
    assert pc._FORK_SHINGLE_SETS is None

    # Identical signatures for 12 rows yield 66 candidates, so verification
    # reaches its own pool even though signatures are supplied.
    assert pc.near_dup_drop(sets[:12], 0.85, workers=4, sigs=sigs[:12]) == (set(range(1, 12)), 66)
    assert (pc._FORK_SHINGLE_SETS, pc._FORK_THRESHOLD) == (None, 0.0)


def test_run_hygiene_forwards_workers_with_precomputed_signatures(tmp_path, monkeypatch):
    rows = [{"task_id": f"r-{i}", "prompt": f"corpus document {i}"} for i in range(64)]
    traces = _write_jsonl(tmp_path / "traces.jsonl", rows)
    serial = hy.run_hygiene([traces], {}, near_dedup_workers=1)
    real_near_dup_drop = pc.near_dup_drop
    forwarded = []

    def capture(shingle_sets, threshold, *, workers=1, sigs=None):
        forwarded.append((workers, len(sigs) if sigs is not None else None))
        return real_near_dup_drop(shingle_sets, threshold, workers=1, sigs=sigs)

    monkeypatch.setattr(pc.multiprocessing, "get_context", _fork_unavailable)
    monkeypatch.setattr(pc, "near_dup_drop", capture)
    assert hy.run_hygiene([traces], {}, near_dedup_workers=4) == serial
    assert forwarded == [(4, len(rows))]


def test_run_hygiene_parallel_report_identical(tmp_path):
    rows = _corpus(120)  # >= 64 exercises the pool path
    traces = _write_jsonl(tmp_path / "traces.jsonl", rows)
    benches = _benches(tmp_path)
    serial = hy.run_hygiene([traces], benches, near_dedup_workers=1)
    parallel = hy.run_hygiene([traces], benches, near_dedup_workers=4)
    assert json.dumps(parallel, sort_keys=True) == json.dumps(serial, sort_keys=True)
    assert parallel["counts"]["near_duplicates"] > 0
    assert parallel["counts"]["near_dup_pairs_verified"] > 0


def test_run_hygiene_small_corpus_matches_serial(tmp_path):
    """Below the pool threshold the same report must come out either way."""
    rows = _corpus(12)
    traces = _write_jsonl(tmp_path / "traces.jsonl", rows)
    benches = _benches(tmp_path)
    serial = hy.run_hygiene([traces], benches, near_dedup_workers=1)
    parallel = hy.run_hygiene([traces], benches, near_dedup_workers=4)
    assert json.dumps(parallel, sort_keys=True) == json.dumps(serial, sort_keys=True)


def test_run_hygiene_default_workers_is_parallel_capable(tmp_path):
    """Default (workers=0) auto-selects a pool; the report must still equal
    the forced-serial report."""
    rows = _corpus(80)
    traces = _write_jsonl(tmp_path / "traces.jsonl", rows)
    benches = _benches(tmp_path)
    serial = hy.run_hygiene([traces], benches, near_dedup_workers=1)
    auto = hy.run_hygiene([traces], benches)
    assert json.dumps(auto, sort_keys=True) == json.dumps(serial, sort_keys=True)
