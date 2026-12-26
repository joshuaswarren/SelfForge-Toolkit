"""Parity tests for the single-pass ``ttsp.audit_isolation``.

The shipped version replaces the nested ``t in d.text`` scan with one
lookahead-regex pass per document plus a 2-byte-bucket sibling check at each
reported offset. These tests pin byte-identical output against the verbatim
pre-change implementation over adversarial inputs (overlapping ids, regex
metacharacters, one-character ids, unicode, boundary placements).
"""
import random
import string
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import ttsp  # noqa: E402
from ttsp import Doc, TtspConfig  # noqa: E402


def _ref_audit(docs, held_out_task_ids):
    """Pre-change implementation, verbatim."""
    ids = sorted({str(t) for t in held_out_task_ids if str(t)})
    return [(d.doc_id, t) for d in docs for t in ids if t in d.text]


def test_overlapping_ids_are_all_reported():
    docs = [Doc(doc_id="d0", text="xabc")]
    held = ["ab", "abc", "bc", "xab"]
    assert ttsp.audit_isolation(docs, held) == _ref_audit(docs, held)
    assert ttsp.audit_isolation(docs, held) == [
        ("d0", "ab"), ("d0", "abc"), ("d0", "bc"), ("d0", "xab")]


def test_one_char_and_boundary_ids():
    docs = [Doc(doc_id="d0", text="k"), Doc(doc_id="d1", text="ek"),
            Doc(doc_id="d2", text="ke"), Doc(doc_id="d3", text="q")]
    held = ["k", "ek", "q"]
    assert ttsp.audit_isolation(docs, held) == _ref_audit(docs, held)
    assert ("d0", "k") in ttsp.audit_isolation(docs, held)
    assert ("d1", "ek") in ttsp.audit_isolation(docs, held)
    assert ("d2", "k") in ttsp.audit_isolation(docs, held)


def test_pairs_come_back_in_sorted_id_order_per_doc():
    docs = [Doc(doc_id="d", text="zz b2 a1 c3 yy")]
    held = ["c3", "a1", "b2"]
    assert ttsp.audit_isolation(docs, held) == [("d", "a1"), ("d", "b2"), ("d", "c3")]


def test_empty_id_set_matches_reference():
    docs = [Doc(doc_id="d", text="anything task-x")]
    assert ttsp.audit_isolation(docs, []) == _ref_audit(docs, []) == []
    assert ttsp.audit_isolation(docs, [None, "", 0]) == []


def test_non_str_ids_are_stringified_like_reference():
    docs = [Doc(doc_id="d", text="id 42 appears")]
    held = [42, "x"]
    assert ttsp.audit_isolation(docs, held) == _ref_audit(docs, held)


def test_fuzz_against_reference():
    rng = random.Random(99)
    pool = ["task-mbpp-00317", "task-mbpp-0031", "task-mb", "ab", "abc", "x",
            "task-(special)", "t.++", "é-k", "aa", "a" * 40, "z", "|", "\\d",
            "k[0]", ".*"]
    pool += [f"task-{f}-{i:04d}" for f in ("gsm8k", "mbpp", "arc")
             for i in range(rng.randint(1, 6))]
    for _ in range(30):
        docs = []
        for i in range(60):
            body = "".join(rng.choice(string.ascii_lowercase + " .\n()é|[]*")
                           for _ in range(rng.randint(0, 400)))
            if rng.random() < 0.3:
                pos = rng.randint(0, len(body))
                body = body[:pos] + rng.choice(pool) + body[pos:]
            docs.append(Doc(doc_id=f"d{i}", text=body))
        held = rng.sample(pool, k=rng.randint(0, len(pool)))
        assert ttsp.audit_isolation(docs, held) == _ref_audit(docs, held)


def test_heterogeneous_prefix_ids_match_reference():
    """Ids sharing no common prefix: the shape that regressed the first
    single-pass alternation (w15/w14 review). Buckets keyed on the first
    k chars must still report exactly the reference pairs."""
    held = []
    for i in range(120):
        held += [f"gsm8k-{i:05d}", f"django__django-{i}", f"{i:06x}",
                 f"mbpp/sanitize/{i}", f" HumanEval/{i:03d}"]
    rng = random.Random(23)
    filler = "trace evidence reward entropy " * 20
    docs = []
    for i in range(200):
        text = filler * rng.randint(1, 3)
        if rng.random() < 0.05:
            pos = rng.randint(0, len(text))
            text = text[:pos] + rng.choice(held) + text[pos:]
        docs.append(Doc(doc_id=f"d{i:04d}", text=text))
    assert ttsp.audit_isolation(docs, held) == _ref_audit(docs, held)


def test_bucket_prefix_present_but_id_absent_leaks_nothing():
    """A doc containing a bucket's first-k prefix but no full id must not
    report a leak. The 1-char id forces the shared k down to 1 and still
    reports its own true occurrences."""
    docs = [Doc(doc_id="d0", text="gsm8k-99999 tail only"),
            Doc(doc_id="d1", text="django__django-XXX")]
    held = ["gsm8k-00001", "django__django-1", "a"]
    assert ttsp.audit_isolation(docs, held) == _ref_audit(docs, held)
    assert ttsp.audit_isolation(docs, held) == [("d0", "a"), ("d1", "a")]


def test_heterogeneous_timing_not_slower_than_reference():
    """Wall-clock parity guard for the heterogeneous-prefix shape: the
    bucketed scan must not fall back to per-offset alternation retries
    (the reviewed regression measured ~24x slower). Bound is generous for
    a shared box but decisively below that failure mode."""
    held = []
    for i in range(300):
        held += [f"gsm8k-{i:05d}", f"django__django-{i}", f"{i:06x}"]
    docs = [Doc(doc_id=f"d{i:04d}",
                text="solver trace converged reward " * 30)
            for i in range(1500)]
    old = min(_time_one(_ref_audit, docs, held) for _ in range(3))
    new = min(_time_one(ttsp.audit_isolation, docs, held) for _ in range(3))
    assert new <= old * 1.5, f"heterogeneous audit regressed: {new:.3f}s vs {old:.3f}s"


def _time_one(fn, docs, held):
    import time
    t0 = time.perf_counter()
    fn(docs, held)
    return time.perf_counter() - t0


def test_build_corpus_manifest_leaks_match_reference():
    cfg = TtspConfig(heldout_frac=0.3, seed=7)
    docs = [Doc(doc_id=f"d{i:03d}", text=f"agent note {i} " + "word " * 10)
            for i in range(12)]
    docs[3].text += " names task-xyz-1"
    docs[7].text += " names task-xyz-2 and task-xyz-1"
    held = ["task-xyz-1", "task-xyz-2", "task-absent"]
    leaks = ttsp.audit_isolation(docs, held)
    assert leaks == _ref_audit(docs, held)
    train, heldout, man = ttsp.build_corpus(docs, cfg, held_out_task_ids=held)
    assert man["task_leaks"] == [list(x) for x in _ref_audit(docs, held)]
    assert man["n_task_leak_dropped"] == len({d for d, _ in leaks}) == 2
    assert man["n_task_ids_audited"] == 3
    kept = {d.doc_id for d in train} | {d.doc_id for d in heldout}
    assert "d003" not in kept and "d007" not in kept
