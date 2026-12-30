"""Tests for scripts/ngram_rollback_promoter.py (Workbook #212).

The promoter is pure and deterministic — these pin the promote/rollback
contract of the TensorFold-style note layer: same journal, same fold, same
event order, every time.

Run: python3 -m pytest tests/test_ngram_rollback_promoter.py   (no deps)
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import ngram_rollback_promoter as nrp

MINI = dict(min_stable=2, min_uses=2, top_k=4)


def teach(subject, text, date="2026-01-01"):
    op = {"op": "teach", "subject": subject, "text": text}
    if date is not None:
        op["effective_date"] = date
    return op


def correct(subject, text, date="2026-01-02"):
    return {"op": "correct", "subject": subject, "text": text,
            "effective_date": date}


def make_eligible(subject="capital of France"):
    """Journal prefix that leaves one stable, twice-used live fact."""
    return [
        teach(subject, "Paris is the capital of France"),
        {"op": "use", "subject": subject},
        {"op": "use", "subject": subject},
        teach("other", "an unrelated stable note"),
    ]


def test_promote_pass_pins_a_stable_used_fact():
    res = nrp.Promoter(**MINI).run(make_eligible() + [{"op": "promote_pass"}])
    assert [p.fact_id for p in res.pending_promotions] == ["capital of France#v1"]
    promote_events = [e for e in res.events if e["kind"] == "promote"]
    assert len(promote_events) == 1
    assert promote_events[0]["version"] == 1
    assert promote_events[0]["seq"] == 5


def test_no_promotion_before_a_pass_even_when_eligible():
    res = nrp.Promoter(**MINI).run(make_eligible())
    assert res.pending_promotions == ()
    assert not res.promotions


def test_fresh_or_unused_facts_stay_unpromoted():
    ops = [
        teach("a", "alpha"),
        teach("b", "beta"),
        {"op": "use", "subject": "b"},       # only one use — below min_uses
        {"op": "use", "subject": "b"},
        {"op": "promote_pass"},               # a is too fresh, b qualifies
    ]
    res = nrp.Promoter(min_stable=3, min_uses=2, top_k=4).run(ops)
    assert [p.subject for p in res.pending_promotions] == ["b"]


def test_correction_rolls_back_the_pin_immediately():
    ops = make_eligible() + [
        {"op": "promote_pass"},                    # pin v1 at seq 5
        correct("capital of France", "Lyon is the capital of France"),
    ]
    res = nrp.Promoter(**MINI).run(ops)
    assert [r.fact_id for r in res.rollbacks] == ["capital of France#v1"]
    rb = res.rollbacks[0]
    assert rb.reason == "version_superseded"
    assert rb.seq == 6                            # same position as the write
    assert res.pending_promotions == ()
    assert res.live_facts["capital of France"].text.startswith("Lyon")


def test_take_back_rolls_back_and_exposes_the_older_version():
    ops = make_eligible() + [
        correct("capital of France", "Lyon is the capital of France"),
        {"op": "use", "subject": "capital of France"},  # ages v2 to min_stable
        {"op": "promote_pass"},                    # pin v2 (now stable+used)
        {"op": "take_back", "subject": "capital of France"},
    ]
    res = nrp.Promoter(**MINI).run(ops)
    assert [r.version for r in res.rollbacks] == [2]
    assert res.rollbacks[0].reason == "retracted"
    # v1 surfaces again — it was superseded, never retracted.
    assert res.live_facts["capital of France"].version == 1


def test_a_corrected_fact_can_re_promote_once_it_is_stable_again():
    ops = make_eligible() + [
        {"op": "promote_pass"},
        correct("capital of France", "Lyon is the capital of France"),
        {"op": "use", "subject": "capital of France"},
        {"op": "use", "subject": "capital of France"},
        teach("pad", "filler to age the live version"),
        {"op": "promote_pass"},
    ]
    res = nrp.Promoter(**MINI).run(ops)
    assert [p.fact_id for p in res.promotions] == [
        "capital of France#v1", "capital of France#v2"]
    assert [r.fact_id for r in res.rollbacks] == ["capital of France#v1"]
    assert [p.fact_id for p in res.pending_promotions] == [
        "capital of France#v2"]


def test_back_dated_correction_never_outranks_a_newer_dated_fact():
    ops = [
        teach("launch day", "the launch is on a weekday", "2026-03-05"),
        correct("launch day", "the launch is Tuesday", "2026-01-01"),
    ]
    res = nrp.Promoter(**MINI).run(ops)
    assert res.live_facts["launch day"].version == 1


def test_take_back_uses_live_version_not_newest_arrival():
    ops = [
        teach("s", "first", "2026-03-01"),
        correct("s", "second", "2026-01-01"),      # back-dated: stays v1 live
        {"op": "take_back", "subject": "s"},        # retracts v1, not v2
    ]
    res = nrp.Promoter(**MINI).run(ops)
    assert res.live_facts["s"].version == 2


def test_determinism_same_journal_same_fold():
    ops = make_eligible() + [
        {"op": "promote_pass"},
        correct("capital of France", "Lyon is the capital of France"),
        {"op": "promote_pass"},
        {"op": "take_back", "subject": "capital of France"},
        {"op": "promote_pass"},
    ]
    a = nrp.Promoter(**MINI).run(ops)
    b = nrp.Promoter(**MINI).run([dict(o) for o in ops])
    assert nrp.state_sha256(a) == nrp.state_sha256(b)
    assert a.events == b.events


def test_top_k_caps_and_orders_by_use_count():
    ops = []
    for i, n_uses in enumerate((5, 1, 3, 9, 2)):
        subj = f"fact{i}"
        ops.append(teach(subj, f"content {i}"))
        ops += [{"op": "use", "subject": subj}] * n_uses
        ops.append(teach(f"pad{i}", "spacer"))     # age each write by one
    ops.append({"op": "promote_pass"})
    res = nrp.Promoter(min_stable=1, min_uses=1, top_k=3).run(ops)
    # res.promotions keeps emission (rank) order; pending sorts by fact_id.
    assert [p.subject for p in res.promotions] == ["fact3", "fact0", "fact2"]
    assert {p.subject for p in res.pending_promotions} == {
        "fact3", "fact0", "fact2"}


def test_rollback_burst_order_is_deterministic():
    ops = []
    for i in range(3):
        ops.append(teach(f"s{i}", f"v0 {i}"))
        ops += [{"op": "use", "subject": f"s{i}"}] * 2
        ops.append(teach(f"spacer{i}", "x"))
    ops.append({"op": "promote_pass"})
    # One op that stales all three pins at once? impossible — but corrections
    # land as separate ops; order them and check seqs still increase.
    ops += [correct("s2", "new"), correct("s0", "new"), correct("s1", "new")]
    res = nrp.Promoter(min_stable=1, min_uses=1, top_k=4).run(ops)
    assert [r.subject for r in res.rollbacks] == ["s2", "s0", "s1"]
    assert [r.seq for r in res.rollbacks] == sorted(r.seq for r in res.rollbacks)


def test_lookup_ranks_by_ngram_overlap_not_wording():
    ops = [
        teach("capital of France", "Paris is the capital of France"),
        teach("population of France", "France has sixty-eight million people"),
    ]
    res = nrp.Promoter(**MINI).run(ops)
    hit = nrp.lookup(res, "what is the capital of France", top=1)
    assert hit[0][0] == "capital of France"
    assert nrp.lookup(res, "unrelated waffle about clouds") == []


def test_receipt_shape_and_state_hash():
    ops = make_eligible() + [{"op": "promote_pass"}]
    res = nrp.Promoter(**MINI).run(ops)
    rec = nrp.receipt(res, min_stable=2, min_uses=2, top_k=4, ngram=2)
    assert rec["schema"] == nrp.SCHEMA
    assert rec["ops_read"] == len(ops)
    assert rec["promotions"] == 1 and rec["rollbacks"] == 0
    assert rec["pending_promotions"] == ["capital of France#v1"]
    assert rec["live"]["capital of France"]["text"].startswith("Paris")
    assert len(rec["state_sha256"]) == 64


def test_journal_errors_are_loud():
    p = nrp.Promoter(**MINI)
    with pytest.raises(nrp.PromoterError, match="unknown op"):
        list(p.run([{"op": "mutate"}]))
    with pytest.raises(nrp.PromoterError, match="unknown subject"):
        list(nrp.Promoter(**MINI).run([{"op": "use", "subject": "ghost"}]))
    with pytest.raises(nrp.PromoterError, match="unknown subject"):
        list(nrp.Promoter(**MINI).run(
            [{"op": "take_back", "subject": "ghost"}]))
    with pytest.raises(nrp.PromoterError, match="fully retracted"):
        list(nrp.Promoter(**MINI).run([
            teach("s", "x"), {"op": "take_back", "subject": "s"},
            {"op": "take_back", "subject": "s"},
        ]))
    with pytest.raises(nrp.PromoterError, match="effective_date"):
        list(nrp.Promoter(**MINI).run([teach("s", "x", "March 5")]))


def test_arg_validation():
    for bad in (dict(min_stable=0), dict(min_uses=0), dict(top_k=0),
                dict(ngram=0)):
        with pytest.raises(nrp.PromoterError):
            nrp.Promoter(**bad)


def test_cli_receipt_and_events(tmp_path, capsys):
    journal = tmp_path / "ops.jsonl"
    ops = make_eligible() + [
        {"op": "promote_pass"},
        correct("capital of France", "Lyon is the capital of France"),
    ]
    journal.write_text("".join(json.dumps(o) + "\n" for o in ops))
    receipt_path = tmp_path / "out" / "receipt.json"
    rc = nrp.main(["--journal", str(journal), "--receipt", str(receipt_path),
                   "--events", "--min-stable", "2", "--min-uses", "2"])
    assert rc == 0
    out = capsys.readouterr().out
    assert '"kind": "promote"' in out and '"kind": "rollback"' in out
    rec = json.loads(receipt_path.read_text())
    assert rec["schema"] == nrp.SCHEMA
    assert rec["promotions"] == 1 and rec["rollbacks"] == 1
    assert rec["live"]["capital of France"]["text"].startswith("Lyon")


def test_word_ngrams_handle_short_and_empty_docs():
    assert nrp.word_ngrams("") == frozenset()
    assert nrp.word_ngrams("solo", 2) == frozenset([("solo",)])
    grams = nrp.word_ngrams("The cat, the CAT!", 2)
    assert grams == {("the", "cat"), ("cat", "the"), ("the", "cat")}


def _mixed_journal(rng, subjects, words):
    """Seeded journal: teaches, corrections, uses, take_backs and pass ops."""
    ops = []
    vocab = [f"w{i}" for i in range(words)]
    for i in range(subjects):
        text = " ".join(rng.choice(vocab) for _ in range(rng.randint(8, 40)))
        ops.append(teach(f"subject-{i}", text))
        if i % 7 == 0:
            ops.append(correct(f"subject-{i}", " ".join(rng.choice(vocab) for _ in range(20))))
        if i % 5 == 0:
            ops.append({"op": "use", "subject": f"subject-{i}"})
        if i % 11 == 0:
            ops.append({"op": "take_back", "subject": f"subject-{i}"})
            ops.append(teach(f"subject-{i}", " ".join(rng.choice(vocab) for _ in range(15))))
        if i % 50 == 0:
            ops.append({"op": "promote_pass"})
    return ops, vocab


def test_fact_index_lookup_is_identical_to_linear_lookup():
    import random
    rng = random.Random(212)
    ops, vocab = _mixed_journal(rng, subjects=220, words=900)
    res = nrp.Promoter(**MINI).run(ops)
    index = nrp.FactIndex(res)
    live_texts = " ".join(v.text for v in res.live_facts.values())
    probes = [
        "",
        "unrelated waffle about clouds",
        " ".join(rng.choice(vocab) for _ in range(12)),
        " ".join(rng.choice(live_texts.split() or vocab) for _ in range(10)),
        vocab[rng.randrange(len(vocab))],
    ]
    for top in (1, 3, 10):
        for query in probes + [" ".join(rng.choice(vocab) for _ in range(6)) for _ in range(60)]:
            want = nrp.lookup(res, query, top=top)
            assert index.lookup(query, top=top) == want
            # the unified entry point answers the same on either fold form
            assert nrp.lookup(index, query, top=top) == want


def test_fact_index_lookup_honors_explicit_ngram():
    res = nrp.Promoter(**MINI, ngram=1).run(make_eligible("alpha"))
    index = nrp.FactIndex(res, ngram=1)
    query = "capital france"
    assert nrp.lookup(index, query) == nrp.lookup(res, query, ngram=1)
    assert nrp.lookup(index, query)
    # an explicit width other than the index's is rejected, not silently
    # answered from postings built at a different width
    with pytest.raises(nrp.PromoterError, match="ngram"):
        nrp.lookup(index, query, ngram=nrp.DEFAULT_NGRAM)


def test_fact_index_is_a_construction_snapshot():
    """A fold mutation after indexing must not corrupt the index's answer."""
    res = nrp.Promoter(**MINI).run(
        make_eligible("alpha") + make_eligible("beta"))
    index = nrp.FactIndex(res)
    before = index.lookup("capital france", top=5)
    # Removing a live fact leaves the index's snapshot intact (no KeyError).
    removed = next(iter(res.live_facts))
    res.live_facts.pop(removed)
    assert index.lookup("capital france", top=5) == before
    # Replacing a retained version is equally invisible to the snapshot.
    subject, version = next(iter(res.live_facts.items()))
    res.live_facts[subject] = replace(version, ngrams=nrp.word_ngrams("holographic pancakes"))
    assert nrp.lookup(res, "holographic pancakes", top=5)
    assert index.lookup("holographic pancakes", top=5) == []


def test_fact_index_negative_top_matches_linear_slice():
    """`top<0` slices the tail of the ranked list; zero-overlap subjects
    count toward that slice even though the index never scores them."""
    import random
    rng = random.Random(97)
    ops, vocab = _mixed_journal(rng, subjects=60, words=400)
    res = nrp.Promoter(**MINI).run(ops)
    index = nrp.FactIndex(res)
    probes = [" ".join(rng.choice(vocab) for _ in range(8)) for _ in range(40)]
    probes += [" ".join(v.text for v in res.live_facts.values())[:200]]
    n = len(res.live_facts)
    for top in (-1, -2, -n + 1, -n, -n - 4, 0):
        for query in probes:
            assert index.lookup(query, top=top) == nrp.lookup(res, query, top=top)


def test_fact_index_edges_and_validation():
    empty = nrp.Promoter(**MINI).run([])
    idx = nrp.FactIndex(empty)
    assert idx.lookup("anything") == [] and nrp.lookup(idx, "anything") == []
    with pytest.raises(nrp.PromoterError, match="ngram"):
        nrp.FactIndex(empty, ngram=0)
