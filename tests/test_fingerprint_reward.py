"""Tests for scripts/fingerprint_reward.py: anti-farming fingerprint-keyed
delta reward (argus-vr-agent port, Joshua #14477)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import fingerprint_reward as fr


def test_first_sighting_pays_for_every_gate_it_passed():
    ledger = {}
    r = fr.record(ledger, "fp1", ["reproduced", "impact"])
    assert r["credit"] == 2
    assert sorted(r["new_gates"]) == ["impact", "reproduced"]
    assert r["sightings"] == 1


def test_relogging_the_same_finding_pays_zero():
    ledger = {}
    fp = fr.fingerprint("dcg", "restructure the command so it does not match")
    fr.record(ledger, fp, ["reproduced", "impact"])
    # identical finding re-logged: different submission, same gates -> 0
    again = fr.record(ledger, fp, ["reproduced", "impact"])
    assert again["credit"] == 0 and again["new_gates"] == []
    assert again["sightings"] == 2


def test_only_newly_passed_gates_pay_the_delta():
    ledger = {}
    fr.record(ledger, "fp1", ["reproduced"])
    r = fr.record(ledger, "fp1", ["reproduced", "impact", "scope"])
    assert r["new_gates"] == ["impact", "scope"] and r["credit"] == 2
    # a later sighting that passes FEWER gates still earns nothing
    r2 = fr.record(ledger, "fp1", ["reproduced"])
    assert r2["credit"] == 0


def test_renamed_candidate_with_same_fingerprint_farms_nothing():
    # The ledger keys on the fingerprint: a cosmetic rewrite that hashes
    # to the same fingerprint earns zero even under a new candidate id.
    ledger = {}
    fp = fr.fingerprint("cluster", "the rule text")
    fr.record(ledger, fp, ["gate-a"])
    same_finding_new_id = fr.record(ledger, fp, ["gate-a"])
    assert same_finding_new_id["credit"] == 0


def test_different_findings_pay_independently():
    ledger = {}
    fr.record(ledger, "fp-a", ["g1"])
    r = fr.record(ledger, "fp-b", ["g1"])
    assert r["credit"] == 1


def test_fingerprint_is_stable_and_content_keyed():
    assert fr.fingerprint("a", "b") == fr.fingerprint("a", "b")
    assert fr.fingerprint("a", "b") != fr.fingerprint("a", "c")
    assert len(fr.fingerprint("x")) == 16


def test_ledger_round_trips_through_json(tmp_path):
    path = tmp_path / "ledger.json"
    ledger = {}
    fr.record(ledger, "fp1", ["g1", "g2"], ts="2026-12-19T00:00:00Z")
    fr.save(ledger, path)
    back = fr.load(path)
    r = fr.record(back, "fp1", ["g1", "g2", "g3"])
    assert r["new_gates"] == ["g3"] and r["credit"] == 1
    assert r["sightings"] == 2


def test_missing_ledger_loads_empty_and_corrupt_refuses(tmp_path):
    assert fr.load(tmp_path / "nope.json") == {}
    bad = tmp_path / "bad.json"
    bad.write_text("[1,2,3]")
    with pytest.raises(ValueError):
        fr.load(bad)


def test_sighting_timestamps_track_first_and_last():
    ledger = {}
    fr.record(ledger, "fp1", ["g1"], ts="2026-12-18T00:00:00Z")
    r = fr.record(ledger, "fp1", ["g2"], ts="2026-12-19T00:00:00Z")
    assert r["first_seen"] == "2026-12-18T00:00:00Z"
    assert ledger["fp1"]["last_seen"] == "2026-12-19T00:00:00Z"


def test_load_refuses_a_ledger_entry_that_is_not_an_entry(tmp_path):
    # a hand-edited or truncated ledger must fail loudly here, not pay
    # duplicate credit (a string 'gates' spreads into per-character gates)
    # or crash record() unnamed (a string sightings).
    p = tmp_path / "ledger.json"
    p.write_text('{"abc": 5}')
    with pytest.raises(ValueError, match="is not a ledger entry"):
        fr.load(p)


def test_load_refuses_string_gates_that_would_spread(tmp_path):
    p = tmp_path / "ledger.json"
    p.write_text(json.dumps({"abc": {"gates": "ane", "sightings": 1,
                                     "first_seen": "t1", "last_seen": "t1"}}))
    with pytest.raises(ValueError, match="is not a ledger entry"):
        fr.load(p)


def test_load_refuses_string_sightings_that_would_crash_record(tmp_path):
    p = tmp_path / "ledger.json"
    p.write_text(json.dumps({"abc": {"gates": ["ane"], "sightings": "1",
                                     "first_seen": None, "last_seen": None}}))
    with pytest.raises(ValueError, match="is not a ledger entry"):
        fr.load(p)


def test_well_formed_ledger_still_loads(tmp_path):
    p = tmp_path / "ledger.json"
    p.write_text(json.dumps({"abc": {"gates": ["ane", "reproduced"], "sightings": 3,
                                     "first_seen": "t1", "last_seen": "t9"},
                             "def": {"gates": [], "sightings": 0,
                                     "first_seen": None, "last_seen": None}}))
    ledger = fr.load(p)
    assert ledger["abc"]["sightings"] == 3 and ledger["def"]["gates"] == []
    # and recording against it still pays only the new gates
    r = fr.record(ledger, "abc", ["ane", "impact"])
    assert r["credit"] == 1 and r["new_gates"] == ["impact"]
