"""Tests for scripts/self_review.py (WB #295 — failure ledger and pre-claim review).

Run: python3 -m pytest tests/test_self_review.py
Network-free: ledgers and evidence files live under tmp_path.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import campaign_state as cs
import self_review as sr

IDEA = "transpose KV before quant"
CLOSE = "transpose costs more than it saves -> quantize in place -> close"
OPEN = "transpose costs more than it saves -> quantize in place -> open"
MEASURED = {"samples": [396, 394, 397, 395], "target": 412, "better": "higher",
            "unit": "%", "condition": "batch 1"}
FULL = {**MEASURED, "next_variant": "quantize in place"}


@pytest.fixture
def lab(tmp_path):
    """(campaign root, campaign id, evidence file)"""
    root = tmp_path / "campaign"
    cid = cs.new_campaign(root, "gen9", "m4-max")["id"]
    evidence = tmp_path / "bench.json"
    evidence.write_text("[396, 394, 397, 395]")
    return root, cid, evidence


def close(lab, hypothesis=IDEA, entry=CLOSE, **kwargs):
    root, cid, evidence = lab
    return sr.log_failure(root, cid, hypothesis, entry,
                          **{"closure": MEASURED, "evidence": evidence, **kwargs})


def new_file(lab, text="a new run"):
    path = lab[2].parent / "new.json"
    path.write_text(text)
    return path


# ---- one-line entries -----------------------------------------------------------------


def test_entry_parses_and_keeps_tight_arrows():
    assert sr.parse_entry(" fp8->fp16 cast is slow -> keep fp8 -> open ") == (
        "fp8->fp16 cast is slow", "keep fp8", False)
    assert sr.parse_entry("a -> b -> close") == ("a", "b", True)


@pytest.mark.parametrize("entry", [
    "", "too slow", "too slow -> open", "too slow -> retry -> maybe", "too slow -> retry -> Close",
    "too slow -> - -> open", "- -> retry -> open", "a -> b -> c -> open", "a\nb -> c -> open",
    "a " * sr.MAX_LINE + "-> b -> open", None,
])
def test_malformed_entry_is_refused(entry):
    with pytest.raises(sr.ReviewError):
        sr.parse_entry(entry)


def test_line_length_limit_is_inclusive():
    assert sr._one_line("x", "a" * sr.MAX_LINE)
    with pytest.raises(sr.ReviewError):
        sr._one_line("x", "a" * (sr.MAX_LINE + 1))


# ---- closure proof ------------------------------------------------------------------------


def physical(**kwargs):
    base = {k: v for k, v in FULL.items() if k != "samples"}
    return {**base, "limit": 400, **kwargs}


@pytest.mark.parametrize("closure", [
    FULL,
    {**FULL, "better": "lower", "target": 390},
    physical(),
    physical(better="lower", limit=5.0, target=4.9),
])
def test_out_of_reach_targets_close(closure):
    sr.check_closure(closure)


# mean 395.5, sample stdev 1.291: the best case is 398.08 upward and 392.92 downward
@pytest.mark.parametrize("closure", [
    {**FULL, "target": 398},
    {**FULL, "better": "lower", "target": 393},
    {**FULL, "samples": [398, 398, 398, 398], "target": 398},
    physical(limit=412),
    physical(better="lower", limit=4.9, target=4.9),
    physical(better="lower", limit=400, target=412),
])
def test_reachable_targets_stay_open(closure):
    with pytest.raises(sr.ReviewError, match="leave it open"):
        sr.check_closure(closure)


def test_noise_margin_is_two_sample_deviations():
    sr.check_closure({**FULL, "target": 398.1})
    sr.check_closure({**FULL, "better": "lower", "target": 392.9})


@pytest.mark.parametrize("change", [
    {"samples": [396, 394, 397]},
    {"samples": [396, 394, 397, float("nan")]},
    {"samples": [396, 394, 397, True]},
    {"samples": [396, 394, 397, "395"]},
    {"samples": "3963"},
    {"samples": 396},
    {"limit": 400},
    {"target": None},
    {"target": float("inf")},
    {"better": "bigger", "target": 300},
    {"unit": " "},
    {"unit": None},
    {"condition": ""},
    {"next_variant": None},
])
def test_incomplete_or_invalid_proof_is_refused(change):
    with pytest.raises(sr.ReviewError):
        sr.check_closure({**FULL, **change})


def test_a_boolean_is_not_a_limit():
    with pytest.raises(sr.ReviewError, match="finite number"):
        sr.check_closure(physical(limit=True))


def test_words_alone_cannot_close():
    no_numbers = {k: v for k, v in FULL.items() if k != "samples"}
    with pytest.raises(sr.ReviewError, match="measured samples or a physical limit"):
        sr.check_closure({**no_numbers, "reason": "deadline, looks impossible"})
    with pytest.raises(sr.ReviewError):
        sr.check_closure("impossible")


# ---- logging ---------------------------------------------------------------------------------


def test_open_failure_is_recorded_with_its_next_variant(lab):
    root, cid, _ = lab
    written = sr.log_failure(root, cid, IDEA, OPEN)
    assert sr.load_ledger(root) == [written]
    assert (written["cause"], written["next_variant"], written["kind"]) == (
        "transpose costs more than it saves", "quantize in place", "failure")
    assert written["evidence"] is None
    (hit,) = sr.propose(root, IDEA)["hits"]
    assert (hit["status"], hit["cause"], hit["next_variant"]) == (
        "open", written["cause"], written["next_variant"])
    assert not cs.deadends_path(root).exists()
    assert "quantize in place" in cs._jsonl_rows(root / "memory.jsonl")[0]["body"]


def test_closure_lands_in_the_shared_dead_end_corpus(lab):
    root, cid, evidence = lab
    close(lab)
    (hit,) = cs.check_deadend(root, IDEA)
    assert hit["falsified_by"] == "transpose costs more than it saves"
    assert hit["evidence"] == str(evidence)
    assert hit["closure"]["samples"] == MEASURED["samples"]
    assert not sr.failures_path(root).exists()
    assert cs.resume(root, cid)["deadends"]["n"] == 1


def test_same_proof_is_a_duplicate_and_a_new_proof_is_a_new_row(lab):
    root = lab[0]
    close(lab)
    assert close(lab)["duplicate"] is True
    assert len(sr.load_ledger(root)) == 1
    close(lab, evidence=new_file(lab))
    assert len(sr.load_ledger(root)) == 2


def test_proof_upgrades_a_free_text_dead_end(lab):
    root, cid, _ = lab
    cs.add_deadend(root, cid, IDEA, "looked slow")
    close(lab)
    assert ["closure" in r for r in sr.load_ledger(root)] == [False, True]


@pytest.mark.parametrize("change", [
    {"closure": None},
    {"closure": {**MEASURED, "target": 396}},
    {"evidence": None},
    {"evidence": "/nonexistent/bench.json"},
    {"entry": OPEN},
    {"entry": "slow -> Transpose KV, before quant! -> close"},
    {"hypothesis": "  "},
])
def test_bad_log_writes_nothing(lab, change):
    with pytest.raises(sr.ReviewError):
        close(lab, **change)
    assert sr.load_ledger(lab[0]) == []


def test_empty_evidence_file_is_refused(lab):
    with pytest.raises(sr.ReviewError, match="is empty"):
        close(lab, evidence=new_file(lab, " \n"))
    with pytest.raises(sr.ReviewError, match="does not exist"):
        sr.log_failure(lab[0], lab[1], IDEA, OPEN, evidence="gone.json")


def test_unknown_campaign_is_refused(lab):
    with pytest.raises(KeyError):
        sr.log_failure(lab[0], "nope-0000", IDEA, OPEN)


def test_next_variant_must_clear_the_dead_end_search(lab):
    root, cid, _ = lab
    dead = close(lab)
    entry = "loads stall -> transpose KV before quant -> open"
    with pytest.raises(sr.ReviewError, match=dead["id"]):
        sr.log_failure(root, cid, "fuse the loads", entry)
    assert len(sr.load_ledger(root)) == 1
    sr.log_failure(root, cid, "fuse the loads", entry, new_evidence=new_file(lab))
    similar = "loads stall -> transpose KV after quant -> open"
    sr.log_failure(root, cid, "fuse the loads", similar,
                   distinct={dead["id"]: "quantized layout is transposed, not the raw one"})
    assert len(sr.load_ledger(root)) == 3


# ---- dead-end search ----------------------------------------------------------------------------


@pytest.mark.parametrize("wording", [
    IDEA, "Transpose-KV before quant.", "quantize after a KV transpose",
    "transposing the kv_cache before quantization",
])
def test_closed_idea_is_found_under_other_wording(lab, wording):
    dead = close(lab)
    report = sr.propose(lab[0], wording)
    assert report["verdict"] == "blocked"
    assert report["unanswered"] == [dead["id"]]
    assert report["hits"][0]["status"] == "closed"
    assert report["hits"][0]["cause"] == "transpose costs more than it saves"


def test_word_endings_and_filler_words_do_not_change_the_score(lab):
    close(lab)
    assert sr.propose(lab[0], "quantize after a KV transpose")["hits"][0]["score"] == 0.75


def test_unrelated_idea_is_clear_and_reports_the_search_size(lab):
    close(lab)
    report = sr.propose(lab[0], "widen the FP8 matmul kernel")
    assert (report["verdict"], report["hits"], report["searched"]) == ("clear", [], 1)


def test_similarity_threshold_is_inclusive_and_hits_are_ranked(lab):
    root, cid, _ = lab
    cs.add_deadend(root, cid, "alpha beta gamma delta", "slow")
    cs.add_deadend(root, cid, "alpha beta", "slow")
    assert [h["score"] for h in sr.propose(root, "alpha beta")["hits"]] == [1.0, 0.67]
    assert [h["score"] for h in sr.propose(root, "alpha beta one two")["hits"]] == [0.67, 0.5]
    assert sr.propose(root, "alpha one two three")["hits"] == []


def test_same_words_in_another_order_are_similar_not_same(lab):
    dead = close(lab)
    swapped = "quant before transpose KV"
    assert sr.propose(lab[0], swapped)["verdict"] == "blocked"
    assert sr.propose(lab[0], swapped, distinct={dead["id"]: "quant runs first"})["verdict"] \
        == "clear"


def test_same_idea_needs_evidence_the_closure_did_not_cite(lab):
    root, _, evidence = lab
    dead = close(lab)
    why = {dead["id"]: "this time it is different"}
    assert sr.propose(root, IDEA, distinct=why)["verdict"] == "blocked"
    assert sr.propose(root, IDEA, new_evidence=evidence)["verdict"] == "blocked"
    copy = new_file(lab, evidence.read_text())
    assert sr.propose(root, IDEA, new_evidence=copy)["verdict"] == "blocked"
    assert sr.propose(root, IDEA, new_evidence=new_file(lab))["verdict"] == "clear"


def test_every_matching_dead_end_needs_its_own_answer(lab):
    first = close(lab)
    second = close(lab, hypothesis="transpose KV before the matmul",
                   distinct={first["id"]: "x"})
    query = "transpose KV before softmax"
    report = sr.propose(lab[0], query, distinct={first["id"]: "softmax, not quant"})
    assert report["unanswered"] == [second["id"]]


def test_difference_must_say_something(lab):
    dead = close(lab)
    with pytest.raises(sr.ReviewError, match=dead["id"]):
        sr.propose(lab[0], "transpose KV after quant", distinct={dead["id"]: " "})


def test_free_text_dead_end_blocks_until_answered(lab):
    root, cid, _ = lab
    dead = cs.add_deadend(root, cid, IDEA, "looked slow")
    report = sr.propose(root, IDEA)
    assert (report["verdict"], report["hits"][0]["status"]) == ("blocked", "closed-unproven")
    assert sr.propose(root, IDEA, distinct={dead["id"]: "never measured"})["verdict"] == "clear"


def test_declared_next_variant_is_not_blocked_by_its_parent(lab):
    close(lab, entry="wrong order -> transpose KV after quant -> close")
    assert sr.propose(lab[0], "Transpose KV after quant")["verdict"] == "clear"
    assert sr.propose(lab[0], "transpose KV after the quant step")["verdict"] == "blocked"


def test_third_open_failure_parks_the_idea(lab):
    root, cid, evidence = lab
    for _ in range(2):
        sr.log_failure(root, cid, IDEA, OPEN, evidence=evidence)
        assert sr.propose(root, IDEA)["verdict"] == "clear"
    row = sr.log_failure(root, cid, IDEA, OPEN, evidence=evidence)
    report = sr.propose(root, IDEA, distinct={row["id"]: "one more try"})
    assert report["verdict"] == "blocked"
    assert {h["status"] for h in report["hits"]} == {"retry-exhausted"}
    assert sr.propose(root, IDEA, new_evidence=evidence)["verdict"] == "blocked"
    assert sr.propose(root, IDEA, new_evidence=new_file(lab))["verdict"] == "clear"
    other = "transpose KV after quant"
    assert sr.propose(root, other)["verdict"] == "clear"
    sr.log_failure(root, cid, other, OPEN)
    status = {h["hypothesis"]: h["status"] for h in sr.propose(root, IDEA)["hits"]}
    assert status == {IDEA: "retry-exhausted", other: "open"}


def test_only_open_failures_of_the_same_idea_count_as_retries(lab):
    root, cid, _ = lab
    sr.log_failure(root, cid, IDEA, OPEN)
    for _ in range(3):
        sr.log_failure(root, cid, "fuse the loads", OPEN)
    assert sr.propose(root, IDEA)["verdict"] == "clear"
    for text in ("one", "two", "three"):
        close(lab, evidence=new_file(lab, text))
    statuses = [h["status"] for h in sr.propose(root, IDEA)["hits"]]
    assert sorted(statuses) == ["closed", "closed", "closed", "open"]


def test_search_without_a_campaign_is_not_a_clear(tmp_path):
    with pytest.raises(sr.ReviewError, match="no campaign"):
        sr.propose(tmp_path / "typo", IDEA)


def test_ideas_made_of_stop_words_still_compare(lab):
    root, cid, _ = lab
    cs.add_deadend(root, cid, "to the", "slow")
    assert sr.propose(root, "then by")["verdict"] == "clear"
    assert sr.propose(root, "to the")["verdict"] == "blocked"
    with pytest.raises(sr.ReviewError):
        sr.propose(root, "->")


@pytest.mark.parametrize("closure", [{**FULL, "target": 300}, None, {}])
def test_edited_proof_fails_the_read(lab, closure):
    root = lab[0]
    close(lab)
    (row,) = cs._jsonl_rows(cs.deadends_path(root))
    cs.deadends_path(root).write_text(json.dumps({**row, "closure": closure}) + "\n")
    with pytest.raises(sr.ReviewError):
        sr.propose(root, "anything else")


# ---- pre-claim checklist -----------------------------------------------------------------------------


@pytest.fixture
def claim(lab):
    held = {"result": "held", "note": "looked for it", "evidence": str(lab[2])}
    return {"claim": "prefill is 12% faster", "hypothesis": "fuse the loads",
            "checks": {**{name: dict(held) for name in sr.CHECKS},
                       "recompute": {**held, "claimed": 12, "recomputed": 11.5, "tolerance": 0.5}}}


def problems(lab, claim):
    report = sr.review_claim(lab[0], claim)
    names = [f["check"] for f in report["findings"]]
    assert report["verdict"] == ("blocked" if names else "ready")
    return names


def test_fully_answered_claim_is_ready(lab, claim):
    assert problems(lab, claim) == []


@pytest.mark.parametrize("name", sr.CHECKS)
def test_each_check_is_required(lab, claim, name):
    del claim["checks"][name]
    assert problems(lab, claim) == [name]


def test_an_empty_checklist_lists_every_question(lab, claim):
    del claim["checks"]
    report = sr.review_claim(lab[0], claim)
    assert [f["check"] for f in report["findings"]] == list(sr.CHECKS)
    assert all(q in f["problem"] for q, f in zip(sr.CHECKS.values(), report["findings"]))


@pytest.mark.parametrize("name", sr.CHECKS)
def test_only_optional_checks_accept_not_applicable(lab, claim, name):
    claim["checks"][name] = {"result": "na", "note": "no classifier involved"}
    assert problems(lab, claim) == ([name] if name in ("counterexample", "recompute") else [])
    claim["checks"][name]["note"] = ""
    assert problems(lab, claim) == [name]


@pytest.mark.parametrize("change", [
    {"result": "broke"}, {"result": None}, {"note": ""}, {"note": "a\nb"},
    {"evidence": None}, {"evidence": "gone.txt"},
])
def test_a_check_that_did_not_hold_blocks(lab, claim, change):
    claim["checks"]["mock_gap"].update(change)
    assert problems(lab, claim) == ["mock_gap"]


@pytest.mark.parametrize("numbers,ok", [
    ({"recomputed": 11.5, "tolerance": 0.5}, True),
    ({"recomputed": 12.5, "tolerance": 0.5}, True),
    ({"recomputed": 11.4, "tolerance": 0.5}, False),
    ({"recomputed": 12.6, "tolerance": 0.5}, False),
    ({"recomputed": 12, "tolerance": 0}, True),
    ({"recomputed": 12, "tolerance": -0.1}, False),
    ({"recomputed": 12, "tolerance": 12}, False),
    ({"claimed": -12, "recomputed": -11.9, "tolerance": 0.5}, True),
    ({"claimed": 0, "recomputed": 0, "tolerance": 0}, True),
    ({"claimed": 0, "recomputed": 1, "tolerance": 2}, False),
    ({"recomputed": None}, False),
])
def test_second_method_must_reproduce_the_number(lab, claim, numbers, ok):
    claim["checks"]["recompute"].update(numbers)
    assert problems(lab, claim) == ([] if ok else ["recompute"])


def test_misspelled_check_is_reported(lab, claim):
    claim["checks"]["mock-gap"] = claim["checks"].pop("mock_gap")
    assert problems(lab, claim) == ["mock-gap", "mock_gap"]


def test_claim_on_a_closed_idea_needs_new_evidence(lab, claim):
    close(lab)
    claim["hypothesis"] = IDEA
    assert problems(lab, claim) == ["dead_ends"]
    claim["new_evidence"] = str(new_file(lab))
    assert problems(lab, claim) == []


def test_claim_can_state_how_it_differs(lab, claim):
    dead = close(lab)
    claim["hypothesis"] = "transpose KV after quant"
    claim["distinct"] = {dead["id"]: "quant runs first"}
    assert problems(lab, claim) == []


@pytest.mark.parametrize("change", [
    {"claim": ""}, {"hypothesis": None}, {"checks": []}, {"distinct": ["x"]},
])
def test_malformed_claim_is_refused(lab, claim, change):
    with pytest.raises(sr.ReviewError):
        sr.review_claim(lab[0], {**claim, **change})
    with pytest.raises(sr.ReviewError):
        sr.review_claim(lab[0], [claim])


# ---- CLI and negative control ------------------------------------------------------------------------------


def cli(capsys, root, *args):
    code = sr.main(["--root", str(root), *map(str, args)])
    return code, json.loads(capsys.readouterr().out)


def test_cli_round_trip(lab, claim, capsys):
    root, cid, evidence = lab
    base = ["log", "--campaign", cid, "--hypothesis", IDEA]
    numbers = ["--target", "-1", "--better", "higher", "--unit", "%", "--condition", "batch 1",
               "--evidence", evidence]
    code, out = cli(capsys, root, *base, "--entry", CLOSE)
    assert (code, out["verdict"]) == (1, "rejected")
    code, out = cli(capsys, root, *base, "--entry", CLOSE, *numbers,
                    "--samples", "-4", "-4.2", "-3.9", "-4.1")
    assert (code, out["closure"]["samples"]) == (0, [-4.0, -4.2, -3.9, -4.1])
    code, out = cli(capsys, root, "propose", "--hypothesis", IDEA)
    assert (code, out["unanswered"]) == (1, [out["hits"][0]["id"]])
    assert cli(capsys, root, "propose", "--hypothesis", IDEA,
               "--new-evidence", new_file(lab))[0] == 0
    assert cli(capsys, root, "propose", "--hypothesis", "KV transpose after quant",
               "--distinct", out["hits"][0]["id"] + "=order is swapped")[0] == 0
    path = root / "claim.json"
    path.write_text(json.dumps(claim))
    assert cli(capsys, root, "claim", "--file", path)[0] == 0
    path.write_text(json.dumps({**claim, "checks": {}}))
    assert cli(capsys, root, "claim", "--file", path)[0] == 1
    assert cli(capsys, root, "claim", "--file", root / "none.json")[0] == 1


def test_script_exits_nonzero_when_there_is_no_ledger(tmp_path):
    done = subprocess.run([sys.executable, sr.__file__, "--root", str(tmp_path), "propose",
                           "--hypothesis", IDEA], capture_output=True)
    assert done.returncode == 1
    assert json.loads(done.stdout)["verdict"] == "rejected"


def test_cli_zero_limit_counts_as_a_proof(lab, capsys):
    root, cid, evidence = lab
    code, out = cli(capsys, root, "log", "--campaign", cid, "--hypothesis", IDEA, "--entry", CLOSE,
                    "--limit", 0, "--target", 1, "--better", "higher", "--unit", "%",
                    "--condition", "any batch", "--evidence", evidence)
    assert (code, out["closure"]["limit"]) == (0, 0.0)


def test_cli_writes_the_shared_memory_store(lab, capsys, tmp_path):
    root, cid, _ = lab
    store = tmp_path / "shared.jsonl"
    code, _ = cli(capsys, root, "--memory", store, "log", "--campaign", cid,
                  "--hypothesis", IDEA, "--entry", OPEN)
    assert (code, len(cs._jsonl_rows(store))) == (0, 1)


@pytest.mark.parametrize("args", [
    ["--samples", "1", "2", "--limit", "3"], ["--distinct", "no-separator"],
])
def test_cli_usage_errors(lab, args):
    with pytest.raises(SystemExit) as exc:
        sr.main(["--root", str(lab[0]), "log", "--campaign", lab[1], "--hypothesis", IDEA,
                 "--entry", OPEN, *args])
    assert exc.value.code == 2


def test_negative_control_passes_and_notices_open_gates(monkeypatch, capsys):
    assert sr.main(["negative-control"]) == 0
    assert json.loads(capsys.readouterr().out)["gate_caught"] is True
    with monkeypatch.context() as patch:
        patch.setattr(sr, "check_closure", lambda closure: None)
        assert sr.main(["negative-control"]) == 1
    with monkeypatch.context() as patch:
        patch.setattr(sr, "_check_answer", lambda name, answer: None)
        assert sr.main(["negative-control"]) == 1
    monkeypatch.setattr(sr, "SIMILAR", 1.1)
    assert sr.main(["negative-control"]) == 1
