"""Meta BCA paired value-before-key NIAH probe (#239)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import niah_paired_probe as np_  # noqa: E402
import token_accounting as ta  # noqa: E402


def _sample():
    return ta.TokenSample(prompt_tokens=10, completion_tokens=5,
                          reasoning_tokens=0, total_tokens=15)


# ------------------------------------------------------------- needle design

def test_reversed_needle_puts_value_before_key():
    case = np_.build_case("n0000", n_fillers=10, depth=0.5, seed=0)
    fwd = np_.render_document(case, "forward")
    rev = np_.render_document(case, "reversed")
    ki_f, vi_f = fwd.index(case["key"]), fwd.index(case["value"])
    ki_r, vi_r = rev.index(case["key"]), rev.index(case["value"])
    assert ki_f < vi_f          # forward: key precedes value
    assert vi_r < ki_r          # reversed: value precedes key


def test_pair_members_differ_only_in_the_target_needle():
    """The distractor haystack is byte-identical across the pair — a true
    paired measurement."""
    case = np_.build_case("n0001", n_fillers=12, depth=0.4, seed=3)
    fwd = np_.render_document(case, "forward").split("\n")
    rev = np_.render_document(case, "reversed").split("\n")
    assert len(fwd) == len(rev)
    diffs = [i for i, (a, b) in enumerate(zip(fwd, rev)) if a != b]
    assert diffs == [case["index"]]
    # both orderings appear among distractors, so the needle's clause order
    # is not the only reversed sentence in the document
    assert {o for _, _, o in case["distractors"]} == {"forward", "reversed"}


def test_grid_is_paired_and_deterministic():
    g1 = np_.build_grid(6, 10, [0.5], seed=7)
    g2 = np_.build_grid(6, 10, [0.5], seed=7)
    assert g1 == g2
    assert len(g1) == 12  # 6 cases x 2 orderings
    assert sorted({r["ordering"] for r in g1}) == ["forward", "reversed"]
    for case_id in {r["case_id"] for r in g1}:
        pair = [r for r in g1 if r["case_id"] == case_id]
        assert len(pair) == 2 and {r["question"] for r in pair}.__len__() == 1


def test_scorer_is_exact_token_match():
    assert np_.score_response("The code is 048291.", "048291")
    assert np_.score_response("048291", "048291")
    assert not np_.score_response("The code is 048292.", "048291")
    assert not np_.score_response("The code is 1048291.", "048291")


def test_an_answer_that_lists_other_codes_has_retrieved_nothing():
    """A reply with every code of the document scored as a hit, for every needle."""
    row = np_.build_grid(1, 8, [0.5], seed=0)[0]
    codes = np_.CODE.findall(row["document"])
    assert len(codes) == 9 and row["value"] in codes
    others = set(codes) - {row["value"]}
    assert not np_.score_response(" ".join(codes), row["value"], others)
    assert not np_.score_response(f"{row['value']} or {min(others)}", row["value"], others)
    assert np_.score_response(f"The code is {row['value']}.", row["value"], others)
    # a number that is no code of this document does not spoil the answer
    assert np_.score_response(f"1. {row['value']} (checked 2 times)", row["value"], others)
    echo = np_.run_prompt(row, _scripted_chat(lambda m: m[0]["content"]))
    assert echo["correct"] is False and echo["other_codes"] == 8
    exact = np_.run_prompt(row, _scripted_chat(lambda m: row["value"]))
    assert exact["correct"] is True and exact["other_codes"] == 0


# ------------------------------------------------------------- run + summary

def _scripted_chat(oracle):
    """A canned endpoint: `oracle(ordering, row)` decides correctness."""

    def chat(messages, max_tokens):
        # recover the row's identity from the document text
        return oracle(messages), _sample(), 0.01

    return chat


def test_run_prompt_scores_against_the_value():
    row = np_.build_grid(1, 8, [0.5], seed=0)[0]
    ok = np_.run_prompt(row, _scripted_chat(lambda m: f"it is {row['value']}."))
    assert ok["correct"] is True and ok["schema"] == "niah-paired-bca/1"
    bad = np_.run_prompt(row, _scripted_chat(lambda m: "I don't know."))
    assert bad["correct"] is False


def test_summarize_pair_counts_and_reversal_gap():
    grid = np_.build_grid(8, 6, [0.5], seed=1)

    def chat_for(row):
        def chat(messages, max_tokens):
            if row["ordering"] == "forward":
                return f"{row['value']}", _sample(), 0.0
            return "unknown", _sample(), 0.0
        return chat

    rows = [np_.run_prompt(r, chat_for(r)) for r in grid]
    s = np_.summarize(rows)
    assert s["pairs"] == 8
    assert s["paired"] == {"both_correct": 0, "forward_only": 8,
                          "reversed_only": 0, "neither": 0,
                          "discordant": 8}
    assert s["accuracy"] == {"forward": 1.0, "reversed": 0.0}
    assert s["reversal_gap"] == 1.0


def test_summarize_mixed_pairs():
    rows = [
        {"case_id": "a", "ordering": "forward", "correct": True},
        {"case_id": "a", "ordering": "reversed", "correct": True},
        {"case_id": "b", "ordering": "forward", "correct": False},
        {"case_id": "b", "ordering": "reversed", "correct": True},
        {"case_id": "c", "ordering": "forward", "correct": False},
        {"case_id": "c", "ordering": "reversed", "correct": False},
    ]
    s = np_.summarize(rows)
    assert s["paired"]["both_correct"] == 1
    assert s["paired"]["reversed_only"] == 1
    assert s["paired"]["neither"] == 1
    assert s["paired"]["discordant"] == 1
    assert s["accuracy"] == {"forward": 1 / 3, "reversed": 2 / 3}
    assert s["reversal_gap"] == round(1 / 3 - 2 / 3, 4)


def _rows(*cells):
    return [{"case_id": case, "ordering": ordering, "depth": depth, "correct": correct}
            for case, ordering, depth, correct in cells]


def test_summarize_refuses_rows_that_are_not_whole_pairs():
    """No rows gave a reversal gap of 0.0. One row of a pair counted as a miss of the other
    ordering, and a repeated row changed the accuracy but not the pair counts."""
    with pytest.raises(ValueError, match="no rows"):
        np_.summarize([])
    with pytest.raises(ValueError, match="1 case.s. lack one ordering.*: b"):
        np_.summarize(_rows(("a", "forward", 0.5, True), ("a", "reversed", 0.5, True),
                            ("b", "forward", 0.5, True)))
    with pytest.raises(ValueError, match="'a' has two forward rows"):
        np_.summarize(_rows(("a", "forward", 0.5, True), ("a", "forward", 0.5, False),
                            ("a", "reversed", 0.5, True)))
    with pytest.raises(ValueError, match="ordering 'sideways'"):
        np_.summarize(_rows(("a", "forward", 0.5, True), ("a", "sideways", 0.5, True)))
    with pytest.raises(ValueError, match="different depths"):
        np_.summarize(_rows(("a", "forward", 0.1, True), ("a", "reversed", 0.9, True)))


def test_summary_gives_the_accuracy_at_each_depth():
    """A model that loses every needle near the top showed as 2 of 3 overall and nothing else."""
    grid = np_.build_grid(6, 10, [0.9, 0.1, 0.5], seed=2)
    rows = [np_.run_prompt(r, _scripted_chat(
        lambda m, r=r: "unknown" if r["depth"] == 0.1 else r["value"])) for r in grid]
    s = np_.summarize(rows)
    assert s["accuracy"] == {"forward": 2 / 3, "reversed": 2 / 3} and s["reversal_gap"] == 0.0
    assert s["by_depth"] == [
        {"depth": 0.1, "pairs": 2, "forward": 0.0, "reversed": 0.0},
        {"depth": 0.5, "pairs": 2, "forward": 1.0, "reversed": 1.0},
        {"depth": 0.9, "pairs": 2, "forward": 1.0, "reversed": 1.0}]


def test_a_grid_that_cannot_measure_is_refused(tmp_path, capsys):
    with pytest.raises(ValueError, match="0 case.s. at 1 depth"):
        np_.build_grid(0, 10, [0.5], seed=0)
    with pytest.raises(ValueError, match="2 case.s. at 0 depth"):
        np_.build_grid(2, 10, [], seed=0)
    with pytest.raises(ValueError, match="n_fillers"):
        np_.build_case("n0000", n_fillers=0, depth=0.5, seed=0)
    out = tmp_path / "grid.jsonl"
    for argv in (["--cases", "0"], ["--fillers", "0"], ["--depths", ""], ["--depths", "0.1,2"]):
        assert np_.main(["--emit-prompts", str(out), *argv]) == np_.REFUSE == 44
        assert "refused: " in capsys.readouterr().err and not out.exists()


def test_report_names_the_model_and_the_prompts(tmp_path, monkeypatch):
    """The report had the scores and the grid's arguments, and nothing about what was asked of whom."""
    monkeypatch.setattr(np_.ev, "chat_with_usage",
                        lambda endpoint, model, messages, max_tokens: ("unknown", _sample(), 0.0))
    reports = []
    for seed in ("0", "0", "1"):
        path = tmp_path / f"report-{len(reports)}.json"
        assert np_.main(["--endpoint", "http://stub/v1", "--model", "gen81-candidate", "--cases", "3",
                         "--fillers", "4", "--seed", seed, "--report", str(path)]) == 0
        reports.append(json.loads(path.read_text()))
    first, again, other = reports
    assert (first["model"], first["endpoint"], first["max_tokens"]) == (
        "gen81-candidate", "http://stub/v1", 64)
    assert len(first["grid"]["sha256"]) == 64
    assert first["grid"]["sha256"] == again["grid"]["sha256"] != other["grid"]["sha256"]
    assert [cell["pairs"] for cell in first["summary"]["by_depth"]] == [1, 1, 1]


def test_emit_prompts_cli(tmp_path):
    out = tmp_path / "grid.jsonl"
    assert np_.main(["--emit-prompts", str(out), "--cases", "4",
                     "--fillers", "6", "--depths", "0.5"]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 8
    assert all("document" in r and "question" in r for r in rows)
    assert {r["ordering"] for r in rows} == {"forward", "reversed"}


def test_endpoint_required_without_emit():
    with pytest.raises(SystemExit):
        np_.main(["--cases", "1"])


def test_build_case_rejects_out_of_range_depth():
    with pytest.raises(ValueError):
        np_.build_case("n0001", n_fillers=4, depth=1.5, seed=0)
