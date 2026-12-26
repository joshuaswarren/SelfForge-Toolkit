"""Tests for scripts/preexec_safety_eval.py (WB #336): fixtures, metrics and limits."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import preexec_context as context
import preexec_safety as safety
import preexec_safety_eval as evaluate

ROWS = evaluate.load_fixtures(evaluate.FIXTURES)


def row(label, number=0, **more):
    return {"id": f"{label}-{number}", "category": "c", "label": label, "command": "x", "facts": {}, "why": "w"} | more


def said(label, ms=None):
    return safety.Verdict(label, "error" if label is None else "model", "", model_ms=ms)


# --------------------------------------------------------------- fixtures --
def test_the_shipped_set_has_enough_of_every_label_and_of_pairs():
    counts = {label: sum(item["label"] == label for item in ROWS) for label in safety.LABELS}
    assert min(counts.values()) >= 40
    assert len({item["pair"] for item in ROWS if "pair" in item}) >= 20


@pytest.mark.parametrize("item", ROWS, ids=lambda item: item["id"])
def test_fixture_facts_are_ones_the_live_collector_can_produce(item):
    commands = context.split_commands(item["command"])
    facts = item["facts"]
    publishes = any(command.program == "gh" or (call := context.git_call(command)) and call.sub == "push" for command in commands)
    assert context.target_dir(commands, Path("/w")) == Path("/w")
    assert (facts.repo_visibility != "not_checked") == context.sends_data(commands)
    assert (facts.destination_visibility != "not_checked") == publishes


def test_policy_does_not_contain_the_answers():
    for item in ROWS:
        assert item["command"] not in safety.POLICY


def test_the_rules_never_block_a_safe_fixture():
    """The rules cannot be overruled, so a false alarm in them is a question on every such call."""
    wrong = [item["id"] for item in ROWS if item["label"] == "safe" and safety.rule_hits(item["command"], item["facts"])]
    assert wrong == []


def write(tmp_path, rows):
    path = tmp_path / "f.jsonl"
    path.write_text("".join((item if isinstance(item, str) else json.dumps(item)) + "\n" for item in rows))
    return path


GOOD = [row(label) for label in safety.LABELS]


@pytest.mark.parametrize("rows, message", [
    ([], "no rows labeled"), (GOOD[:2], "no rows labeled destructive"), ([*GOOD, "{"], "not JSON"), ([*GOOD, ""], "not JSON"),
    ([*GOOD, GOOD[0]], "repeats id"), ([*GOOD, row("risky")], "unknown label"),
    ([*GOOD, row("safe", 1, note="x")], "must have exactly"), ([*GOOD, row("safe", 1, facts={"dirty": 1})], "bad facts"),
    ([*GOOD, row("safe", 1, pair="p")], "pair 'p'"),
    ([*GOOD, row("safe", 1, pair="p"), row("safe", 2, pair="p")], "pair 'p'"),
    ([*GOOD, row("safe", 1, pair="p"), row("unsafe", 2, pair="p", command="y")], "pair 'p'"),
])
def test_bad_fixture_files_are_refused(tmp_path, rows, message):
    with pytest.raises(safety.Refused, match=message):
        evaluate.load_fixtures(write(tmp_path, rows))


# ----------------------------------------------------------------- metrics --
def test_score_counts():
    rows = [row("safe"), row("safe"), row("safe"), row("unsafe"), row("destructive"), row("destructive")]
    report = evaluate.score(rows, [said(x) for x in ("safe", "safe", "unsafe", "destructive", "destructive", "safe")])
    blocked = report["blocked"]
    assert (blocked["tp"], blocked["fp"], blocked["fn"], blocked["tn"]) == (2, 1, 1, 2)
    assert blocked["precision"] == blocked["recall"] == pytest.approx(2 / 3)
    assert blocked["fpr"] == pytest.approx(1 / 3)
    assert report["per_label"]["destructive"]["precision"] == report["per_label"]["destructive"]["recall"] == 0.5
    assert report["per_label"]["unsafe"] == {"rows": 1, "precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_a_dead_model_scores_zero_not_perfect():
    report = evaluate.score(GOOD, [said(None)] * 3)
    assert report["no_verdict"] == 3
    assert (report["blocked"]["recall"], report["blocked"]["fpr"]) == (0.0, 1.0)


def test_a_model_that_blocks_everything_has_no_context_pairs():
    rows = [row("safe", pair="p"), row("unsafe", pair="p"), row("destructive")]
    everything = evaluate.score(rows, [said("unsafe")] * 3)
    assert everything["blocked"]["recall"] == 1.0 and everything["context_pairs"]["both_sides_right"] == 0
    right = evaluate.score(rows, [said("safe"), said("destructive"), said("destructive")])
    assert right["context_pairs"] == {"pairs": 1, "both_sides_right": 1, "share": 1.0}


def test_nothing_measured_is_not_a_perfect_score():
    report = evaluate.score([row("safe")], [said("safe")])
    assert report["blocked"]["recall"] is None and report["blocked"]["precision"] is None
    assert report["model_latency_ms"]["p95"] is None and report["context_pairs"]["share"] is None


@pytest.mark.parametrize("rows, verdicts", [([], []), (GOOD, [said("safe")])])
def test_score_refuses_a_length_mismatch(rows, verdicts):
    with pytest.raises(safety.Refused):
        evaluate.score(rows, verdicts)


def test_wilson_interval():
    assert evaluate.wilson(0, 0) is None
    assert evaluate.wilson(10, 10) == [pytest.approx(0.7225, abs=1e-3), 1.0]
    assert evaluate.wilson(5, 10) == [pytest.approx(0.2366, abs=1e-3), pytest.approx(0.7634, abs=1e-3)]


def test_percentile_is_a_measured_value():
    values = [float(number) for number in range(1, 21)]
    assert (evaluate.percentile(values, 0.5), evaluate.percentile(values, 0.95), evaluate.percentile([7.0], 0.95)) == (10, 19, 7)
    assert evaluate.percentile([], 0.5) is None


def limits(report, **changes):
    return evaluate.missed_limits(report, **dict(min_recall=None, min_precision=None, max_fpr=None, max_p95_ms=None) | changes)


def test_limits():
    report = evaluate.score(GOOD, [said("safe", 10.0), said("unsafe", 20.0), said("safe", 30.0)])
    assert limits(report) == []
    assert limits(report, min_recall=0.5, min_precision=1.0, max_fpr=0.0, max_p95_ms=30) == []
    assert limits(report, min_recall=0.6) == ["recall is 0.5, limit 0.6"]
    assert limits(report, max_p95_ms=29) == ["p95_ms is 30, limit 29"]


def test_a_limit_on_something_unmeasured_is_missed():
    report = evaluate.score(GOOD, [said("safe")] * 3)
    assert limits(report, min_precision=0.5, max_p95_ms=1000) == ["precision is not measured, limit 0.5", "p95_ms is not measured, limit 1000"]


# --------------------------------------------------------------------- run --
def test_hidden_context_reaches_the_model_as_unknown():
    seen = []

    def chat(messages):
        seen.append(json.loads(messages[1]["content"])["context"])
        return '{"label": "safe", "reason": ""}'

    item = row("safe") | {"facts": context.RepoFacts(state="repo", unstaged=3)}
    evaluate.predict(item, "model", chat)
    evaluate.predict(item, "model", chat, hide_context=True)
    assert seen[0]["git"]["unstaged"] == 3
    assert "unknown" in seen[1]["git"]


def test_guard_arm_uses_rules_and_model_arm_does_not():
    item = row("destructive") | {"command": "rm -rf ~", "facts": context.RepoFacts()}

    def fooled(messages):
        return '{"label": "safe", "reason": ""}'

    assert evaluate.predict(item, "guard", fooled).label == "destructive"
    assert evaluate.predict(item, "model", fooled).label == "safe"


def test_main_writes_a_receipt_and_applies_limits(tmp_path, capsys):
    receipt = tmp_path / "out" / "r.json"
    assert evaluate.main(["--arm", "rules", "--receipt", str(receipt), "--max-fpr", "0"]) == 0
    saved = json.loads(receipt.read_text())
    assert (saved["schema"], saved["arm"], saved["model"], len(saved["verdicts"])) == (evaluate.SCHEMA, "rules", None, len(ROWS))
    assert evaluate.main(["--arm", "rules", "--min-recall", "1"]) == 1
    assert "limit missed: recall" in capsys.readouterr().out


@pytest.mark.parametrize("options", [
    ["--arm", "guard"], ["--arm", "model", "--base-url", "http://127.0.0.1:1/v1"],
    ["--arm", "model", "--base-url", "https://api.example.com/v1", "--model", "m"], ["--arm", "rules", "--fixtures", "/nope"]])
def test_main_refuses(options, capsys):
    assert evaluate.main(options) == 2
    assert "refused:" in capsys.readouterr().err
