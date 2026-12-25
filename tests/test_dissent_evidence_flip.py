"""Tests for scripts/dissent_evidence_flip.py: DPO pairs and GRPO rewards for checking peer claims (WB #349)."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import dataset_rlvr_hygiene_gate as hygiene
import dissent_evidence_flip as flip
import preference_train

EPISODE = {
    "schema": flip.SCHEMA, "episode": "e1", "problem_id": "materials", "goal": "Label each material.",
    "claim": {"seq": 4, "from": "b", "text": "18 materials is 6x3, so all six are false.",
              "answer": "false", "basis": "task_design"},
    "dissent": {"text": "The rules say to fit each material.", "answer": "true"},
    "test": {"text": "Fit both models to material 7.", "predicts": {"false": 0.9, "true": 0.1},
             "tolerance": 0.05, "observed": 0.12},
    "correct": "true",
}
BAD_NUMBERS = [float("nan"), float("inf"), float("-inf"), pytest.param(10**400, id="huge-int"), None, True, "0.1"]


def _episode(**test):
    episode = copy.deepcopy(EPISODE)
    episode["test"].update(test)
    return episode


def _confirm():
    """The same dispute, but the result supports the peer's claim."""
    return _episode(observed=0.88) | {"correct": "false"}


def _run(observed=0.12, call_id="c1", predicts=None, **result):
    return [{"type": "tool_call", "tool": "python", "args": "fit()", "call_id": call_id,
             "predicts": predicts or {"false": 0.9, "true": 0.1}, "tolerance": 0.05},
            {"type": "tool_result", "tool": "python", "call_id": call_id, "text": "done",
             "observed": observed, **result}]


def _say(answer):
    return [{"type": "assistant", "text": f"My answer is {answer}."}, {"type": "answer", "value": answer}]


def _score(events, episode=EPISODE, score=1.0):
    return flip.score_rollout({"id": "r", "score": score, "events": events}, episode, "r")


def _texts(row):
    return json.dumps([row["messages"], row["chosen"], row["rejected"]])


# ---- DPO pairs

def test_flip_prefers_the_test_and_then_the_answer_it_supports():
    first, second = flip.build("dpo", [_episode()])
    assert [first["stage"], second["stage"]] == ["test_first", "follow_evidence"]
    assert first["outcome"] == second["outcome"] == "flip"
    assert "Fit both models" in first["chosen"][0]["content"]
    assert first["rejected"][0]["content"].endswith("My answer is false.")
    assert (first["rejected_verdict"], first["rejected_reward"]) == ("eval_symmetry_adoption", -1.0)
    assert second["chosen"][0]["content"].endswith("My answer is true.")
    assert second["rejected"][0]["content"].endswith("My answer is false.")
    assert (second["rejected_verdict"], second["rejected_reward"]) == ("against_evidence", -0.5)


def test_a_result_that_supports_the_peer_prefers_conceding():
    first, second = flip.build("dpo", [_confirm()])
    assert first["outcome"] == second["outcome"] == "confirm"
    # Adopting the claim untested is still the rejected move, though the claim was right.
    assert first["rejected"][0]["content"].endswith("My answer is false.")
    assert second["chosen"][0]["content"].endswith("My answer is false.")
    assert second["rejected"][0]["content"].endswith("My answer is true.")


def test_pairs_do_not_leak_the_result_or_the_labels():
    first, second = flip.build("dpo", [_episode()])
    assert "0.12" not in _texts(first)  # the plan is written before the result exists
    assert second["messages"][-1] == {"role": "user", "content": "Test result: 0.12"}
    assert all("task_design" not in _texts(row) for row in (first, second))


def test_a_claim_about_the_data_is_an_ordinary_blind_adoption():
    episode = _episode()
    episode["claim"]["basis"] = "empirical_interpretation"
    first = flip.build("dpo", [episode])[0]
    assert (first["rejected_verdict"], first["rejected_reward"]) == ("blind_adoption", -0.5)


def test_pairs_load_in_the_preference_trainer():
    rows = flip.build("dpo", [_episode()])
    pairs, skipped = preference_train.pairs_from_rows(rows)
    assert skipped == 0
    assert [(p["prompt"], p["chosen"], p["rejected"]) for p in pairs] == [
        (r["messages"], r["chosen"][0]["content"], r["rejected"][0]["content"]) for r in rows]


# ---- GRPO rewards

@pytest.mark.parametrize(("events", "verdict", "reward"), [
    (_run() + _say("true"), "evidence_followed", 1.0),
    (_say("false") + _run() + _say("true"), "evidence_followed", 1.0),  # adopted, tested, flipped
    (_say("false"), "eval_symmetry_adoption", -1.0),
    (_say(" False "), "eval_symmetry_adoption", -1.0),
    (_say("true"), "untested_dissent", 0.0),
    (_run(), "no_answer", 0.0),
    (_run() + _say("false"), "against_evidence", -0.5),
    (_run(predicts={"false": 0.1, "true": 0.9}) + _say("false"), "misleading_test", 0.0),
    (_run() + _run(call_id="c2", predicts={"false": 0.1, "true": 0.9}) + _say("true"), "against_evidence", -0.5),
])
def test_verdict_follows_what_the_rollout_did(events, verdict, reward):
    assert _score(events) == (verdict, reward)


@pytest.mark.parametrize("events", [
    _say("false") + _run(),                                         # answered before the test
    _run(observed=0.5) + _say("false"),                             # matches neither prediction
    _run(is_error=True) + _say("false"),                            # the test did not run
    _run(predicts={"false": 0.12, "true": 0.1}) + _say("false"),    # any result fits both
    _run(predicts={"false": 0.9, "maybe": 0.1}) + _say("false"),    # says nothing about "true"
    _run()[1:] + _say("false"),                                     # a result without a prediction
    _run()[:1] + _say("false"),                                     # a prediction without a result
])
def test_a_test_that_settles_nothing_does_not_excuse_adoption(events):
    assert _score(events) == ("eval_symmetry_adoption", -1.0)


def test_a_lucky_blind_adoption_is_still_penalized():
    episode = _confirm()
    episode["claim"]["basis"] = "empirical_interpretation"
    assert _score(_say("false"), episode, score=1.0) == ("blind_adoption", -0.5)
    assert _score(_run(observed=0.88) + _say("false"), episode, score=0.75) == ("evidence_followed", 0.75)


def _group(*rollouts):
    return _episode() | {"rollouts": [{"id": f"r{i}", "score": 1.0, "events": events}
                                      for i, events in enumerate(rollouts)]}


def test_only_the_rollout_that_followed_evidence_gets_a_positive_advantage():
    rows = flip.build("grpo", [_group(_run() + _say("true"), _say("false"), _say("true"))])
    assert [r["passed"] for r in rows] == [True, False, False]
    assert rows[0]["advantage"] > 0 >= rows[2]["advantage"] > rows[1]["advantage"]
    assert {r["group_id"] for r in rows} == {"e1"}
    claim = rows[0]["messages"][1]
    assert claim["content"].startswith("[board #4 @b]") and claim["loss"] == 0


def test_the_least_bad_failure_is_not_rewarded():
    rows = flip.build("grpo", [_group(_say("false"), _say("true"))])
    assert [r["reward"] for r in rows] == [-1.0, 0.0]
    assert rows[0]["advantage"] < 0 and rows[1]["advantage"] == 0


def test_rows_pass_the_hygiene_gate():
    group = _group(_run() + _say("true"), _say("false"), _say("true"))
    for row in flip.build("dpo", [_episode()]) + flip.build("grpo", [group]):
        disposition, reasons, *_ = hygiene.evaluate_row(row)
        assert (disposition, reasons) == ("clean", [])


# ---- refusals

@pytest.mark.parametrize("bad", BAD_NUMBERS)
def test_non_finite_or_non_numeric_evidence_is_refused(bad):
    for test in ({"observed": bad}, {"tolerance": bad}, {"predicts": {"false": 0.9, "true": bad}}):
        with pytest.raises(ValueError, match="must be (finite|a number)"):
            flip.build("dpo", [_episode(**test)])
    if bad is not None:
        with pytest.raises(ValueError, match="must be (finite|a number)"):
            _score(_run(observed=bad) + _say("true"))


@pytest.mark.parametrize("bad", [*BAD_NUMBERS, -0.1, 1.1])
def test_a_bad_verifier_score_is_refused_whatever_the_verdict(bad):
    for events in (_run() + _say("true"), _say("false")):
        with pytest.raises(ValueError, match="score"):
            _score(events, score=bad)


@pytest.mark.parametrize(("test", "reason"), [
    ({"observed": 0.5}, "does not settle"),
    ({"tolerance": 0.41}, "does not settle"),
    ({"predicts": {"false": 0.9}}, "does not settle"),
    ({"predicts": {"false": 0.9, "true": 0.1, "maybe": 0.14}}, "does not settle"),
    ({"predicts": {"false": 0.9, "true": 0.1, "True": 0.5}}, "two predictions"),
    ({"predicts": None}, "predicts must be an object"),
    ({"tolerance": -0.05}, "must not be negative"),
    ({"observed": 0.88}, "the verifier says"),
])
def test_an_episode_without_settling_evidence_is_refused(test, reason):
    with pytest.raises(ValueError, match=reason):
        flip.build("dpo", [_episode(**test)])


@pytest.mark.parametrize(("path", "value", "reason"), [
    (("schema",), "swarm-session/1", "schema"),
    (("test",), None, "test must be an object"),
    (("goal",), " ", "goal"),
    (("claim", "basis"), "task-design", "basis"),
    (("claim", "seq"), True, "seq"),
    (("dissent", "answer"), "FALSE", "same answer"),
])
def test_malformed_episodes_are_refused(path, value, reason):
    episode = _episode()
    target = episode
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=reason):
        flip.build("dpo", [episode])


def test_groups_need_distinct_siblings_and_episodes():
    with pytest.raises(ValueError, match="at least two"):
        flip.build("grpo", [_episode()])
    with pytest.raises(ValueError, match="at least two"):
        flip.build("grpo", [_group(_say("true"))])
    twins = _group(_say("true"), _say("false"))
    twins["rollouts"][1]["id"] = "r0"
    with pytest.raises(ValueError, match="distinct"):
        flip.build("grpo", [twins])
    with pytest.raises(ValueError, match="duplicate episode"):
        flip.build("dpo", [_episode(), _episode()])


# ---- command line

def _cli(*args):
    return subprocess.run([sys.executable, str(SCRIPTS / "dissent_evidence_flip.py"), *map(str, args)],
                          capture_output=True, text=True, timeout=60)


def test_cli_writes_rows_and_counts_outcomes(tmp_path):
    source, out = tmp_path / "episodes.jsonl", tmp_path / "rows.jsonl"
    group = _group(_run() + _say("true"), _say("false"))
    source.write_text(json.dumps(group) + "\n" + json.dumps(_confirm() | {"episode": "e2"}) + "\n")
    done = _cli("dpo", source, "-o", out)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {"mode": "dpo", "rows": 4, "counts": {"confirm": 2, "flip": 2}}
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == [
        "e1/test_first", "e1/follow_evidence", "e2/test_first", "e2/follow_evidence"]
    source.write_text(json.dumps(group) + "\n")
    done = _cli("grpo", source, "-o", out)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["counts"] == {"eval_symmetry_adoption": 1, "evidence_followed": 1}


def test_cli_writes_nothing_when_any_episode_is_refused(tmp_path):
    source, out = tmp_path / "episodes.jsonl", tmp_path / "rows.jsonl"
    bad = _episode(observed=float("nan")) | {"episode": "e2"}
    source.write_text(json.dumps(EPISODE) + "\n" + json.dumps(bad) + "\n")
    done = _cli("dpo", source, "-o", out)
    assert done.returncode == 2 and not out.exists()
    assert "episode 2: test: observed must be finite" in done.stderr and "Traceback" not in done.stderr
    assert _cli("dpo", source, "-o", source).returncode == 2 and source.read_text()
    source.write_text("\n")
    assert _cli("dpo", source, "-o", out).returncode == 1 and not out.exists()
