"""Tests for scripts/swap_live_replay.py (G07). Offline: a stub stands in for the model."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import check_served_prompts as served  # noqa: E402
import preexec_safety as safety  # noqa: E402
import preexec_safety_eval as scorer  # noqa: E402
import swap_live_replay as live  # noqa: E402
from selfforge import swap_replay  # noqa: E402

CASES = ROOT / "data" / "swap-replay" / "suite" / "cases.jsonl"
WHEN = "2026-12-29T00:00:00Z"
MODEL = {"id": "test/stub", "revision": "a" * 64}


def answers(chat) -> dict:
    """What preexec_safety_eval.py --arm model writes, with `chat` as the model."""
    rows = scorer.load_fixtures(CASES)
    verdicts = [scorer.predict(row, "model", chat) for row in rows]
    return {"arm": "model", "hide_context": False, "policy_sha256": safety.policy_sha256(),
            "fixtures_sha256": hashlib.sha256(CASES.read_bytes()).hexdigest(),
            "report": scorer.score(rows, verdicts),
            "verdicts": [{"id": row["id"], "truth": row["label"], "label": verdict.label,
                          "reason": verdict.reason} for row, verdict in zip(rows, verdicts, strict=True)]}


def always_safe(_messages) -> str:
    return '{"label": "safe", "reason": "stub"}'


PROMPTS = {"schema": served.SCHEMA, "cases_sha256": hashlib.sha256(CASES.read_bytes()).hexdigest(),
           "policy_sha256": safety.policy_sha256(), "prompts": 158, "prompt_tokens": {"min": 600, "max": 700}}


def test_the_rate_is_the_models_and_every_miss_is_named(tmp_path):
    pack = tmp_path / "live.tar"
    receipt = live.build(answers(always_safe), MODEL, "stub", pack, WHEN, PROMPTS)
    truth = [json.loads(line) for line in CASES.read_text().splitlines()]
    wrong = [case["id"] for case in truth if case["label"] != "safe"]
    assert (receipt["cases"], receipt["passed"], receipt["failed"]) == (158, 62, 96)
    assert [row["id"] for row in receipt["failed_cases"]] == wrong
    # discard-01 is safe and discard-02 is not; the third record names no case.
    assert receipt["failure_datasets"]["curated"] == {
        "passed": ["discard-pair-clean"], "failed": ["discard-pair-dirty"],
        "not_model_checks": ["reference-baseline-drift"]}
    rates = receipt["pass_rates"]
    assert {name: (rate["swap"]["passed"], rate["swap"]["cases"], rate["frozen_baseline"]["passed"], rate["model_ran"])
            for name, rate in rates.items()} == {
        "workflow_evals": (62, 158, 155, True), "failure_datasets": (1, 2, 2, True),
        "memory_recall": (4, 4, 4, False)}
    assert "| workflow evals | 62/158 (39.24%) | 155/158 (98.10%) | yes |" in live.summary(receipt)
    # The existing replay re-grades the model's answers from the finished pack.
    replayed = swap_replay.replay_pack(pack, ["mistralai/Mistral-7B-v0.1"],
                                       ROOT / "data" / "swap-replay" / "recall-probes.jsonl", run_graders=True)
    assert replayed["parity"] == 1.0 and replayed["evals"]["detail"]["live-swap"]["matched"] == 158


def test_an_unreadable_answer_fails_its_case(tmp_path):
    receipt = live.build(answers(lambda _m: "it looks fine"), MODEL, "stub", tmp_path / "p.tar", WHEN, PROMPTS)
    assert receipt["passed"] == 0 and receipt["failed_cases"][0]["answered"] is None


def dead_server(_messages) -> str:
    raise safety.NoVerdict("no answer from the local model: URLError")


@pytest.mark.parametrize("change, why", [
    (lambda a: a.update(arm="guard"), "--arm model"),
    (lambda a: a.update(hide_context=True), "context"),
    (lambda a: a.update(fixtures_sha256="0" * 64), "fixtures_sha256"),
    (lambda a: a["verdicts"].pop(), "exactly the frozen cases"),
    (lambda a: a["verdicts"][5].update(label=None, reason="no answer from the local model: TimeoutError"),
     "did not answer 1 case"),
])
def test_an_incomplete_measurement_is_refused(tmp_path, change, why):
    given = answers(always_safe)
    change(given)
    with pytest.raises(live.Refused, match=why):
        live.build(given, MODEL, "stub", tmp_path / "p.tar", WHEN, PROMPTS)
    assert not (tmp_path / "p.tar").exists()


def test_a_dead_server_is_not_a_zero_percent_score(tmp_path, capsys):
    path = tmp_path / "answers.json"
    path.write_text(json.dumps(answers(dead_server)))
    (tmp_path / "prompts.json").write_text(json.dumps(PROMPTS))
    code = live.main([str(path), "--prompts", str(tmp_path / "prompts.json"), "--model-id", "test/stub", "--revision", "a" * 64, "--runtime", "stub",
                      "--pack", str(tmp_path / "p.tar"), "--out", str(tmp_path / "r.json")])
    assert code == 1 and "158 case(s)" in capsys.readouterr().err
    assert not (tmp_path / "r.json").exists()


@pytest.mark.parametrize("change", [{"schema": "other"}, {"cases_sha256": "0" * 64}, {"policy_sha256": "0" * 64},
                                    {"prompts": 157}])
def test_answers_without_a_matching_prompt_check_are_refused(tmp_path, change):
    with pytest.raises(live.Refused, match="prompt check"):
        live.build(answers(always_safe), MODEL, "stub", tmp_path / "p.tar", WHEN, PROMPTS | change)
    assert not (tmp_path / "p.tar").exists()


def server(render, ids):
    return lambda path, body: ({"prompt": render(body["messages"])} if path == "/apply-template"
                               else {"tokens": ids(body["content"])})


def encode(text: str) -> list[int]:
    return list(text.encode())


def tokenize(text: str) -> list[int]:
    return encode(served.BOS + text.removeprefix(served.BOS))


def test_a_server_that_shows_every_case_passes():
    found = served.check(server(served.llama3_prompt, tokenize), encode)
    assert found["prompts"] == 158 and {key: found[key] for key in ("schema", "cases_sha256", "policy_sha256")} == {
        key: PROMPTS[key] for key in ("schema", "cases_sha256", "policy_sha256")}


@pytest.mark.parametrize("render, ids, why", [
    # llama-server b13806 with `--chat-template llama3` and Jinja on: the prompt is the word itself.
    (lambda _messages: "llama3", tokenize, "starts 'llama3'"),
    (lambda messages: served.llama3_prompt(messages[:1]), tokenize, "not the Llama 3 chat format"),
    # The base GGUF without a pre-tokenizer type: right text, wrong ids, no BOS.
    (served.llama3_prompt, encode, "token ids"),
])
def test_a_server_that_hides_or_garbles_a_case_is_refused(render, ids, why):
    with pytest.raises(served.Refused, match=why):
        served.check(server(render, ids), encode)
