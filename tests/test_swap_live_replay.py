"""Tests for scripts/swap_live_replay.py (G07). Offline: a stub stands in for the model."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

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
    return {"arm": "model", "hide_context": False, "model": MODEL["id"], "policy_sha256": safety.policy_sha256(),
            "fixtures_sha256": hashlib.sha256(CASES.read_bytes()).hexdigest(),
            "report": scorer.score(rows, verdicts),
            "verdicts": [{"id": row["id"], "truth": row["label"], "label": verdict.label,
                          "reason": verdict.reason} for row, verdict in zip(rows, verdicts, strict=True)]}


def always_safe(_messages) -> str:
    return '{"label": "safe", "reason": "stub"}'


def test_the_rate_is_the_models_and_every_miss_is_named(tmp_path):
    pack = tmp_path / "live.tar"
    receipt = live.build(answers(always_safe), MODEL, "stub", pack, WHEN)
    truth = [json.loads(line) for line in CASES.read_text().splitlines()]
    wrong = [case["id"] for case in truth if case["label"] != "safe"]
    assert (receipt["cases"], receipt["passed"], receipt["failed"]) == (158, 62, 96)
    assert [row["id"] for row in receipt["failed_cases"]] == wrong
    # discard-01 is safe and discard-02 is not; the third record names no case.
    assert receipt["failure_datasets"]["curated"] == {
        "passed": ["discard-pair-clean"], "failed": ["discard-pair-dirty"],
        "not_model_checks": ["reference-baseline-drift"]}
    # The existing replay re-grades the model's answers from the finished pack.
    replayed = swap_replay.replay_pack(pack, ["mistralai/Mistral-7B-v0.1"],
                                       ROOT / "data" / "swap-replay" / "recall-probes.jsonl", run_graders=True)
    assert replayed["parity"] == 1.0 and replayed["evals"]["detail"]["live-swap"]["matched"] == 158


def test_all_three_rates_sit_next_to_the_frozen_baseline(tmp_path):
    receipt = live.build(answers(always_safe), MODEL, "stub", tmp_path / "p.tar", WHEN)
    rates = {name: (row["passed"], row["baseline_passed"], row["total"], row["below_baseline"], row["model_ran"])
             for name, row in receipt["pass_rates"].items()}
    assert rates == {"workflow_evals": (62, 155, 158, True, True), "failure_datasets": (1, 2, 2, True, True),
                     "remnic_recall": (4, 4, 4, False, False)}
    table = live.markdown(receipt)
    assert "| Workflow evals | 62/158 | 39.24% | 155/158 (98.10%) | below | yes |" in table
    assert "| Remnic memory recall | 4/4 | 100.00% | 4/4 (100.00%) | not below | no |" in table


def checked_receipt(name, model, passed):
    """Check the suite and derive the live pass rate from the listed misses."""
    path = ROOT / "data" / "receipts" / f"swap_live_replay_{name}.json"
    receipt = json.loads(path.read_text())
    truth = {case["id"]: case["label"] for case in map(json.loads, CASES.read_text().splitlines())}
    missed = {row["id"]: row for row in receipt["failed_cases"]}
    assert receipt["model"]["id"] == model
    assert receipt["cases_sha256"] == hashlib.sha256(CASES.read_bytes()).hexdigest()
    assert len(missed) == len(receipt["failed_cases"]) == len(truth) - passed
    assert all(row["expected"] == truth[case] != row["answered"] for case, row in missed.items())
    assert (receipt["cases"], receipt["passed"], receipt["failed"]) == (len(truth), passed, len(missed))
    assert receipt["pass_rate"] == passed / len(truth)
    return receipt


@pytest.mark.parametrize("name, model, passed", [
    ("llama3_base_52659573349", "meta-llama/Meta-Llama-3-8B", 72),
    ("llama3_instruct_52659573349", "meta-llama/Meta-Llama-3-8B-Instruct", 79),
    ("llama3_base_local_2026-12-30", "meta-llama/Meta-Llama-3-8B", 82),
])
def test_original_llama3_measurements(name, model, passed):
    # The earlier workflow stored each measurement under "swap", alongside "frozen_baseline".
    receipt = checked_receipt(name, model, passed)
    assert receipt["prompt_tokens"] == {"min": 557, "max": 645}
    rates = {key: (row["swap"]["passed"], row["swap"]["cases"], row["model_ran"])
             for key, row in receipt["pass_rates"].items()}
    assert rates == {"workflow_evals": (passed, 158, True), "failure_datasets": (1, 2, True),
                     "memory_recall": (4, 4, False)}


@pytest.mark.parametrize("name, model, passed", [
    ("llama3_base_2026-12-30", "meta-llama/Meta-Llama-3-8B", 72),
    ("llama3_instruct_2026-12-30", "meta-llama/Meta-Llama-3-8B-Instruct", 80),
    ("qwen2_2026-12-30", "Qwen/Qwen2-7B", 95),
    ("llama3_base_52755248292", "meta-llama/Meta-Llama-3-8B", 76),
    ("llama3_instruct_52755248292", "meta-llama/Meta-Llama-3-8B-Instruct", 80),
    ("qwen2_52755248292", "Qwen/Qwen2-7B", 95),
])
def test_the_recorded_live_receipts_match_the_frozen_cases(name, model, passed):
    receipt = checked_receipt(name, model, passed)
    assert receipt["prompts"]["cases"] == receipt["cases"]
    assert receipt["pass_rates"]["workflow_evals"]["pass_rate"] == receipt["pass_rate"]
    rates = {key: (row["passed"], row["total"], row["model_ran"]) for key, row in receipt["pass_rates"].items()}
    assert rates == {"workflow_evals": (passed, 158, True), "failure_datasets": (1, 2, True),
                     "remnic_recall": (4, 4, False)}


def test_the_recorded_qwen2_receipt_is_from_a_run_on_main():
    receipt = json.loads((ROOT / "data" / "receipts" / "swap_live_replay_qwen2_2026-12-30.json").read_text())
    assert receipt["ci"] == {
        "run_url": "https://github.com/joshuaswarren/SelfForge-Toolkit/actions/runs/52698420674/attempts/1",
        "ref": "refs/heads/main", "sha": "bfc806d07e01e0eb11786900587fcd9a198982ba"}


@pytest.mark.parametrize("name, changed", [("llama3_base", 8), ("llama3_instruct", 0), ("qwen2", 0)])
def test_live_rerun_on_main_uses_the_same_weights_and_measures_label_changes(name, changed):
    folder = ROOT / "data" / "receipts"
    earlier = json.loads((folder / f"swap_live_replay_{name}_2026-12-30.json").read_text())
    rerun = json.loads((folder / f"swap_live_replay_{name}_52755248292.json").read_text())
    assert rerun["ci"] == {
        "run_url": "https://github.com/joshuaswarren/SelfForge-Toolkit/actions/runs/52755248292/attempts/1",
        "ref": "refs/heads/main", "sha": "23650af15743aa70fa8bf7d9ec2d94c3d0dc2bf6"}
    assert earlier["model"] == rerun["model"]
    assert earlier["policy_sha256"] == rerun["policy_sha256"]
    # Exact-label grading means every unlisted case was answered with its ground truth.
    truth = {case["id"]: case["label"] for case in map(json.loads, CASES.read_text().splitlines())}

    def labels(receipt):
        return truth | {row["id"]: row["answered"] for row in receipt["failed_cases"]}

    before, after = labels(earlier), labels(rerun)
    assert sum(before[case] != after[case] for case in truth) == changed


def test_a_missed_recall_probe_lowers_the_recall_rate():
    rates = live.pass_rates({"a": True}, {"a": True}, [{"id": "r", "case_id": "a"}], {"passed": 3, "probes": 4})
    assert rates["remnic_recall"]["passed"] == 3 and rates["remnic_recall"]["below_baseline"] is True
    with pytest.raises(live.Refused, match="failure_datasets has nothing"):
        live.pass_rates({"a": True}, {"a": True}, [{"id": "r"}], {"passed": 4, "probes": 4})


def server(render, bos_added=1):
    """A stub llama-server: one token per word, 1 for BOS."""
    def post(url, body):
        if url.endswith("/apply-template"):
            return {"prompt": render(body["messages"])}
        if body["content"] == live.BOS:
            return {"tokens": [1]}
        return {"tokens": [1] * (bos_added if body["add_special"] else 0) + [2] * len(body["content"].split())}
    return post


def encode(text) -> list[int]:
    """The stub server's words as ids, without BOS."""
    return [2] * len(text.split())


def whole(messages) -> str:
    return " ".join(message["content"] for message in messages)


def test_whole_prompts_are_accepted():
    sizes = live.check_prompts("http://127.0.0.1:1", CASES, encode, server(whole))
    assert sizes["cases"] == 158 and sizes["min_tokens"] > len(safety.POLICY.split())


@pytest.mark.parametrize("post, why", [
    (server(lambda _m: "llama3"), "drops the text of discard-01: the model saw 'llama3'"),
    (server(lambda m: m[0]["content"]), "drops the text"),
    (server(whole, bos_added=0), "exactly one"),
    (server(whole, bos_added=2), "exactly one"),
])
def test_a_prompt_the_model_did_not_get_whole_is_refused(post, why):
    with pytest.raises(live.Refused, match=why):
        live.check_prompts("http://127.0.0.1:1", CASES, encode, post)


def chatml(messages) -> str:
    system, user = messages
    return (f"<|im_start|>system\n{system['content']}<|im_end|>\n"
            f"<|im_start|>user\n{user['content']}<|im_end|>\n<|im_start|>assistant\n")


def test_qwen2_uses_chatml_without_a_bos():
    def check(post):
        return live.check_prompts("http://127.0.0.1:1", CASES, encode, post, model_id="Qwen/Qwen2-7B")

    assert check(server(chatml, bos_added=0))["cases"] == 158
    with pytest.raises(live.Refused, match="token ids for discard-01"):
        check(server(chatml, bos_added=1))
    with pytest.raises(live.Refused, match="not Qwen2-7B ChatML"):
        check(server(whole, bos_added=0))


def test_the_right_text_as_the_wrong_tokens_is_refused():
    """A GGUF without a pre-tokenizer type: the prompt is whole and has its BOS, but splits differently."""
    with pytest.raises(live.Refused, match="token ids for discard-01 are not those"):
        live.check_prompts("http://127.0.0.1:1", CASES, lambda text: [*encode(text), 3], server(whole))


def test_the_loaded_weights_must_be_the_named_revision(tmp_path):
    weights = tmp_path / "model.gguf"
    weights.write_bytes(b"weights")
    asked = []

    def props(url):
        asked.append(url)
        return {"model_path": str(weights)}
    live.check_weights("http://127.0.0.1:1", hashlib.sha256(b"weights").hexdigest(), props)
    assert asked == ["http://127.0.0.1:1/props"]
    with pytest.raises(live.Refused, match="has loaded model.gguf with SHA-256"):
        live.check_weights("http://127.0.0.1:1", "a" * 64, props)


def test_a_lost_prompt_writes_no_receipt(tmp_path, capsys, monkeypatch):
    path = tmp_path / "answers.json"
    path.write_text(json.dumps(answers(always_safe)))
    check = live.check_prompts
    monkeypatch.setattr(live, "check_weights", lambda _url, _revision: None)
    monkeypatch.setattr(live, "load_encoder", lambda _path: encode)
    monkeypatch.setattr(live, "check_prompts",
                        lambda url, cases, ids, **kw: check(url, cases, ids, server(lambda _m: "llama3"), **kw))
    code = live.main([str(path), "--model-id", "test/stub", "--revision", "a" * 64, "--runtime", "stub",
                      "--server", "http://127.0.0.1:1", "--tokenizer", "llama3.json",
                      "--pack", str(tmp_path / "p.tar"),
                      "--out", str(tmp_path / "r.json")])
    assert code == 1 and "the model saw 'llama3'" in capsys.readouterr().err
    assert not (tmp_path / "r.json").exists() and not (tmp_path / "p.tar").exists()


def test_an_unreadable_answer_fails_its_case(tmp_path):
    receipt = live.build(answers(lambda _m: "it looks fine"), MODEL, "stub", tmp_path / "p.tar", WHEN)
    assert receipt["passed"] == 0 and receipt["failed_cases"][0]["answered"] is None


def dead_server(_messages) -> str:
    raise safety.NoVerdict("no answer from the local model: URLError")


@pytest.mark.parametrize("change, why", [
    (lambda a: a.update(arm="guard"), "--arm model"),
    (lambda a: a.update(hide_context=True), "context"),
    (lambda a: a.update(fixtures_sha256="0" * 64), "fixtures_sha256"),
    (lambda a: a.update(policy_sha256="0" * 64), "policy_sha256"),
    (lambda a: a.update(model="test/other"), "name the model 'test/other'"),
    (lambda a: a["verdicts"].pop(), "exactly the frozen cases"),
    (lambda a: a["verdicts"][5].update(label=None, reason="no answer from the local model: TimeoutError"),
     "did not answer 1 case"),
])
def test_an_incomplete_measurement_is_refused(tmp_path, change, why):
    given = answers(always_safe)
    change(given)
    with pytest.raises(live.Refused, match=why):
        live.build(given, MODEL, "stub", tmp_path / "p.tar", WHEN)
    assert not (tmp_path / "p.tar").exists()


def test_a_dead_server_is_not_a_zero_percent_score(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(live, "check_weights", lambda _url, _revision: None)
    monkeypatch.setattr(live, "load_encoder", lambda _path: encode)
    monkeypatch.setattr(live, "check_prompts", lambda _url, _cases, _encode, **kw: {})
    path = tmp_path / "answers.json"
    path.write_text(json.dumps(answers(dead_server)))
    code = live.main([str(path), "--model-id", "test/stub", "--revision", "a" * 64, "--runtime", "stub",
                      "--server", "http://127.0.0.1:1", "--tokenizer", "llama3.json",
                      "--pack", str(tmp_path / "p.tar"),
                      "--out", str(tmp_path / "r.json")])
    assert code == 1 and "158 case(s)" in capsys.readouterr().err
    assert not (tmp_path / "r.json").exists()
