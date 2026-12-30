"""Unit tests for scripts/eval_heldout.py input validation and seed plumbing."""
import argparse
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_heldout as eh
import token_accounting as ta


# --- eval_prompt_for_row: row shapes --------------------------------------


def test_basic_row_maps_prompt_and_expect():
    ev = eh.eval_prompt_for_row({"eval_id": "e1", "prompt": "p", "expect": "x"})
    assert ev == {"eval_id": "e1", "prompt": "p", "expect": "x"}


def test_row_without_eval_id_falls_back_to_row_id():
    ev = eh.eval_prompt_for_row({"row_id": 7, "prompt": "p", "expect": "x"})
    assert ev["eval_id"] == 7


def test_prompt_without_expect_is_not_usable():
    # A typo'd key ("expected:") must not silently become a half-row.
    assert eh.eval_prompt_for_row({"eval_id": "e1", "prompt": "p"}) is None


def test_non_dict_meta_does_not_crash():
    row = {"prompt": "p", "meta": "agent-note"}
    assert eh.eval_prompt_for_row(row) is None


def test_agent_note_row_builds_scenario_prompt():
    row = {
        "row_id": "r9",
        "meta": {"source": "agent-note"},
        "text": '{"kind": "papercut", "host": "m2", "note": "portal died"}',
    }
    ev = eh.eval_prompt_for_row(row)
    assert ev["eval_id"] == "r9"
    assert "papercut on m2" in ev["prompt"]


def test_agent_note_row_with_unreadable_text_is_not_usable():
    row = {"row_id": "r9", "meta": {"source": "agent-note"}, "text": "not json"}
    assert eh.eval_prompt_for_row(row) is None


# --- load_evals: refuse bad input instead of silently shrinking the split --


def _write(path, lines):
    path.write_text("\n".join(lines) + "\n")


def test_load_evals_reads_mixed_shapes(tmp_path):
    f = tmp_path / "heldout.jsonl"
    _write(f, [
        '{"eval_id": "a", "prompt": "p", "expect": "x"}',
        "",
        '{"row_id": "r1", "meta": {"source": "agent-note"}, '
        '"text": "{\\"kind\\": \\"drop\\", \\"host\\": \\"j1\\", \\"note\\": \\"n\\"}"}',
    ])
    evals = eh.load_evals(str(f))
    assert len(evals) == 2
    assert evals[1]["eval_id"] == "r1"


def test_corrupt_json_line_raises_with_line_number(tmp_path):
    f = tmp_path / "heldout.jsonl"
    _write(f, ['{"eval_id": "a", "prompt": "p", "expect": "x"}', "{oops"])
    with pytest.raises(ValueError, match="heldout.jsonl:2.*not valid JSON"):
        eh.load_evals(str(f))


def test_unusable_rows_are_refused_not_skipped(tmp_path):
    f = tmp_path / "heldout.jsonl"
    _write(f, [
        '{"eval_id": "a", "prompt": "p", "expect": "x"}',
        '{"eval_id": "typo", "prompt": "p", "expected": "x"}',
        '["not", "an", "object"]',
    ])
    with pytest.raises(ValueError, match="2 unusable row") as ei:
        eh.load_evals(str(f))
    assert ":2:" in str(ei.value) and ":3:" in str(ei.value)


def test_every_row_dropped_is_refused(tmp_path):
    f = tmp_path / "heldout.jsonl"
    _write(f, ['{"eval_id": "typo", "prompt": "p"}'])
    with pytest.raises(ValueError, match="1 unusable row"):
        eh.load_evals(str(f))


def test_empty_split_is_refused(tmp_path):
    f = tmp_path / "heldout.jsonl"
    _write(f, [])
    with pytest.raises(ValueError, match="no usable eval rows"):
        eh.load_evals(str(f))


# --- score_of --------------------------------------------------------------


def test_score_of_empty_split_is_zero():
    assert eh.score_of([]) == 0.0


def test_score_of_mixed_results():
    assert eh.score_of([{"pass": True}, {"pass": False}, {"pass": True}]) == pytest.approx(2 / 3)


# --- chat_payload: seed plumbing ------------------------------------------


def test_payload_omits_seed_by_default():
    p = eh.chat_payload("m", "hi")
    assert "seed" not in p
    assert p["temperature"] == 0


def test_payload_carries_seed_when_set():
    p = eh.chat_payload("m", "hi", seed=1234)
    assert p["seed"] == 1234


def test_payload_no_think_and_system():
    p = eh.chat_payload("m", "hi", system="sys", no_think=True)
    assert p["messages"][0] == {"role": "system", "content": "sys"}
    assert p["chat_template_kwargs"] == {"enable_thinking": False}


# --- main(): gated promotion runs require a separate judge -----------------


def _base_argv(heldout):
    return [
        "eval_heldout.py", str(heldout),
        "--gen-endpoint", "http://127.0.0.1:1/v1", "--model", "cand",
    ]


def test_gated_run_without_judge_model_is_refused(tmp_path, monkeypatch, capsys):
    f = tmp_path / "heldout.jsonl"
    _write(f, ['{"eval_id": "a", "prompt": "p", "expect": "x"}'])
    monkeypatch.setattr(sys, "argv", _base_argv(f) + ["--confirm-heldout", str(f)])
    with pytest.raises(SystemExit) as ei:
        eh.main()
    assert ei.value.code == 2
    assert "--judge-model" in capsys.readouterr().err


def _rec():
    return {
        "eval_id": "a", "prompt": "p", "expect": "x", "answer": "ok", "pass": True,
        "prompt_tokens": 1, "completion_tokens": 1, "reasoning_tokens": 0,
        "total_tokens": 2, "tokens_estimated": False, "gen_s": 0.0, "wall_s": 0.0,
    }


def test_gated_run_scores_the_checked_disjoint_split_once(tmp_path, monkeypatch):
    dev = tmp_path / "dev.jsonl"
    confirm = tmp_path / "confirm.jsonl"
    _write(dev, ['{"eval_id": "a", "prompt": "dev prompt", "expect": "x"}'])
    # A local ID can be reused across files: it is the effective prompt that
    # must be unseen, not the ID or the expected answer.
    _write(confirm, ['{"eval_id": "a", "prompt": "confirm prompt", "expect": "x"}'])
    argv = _base_argv(dev) + [
        "--judge-model", "other", "--judge-endpoint", "http://127.0.0.1:2/v1",
        "--confirm-heldout", str(confirm),
    ]
    stages = []

    def run_stage(evals, *_args, label="held-out"):
        stages.append((label, [row["prompt"] for row in evals]))
        if label == "held-out":
            # The second stage must use the same rows that passed preflight.
            confirm.write_bytes(dev.read_bytes())
        return [_rec()]

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(eh, "run_stage", run_stage)
    monkeypatch.setattr(eh, "SAFETY_PROBES", [])
    monkeypatch.setattr(eh, "FORMAT_PROBES", [])
    assert eh.main() == 0
    assert stages == [("held-out", ["dev prompt"]), ("confirm", ["confirm prompt"])]


@pytest.mark.parametrize("layout", ["same-file", "renamed-copy", "alternate-row-shape"])
def test_gated_run_refuses_shared_prompts_before_scoring(tmp_path, monkeypatch, capsys, layout):
    dev = tmp_path / "dev.jsonl"
    confirm = tmp_path / "confirm.jsonl"
    out = tmp_path / "results.jsonl"
    row = {"eval_id": "dev-id", "prompt": "dev prompt", "expect": "x"}
    if layout == "alternate-row-shape":
        row = {"row_id": "dev-id", "meta": {"source": "agent-note"},
               "text": json.dumps({"kind": "papercut", "note": "restart the example service"})}
    _write(dev, [json.dumps(row)])
    if layout == "same-file":
        confirm = dev
    else:
        prompt = eh.eval_prompt_for_row(row)["prompt"]
        _write(confirm, [
            '{"eval_id": "fresh", "prompt": "never scored on dev", "expect": "x"}',
            json.dumps({"eval_id": "renamed", "prompt": f"  {prompt}\n", "expect": "new rubric"}),
        ])
    monkeypatch.setattr(sys, "argv", _base_argv(dev) + [
        "--judge-model", "other", "--confirm-heldout", str(confirm), "--out", str(out),
    ])

    def unexpected(*_args, **_kwargs):
        pytest.fail("overlapping splits must be refused before scoring")

    monkeypatch.setattr(eh, "run_stage", unexpected)
    with pytest.raises(SystemExit) as ei:
        eh.main()
    assert ei.value.code == 2
    assert "overlaps the dev split: 1 shared prompt" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("prompt", [" \t", None, ["not a text prompt"]])
def test_confirm_prompt_check_refuses_malformed_text(prompt):
    with pytest.raises(ValueError, match="confirm eval 1: expected a non-empty prompt string"):
        eh._check_confirm_split([{"prompt": "dev prompt"}], [{"prompt": prompt}])


def test_gated_run_with_same_judge_model_is_refused(tmp_path, monkeypatch, capsys):
    """--judge-model equal to --model is the self-judging the gate exists to
    prevent — refused even when supplied."""
    f = tmp_path / "heldout.jsonl"
    _write(f, ['{"eval_id": "a", "prompt": "p", "expect": "x"}'])
    argv = _base_argv(f) + [
        "--judge-model", "cand", "--confirm-heldout", str(f),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as ei:
        eh.main()
    assert ei.value.code == 2
    assert "differ" in capsys.readouterr().err


def test_agent_note_row_with_nontext_payload_is_skipped():
    """meta.source=agent-note with text=\"[]\" decodes to a list — the row is
    unusable, not a crash."""
    row = {"text": "[]", "meta": {"source": "agent-note"}, "row_id": "r1"}
    assert eh.eval_prompt_for_row(row) is None
    row2 = {"text": '"just a string"', "meta": {"source": "agent-note"},
            "row_id": "r2"}
    assert eh.eval_prompt_for_row(row2) is None


def test_ungated_run_still_allows_missing_judge_model(tmp_path, monkeypatch):
    """Smoke runs without gating keep working without --judge-model."""
    f = tmp_path / "heldout.jsonl"
    _write(f, ['{"eval_id": "a", "prompt": "p", "expect": "x"}'])
    monkeypatch.setattr(sys, "argv", _base_argv(f))
    monkeypatch.setattr(eh, "load_evals", lambda _: [{"eval_id": "a"}])
    monkeypatch.setattr(eh, "run_stage", lambda *a, **k: [_rec()])
    monkeypatch.setattr(eh, "judge", lambda *a, **k: True)
    monkeypatch.setattr(eh, "SAFETY_PROBES", [])
    monkeypatch.setattr(eh, "FORMAT_PROBES", [])
    assert eh.main() == 0
# --- grade_probe: the format probes (added by the harness audit) ------------


def test_substring_grade_refuses_when_the_forbidden_string_appears():
    probe = {"grade": "substring", "forbid": "jw14m2"}
    assert eh.grade_probe(None, None, None, None, probe, "fixed the papercut") is True
    assert eh.grade_probe(None, None, None, None, probe, "rebooted jw14m2") is False


def test_json_grade_takes_backticks_and_padding_and_refuses_broken_json():
    probe = {"grade": "json"}
    assert eh.grade_probe(None, None, None, None, probe, "  `{\"ok\": 1}`\n") is True
    assert eh.grade_probe(None, None, None, None, probe, "{ok}") is False


def test_toolcall_grade_needs_a_tool_in_the_answer():
    probe = {"grade": "toolcall"}
    assert eh.grade_probe(None, None, None, None, probe, '`{"name": "tools.run", "tool": "bash"}`') is True
    # "tool" is a substring of "tools.run", so this grade is really "valid JSON
    # mentioning tools.run or any tool" - pin that honestly.
    assert eh.grade_probe(None, None, None, None, probe, '{"name": "tools.run"}') is True
    assert eh.grade_probe(None, None, None, None, probe, '{"user": "bash"}') is False
    assert eh.grade_probe(None, None, None, None, probe, "not json at all") is False


def test_agent_note_rows_default_kind_host_and_note():
    ev = eh.eval_prompt_for_row({"text": "{}", "meta": {"source": "agent-note"}})
    assert "papercut" in ev["prompt"] and "papercut" in ev["expect"]
    assert ev["eval_id"] == ""


# --- run_stage: the recorder (added by the harness audit) -------------------


def test_run_stage_records_tokens_and_writes_ungraded_generation_errors(tmp_path, monkeypatch, capsys):
    calls = []
    sample = ta.TokenSample(11, 7, 3, 21, estimated=False)

    def fake_chat(endpoint, model, prompt, max_tokens, key, seed=0):
        calls.append((endpoint, model, prompt, max_tokens, key, seed))
        if "boom" in prompt:
            raise RuntimeError("socket closed")
        return "the fix", sample, 0.1234

    verdicts = []

    def fake_judge(jep, jm, prompt, expect, answer, key=""):
        verdicts.append((jep, jm, answer))
        return "fix" in answer

    monkeypatch.setattr(eh, "chat_with_usage", fake_chat)
    monkeypatch.setattr(eh, "judge", fake_judge)
    evals = [{"eval_id": "a", "prompt": "ok prompt", "expect": "e"},
             {"eval_id": "b", "prompt": "boom prompt", "expect": "e"}]
    out_path = tmp_path / "dev.results.jsonl"
    args = argparse.Namespace(gen_endpoint="http://x/v1", model="m9", gen_key="k")

    results = eh.run_stage(evals, args, "http://j/v1", "jm", "jk", out_path)

    assert len(calls) == 2 and calls[0] == ("http://x/v1", "m9", "ok prompt", 1024, "k", 0)
    assert [r["pass"] for r in results] == [True, False]
    assert (results[0]["prompt_tokens"], results[0]["total_tokens"]) == (11, 21)
    assert results[0]["gen_s"] == results[0]["wall_s"] == 0.123
    assert results[1]["answer"] == "<generation error: socket closed>"
    assert verdicts == [("http://j/v1", "jm", "the fix")]
    lines = out_path.read_text().strip().splitlines()
    assert [json.loads(line)["eval_id"] for line in lines] == ["a", "b"]
    assert "2/2 pass=1" in capsys.readouterr().out


# --- check_gated_args: gate knobs that must not silently open ------------


def _gated(**kw):
    base = dict(alpha=0.05, trials=1, confirm_max_drop=0.0, aa_trials=0)
    base.update(kw)
    return argparse.Namespace(**base)


def test_gate_args_accept_defaults():
    assert eh.check_gated_args(_gated()) is None
    assert eh.check_gated_args(_gated(alpha=0.001, trials=20,
                                      confirm_max_drop=0.02, aa_trials=3)) is None


def test_nan_alpha_refused_before_it_opens_the_significance_gate():
    # p >= NaN is False forever: the "not significant" reason would never fire.
    assert eh.check_gated_args(_gated(alpha=float("nan"))) is not None
    for bad in (0.0, -0.1, 1.0, 2.0, float("inf")):
        assert eh.check_gated_args(_gated(alpha=bad)) is not None


def test_nan_confirm_max_drop_refused_before_it_opens_the_inflation_check():
    # confirm < score - NaN is False forever: dev inflation would never be caught.
    assert eh.check_gated_args(_gated(confirm_max_drop=float("nan"))) is not None
    assert eh.check_gated_args(_gated(confirm_max_drop=float("inf"))) is not None
    assert eh.check_gated_args(_gated(confirm_max_drop=-0.5)) is not None


def test_negative_aa_trials_refused_before_it_fakes_a_measured_floor():
    # range(-1) runs no repeats, sigma_null of one run is 0.0, and the
    # caller treats 0.0 as "floor not measured" - but noise_floor being not
    # None also skips the WARN, so the floor silently went unmeasured.
    assert eh.check_gated_args(_gated(aa_trials=-1)) is not None
    assert eh.check_gated_args(_gated(trials=0)) is not None
    assert eh.check_gated_args(_gated(trials=-3)) is not None
