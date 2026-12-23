"""Unit tests for scripts/tool_call_bench.py (Tier-2 tool-call canary).

The vendored tool_eval_bench package imports lazily, so these tests run
with zero third-party deps: they stub the bench seam (_load_bench) and
drive resolve_cohort/run/compare on fake scenario/result objects.
"""
from __future__ import annotations

import asyncio
import json
import sys
import types
from enum import Enum
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import tool_call_bench as tcb  # noqa: E402


def _scen(sid: str, multiturn: bool = False):
    return types.SimpleNamespace(
        id=sid,
        follow_up_messages=["next question"] if multiturn else [],
    )


def _fake_scen_mod():
    standard = [_scen("TC-01"), _scen("TC-26", True), _scen("TC-46", True)]
    return types.SimpleNamespace(
        ALL_SCENARIOS=standard,
        SCENARIOS=[_scen("TC-01")],
        EXTENDED_SCENARIOS=[_scen("TC-16")],
        AGENTIC_SCENARIOS=[_scen("TC-26", True), _scen("TC-46", True)],
        PLANNING_SCENARIOS=[_scen("TC-62", True)],
        ADVERSARIAL_SCENARIOS=[_scen("TC-60", True)],
        STRUCTURED_SCENARIOS=[_scen("TC-64")],
        LARGE_TOOLSET_SCENARIOS=[_scen("TC-37")],
        ALL_SCENARIOS_WITH_HARDMODE=[*standard, _scen("TC-71")],
    )


def test_resolve_cohort_tier2_picks_only_multiturn():
    sel = tcb.resolve_cohort(_fake_scen_mod(), "tier2")
    assert [s.id for s in sel] == ["TC-26", "TC-46"]


def test_resolve_cohort_named_pack():
    sel = tcb.resolve_cohort(_fake_scen_mod(), "agentic")
    assert [s.id for s in sel] == ["TC-26", "TC-46"]
    sel = tcb.resolve_cohort(_fake_scen_mod(), "short")
    assert [s.id for s in sel] == ["TC-01"]


def test_resolve_cohort_explicit_ids_override_cohort():
    sel = tcb.resolve_cohort(_fake_scen_mod(), "short", ids=["tc-26", "TC-46"])
    assert [s.id for s in sel] == ["TC-26", "TC-46"]


def test_resolve_cohort_unknown_id_errors():
    with pytest.raises(SystemExit, match="TC-99"):
        tcb.resolve_cohort(_fake_scen_mod(), "all", ids=["TC-99"])


def test_resolve_cohort_all_includes_hardmode():
    # --cohort all must reach the hard-mode scenarios, not just the
    # 69 standard ones; explicit TC ids must resolve them too.
    sel = tcb.resolve_cohort(_fake_scen_mod(), "all")
    assert "TC-71" in [s.id for s in sel]
    sel = tcb.resolve_cohort(_fake_scen_mod(), "short", ids=["tc-71"])
    assert [s.id for s in sel] == ["TC-71"]


class _Status(str, Enum):
    PASS = "pass"
    PARTIAL = "partial"
    FAIL = "fail"


def test_scenario_rows_dict_and_object():
    result = {
        "scores": {
            "scenario_results": [
                {"scenario_id": "TC-46", "status": "pass", "points": 5,
                 "turn_count": 11, "duration_seconds": 4.2,
                 "prompt_tokens": 900, "completion_tokens": 120},
                types.SimpleNamespace(
                    scenario_id="TC-63",
                    status=_Status.FAIL,
                    points=0, turn_count=3, duration_seconds=1.0,
                    prompt_tokens=100, completion_tokens=20,
                    failure_kind="unparsed_tool_call"),
            ]
        }
    }
    rows = tcb.scenario_rows(result)
    assert rows[0]["id"] == "TC-46" and rows[0]["status"] == "pass"
    assert rows[1]["id"] == "TC-63" and rows[1]["failure_kind"] == "unparsed_tool_call"
    # A real str-enum member str()s as "_Status.FAIL"; the row must store
    # the canonical lowercase value that run() counts on.
    assert rows[1]["status"] == "fail"


def _args(**kw):
    d = dict(base_url="http://x/v1", model="m", cohort="tier2",
             scenarios=None, backend="unknown", api_key_env=None,
             temperature=0.0, max_turns=8, concurrency=2, timeout=60.0,
             seed=7, no_probe=True, receipt=None, skip_protocol_gate=True)
    d.update(kw)
    return types.SimpleNamespace(**d)


def test_run_calls_api_with_selected_scenarios(monkeypatch, tmp_path):
    scen_mod = _fake_scen_mod()
    captured = {}

    async def fake_run_benchmark(**kw):
        captured.update(kw)
        return {"scores": {"final_score": 88, "scenario_results": [
            {"scenario_id": s.id, "status": "pass", "points": 1}
            for s in kw["scenarios"]]}, "final_score": 88}

    monkeypatch.setattr(tcb, "_load_bench",
                        lambda: (types.SimpleNamespace(run_benchmark=fake_run_benchmark), scen_mod))
    out = tmp_path / "r.json"
    rec = tcb.run(_args(receipt=str(out)))
    assert [s.id for s in captured["scenarios"]] == ["TC-26", "TC-46"]
    assert captured["backend"] == "unknown"
    assert captured["persist"] is False and captured["probe_engine"] is False
    assert captured["max_turns"] == 8 and captured["concurrency"] == 2
    assert rec["result"]["final_score"] == 88
    assert rec["scenario_ids"] == ["TC-26", "TC-46"]
    assert json.loads(out.read_text())["cohort"] == "tier2"


def test_run_api_key_from_env(monkeypatch, tmp_path):
    scen_mod = _fake_scen_mod()
    captured = {}

    async def fake_run_benchmark(**kw):
        captured.update(kw)
        return {"scores": {"scenario_results": []}}

    monkeypatch.setenv("TEB_KEY", "sekrit")
    monkeypatch.setattr(tcb, "_load_bench",
                        lambda: (types.SimpleNamespace(run_benchmark=fake_run_benchmark), scen_mod))
    tcb.run(_args(api_key_env="TEB_KEY"))
    assert captured["api_key"] == "sekrit"


def test_run_empty_cohort_errors(monkeypatch):
    scen_mod = _fake_scen_mod()
    scen_mod.ALL_SCENARIOS = [s for s in scen_mod.ALL_SCENARIOS
                            if not s.follow_up_messages]
    monkeypatch.setattr(tcb, "_load_bench",
                        lambda: (types.SimpleNamespace(run_benchmark=None), scen_mod))
    with pytest.raises(SystemExit, match="zero scenarios"):
        tcb.run(_args())


def test_compare_matrix(tmp_path, capsys):
    def rec(model, score, rows):
        return {"suite": "tool-call-bench", "cohort": "tier2", "model": model,
                "wall_secs": 12.0, "result": {"final_score": score},
                "rows": rows}

    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps(rec("modelA", 70, [
        {"id": "TC-26", "status": "pass"}, {"id": "TC-46", "status": "fail"}])))
    b.write_text(json.dumps(rec("modelB", 90, [
        {"id": "TC-26", "status": "pass"}, {"id": "TC-46", "status": "pass"}])))
    assert tcb.compare([str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "TC-26" in out and "TC-46" in out
    assert "final_score=70" in out and "final_score=90" in out
    assert "+20" in out


def test_main_cohorts_dispatch(monkeypatch, capsys):
    monkeypatch.setattr(tcb, "_load_bench",
                        lambda: (None, _fake_scen_mod()))
    assert tcb.main(["cohorts"]) == 0
    out = capsys.readouterr().out
    assert "tier2: 2 scenarios" in out
    assert "TC-46" in out


def test_main_compare_dispatch(tmp_path):
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"model": "m", "result": {"final_score": 1},
                             "rows": []}))
    assert tcb.main(["compare", str(a)]) == 0


def test_load_bench_missing_package(monkeypatch, tmp_path):
    monkeypatch.setattr(tcb, "VENDOR_SRC", tmp_path / "nope")
    monkeypatch.delitem(sys.modules, "tool_eval_bench", raising=False)
    real_import = __import__

    def blocked(name, *a, **kw):
        if name.startswith("tool_eval_bench"):
            raise ImportError("no module named tool_eval_bench")
        return real_import(name, *a, **kw)

    monkeypatch.setattr("builtins.__import__", blocked)
    with pytest.raises(SystemExit, match="tool-eval-bench import failed"):
        tcb._load_bench()


# ---------------------------------------------------------------------------
# tool_choice="auto" protocol gate (#15709 catch)
# ---------------------------------------------------------------------------


def _msg(content, calls):
    return types.SimpleNamespace(content=content, tool_calls=calls)


def _call(name="get_current_weather", arguments='{"location": "Paris"}'):
    return types.SimpleNamespace(id="call_0", name=name, arguments_str=arguments)


def test_message_violations_clean_message_passes():
    assert tcb.message_violations(
        None, [_call()], min_calls=1, label="single") == []
    assert tcb.message_violations(
        "", [_call(), _call()], min_calls=2, label="parallel") == []


def test_message_violations_atem_markup_in_content_fails():
    for markup in ("<atem:function_calls>", "<atem:invoke", "</atem:invoke>"):
        out = tcb.message_violations(
            f"sure! {markup}", [_call()], min_calls=1, label="single")
        assert any("leaked into message.content" in v for v in out), markup


def test_message_violations_atem_invoke_missing_to_recipient_still_fails():
    # #15709: an <atem:invoke> leaked without its to=<fn_name> recipient is
    # still raw protocol markup — the gate must catch it, not pattern-match
    # only well-formed leaks.
    out = tcb.message_violations(
        '<atem:invoke>{"location": "Paris"}</atem:invoke>',
        [_call()], min_calls=1, label="single")
    assert any("leaked into message.content" in v for v in out)


def test_message_violations_template_markup_in_content_fails():
    out = tcb.message_violations(
        "<|start|>assistant to=get_weather<|message|>{...}",
        [_call()], min_calls=1, label="single")
    assert any("leaked into message.content" in v for v in out)


def test_message_violations_missing_function_name_fails_loudly():
    # A parsed call with no to=<fn_name> recipient must fail loudly, not pass
    # as a valid tool_call.
    bad = types.SimpleNamespace(id="call_0", name=None, arguments_str="{}")
    out = tcb.message_violations(None, [bad], min_calls=1, label="single")
    assert any("to=<fn_name>" in v for v in out)
    dict_call = {"id": "call_0", "type": "function",
                 "function": {"arguments": "{}"}}
    out = tcb.message_violations(None, [dict_call], min_calls=1, label="single")
    assert any("to=<fn_name>" in v for v in out)


def test_message_violations_rejects_unknown_and_unoffered_tool_names():
    for name in ("unknown_tool", "delete_everything"):
        out = tcb.message_violations(
            None, [_call(name=name)], min_calls=1, label="single")
        assert any(f"{name!r} was not offered" in violation for violation in out)


def test_message_violations_missing_arguments_fail():
    for call in (
        types.SimpleNamespace(id="call_0", name="get_current_weather", arguments_str=None),
        {"id": "call_0", "type": "function",
         "function": {"name": "get_current_weather"}},
    ):
        out = tcb.message_violations(None, [call], min_calls=1, label="single")
        assert any("arguments are missing" in violation for violation in out)


def test_message_violations_bad_arguments_fail():
    bad = _call(arguments="not-json{")
    assert any("not valid JSON" in v for v in
               tcb.message_violations(None, [bad], min_calls=1, label="single"))
    scalar = _call(arguments='"just-a-string"')
    assert any("not a JSON object" in v for v in
               tcb.message_violations(None, [scalar], min_calls=1, label="single"))


def test_message_violations_min_calls_enforced():
    out = tcb.message_violations(None, [_call()], min_calls=2, label="parallel")
    assert any(">= 2" in v for v in out)
    out = tcb.message_violations(None, [], min_calls=1, label="single")
    assert any(">= 1" in v for v in out)


def test_gate_probes_all_clean():
    async def fake_call(messages, tools, parallel_tool_calls):
        n = 2 if parallel_tool_calls else 1
        return _msg(None, [_call() for _ in range(n)])

    violations = asyncio.run(tcb._gate_probes(fake_call))
    assert violations == []


def test_gate_probes_three_legs_and_parallel_flag():
    seen = []

    async def fake_call(messages, tools, parallel_tool_calls):
        seen.append(parallel_tool_calls)
        return _msg(None, [_call() for _ in range(3)])

    assert asyncio.run(tcb._gate_probes(fake_call)) == []
    # four legs: single, parallel, multi-turn[1], multi-turn[2]
    assert seen == [None, True, None, None]


def test_gate_probes_flags_each_leaking_leg():
    leak = "<atem:function_calls><atem:invoke"

    async def fake_call(messages, tools, parallel_tool_calls):
        return _msg(leak, [_call() for _ in range(2)])

    violations = asyncio.run(tcb._gate_probes(fake_call))
    labels = {v.split(":")[0] for v in violations}
    assert labels == {"single", "parallel", "multi-turn[1]", "multi-turn[2]"}


def test_gate_exits_nonzero_on_violations(monkeypatch, capsys):
    async def fake_probes(call):
        return ["single: raw markup leaked"]

    monkeypatch.setattr(tcb, "_gate_probes", fake_probes)
    monkeypatch.setattr(tcb, "_load_bench", lambda: (None, None))
    monkeypatch.setitem(sys.modules, "tool_eval_bench.adapters.factory",
                        types.SimpleNamespace(build_adapter=lambda *a, **k: None))
    with pytest.raises(SystemExit) as exc:
        tcb.gate(_args())
    assert exc.value.code == 1
    assert "GATE FAIL" in capsys.readouterr().err


def test_gate_passes_clean(monkeypatch, capsys):
    async def fake_probes(call):
        return []

    monkeypatch.setattr(tcb, "_gate_probes", fake_probes)
    monkeypatch.setattr(tcb, "_load_bench", lambda: (None, None))
    monkeypatch.setitem(sys.modules, "tool_eval_bench.adapters.factory",
                        types.SimpleNamespace(build_adapter=lambda *a, **k: None))
    report = tcb.gate(_args())
    assert report["violations"] == []
    assert "all clean" in capsys.readouterr().out


def test_run_invokes_gate_by_default(monkeypatch):
    calls = []

    def fake_gate(args):
        calls.append(args)

    async def fake_run_benchmark(**kw):
        return {"scores": {"scenario_results": []}}

    monkeypatch.setattr(tcb, "gate", fake_gate)
    monkeypatch.setattr(tcb, "_load_bench",
                        lambda: (types.SimpleNamespace(run_benchmark=fake_run_benchmark),
                                 _fake_scen_mod()))
    tcb.run(_args(skip_protocol_gate=False))
    assert len(calls) == 1


def test_run_skips_gate_when_flagged(monkeypatch):
    async def fake_run_benchmark(**kw):
        return {"scores": {"scenario_results": []}}

    monkeypatch.setattr(tcb, "gate",
                        lambda args: pytest.fail("gate must not run"))
    monkeypatch.setattr(tcb, "_load_bench",
                        lambda: (types.SimpleNamespace(run_benchmark=fake_run_benchmark),
                                 _fake_scen_mod()))
    tcb.run(_args(skip_protocol_gate=True))
