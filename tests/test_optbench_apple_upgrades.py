"""Tests for the WB #296 OptBench-Apple upgrades:

* ``--completion-cap`` single-turn non-thinking token cap in
  ``optbench_apple_eval.run_task_eval``;
* ``--trace-out`` per-turn trace payload for the harvester;
* ``optbench_apple_compare`` pairwise 2x2 + exact McNemar + cost report;
* ``optbench_trace_harvest`` Gen-8 unique-winner / failure-contrast rows.

Run: python3 -m pytest tests/test_optbench_apple_upgrades.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import optbench_apple as v5  # noqa: E402
import optbench_apple_compare as cmp  # noqa: E402
import optbench_apple_eval as ev  # noqa: E402
import optbench_trace_harvest as hv  # noqa: E402
import token_accounting as ta  # noqa: E402

TASKS = v5.load_tasks_apple()
TASK = TASKS[0]

PASS = {"verdict": "pass", "reason": "ok", "speedup": 2.0,
        "max_abs_err": 0.0, "cand_median_s": 1.0, "ref_median_s": 2.0}
FAIL = {"verdict": "fail", "reason": "bad", "speedup": None,
        "max_abs_err": None, "cand_median_s": None, "ref_median_s": None}

WIN_BODY = "def forward(x):\n    return x + 1\n"
LOSE_BODY = "def forward(x):\n    return x # router_topk shape bug\n"


def _sample(c=10):
    return ta.TokenSample(prompt_tokens=100, completion_tokens=c,
                          reasoning_tokens=0, total_tokens=100 + c,
                          estimated=False)


def _chat(bodies, seen):
    it = iter(bodies)

    def chat(messages, max_tokens):
        seen.append(max_tokens)
        body = next(it)
        return body, _sample(), 0.01
    return chat


# ---------------------------------------------------------------------------
# completion cap
# ---------------------------------------------------------------------------

def test_completion_cap_clamps_request_budget():
    seen = []
    row = ev.run_task_eval(TASK, _chat([WIN_BODY], seen),
                           lambda s, t: dict(PASS),
                           max_tokens=8192, completion_cap=256)
    assert seen == [256]
    assert row["solved"] is True


def test_completion_cap_zero_disables():
    seen = []
    ev.run_task_eval(TASK, _chat([WIN_BODY], seen),
                     lambda s, t: dict(PASS),
                     max_tokens=8192, completion_cap=0)
    assert seen == [8192]


def test_completion_cap_never_raises_budget():
    seen = []
    ev.run_task_eval(TASK, _chat([WIN_BODY], seen),
                     lambda s, t: dict(PASS),
                     max_tokens=128, completion_cap=1024)
    assert seen == [128]


def test_cap_applies_every_turn():
    seen = []
    ev.run_task_eval(TASK, _chat([LOSE_BODY, WIN_BODY], seen),
                     lambda s, t: dict(FAIL) if "bug" in s else dict(PASS),
                     turns=3, max_tokens=8192, completion_cap=512)
    assert seen == [512, 512]


# ---------------------------------------------------------------------------
# trace payload
# ---------------------------------------------------------------------------

def test_trace_absent_by_default():
    row = ev.run_task_eval(TASK, _chat([WIN_BODY], []),
                           lambda s, t: dict(PASS))
    assert "trace" not in row


def test_trace_records_prompt_and_turns():
    row = ev.run_task_eval(
        TASK, _chat([LOSE_BODY, WIN_BODY], []),
        lambda s, t: dict(FAIL) if "bug" in s else dict(PASS),
        turns=3, include_trace=True)
    tr = row["trace"]
    assert tr["task_id"] == TASK.task_id
    assert tr["solved"] is True
    assert tr["prompt_messages"][0]["role"] == "user"
    # conversation includes the assistant fail + feedback before turn 2
    roles = [m["role"] for m in tr["prompt_messages"]]
    assert roles[:3] == ["user", "assistant", "user"]
    assert [t["turn"] for t in tr["turns_detail"]] == [1, 2]
    assert tr["turns_detail"][0]["verdict"] == "fail"
    assert tr["turns_detail"][1]["verdict"] == "pass"
    assert "bug" in tr["turns_detail"][0]["response"]


# ---------------------------------------------------------------------------
# compare: 2x2 + McNemar + cost
# ---------------------------------------------------------------------------

def _row(tid, solved, ct=100, wt=2.0, pt=50):
    return {"task_id": tid, "solved": solved, "verdict": "pass" if solved else "fail",
            "prompt_tokens": pt, "completion_tokens": ct,
            "reasoning_tokens": 0, "total_tokens": pt + ct,
            "gen_s": 0.1, "wall_s": wt}


def test_mcnemar_exact_values():
    assert cmp.mcnemar_exact_two_sided(0, 0) == 1.0
    assert cmp.mcnemar_exact_two_sided(5, 0) == 2 / 32
    assert cmp.mcnemar_exact_two_sided(3, 3) == 1.0
    assert abs(cmp.mcnemar_exact_two_sided(3, 1) - 0.625) < 1e-9
    assert cmp.mcnemar_exact_two_sided(1, 5) == cmp.mcnemar_exact_two_sided(5, 1)


def test_compare_2x2_and_cost():
    a = {"t1": _row("t1", True, ct=200), "t2": _row("t2", True, ct=8000),
         "t3": _row("t3", False, ct=8000), "t4": _row("t4", False, ct=8000)}
    b = {"t1": _row("t1", True, ct=150), "t2": _row("t2", False, ct=300),
         "t3": _row("t3", True, ct=120), "t4": _row("t4", False, ct=8100)}
    rep = cmp.compare(a, b, "a", "b")
    cells = rep["table_2x2"]
    assert cells["a+b+"]["task_ids"] == ["t1"]
    assert cells["a only"]["task_ids"] == ["t2"]
    assert cells["b only"]["task_ids"] == ["t3"]
    assert cells["neither"]["task_ids"] == ["t4"]
    assert rep["mcnemar"]["b_a_only"] == 1
    assert rep["mcnemar"]["c_b_only"] == 1
    assert rep["mcnemar"]["p_value_two_sided_exact"] == 1.0
    # cost: B's failed rows are cheap vs A's runaway fails
    assert rep["cost_a"]["failed"]["completion_tokens_total"] == 16000
    assert rep["cost_b"]["failed"]["completion_tokens_total"] == 8400
    d = rep["paired_cost_delta_b_minus_a"]["completion_tokens"]
    assert d["total_delta"] == (150 + 300 + 120 + 8100) - (200 + 8000 + 8000 + 8000)


def test_compare_flags_unpaired_tasks():
    a = {"t1": _row("t1", True)}
    b = {"t2": _row("t2", True)}
    rep = cmp.compare(a, b, "a", "b")
    assert rep["paired_tasks"] == 0
    assert rep["unpaired_a_only"] == ["t1"]
    assert rep["unpaired_b_only"] == ["t2"]
    assert rep["mcnemar"]["p_value_two_sided_exact"] == 1.0


def test_compare_main_cli(tmp_path, capsys):
    pa = tmp_path / "a.jsonl"
    pb = tmp_path / "b.jsonl"
    pa.write_text(json.dumps(_row("t1", True)) + "\n")
    pb.write_text(json.dumps(_row("t1", False, ct=512)) + "\n")
    assert cmp.main([str(pa), str(pb)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["table_2x2"]["a only"]["n"] == 1
    assert rep["table_2x2"]["b only"]["n"] == 0


# ---------------------------------------------------------------------------
# trace harvester
# ---------------------------------------------------------------------------

def _trace_row(tid, run, solved, body=WIN_BODY, verdict="pass",
               speedup=2.0):
    return {
        "task_id": tid, "solved": solved, "speedup": speedup,
        "verdict": verdict, "_run": run,
        "trace": {
            "task_id": tid,
            "prompt_messages": [
                {"role": "user", "content": f"prompt for {tid}"}],
            "turns_detail": [
                {"turn": 1, "response": body,
                 "verdict": verdict, "reason": None}],
            "verdict": verdict, "reason": None, "solved": solved,
        },
    }


def test_harvest_unique_winner_and_contrast():
    rows = [
        _trace_row("oa-pub-040", "35b", True),
        _trace_row("oa-pub-040", "30b", False, body=LOSE_BODY, verdict="fail"),
        _trace_row("oa-pub-055", "35b", True),
        _trace_row("oa-pub-055", "30b", True),
        _trace_row("oa-pub-056", "35b", False, body=LOSE_BODY, verdict="fail"),
        _trace_row("oa-pub-056", "30b", False, body=LOSE_BODY, verdict="fail"),
        _trace_row("oa-pub-057", "35b", True),
        _trace_row("oa-pub-057", "30b", True),
        _trace_row("oa-pub-057", "7b", False, body=LOSE_BODY, verdict="fail"),
    ]
    out, counts = hv.harvest(rows)
    kinds = {}
    for r in out:
        kinds.setdefault(r["kind"], []).append(r)
    # oa-pub-040: unique winner -> SFT row + contrast pair vs 30b
    uw = [r for r in kinds["unique_winner"] if r["meta"]["task_id"] == "oa-pub-040"]
    assert len(uw) == 1
    assert uw[0]["messages"][-1]["role"] == "assistant"
    assert "return x + 1" in uw[0]["messages"][-1]["content"]
    # oa-pub-056 all-fail -> nothing
    assert not any(r["meta"]["task_id"] == "oa-pub-056" for r in out)
    # oa-pub-057 two winners + one loser -> contrast pair only
    assert not any(r["kind"] == "unique_winner"
                   and r["meta"]["task_id"] == "oa-pub-057" for r in out)
    pairs = [r for r in kinds["failure_contrast"]
             if r["meta"]["task_id"] == "oa-pub-057"]
    assert len(pairs) == 1
    assert "router_topk" in pairs[0]["rejected"][0]["content"]
    assert pairs[0]["meta"]["pair_id"].startswith("oa-pub-057:")
    # oa-pub-040 also yields a contrast pair (unique winner + loser)
    assert any(r["meta"]["task_id"] == "oa-pub-040"
               for r in kinds["failure_contrast"])
    # only oa-pub-040 has exactly one winner -> 1 unique_winner row
    assert counts["unique_winner"] == 1


def test_harvest_skips_rows_without_trace():
    rows = [{"task_id": "oa-pub-001", "solved": True}]
    out, counts = hv.harvest(rows)
    assert out == []
    assert counts["skipped_no_trace"] == 1


def test_harvest_main_cli(tmp_path, capsys):
    pa = tmp_path / "run_a.jsonl"
    pb = tmp_path / "run_b.jsonl"
    out = tmp_path / "gen8.jsonl"
    pa.write_text(json.dumps(_trace_row("oa-pub-040", "a", True)) + "\n")
    pb.write_text(json.dumps(_trace_row("oa-pub-040", "b", False,
                                        body=LOSE_BODY, verdict="fail")) + "\n")
    assert hv.main(["--traces", str(pa), str(pb),
                    "--names", "a", "b", "--out", str(out)]) == 0
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert {r["kind"] for r in lines} == {"unique_winner", "failure_contrast"}
    capsys.readouterr()
