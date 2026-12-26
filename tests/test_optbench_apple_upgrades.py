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

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import optbench_apple as v5  # noqa: E402
import optbench_apple_compare as cmp  # noqa: E402
import optbench_apple_eval as ev  # noqa: E402
import optbench_trace_harvest as hv  # noqa: E402
import token_accounting as ta  # noqa: E402

TASKS = v5.load_tasks_apple()
TASK = TASKS[0]


@pytest.mark.parametrize(("bad", "reason"), [
    (b"[]", "expected a JSON object"),
    (b"\xff", "invalid UTF-8"),
    (b"[1", "not valid JSON"),
])
def test_public_apple_jsonl_names_the_file_and_physical_line(tmp_path, bad, reason):
    path = tmp_path / "public_benchmark.jsonl"
    path.write_bytes(b"\n" + bad + b"\n")
    with pytest.raises(ValueError, match=rf"public_benchmark\.jsonl:2: .*{reason}"):
        ev.load_public_tasks(path)


def test_public_apple_jsonl_accepts_a_pinned_row_after_a_blank_line(tmp_path):
    path = tmp_path / "public_benchmark.jsonl"
    path.write_text("\n" + json.dumps(TASK.to_public_row(), ensure_ascii=False) + "\n", encoding="utf-8")
    assert ev.load_public_tasks(path) == [TASK]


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


def test_nonfinite_speedup_on_a_pass_fails_not_solved():
    # nan/inf slip the `< min_speedup` recheck (nan < x is False) and a
    # non-number raised TypeError — a pass with an unmeasurable speedup is
    # a fail, not a solve.
    for bad in (float("nan"), float("inf"), float("-inf"), "2.0x", True):
        row = ev.run_task_eval(TASK, _chat([WIN_BODY], []),
                               lambda s, t, v=bad: {**PASS, "speedup": v})
        assert row["verdict"] == "fail" and row["solved"] is False, bad
        assert "non-finite" in row["reason"]


def test_a_parity_pass_below_the_speed_floor_retries_and_keeps_the_trace():
    verdicts = iter([{**PASS, "speedup": TASK.min_speedup / 2}, PASS])
    row = ev.run_task_eval(
        TASK, _chat([LOSE_BODY, WIN_BODY], []), lambda *_: next(verdicts),
        turns=2, include_trace=True,
    )
    assert row["solved"] and row["turns"] == 2
    first, second = row["trace"]["turns_detail"]
    assert first["verdict"] == "fail" and "speedup" in first["reason"]
    assert second["verdict"] == "pass"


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
    assert cells["both"]["task_ids"] == ["t1"]
    assert cells["a_only"]["task_ids"] == ["t2"]
    assert cells["b_only"]["task_ids"] == ["t3"]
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
    assert rep["table_2x2"]["a_only"]["n"] == 1
    assert rep["table_2x2"]["b_only"]["n"] == 0
    assert rep["labels"] == {"a": "a", "b": "b"}


def test_load_rows_rejects_corrupt_receipt_lines(tmp_path):
    """A receipt line that is not a JSON object (or not JSON at all) is a
    clean path:line failure, not an AttributeError/JSONDecodeError."""
    bad_object = tmp_path / "obj.jsonl"
    bad_object.write_text(json.dumps(_row("oa-pub-001", True)) + "\n" + "null\n")
    with pytest.raises(SystemExit, match="not a JSON object"):
        cmp.load_rows(bad_object)
    bad_json = tmp_path / "json.jsonl"
    bad_json.write_text('{"task_id": "oa-pub-001",\n')
    with pytest.raises(SystemExit, match="invalid JSON"):
        cmp.load_rows(bad_json)


def test_compare_never_scores_a_string_solved_as_a_solve():
    """``"solved": "false"`` (truthy) in a foreign receipt must not count as
    a solve in the 2x2 table or the cost split; the verdict decides."""
    rows = {"oa-pub-001": {"task_id": "oa-pub-001", "solved": "false", "verdict": "fail",
                           "prompt_tokens": 1, "completion_tokens": 1,
                           "reasoning_tokens": 0, "total_tokens": 2,
                           "gen_s": 0.1, "wall_s": 1.0}}
    assert cmp.cost_report(rows, "x")["n_solved"] == 0
    table = cmp.compare(rows, rows, "a", "b")["table_2x2"]
    assert table["neither"]["n"] == 1 and table["both"]["n"] == 0


def test_extract_candidate_source_survives_a_prose_def_forward_mention():
    """An unfenced reply whose prose restates the signature (the prompt does)
    used to slice from the mention and submit nothing; every occurrence is
    tried and the first parseable function wins."""
    body = ("Write def forward(a, w) as discussed.\n\n"
            "def forward(a, w):\n    return a @ w\n"
            "This is faster because of blocking.")
    assert ev.extract_candidate_source(body) == "def forward(a, w):\n    return a @ w"
    # the fenced path and the no-signature path are unchanged
    assert ev.extract_candidate_source("```python\ndef forward(x):\n    return x\n```\nnoise") \
        == "def forward(x):\n    return x"
    assert ev.extract_candidate_source("x = 1") == "x = 1"
    assert ev.extract_candidate_source("no code here, mentions def forward twice: def forward") == ""


def test_load_tasks_from_rows_flags_a_non_object_input_meta():
    """A hub row with a corrupt ``input_meta`` (parquet drift) is a named
    schema failure, not a TypeError from the normalizer."""
    row = dict(TASK.to_public_row())
    row["input_meta"] = 5
    with pytest.raises(ValueError, match="input_meta must be an object"):
        ev.load_tasks_from_rows([row])
    # a missing input_meta still loads
    plain = {k: v for k, v in TASK.to_public_row().items() if k != "input_meta"}
    assert len(ev.load_tasks_from_rows([plain])) == 1


def test_compare_same_file_stem_keeps_all_cells(tmp_path, capsys):
    """Two receipts named rows.jsonl in different dirs must not collapse
    the 2x2 table (labels are display values, not keys)."""
    da, db = tmp_path / "35b", tmp_path / "30b"
    da.mkdir()
    db.mkdir()
    pa, pb = da / "rows.jsonl", db / "rows.jsonl"
    pa.write_text("".join(json.dumps(_row(t, s)) + "\n"
                          for t, s in (("t1", True), ("t2", True),
                                       ("t3", False), ("t4", False))))
    pb.write_text("".join(json.dumps(_row(t, s)) + "\n"
                          for t, s in (("t1", True), ("t2", False),
                                       ("t3", True), ("t4", False))))
    assert cmp.main([str(pa), str(pb)]) == 0
    rep = json.loads(capsys.readouterr().out)
    cells = rep["table_2x2"]
    assert cells["both"]["task_ids"] == ["t1"]
    assert cells["a_only"]["task_ids"] == ["t2"]
    assert cells["b_only"]["task_ids"] == ["t3"]
    assert cells["neither"]["task_ids"] == ["t4"]
    assert rep["mcnemar"]["b_a_only"] == 1
    assert rep["mcnemar"]["c_b_only"] == 1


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


def test_harvest_unique_winner_requires_all_runs():
    """A task only one run attempted is not a unique win — trace files
    flush per task, so a stopped run leaves exactly this input."""
    rows = [
        _trace_row("oa-pub-040", "a", True),
        _trace_row("oa-pub-040", "b", False, body=LOSE_BODY, verdict="fail"),
        _trace_row("oa-pub-041", "a", True),  # run b stopped before this
    ]
    out, counts = hv.harvest(rows, run_names=["a", "b"])
    uw = [r for r in out if r["kind"] == "unique_winner"]
    assert [r["meta"]["task_id"] for r in uw] == ["oa-pub-040"]
    assert counts["unique_winner"] == 1
    # Without run_names (direct API) the attempted-set check is skipped.
    out2, counts2 = hv.harvest(rows)
    assert counts2["unique_winner"] == 2


def test_harvest_main_counts_skipped_no_trace(tmp_path, capsys):
    pa = tmp_path / "run_a.jsonl"   # plain --out receipt: no trace payload
    pb = tmp_path / "run_b.jsonl"
    out = tmp_path / "gen8.jsonl"
    pa.write_text(json.dumps({"task_id": "oa-pub-040", "solved": True}) + "\n")
    pb.write_text(json.dumps(_trace_row("oa-pub-040", "b", True)) + "\n")
    assert hv.main(["--traces", str(pa), str(pb),
                    "--names", "a", "b", "--out", str(out)]) == 0
    counts = json.loads(capsys.readouterr().out)
    assert counts["skipped_no_trace"] == 1


def test_contrast_pairs_on_first_prompt_only():
    """Multi-turn winner traces must not leak the winner's own failed
    tries and feedback into the shared contrast prompt."""
    win = _trace_row("oa-pub-040", "a", True)
    win["trace"]["prompt_messages"] = [
        {"role": "user", "content": "prompt for oa-pub-040"},
        {"role": "assistant", "content": "first bad try"},
        {"role": "user", "content": "feedback on the try"},
    ]
    lose = _trace_row("oa-pub-040", "b", False,
                      body=LOSE_BODY, verdict="fail")
    out, _ = hv.harvest([win, lose], run_names=["a", "b"])
    pair = [r for r in out if r["kind"] == "failure_contrast"][0]
    assert pair["messages"] == [
        {"role": "user", "content": "prompt for oa-pub-040"}]
    # unique_winner keeps the full winning trajectory.
    uw = [r for r in out if r["kind"] == "unique_winner"][0]
    assert len(uw["messages"]) == 4


# ---------------------------------------------------------------------------
# eval CLI: --trace-out parent dir + --max-tokens precedence
# ---------------------------------------------------------------------------

def _patch_eval_main(monkeypatch, seen):
    def fake_chat(endpoint, model, messages, max_tokens, api_key=""):
        seen.append(max_tokens)
        return WIN_BODY, _sample(), 0.01
    monkeypatch.setattr(ev, "load_public_tasks", lambda source: [TASK])
    monkeypatch.setattr(ev, "chat_with_usage", fake_chat)
    monkeypatch.setattr(v5, "verify_apple_pair",
                        lambda *a, **k: dict(PASS))


def test_eval_main_trace_out_nested_dir(tmp_path, monkeypatch):
    seen = []
    _patch_eval_main(monkeypatch, seen)
    out = tmp_path / "receipts" / "out.jsonl"
    trace = tmp_path / "deep" / "nested" / "trace.jsonl"
    assert ev.main(["--source", "export", "--endpoint", "http://e",
                    "--model", "m", "--out", str(out),
                    "--trace-out", str(trace),
                    "--tasks", "1", "--timing-iters", "0"]) == 0
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["trace"]["solved"] is True
    # Default run: cap applies (1024), printed and recorded.
    assert seen == [1024]
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert summary["max_tokens"] == 1024
    assert summary["completion_cap"] == 1024


def test_eval_main_refuses_trace_alias_before_charging_a_request(tmp_path, monkeypatch, capsys):
    import pytest

    seen = []
    _patch_eval_main(monkeypatch, seen)
    out = tmp_path / "eval.jsonl"
    out.write_text("previous rows\n")
    trace = tmp_path / "trace.jsonl"
    trace.symlink_to(out.name)
    with pytest.raises(SystemExit) as err:
        ev.main(["--source", "export", "--endpoint", "http://e", "--model", "m",
                 "--out", str(out), "--trace-out", str(trace)])
    assert err.value.code == 2
    assert "must be distinct" in capsys.readouterr().err
    assert not seen and out.read_text() == "previous rows\n"


def test_eval_failure_preserves_rows_trace_and_summary(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(ev, "load_public_tasks", lambda source: [TASK, TASK])
    out = tmp_path / "eval.jsonl"
    trace = tmp_path / "trace.jsonl"
    summary = out.with_suffix(".summary.json")
    old = {out: "last good rows\n", trace: "last good trace\n", summary: "last good summary\n"}
    for path, data in old.items():
        path.write_text(data)
    completed = iter([{"verdict": "pass", "solved": True, "total_tokens": 5, "wall_s": 0.1, "trace": {}}])

    def interrupted(*args, **kwargs):
        row = next(completed, None)
        if row is None:
            raise RuntimeError("endpoint lost mid-run")
        return row

    monkeypatch.setattr(ev, "run_task_eval", interrupted)
    with pytest.raises(RuntimeError, match="endpoint lost"):
        ev.main(["--source", "export", "--endpoint", "http://e", "--model", "m",
                 "--out", str(out), "--trace-out", str(trace)])
    assert {path: path.read_text() for path in old} == old
    assert set(tmp_path.iterdir()) == set(old)


def test_eval_trace_flush_failure_does_not_publish_any_new_artifact(tmp_path, monkeypatch):
    import pytest

    _patch_eval_main(monkeypatch, [])
    out = tmp_path / "eval.jsonl"
    trace = tmp_path / "trace.jsonl"
    summary = out.with_suffix(".summary.json")
    old = {out: "last good rows\n", trace: "last good trace\n", summary: "last good summary\n"}
    for path, data in old.items():
        path.write_text(data)

    import eval_artifacts as artifacts

    fsync = artifacts.os.fsync
    calls = []

    def fail_second_sync(fd):
        calls.append(fd)
        if len(calls) == 2:
            raise OSError("trace flush failed")
        fsync(fd)

    monkeypatch.setattr(artifacts.os, "fsync", fail_second_sync)
    with pytest.raises(OSError, match="trace flush failed"):
        ev.main(["--source", "export", "--endpoint", "http://e", "--model", "m",
                 "--out", str(out), "--trace-out", str(trace)])
    assert {path: path.read_text() for path in old} == old
    assert set(tmp_path.iterdir()) == set(old)
@pytest.mark.parametrize("alias_kind", ["receipt", "summary", "symlink", "hardlink"])
def test_eval_refuses_aliased_outputs_before_spending_tokens(tmp_path, monkeypatch, alias_kind):
    seen = []
    _patch_eval_main(monkeypatch, seen)
    out = tmp_path / "out.jsonl"
    out.write_text("keep receipt\n")
    trace = tmp_path / "trace.jsonl"
    if alias_kind == "receipt":
        trace = out
    elif alias_kind == "summary":
        trace = out.with_suffix(".summary.json")
        trace.write_text("keep summary\n")
    elif alias_kind == "symlink":
        trace.symlink_to(out)
    else:
        trace.hardlink_to(out)

    prior_trace = trace.read_text()
    with pytest.raises(SystemExit) as exc:
        ev.main(["--source", "export", "--endpoint", "http://e",
                 "--model", "m", "--out", str(out), "--trace-out", str(trace)])
    assert exc.value.code == 2
    assert seen == []
    assert out.read_text() == "keep receipt\n"
    assert trace.read_text() == prior_trace


def test_eval_main_explicit_max_tokens_wins(tmp_path, monkeypatch):
    seen = []
    _patch_eval_main(monkeypatch, seen)
    out = tmp_path / "out.jsonl"
    assert ev.main(["--source", "export", "--endpoint", "http://e",
                    "--model", "m", "--out", str(out),
                    "--max-tokens", "16384",
                    "--tasks", "1", "--timing-iters", "0"]) == 0
    assert seen == [16384]
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert summary["max_tokens"] == 16384
    assert summary["completion_cap"] == 0


def test_eval_main_completion_cap_zero_uncaps(tmp_path, monkeypatch):
    seen = []
    _patch_eval_main(monkeypatch, seen)
    out = tmp_path / "out.jsonl"
    assert ev.main(["--source", "export", "--endpoint", "http://e",
                    "--model", "m", "--out", str(out),
                    "--completion-cap", "0",
                    "--tasks", "1", "--timing-iters", "0"]) == 0
    assert seen == [8192]


def test_harvest_main_rejects_duplicate_basename_runs(tmp_path):
    """35b/trace.jsonl + 30b/trace.jsonl with no --names would alias both
    runs to 'trace' and fabricate a unique_winner; refuse instead."""
    da, db = tmp_path / "35b", tmp_path / "30b"
    da.mkdir()
    db.mkdir()
    pa, pb = da / "trace.jsonl", db / "trace.jsonl"
    pa.write_text(json.dumps(_trace_row("oa-pub-040", "a", True)) + "\n")
    pb.write_text(json.dumps(_trace_row("oa-pub-040", "b", False,
                                        body=LOSE_BODY, verdict="fail")) + "\n")
    with pytest.raises(SystemExit, match="run names must be unique"):
        hv.main(["--traces", str(pa), str(pb),
                 "--out", str(tmp_path / "gen8.jsonl")])


# ---------------------------------------------------------------------------
# eval CLI: numeric selection args must refuse silent mis-slicing
# ---------------------------------------------------------------------------

def _patch_eval_tasks(monkeypatch, seen, tasks):
    def fake_chat(endpoint, model, messages, max_tokens, api_key=""):
        seen.append(max_tokens)
        return WIN_BODY, _sample(), 0.01
    monkeypatch.setattr(ev, "load_public_tasks", lambda source: list(tasks))
    monkeypatch.setattr(ev, "chat_with_usage", fake_chat)
    monkeypatch.setattr(v5, "verify_apple_pair", lambda *a, **k: dict(PASS))


def test_eval_main_refuses_negative_selection_counts(tmp_path, monkeypatch, capsys):
    """``--tasks -1`` used to slice ``tasks[:-1]`` and quietly drop the last
    pinned task (only ``<= -93`` hit the empty guard); ``--turns 0`` ran one
    turn per task while the summary stamped ``turns: 0``; a negative
    ``--completion-cap`` silently disabled the runaway-spend cap."""
    import pytest
    for flag, value, message in [("--tasks", "-1", "--tasks must be nonnegative"),
                                 ("--turns", "0", "--turns must be at least 1"),
                                 ("--completion-cap", "-5",
                                  "--completion-cap must be nonnegative")]:
        seen = []
        _patch_eval_tasks(monkeypatch, seen, TASKS[:3])
        out = tmp_path / "out.jsonl"
        with pytest.raises(SystemExit) as exc:
            ev.main(["--source", "export", "--endpoint", "http://e",
                     "--model", "m", "--out", str(out),
                     flag, value, "--timing-iters", "0"])
        assert exc.value.code == 2, (flag, value)
        assert message in capsys.readouterr().err
        # refused before any endpoint spend, leaving no receipt or summary
        assert seen == [], (flag, value)
        assert not out.exists() and not out.with_suffix(".summary.json").exists()


def test_eval_main_tasks_cap_counts_from_the_head(tmp_path, monkeypatch):
    seen = []
    _patch_eval_tasks(monkeypatch, seen, TASKS[:3])
    out = tmp_path / "out.jsonl"
    assert ev.main(["--source", "export", "--endpoint", "http://e",
                    "--model", "m", "--out", str(out),
                    "--tasks", "2", "--timing-iters", "0"]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["task_id"] for r in rows] == [t.task_id for t in TASKS[:2]]
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert summary["turns"] == 1 and summary["completion_cap"] == 1024
