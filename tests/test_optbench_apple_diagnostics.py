"""OptBench-Apple diagnostics: failure clusters, Hodoscope export, contamination
exclusions and family-bootstrap CIs, driven through the eval/compare/CLI entry
points. No torch, no network.

Run: python3 -m pytest tests/test_optbench_apple_diagnostics.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import optbench_apple as v5  # noqa: E402
import optbench_apple_compare as cmp  # noqa: E402
import optbench_apple_diagnostics as diag  # noqa: E402
import optbench_apple_eval as ev  # noqa: E402
import token_accounting as ta  # noqa: E402


def _row(task_id, family, solved, reason="ok", tier="t"):
    return {"task_id": task_id, "family": family, "tier": tier,
            "solved": solved, "verdict": "pass" if solved else "fail",
            "reason": reason}


def _audit(path, verdicts):
    path.write_text(json.dumps({
        "schema": "checkpoint-contamination-audit/1",
        "documents": {t: {"verdict": v} for t, v in verdicts.items()},
    }))
    return path


# Reason strings as verify_apple_pair / run_task_eval write them.
@pytest.mark.parametrize(("reason", "signature"), [
    ("compile error: invalid syntax (<candidate>, line 1)", "compile_error"),
    ("verify error: RuntimeError: MPS backend out of memory", "verify_crash:RuntimeError"),
    ("normal: runtime error: TypeError: shape (1,) != (2,)", "runtime_error:TypeError"),
    ("timing runtime error: ValueError: boom", "runtime_error:ValueError"),
    ("normal: non-tensor output", "non_tensor"),
    ("normal: shape (2, 3) != (3, 2)", "shape_mismatch"),
    ("normal: dtype torch.float16 != torch.float32", "dtype_mismatch"),
    ("normal: non-finite output", "non_finite"),
    ("normal: exact non-float mismatch", "numeric_mismatch"),
    ("normal: max_abs_err=1.000e+00 > tol=1.000e-05", "numeric_mismatch"),
    ("speedup 0.800x < required 1.2x", "below_speedup_floor"),
    ("no_turn", "other"),
    (None, "other"),
])
def test_failure_signature(reason, signature):
    clusters = diag.failure_clusters([_row("oa-pub-001", "f", False, reason)])
    assert [c["signature"] for c in clusters] == [signature]


def test_clusters_are_ranked_and_independent_of_row_order():
    rows = [
        _row("oa-pub-003", "b", False, "normal: non-finite output"),
        _row("oa-pub-002", "a", False, "speedup 0.5x < required 1.2x"),
        _row("oa-pub-001", "a", False, "speedup 0.9x < required 1.2x"),
        _row("oa-pub-004", "b", True),
    ]
    got = diag.failure_clusters(rows)
    assert got == diag.failure_clusters(rows[::-1])
    assert got[0] == {
        "signature": "below_speedup_floor", "n": 2, "share_of_failures": 0.6667,
        "task_ids": ["oa-pub-001", "oa-pub-002"], "families": {"a": 2},
        "example_reason": "speedup 0.9x < required 1.2x",
    }
    assert got[1]["signature"] == "non_finite"


def test_solve_rate_ci_resamples_whole_families():
    # Two families, one all-solved and one all-failed: resampling families
    # must reach 0 and 1; resampling tasks almost never would.
    rows = [_row(f"oa-pub-{i:03d}", "good" if i < 20 else "bad", i < 20)
            for i in range(40)]
    got = diag.solve_rate(rows)
    assert got["pass_rate"] == 0.5
    assert got["ci95"] == [0.0, 1.0]
    assert got["n_families"] == 2
    assert got == diag.solve_rate(rows[::-1])


def test_audit_excludes_every_document_that_is_not_clean(tmp_path):
    rows = [_row("oa-pub-001", "a", True), _row("oa-pub-002", "b", True),
            _row("oa-pub-003", "c", False, "no_turn")]
    audit = diag.load_audit(_audit(tmp_path / "r.json", {
        "oa-pub-001": "overlap_only", "oa-pub-002": "unscreened",
        "oa-pub-003": "clean"}))
    got = diag.diagnose(rows, audit)
    assert got["solve_rate"]["pass_rate"] == 0.6667
    assert got["clean"]["excluded"] == {"oa-pub-001": "overlap_only",
                                        "oa-pub-002": "unscreened"}
    assert got["clean"]["solve_rate"]["n_tasks"] == 1
    assert got["clean"]["solve_rate"]["pass_rate"] == 0.0


def test_audit_must_cover_every_scored_task(tmp_path):
    audit = diag.load_audit(_audit(tmp_path / "r.json", {"oa-pub-001": "clean"}))
    with pytest.raises(ValueError, match="oa-pub-002"):
        diag.diagnose([_row("oa-pub-002", "a", True)], audit)


def test_corrupt_solved_values_do_not_score_as_solved():
    """A foreign receipt with ``"solved": "false"`` (truthy) must land in the
    failure clusters and the CI denominator as a failure, not a pass."""
    row = _row("oa-pub-001", "f", False, "runtime boom")
    row["solved"] = "false"
    assert diag.failure_clusters([row])[0]["n"] == 1
    got = diag.solve_rate([row])
    assert got["pass_rate"] == 0.0 and got["ci95"] == [0.0, 0.0]
    # a genuine bool still scores
    assert diag.solve_rate([_row("oa-pub-002", "f", True)])["pass_rate"] == 1.0


def test_trajectory_refuses_a_corrupt_trace():
    """A trace file with a wrong-shaped prompt/turn payload is a named
    ValueError (the CLI prints it), never a KeyError or a silent export."""
    base = {"task_id": "oa-pub-001", "solved": True}
    with pytest.raises(ValueError, match="prompt_messages"):
        diag._trajectory({**base, "trace": {"prompt_messages": {"role": "user"},
                                            "turns_detail": []}})
    with pytest.raises(ValueError, match="turns_detail"):
        diag._trajectory({**base, "trace": {"prompt_messages": [],
                                            "turns_detail": {"turn": 1}}})
    with pytest.raises(ValueError, match="response"):
        diag._trajectory({**base, "trace": {"prompt_messages": [],
                                            "turns_detail": [{"turn": 1}]}})


@pytest.mark.parametrize("payload", [
    {"schema": "something-else", "documents": {}},
    {"schema": "checkpoint-contamination-audit/1"},
    {"schema": "checkpoint-contamination-audit/1",
     "documents": {"oa-pub-001": {"verdict": "fine"}}},
])
def test_bad_audit_report_is_refused(tmp_path, payload):
    path = tmp_path / "r.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="audit"):
        diag.load_audit(path)


def _chat(messages, max_tokens):
    return ("def forward(x):\n    return x\n",
            ta.TokenSample(prompt_tokens=1, completion_tokens=1,
                           reasoning_tokens=0, total_tokens=2, estimated=False),
            0.0)


def _fake_verify(src, task):
    return {"verdict": "fail", "reason": "normal: non-finite output"}


def _run_eval(tmp_path, monkeypatch, *extra):
    tasks = v5.load_tasks_apple()[:2]
    export = tmp_path / "public_benchmark.jsonl"
    export.write_text("".join(json.dumps(t.to_public_row()) + "\n" for t in tasks))
    monkeypatch.setattr(ev, "chat_with_usage",
                        lambda e, m, msgs, mt, api_key="": _chat(msgs, mt))
    monkeypatch.setattr(ev.v5, "verify_apple_pair",
                        lambda src, task, **kw: _fake_verify(src, task))
    out = tmp_path / "receipt.jsonl"
    rc = ev.main(["--source", str(export), "--endpoint", "http://x/v1",
                  "--model", "m", "--out", str(out), *extra])
    return rc, tasks, out


def test_eval_summary_carries_diagnostics(tmp_path, monkeypatch):
    ids = [t.task_id for t in v5.load_tasks_apple()[:2]]
    audit = _audit(tmp_path / "audit.json", {ids[0]: "loss_only", ids[1]: "clean"})
    rc, _, out = _run_eval(tmp_path, monkeypatch, "--audit", str(audit))
    assert rc == 0
    got = json.loads(out.with_suffix(".summary.json").read_text())["diagnostics"]
    assert got["failure_clusters"][0]["signature"] == "non_finite"
    assert got["failure_clusters"][0]["task_ids"] == ids
    assert got["solve_rate"]["n_tasks"] == 2
    assert got["clean"]["excluded"] == {ids[0]: "loss_only"}


def test_eval_refuses_an_incomplete_audit_before_calling_the_model(tmp_path, monkeypatch):
    audit = _audit(tmp_path / "audit.json", {})
    with pytest.raises(SystemExit) as exc:
        _run_eval(tmp_path, monkeypatch, "--audit", str(audit))
    assert exc.value.code == 2
    assert not (tmp_path / "receipt.jsonl").exists()


def test_compare_scores_both_runs_on_the_same_clean_tasks(tmp_path, capsys):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("".join(json.dumps(_row(t, "f", True)) + "\n"
                         for t in ("oa-pub-001", "oa-pub-002")))
    b.write_text("".join(json.dumps(_row(t, "f", False, "no_turn")) + "\n"
                         for t in ("oa-pub-001", "oa-pub-002")))
    audit = _audit(tmp_path / "audit.json",
                   {"oa-pub-001": "clean", "oa-pub-002": "loss_and_overlap"})
    assert cmp.main([str(a), str(b), "--audit", str(audit)]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["table_2x2"]["a_only"]["task_ids"] == ["oa-pub-001"]
    assert got["cost_a"]["n_tasks"] == got["cost_b"]["n_tasks"] == 1
    assert got["audit_excluded"] == {"oa-pub-002": "loss_and_overlap"}


def test_hodoscope_export_writes_the_full_conversation(tmp_path):
    bodies = iter([f"def forward(x):\n    return {n}\n" for n in (1, 2, 3)])
    task = v5.load_tasks_apple()[0]
    row = ev.run_task_eval(
        task, lambda m, mt: (next(bodies), _chat(m, mt)[1], 0.0),
        _fake_verify, turns=3, include_trace=True)
    trace = tmp_path / "trace.jsonl"
    trace.write_text(json.dumps(row) + "\n")
    out = tmp_path / "runs" / "hodo"
    args = ["hodoscope-export", str(trace), "--out-dir", str(out)]

    assert diag.main(args) == 0
    first = (out / f"{task.task_id}.json").read_text()
    assert diag.main(args) == 0  # idempotent
    assert (out / f"{task.task_id}.json").read_text() == first

    got = json.loads(first)
    assert got["id"] == task.task_id
    assert [m["role"] for m in got["messages"]] == [
        "user", "assistant", "user", "assistant", "user", "assistant"]
    assert "return 3" in got["messages"][-1]["content"]
    assert got["metadata"]["score"] == 0.0
    assert got["metadata"]["cluster"] == "non_finite"
    assert got["metadata"]["family"] == task.family


@pytest.mark.parametrize("task_id", ["../escape", "a/b", "", ".hidden"])
def test_hodoscope_export_refuses_unsafe_task_ids(tmp_path, task_id):
    row = _row(task_id, "f", True)
    row["trace"] = {"prompt_messages": [], "turns_detail": []}
    with pytest.raises(ValueError, match="task_id"):
        diag.export_hodoscope([row], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_hodoscope_export_refuses_stale_or_traceless_input(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "old-run.json").write_text("{}")
    row = _row("oa-pub-001", "f", True)
    row["trace"] = {"prompt_messages": [], "turns_detail": []}
    with pytest.raises(ValueError, match="old-run"):
        diag.export_hodoscope([row], out)
    with pytest.raises(ValueError, match="trace"):
        diag.export_hodoscope([_row("oa-pub-001", "f", True)], tmp_path / "other")


def test_report_cli_diagnoses_an_existing_receipt(tmp_path, capsys):
    receipt = tmp_path / "r.jsonl"
    receipt.write_text(json.dumps(_row("oa-pub-001", "f", False, "no_turn")) + "\n")
    assert diag.main(["report", str(receipt)]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["failure_clusters"][0]["signature"] == "other"


def test_signatures_match_the_real_verifier():
    pytest.importorskip("torch")
    task = v5.load_tasks_apple()[0]
    for source, signature in (
        ("def forward(:", "compile_error"),
        (task.ref_impl.replace("def forward(", "def forward(*a):\n    raise KeyError('x')\ndef _unused("),
         "runtime_error:KeyError"),
        ("def forward(*a):\n    return None\n", "non_tensor"),
        ("def forward(x, *a):\n    return x.new_zeros(1, 1, 1, 1, 1)\n", "shape_mismatch"),
    ):
        got = v5.verify_apple_pair(source, task, device="cpu", timing_iters=0, min_speedup=0.0)
        assert diag.failure_signature(got["reason"]) == signature, got["reason"]


def test_equal_sized_clusters_follow_the_larger_one_in_name_order():
    reasons = ["compile error: x", "speedup 0.5x < required 1.2x",
               "normal: non-finite output", "normal: non-finite output"]
    got = diag.failure_clusters(
        [_row(f"oa-pub-{i:03d}", "f", False, r) for i, r in enumerate(reasons)])
    assert [c["signature"] for c in got] == [
        "non_finite", "below_speedup_floor", "compile_error"]


def test_solve_rate_ci_is_the_central_95_percent():
    # 20 one-task families, half solved: the central 95% of Binomial(20, .5) is
    # about 6..14 solved. Pinned to the seeded draws, well inside their extremes.
    rows = [_row(f"oa-pub-{i:03d}", f"f{i:02d}", i < 10) for i in range(20)]
    assert diag.solve_rate(rows)["ci95"] == [0.25, 0.7]


@pytest.mark.parametrize("argv", [[], ["hodoscope-export", "trace.jsonl"]])
def test_cli_requires_a_command_and_an_out_dir(argv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # a readable trace, so only the missing flag can fail
    (tmp_path / "trace.jsonl").write_text("")
    with pytest.raises(SystemExit) as exc:
        diag.main(argv)
    assert exc.value.code == 2
