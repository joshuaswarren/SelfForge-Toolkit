"""OptBench-v5 Gen-8 eval wiring: loading, accounting, trace harvest (#15595, #15615)."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import negative_kernel_traces as nkt  # noqa: E402
import optbench_v5 as v5  # noqa: E402
import optbench_v5_eval as ev  # noqa: E402
import optbench_v5_hf as hf_export  # noqa: E402
import token_accounting as ta  # noqa: E402


CANON = v5.load_tasks_v5()
PASS_VERDICT = {"verdict": "pass", "speedup": 2.0, "max_abs_err": 1e-6,
                "cand_median_s": 0.01, "ref_median_s": 0.02}
FAIL_VERDICT = {"verdict": "fail", "reason": "uniform: max_abs_err=1.2e-1 > tol=1e-3"}


def _sample(p=10, c=20, r=0, est=False):
    return ta.TokenSample(prompt_tokens=p, completion_tokens=c,
                          reasoning_tokens=r, total_tokens=p + c + r,
                          estimated=est)


def _chat(script):
    """Fake chat_fn replaying (text, sample, gen_s) tuples in order."""
    it = iter(script)
    return lambda messages, max_tokens: next(it)


# ------------------------------------------------------------- task loading

def test_task_from_public_row_round_trip():
    task = CANON[7]
    back = ev.task_from_public_row(task.to_public_row())
    assert back == task


def test_task_from_public_row_parquet_input_meta_json():
    row = CANON[3].to_public_row()
    row["input_meta"] = json.dumps(row["input_meta"])
    back = ev.task_from_public_row(row)
    assert back.input_meta == CANON[3].input_meta


def test_load_tasks_from_full_export_jsonl(tmp_path):
    export = tmp_path / "public_benchmark.jsonl"
    export.write_text("".join(json.dumps(t.to_public_row()) + "\n" for t in CANON))
    tasks = ev.load_public_tasks(export)
    assert tasks == CANON


def test_load_tasks_from_export_directory(tmp_path):
    (tmp_path / "public_benchmark.jsonl").write_text(
        "".join(json.dumps(t.to_public_row()) + "\n" for t in CANON[:5]))
    tasks = ev.load_public_tasks(tmp_path)
    assert [t.task_id for t in tasks] == [t.task_id for t in CANON[:5]]


def test_load_tasks_from_hf_export_dir_layout(tmp_path):
    """export_hf_dataset writes data/public_benchmark.jsonl + data/*.parquet."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "public_benchmark.jsonl").write_text(
        "".join(json.dumps(t.to_public_row()) + "\n" for t in CANON[:4]))
    tasks = ev.load_public_tasks(tmp_path)
    assert [t.task_id for t in tasks] == [t.task_id for t in CANON[:4]]


def test_load_tasks_from_parquet_style_rows(tmp_path):
    """Parquet rows carry input_meta as a JSON string — must validate + load."""
    rows = []
    for t in CANON[:4]:
        r = t.to_public_row()
        r["input_meta"] = json.dumps(r["input_meta"])
        rows.append(r)
    export = tmp_path / "r.jsonl"
    export.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tasks = ev.load_public_tasks(export)
    assert tasks == list(CANON[:4])


def test_load_tasks_from_real_parquet_shard(tmp_path):
    pytest.importorskip("pyarrow")
    hf_export._write_parquet(CANON[:4], tmp_path / "test-00000-of-00001.parquet")
    tasks = ev.load_public_tasks(tmp_path / "test-00000-of-00001.parquet")
    assert tasks == list(CANON[:4])


def test_load_tasks_rejects_drifted_row(tmp_path):
    rows = [t.to_public_row() for t in CANON[:3]]
    rows[1]["spec"] = "tampered spec"
    export = tmp_path / "r.jsonl"
    export.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="differ from the pinned manifest"):
        ev.load_public_tasks(export)


def test_load_tasks_rejects_unknown_task_id(tmp_path):
    row = CANON[0].to_public_row()
    row["task_id"] = "v5-pub-999"
    export = tmp_path / "r.jsonl"
    export.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="task_id"):
        ev.load_public_tasks(export)


def test_load_tasks_rejects_schema_invalid_row(tmp_path):
    row = CANON[0].to_public_row()
    row["tolerance"] = -1.0
    export = tmp_path / "r.jsonl"
    export.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="tolerance"):
        ev.load_public_tasks(export)


def test_load_tasks_hf_via_datasets(monkeypatch):
    rows = [t.to_public_row() for t in CANON[:4]]
    calls = []

    def fake_load_dataset(repo, split):
        calls.append((repo, split))
        return rows

    monkeypatch.setitem(sys.modules, "datasets",
                        types.SimpleNamespace(load_dataset=fake_load_dataset))
    tasks = ev.load_public_tasks("hf")
    assert calls == [(ev.DATASET_ID, ev.HF_SPLIT)]
    assert [t.task_id for t in tasks] == [t.task_id for t in CANON[:4]]


def test_load_tasks_hf_missing_datasets(monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(RuntimeError, match="datasets"):
        ev.load_public_tasks("hf")


# ----------------------------------------------------------- per-task eval

def test_run_task_eval_pass_accounting():
    chat = _chat([("```python\ndef forward(x):\n    return x\n```",
                   _sample(100, 40), 2.5)])
    row = ev.run_task_eval(CANON[0], chat, lambda s, t: dict(PASS_VERDICT))
    assert row["solved"] is True and row["verdict"] == "pass"
    assert row["total_tokens"] == 140 and row["turns"] == 1
    assert row["gen_s"] == 2.5 and row["wall_s"] >= 0
    assert row["dataset"] == ev.DATASET_ID and row["license"] == "Apache-2.0"
    assert row["speedup"] == 2.0
    assert hf_export.validate_result_row(row) == []


def test_run_task_eval_retry_accumulates_tokens_and_feedback():
    seen = []

    def chat_fn(messages, max_tokens):
        seen.append([m["role"] for m in messages])
        return ("wrong", _sample(50, 30), 1.0)

    verdicts = [dict(FAIL_VERDICT), dict(PASS_VERDICT)]

    def verify(s, t):
        return verdicts.pop(0)

    row = ev.run_task_eval(CANON[1], chat_fn, verify, turns=3)
    assert row["solved"] is True and row["turns"] == 2
    assert row["total_tokens"] == 160 and row["gen_s"] == 2.0
    # retry turn saw user->assistant->user feedback carrying the failure reason
    assert seen[1] == ["user", "assistant", "user"]
    assert "verdict=fail" in ev.feedback_msg_v5(FAIL_VERDICT)
    assert hf_export.validate_result_row(row) == []


def test_run_task_eval_exhausts_turns_on_fail():
    chat = _chat([("bad", _sample(10, 10), 0.5)] * 2)
    row = ev.run_task_eval(CANON[2], chat, lambda s, t: dict(FAIL_VERDICT),
                           turns=2)
    assert row["solved"] is False and row["verdict"] == "fail"
    assert row["turns"] == 2 and row["total_tokens"] == 40
    assert row["reason"].startswith("uniform:")
    assert hf_export.validate_result_row(row) == []


def test_run_task_eval_speedup_below_min_fails_not_solved():
    verdict = dict(PASS_VERDICT)
    verdict["speedup"] = 1.1            # below MIN_SPEEDUP_V5 = 1.5
    chat = _chat([("src", _sample(), 0.1)])
    row = ev.run_task_eval(CANON[0], chat, lambda s, t: verdict)
    # parity pass under the floor downgrades to fail so solved/verdict agree
    assert row["verdict"] == "fail" and row["solved"] is False
    assert "speedup" in row["reason"]
    assert hf_export.validate_result_row(row) == []


def test_run_task_eval_nonfinite_speedup_fails_not_solved():
    # nan/inf slip the `< min_speedup` recheck (nan < x is False) and a
    # non-number raised TypeError — a pass with an unmeasurable speedup is
    # a fail, not a solve.
    for bad in (float("nan"), float("inf"), float("-inf"), "2.0x", True):
        verdict = dict(PASS_VERDICT)
        verdict["speedup"] = bad
        chat = _chat([("src", _sample(), 0.1)])
        row = ev.run_task_eval(CANON[0], chat, lambda s, t: verdict)
        assert row["verdict"] == "fail" and row["solved"] is False, bad
        assert "non-finite" in row["reason"]


def test_a_parity_pass_below_the_speed_floor_uses_the_remaining_turn():
    verdicts = iter([{**PASS_VERDICT, "speedup": CANON[0].min_speedup / 2}, PASS_VERDICT])
    chat = _chat([("a", _sample(), 0.1), ("b", _sample(), 0.1)])
    row = ev.run_task_eval(CANON[0], chat, lambda *_: next(verdicts), turns=2)
    assert row["solved"] and row["turns"] == 2


def test_below_min_receipt_harvests_without_conflict(tmp_path):
    verdict = dict(PASS_VERDICT)
    verdict["speedup"] = 1.1
    chat = _chat([("src", _sample(), 0.1)])
    row = ev.run_task_eval(CANON[0], chat, lambda s, t: verdict)
    recs = list(nkt.load_traces(_receipt(tmp_path, [row]),
                                ev.DATASET_ID, "Apache-2.0"))
    assert len(recs) == 1 and recs[0]["outcome"] == "failed"


def test_extract_candidate_source_fenced_and_bare():
    ref = CANON[0].ref_impl
    assert "def forward" in ev.extract_candidate_source(
        f"here you go\n```python\n{ref}\n```\ndone")
    bare = ev.extract_candidate_source("def forward(x):\n    return x\n")
    assert bare.startswith("def forward")
    assert ev.extract_candidate_source("no code at all") == ""


def test_summary_carries_total_tokens_to_solve_and_wall():
    chat = _chat([("a", _sample(10, 10), 1.0), ("b", _sample(20, 40), 2.0)])
    verify = iter([dict(PASS_VERDICT), dict(FAIL_VERDICT)])
    rows = [
        ev.run_task_eval(CANON[0], chat, lambda s, t: next(verify)),
        ev.run_task_eval(CANON[1], chat, lambda s, t: next(verify)),
    ]
    summary = v5.summarize_v5_run(rows)
    tts = summary["total_tokens_to_solve"]
    assert tts["tasks"] == 2 and tts["solved"] == 1
    assert tts["total_tokens"] == 80 and tts["solved_total_tokens"] == 20
    assert tts["total_wall_s"] >= 0 and tts["median_wall_s_solved"] is not None
    assert summary["by_tier"][CANON[0].tier]["passed"] == 1


# ---------------------------------------------------------- trace harvest

def _receipt(tmp_path, rows):
    p = tmp_path / "receipt.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def _eval_row(task, solved, verdict):
    row = {"dataset": ev.DATASET_ID, "license": "Apache-2.0",
           "task_id": task.task_id, "tier": task.tier,
           "family": task.family, "variant": task.variant,
           "verdict": verdict, "solved": solved,
           "gen_s": 1.0, "wall_s": 3.5, "turns": 1,
           "prompt_tokens": 10, "completion_tokens": 20,
           "reasoning_tokens": 0, "total_tokens": 30,
           "tokens_estimated": False}
    if not solved:
        row["reason"] = "uniform: max_abs_err=9e-1 > tol=1e-3"
    return row


def test_negative_kernel_traces_harvests_eval_failures(tmp_path):
    rows = [
        _eval_row(CANON[0], True, "pass"),
        _eval_row(CANON[1], False, "fail"),
        _eval_row(CANON[2], False, "fail"),
    ]
    recs = list(nkt.load_traces(_receipt(tmp_path, rows),
                                ev.DATASET_ID, "Apache-2.0"))
    assert len(recs) == 2
    rec = recs[0]
    assert rec["schema"] == "negative-kernel-trace/1"
    assert rec["source"] == ev.DATASET_ID and rec["license"] == "Apache-2.0"
    assert rec["identity"]["task_id"] == CANON[1].task_id
    assert rec["identity"]["family"] == CANON[1].family
    assert rec["outcome"] == "failed"
    # Gen-8 cost accounting survives the harvest
    assert rec["evidence"]["wall_s"] == 3.5
    assert rec["evidence"]["total_tokens"] == 30
    assert "max_abs_err" in rec["evidence"]["reason"]


def test_negative_kernel_traces_rejects_conflicting_receipt(tmp_path):
    bad = _eval_row(CANON[0], True, "fail")
    with pytest.raises(ValueError, match="conflicting"):
        list(nkt.load_traces(_receipt(tmp_path, [bad]),
                             ev.DATASET_ID, "Apache-2.0"))


def test_negative_kernel_traces_skips_positive_and_skip_rows(tmp_path):
    rows = [_eval_row(CANON[0], True, "pass"),
            _eval_row(CANON[1], False, "skip")]
    rows[1].pop("solved")
    recs = list(nkt.load_traces(_receipt(tmp_path, rows),
                                ev.DATASET_ID, "Apache-2.0"))
    assert recs == []


def test_negative_kernel_traces_rejects_wrong_license(tmp_path):
    with pytest.raises(ValueError, match="license"):
        list(nkt.load_traces(_receipt(tmp_path, [_eval_row(CANON[0], False, "fail")]),
                             ev.DATASET_ID, "MIT"))
