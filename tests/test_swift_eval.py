import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import swift_eval as gate


TASKS = [dict(task_id=k, prompt=f"solve {k}", split="heldout",
              verifier={"kind": "harbor", "answer": k}) for k in ("42", "7")]


def logs():
    return [dict(arm=arm, seed=seed, model=f"weights-{arm}", protocol="xhigh-v1",
                 task_id=t["task_id"], prompt=t["prompt"], response=t["task_id"],
                 thinking_ids=[1, 2] * (4 if arm == "base" else 2), finish_reason="stop")
            for seed in range(5) for t in TASKS for arm in ("base", "candidate")]


def test_replays_each_seed_and_counts_raw_ids_not_claimed_totals():
    rows = logs()
    rows[1].update(thinking_tokens=1000, passed=False)
    result = gate.evaluate(TASKS, reversed(rows))
    assert result["verdict"] == "PASS"
    assert [s["seed"] for s in result["per_seed"]] == list(range(5))
    assert result["candidate"]["accuracy"] == result["base"]["accuracy"] == 1
    assert result["base"]["mean_thinking_tokens"] == 8
    assert result["candidate"]["median_thinking_tokens"] == 4
    assert result["paired_correct"] == 10


@pytest.mark.parametrize("change", [
    {"seed": False}, {"seed": 5}, {"arm": "other"}, {"protocol": "low"},
    {"prompt": "different"}, {"task_id": "unknown"}, {"model": "swapped"},
    {"response": " "}, {"thinking_ids": [True]}, {"thinking_ids": [-1]},
    {"thinking_ids": None}, {"finish_reason": "length"}, {"error": "timeout"},
    {"truncated": True}, {"thinking_ids": []},
])
def test_malformed_mismatched_or_truncated_rows_cannot_pass(change):
    rows = logs()
    rows[0].update(change)
    with pytest.raises(ValueError):
        gate.evaluate(TASKS, rows)


def test_gate_requires_the_whole_heldout_matrix():
    rows = logs()
    for bad in ([], [None], rows[:-1], rows[:-4], rows + rows[:1], [r for r in rows if r["task_id"] == "7"]):
        with pytest.raises(ValueError):
            gate.evaluate(TASKS, bad)
    with pytest.raises(ValueError):
        gate.evaluate(TASKS, [dict(r, model="same") for r in rows])
    with pytest.raises(ValueError):
        gate.evaluate(TASKS, rows, verify=lambda *_: "true")
    with pytest.raises(ValueError):
        gate.evaluate([dict(t, verifier={}) for t in TASKS], rows)
    for bad_tasks in ([], TASKS * 2, [dict(t, split="train") for t in TASKS]):
        with pytest.raises(ValueError):
            gate.evaluate(bad_tasks, rows)


def test_one_regressing_seed_cannot_hide_behind_a_gain_on_another():
    rows = logs()
    rows[1].update(response="not 42", passed=True)
    rows[4].update(response="wrong")
    result = gate.evaluate(TASKS, rows)
    assert result["candidate"]["accuracy"] == result["base"]["accuracy"] == .9
    assert result["verdict"] == "FAIL"
    assert result["regressed_seeds"] == [0]


def test_short_failures_or_one_outlier_do_not_count_as_savings():
    rows = logs()
    for row in rows:
        if row["task_id"] == "7":
            row["response"] = "wrong"
        else:
            row["thinking_ids"] = [3] * 8
    assert gate.evaluate(TASKS, rows)["verdict"] == "FAIL"
    rows[1]["thinking_ids"] = [3]
    assert gate.evaluate(TASKS, rows)["verdict"] == "FAIL"  # unchanged median
    assert gate.evaluate(TASKS, logs(), verify=lambda *_: False)["verdict"] == "FAIL"


def test_cli_binds_raw_files_and_rejects_summaries(tmp_path, capsys):
    tasks, raw = tmp_path / "tasks.jsonl", tmp_path / "raw.jsonl"
    for path, data in [(tasks, TASKS), (raw, logs())]:
        path.write_text("".join(json.dumps(row) + "\n" for row in data))
    args = ["--tasks", str(tasks), "--raw", str(raw)]
    assert gate.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["raw_sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert report["tasks_sha256"] == hashlib.sha256(tasks.read_bytes()).hexdigest()
    unchanged = [dict(row, thinking_ids=[0] * 8) for row in logs()]
    raw.write_text("".join(json.dumps(r) + "\n" for r in unchanged))
    assert gate.main(args) == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "FAIL"
    raw.write_text(json.dumps(report))
    assert gate.main(args) != 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "FAIL"


def test_collect_runs_both_checkpoints_at_every_seed_and_preserves_failures(tmp_path):
    raw = tmp_path / "raw.jsonl"
    calls = []

    def generate(model, prompt, seed):
        calls.append((model, prompt, seed))
        return {"thinking_ids": [0] * (8 if model == "A" else 4),
                "response": "wrong" if seed == 3 and prompt == "solve 7" else prompt.split()[1],
                "finish_reason": "stop"}

    gate.collect(TASKS, generate, raw, base="A", candidate="B", protocol="xhigh-v1")
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    assert len(rows) == len(set(calls)) == 20
    assert sum(r["response"] == "wrong" for r in rows) == 2
    assert gate.evaluate(TASKS, rows)["verdict"] == "PASS"
    with pytest.raises(FileExistsError):
        gate.collect(TASKS, generate, raw, base="A", candidate="B", protocol="xhigh-v1")
