"""Tests for the WB #303 harness co-learning dataset hook, trainer hook and snapshot ledger."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import fineenvs  # noqa: E402
import harness_colearn as hc  # noqa: E402
import sft_overfit_guard  # noqa: E402


def task(task_id="multiharness/task-1"):
    return {"schema": fineenvs.TASK_SCHEMA, "task_id": task_id, "family": "multiharness", "split": "train",
            "prompt": [{"role": "user", "content": f"fix {task_id}"}],
            "verifier": {"kind": "harbor"}, "validated": True, "difficulty": None,
            "source": {"dataset": "FineEnvs/SmolDataEnvs-harbor-train", "revision": "r", "path": "tasks/x"}}


def steps(prms, verified=None):
    return [{"i": i, "obs": f"obs-{i}", "action": f"act-{i}", "prm": p,
             "verified": (prms[i] > 0.5 if verified is None else verified[i])} for i, p in enumerate(prms)]


def rollout(task_id="multiharness/task-1", iteration=3, snapshot_id="s" * 16, prms=(0.1, 0.2, 0.8, 0.9),
            verified=None, policy="student-7b", teacher_snapshot_id=None, rid="ro-1"):
    return {"schema": hc.ROLLOUT_SCHEMA, "id": rid, "task_id": task_id, "policy": policy,
            "harness": "refining/1", "iteration": iteration, "snapshot_id": snapshot_id,
            "teacher_snapshot_id": teacher_snapshot_id, "steps": steps(list(prms), verified), "reward": 0.5,
            "source": {"dataset": "wb303", "revision": "r", "rollout_id": rid, "policy_revision": "p1"}}


def label(task_id="multiharness/task-1", start=0, verified=True, action="teacher fix"):
    return {"task_id": task_id, "window_start": start, "action": action, "verified": verified}


@pytest.fixture()
def store(tmp_path):
    return hc.SnapshotStore(tmp_path / "snapshots")


@pytest.fixture()
def state(tmp_path):
    d = tmp_path / "harness"
    (d / "skills").mkdir(parents=True)
    (d / "prompt.md").write_text("you are the harness")
    (d / "skills" / "nav.md").write_text("navigate")
    return d


# ---------------------------------------------------------------------------
# snapshot ledger
# ---------------------------------------------------------------------------

def test_snapshot_gets_an_id_and_a_parent_chain(store, state):
    first = store.snapshot(state, "harness", 1)
    (state / "prompt.md").write_text("you are the harness, refined")
    second = store.snapshot(state, "harness", 2)
    assert first.id != second.id and second.parent == first.id
    assert store.head() == second.id
    assert [s.id for s in store.chain(second.id)] == [first.id, second.id]


def test_snapshot_is_content_addressed(tmp_path, store, state):
    a = store.snapshot(state, "harness", 1)
    again = store.snapshot(state, "harness", 1)  # nothing changed in between
    assert a.id == again.id and store.head() == a.id
    assert len(store.rows()) == 1  # the ledger gains no duplicate row
    (state / "prompt.md").write_text("changed")
    changed = store.snapshot(state, "harness", 2)
    assert changed.id != a.id and changed.parent == a.id


def test_snapshot_refuses_symlinks_and_empty_dirs(tmp_path, store, state):
    link = tmp_path / "link"
    link.mkdir()
    (link / "escape").symlink_to("/etc/hostname")
    with pytest.raises(hc.Refused, match="symlink"):
        store.snapshot(link, "harness", 1)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(hc.Refused, match="nothing to snapshot"):
        store.snapshot(empty, "harness", 1)
    with pytest.raises(hc.Refused, match="kind"):
        store.snapshot(state, "vehicle", 1)


def test_rollback_restores_an_ancestor(tmp_path, store, state):
    first = store.snapshot(state, "harness", 1)
    (state / "prompt.md").write_text("regressed prompt")
    (state / "skills" / "nav.md").write_text("regressed")
    second = store.snapshot(state, "harness", 2)
    into = tmp_path / "restore"
    restored = store.rollback(first.id, into)
    assert restored.id == first.id
    assert (into / "prompt.md").read_text() == "you are the harness"
    assert (into / "skills" / "nav.md").read_text() == "navigate"
    with pytest.raises(hc.Refused, match="not empty"):
        store.rollback(second.id, into)  # the same directory is not empty any more
    other = tmp_path / "other"
    assert store.rollback(second.id, other).id == second.id  # restoring the head is a plain checkout
    assert (other / "prompt.md").read_text() == "regressed prompt"
    with pytest.raises(hc.Refused, match="not in"):
        store.rollback("f" * 16, tmp_path / "yet-another")
    # by construction every ledger entry is an ancestor of the head, so the ancestry
    # refusal is only reachable through a tampered ledger: the broken-chain test covers it


def test_rollback_refuses_a_broken_chain(tmp_path, store, state):
    good = store.snapshot(state, "harness", 1)
    ledger = store.ledger_path
    rows = ledger.read_text().splitlines()
    broken = json.loads(rows[-1])
    broken["parent"] = "0" * 16
    ledger.write_text("\n".join(rows[:-1] + [json.dumps(broken)]) + "\n")
    with pytest.raises(hc.Refused, match="not in"):
        store.chain(good.id)


# ---------------------------------------------------------------------------
# windows and the soft weight
# ---------------------------------------------------------------------------

def test_windows_are_sliding_and_scored():
    wins = hc.windows(rollout(prms=(0.1, 0.5, 0.9)), 2)
    # a short tail window is still a window: the policy's last try gets scored too
    assert [w.reward for w in wins] == [pytest.approx(0.3), pytest.approx(0.7), pytest.approx(0.9)]
    assert wins[0].stop - wins[0].start == 2 and wins[-1].start == 2 and wins[-1].stop == 3


def test_a_step_without_a_prm_score_is_refused():
    bad = rollout()
    bad["steps"][1]["prm"] = None
    with pytest.raises(hc.Refused, match="PRM score"):
        hc.windows(bad, 2)
    empty = rollout()
    empty["steps"] = []
    with pytest.raises(hc.Refused, match="no steps"):
        hc.windows(empty, 2)


def test_soft_weight_rises_as_the_window_gets_worse():
    assert hc._soft_weight(0.1, 0.5, 0.2) == pytest.approx(0.8)
    assert hc._soft_weight(0.6, 0.5, 0.2) == pytest.approx(0.2)  # clamped to w_min
    assert hc._soft_weight(0.3, 0.0, 0.2) == pytest.approx(0.7)  # an all-zero iteration weights at the floor


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def _fixtures(tmp_path, store, prms=(0.1, 0.2, 0.8, 0.9), verified=(True, True, True, True),
              labels=(label(start=0),), teacher_snapshot=True):
    post = tmp_path / "harness"
    (post / "skills").mkdir(parents=True)
    (post / "prompt.md").write_text("harness v3")
    snap = store.snapshot(post, "harness", 3)
    teacher_post = tmp_path / "teacher"
    teacher_post.mkdir()
    (teacher_post / "teacher.md").write_text("teacher notes")
    teacher = store.snapshot(teacher_post, "model", 3) if teacher_snapshot else None
    r = rollout(snapshot_id=snap.id, prms=prms, verified=verified,
                teacher_snapshot_id=teacher.id if teacher else None)
    return [r], list(labels), [task()], snap, teacher


def test_build_distills_a_verified_low_window(tmp_path, store):
    rollouts, labels, tasks, snap, teacher = _fixtures(tmp_path, store)
    result = hc.build(rollouts, labels, tasks, store, window_size=2, iteration=3)
    # windows of [0.15, 0.5, 0.85, 0.9]: median 0.675, the first window is the low one
    assert result["report"]["median_window_reward"] == pytest.approx(0.675)
    (row,) = result["sft"]
    assert row["task_id"] == "multiharness/task-1" and row["replay"] is False
    assert row["weight"] == pytest.approx(0.7778, abs=1e-3)  # 1 - 0.15/0.675
    assert row["messages"][2]["content"] == "teacher fix"
    assert row["messages"][1]["role"] == "user"
    assert row["provenance"]["snapshots"] == {"policy": snap.id, "teacher": teacher.id}
    assert sft_overfit_guard.is_replay(row) is False
    assert 0 < row["weight"] < 1
    # the verified steps become one RLVR replay prompt for the task, gen5 shapes intact
    (prompt,) = result["rlvr"]
    assert prompt["replay"] is True and prompt["schema"] == fineenvs.TASK_SCHEMA
    fineenvs.check_task(prompt)  # the gen5 checker must accept it
    assert sft_overfit_guard.is_replay(prompt) is True
    (group,) = prompt["rollouts"]
    assert group["rewards"] == [1.0, 1.0, 1.0, 1.0]
    assert len(group["messages"]) == 8 and group["messages"][0]["content"] == "obs-0"
    assert group["provenance"]["snapshots"] == {"policy": snap.id}
    assert result["report"]["sft_dropped"] == {"unlabeled": 3, "not_low": 0, "teacher_unverified": 0,
                                               "no_task": 0}


def test_build_drops_labels_on_windows_that_are_not_low(tmp_path, store):
    rollouts, labels, tasks, *_ = _fixtures(tmp_path, store, labels=(label(start=2),))
    result = hc.build(rollouts, labels, tasks, store, window_size=2)
    assert result["sft"] == [] and result["report"]["sft_dropped"]["not_low"] == 1
    assert len(result["rlvr"]) == 1  # the verified steps still feed RLVR


def test_build_drops_an_unverified_teacher_action(tmp_path, store):
    rollouts, labels, tasks, *_ = _fixtures(tmp_path, store, labels=(label(start=0, verified=False),))
    result = hc.build(rollouts, labels, tasks, store, window_size=2)
    assert result["sft"] == [] and result["report"]["sft_dropped"]["teacher_unverified"] == 1


def test_build_drops_labels_without_a_task(tmp_path, store):
    rollouts, labels, tasks, snap, teacher = _fixtures(tmp_path, store, labels=(label(start=0),))
    stranger_snap = teacher.id if teacher else None
    stranger = rollout("multiharness/task-2", snapshot_id=stranger_snap, rid="ro-2")
    result = hc.build([*rollouts, stranger], [label(start=0), label("multiharness/task-2", start=0)],
                      tasks, store, window_size=2)
    assert result["report"]["sft_dropped"]["no_task"] == 1
    assert result["report"]["sft_dropped"]["unlabeled"] == 6  # three unlabeled windows per rollout
    assert [r["task_id"] for r in result["sft"]] == ["multiharness/task-1"]


def test_build_requires_the_snapshot_in_the_ledger(tmp_path, store):
    rollouts, labels, tasks, *_ = _fixtures(tmp_path, store)
    broken = [dict(r, snapshot_id="d" * 16) for r in rollouts]
    with pytest.raises(hc.Refused, match="not in"):
        hc.build(broken, labels, tasks, store, window_size=2)


def test_build_survives_a_missing_teacher_snapshot(tmp_path, store):
    rollouts, labels, tasks, snap, _ = _fixtures(tmp_path, store, teacher_snapshot=False)
    result = hc.build(rollouts, labels, tasks, store, window_size=2)
    assert result["sft"][0]["provenance"]["snapshots"]["teacher"] is None


def test_build_refuses_an_empty_result_and_bad_shapes(tmp_path, store):
    rollouts, labels, tasks, *_ = _fixtures(tmp_path, store)
    (tmp_path / "other-state").mkdir()
    (tmp_path / "other-state" / "x").write_text("other")
    stranger = store.snapshot(tmp_path / "other-state", "env", 2)
    other = rollout(snapshot_id=stranger.id, rid="ro-2")
    with pytest.raises(hc.Refused, match="GRPO groups would mix"):
        hc.build([rollouts[0], other], labels, tasks, store, window_size=2)
    with pytest.raises(hc.Refused, match="produced no rows"):
        hc.build([], [], tasks, store, window_size=2)
    with pytest.raises(hc.Refused, match="two teacher labels"):
        hc.build(rollouts, [label(start=0), label(start=0)], tasks, store, window_size=2)
    with pytest.raises(hc.Refused, match="wb303-rollout"):
        hc.build([{**rollouts[0], "schema": "x"}], labels, tasks, store, window_size=2)
    bad_task = {**tasks[0], "prompt": [{"role": "user", "content": "   "}]}
    with pytest.raises(hc.Refused, match="empty instruction"):
        hc.build(rollouts, labels, [bad_task], store, window_size=2)
    with pytest.raises(hc.Refused, match="window_size"):
        hc.build(rollouts, labels, tasks, store, window_size=0)
    with pytest.raises(hc.Refused, match="w_min"):
        hc.build(rollouts, labels, tasks, store, window_size=2, w_min=1.0)


def test_build_gives_up_on_sft_when_every_window_ties_at_zero(tmp_path, store):
    rollouts, labels, tasks, *_ = _fixtures(tmp_path, store, prms=(0.0, 0.0, 0.0, 0.0),
                                            verified=(True, True, True, True))
    result = hc.build(rollouts, labels, tasks, store, window_size=2)
    # a zero PRM window ties the median, so no window is "low": nothing to rank, no SFT weight.
    assert result["report"]["median_window_reward"] == 0 and result["sft"] == []
    assert result["report"]["sft_dropped"]["not_low"] == 1
    assert len(result["rlvr"]) == 1  # the verifier still marks every step, so RLVR is unaffected


def test_build_weights_a_window_below_the_median(tmp_path, store):
    rollouts, labels, tasks, *_ = _fixtures(tmp_path, store, prms=(0.5, 0.5, 0.19, 0.19),
                                            labels=(label(start=2),))
    result = hc.build(rollouts, labels, tasks, store, window_size=2)
    (row,) = result["sft"]
    # windows are [0.5, 0.345, 0.19, 0.19]; median 0.2675; 1 - 0.19/0.2675
    assert row["weight"] == pytest.approx(0.2897, abs=5e-4)
    assert hc._soft_weight(0.24, 0.2675, 0.2) == 0.2  # the clamp the formula reaches near the median


def test_build_weights_two_windows_differently(tmp_path, store):
    rollouts, labels, tasks, *_ = _fixtures(tmp_path, store, prms=(0.05, 0.15, 0.8, 0.95),
                                            labels=(label(start=0), label(start=1)))
    result = hc.build(rollouts, labels, tasks, store, window_size=2)
    weights = sorted({r["weight"] for r in result["sft"]})
    assert len(weights) >= 2 and all(0 < w < 1 for w in weights)
    assert result["report"]["w_range"] == [weights[0], weights[-1]]
    assert [r["provenance"]["window"] for r in result["sft"]] == [[0, 2], [1, 3]]


# ---------------------------------------------------------------------------
# trainer hook and CLI
# ---------------------------------------------------------------------------

def test_hook_snapshots_and_writes_batches(tmp_path, store, state):
    (state / "prompt.md").write_text("harness v3")
    hook = hc.ColearnHook(store, tmp_path / "batches")
    rollouts, labels, tasks = [rollout()], [label(start=0)], [task()]
    receipt = hook.after_iteration(iteration=3, policy_rollouts=rollouts, labels=labels, tasks=tasks,
                                   harness_dir=state, window_size=2)
    assert receipt["snapshots"]["harness"] == store.head()
    batch = Path(receipt["batch_dir"])
    assert json.loads((batch / "receipt.json").read_text())["iteration"] == 3
    sft = [json.loads(line) for line in (batch / "sft.jsonl").read_text().splitlines()]
    assert sft and sft[0]["provenance"]["snapshots"]["policy"] == store.head()
    assert [json.loads(line) for line in (batch / "rlvr.jsonl").read_text().splitlines()]
    with pytest.raises(hc.Refused, match="exists already"):
        hook.after_iteration(iteration=3, policy_rollouts=rollouts, labels=labels, tasks=tasks,
                             harness_dir=state, window_size=2)


def test_hook_rollback_restores_the_iteration_state(tmp_path, store, state):
    hook = hc.ColearnHook(store, tmp_path / "batches")
    (state / "prompt.md").write_text("harness v3")
    store.snapshot(state, "harness", 3)
    (state / "prompt.md").write_text("harness v4, drifted")
    store.snapshot(state, "harness", 4)
    into = tmp_path / "restore"
    restored = hook.rollback_to(3, into)
    assert restored.iteration == 3
    assert (into / "prompt.md").read_text() == "harness v3"
    with pytest.raises(hc.Refused, match="no harness snapshot"):
        hook.rollback_to(9, into)


def test_cli_snapshot_rollback_and_build(tmp_path):
    d = tmp_path
    state = d / "state"
    state.mkdir()
    (state / "f.txt").write_text("x")
    snaps = d / "snapshots"
    assert hc.main(["snapshot", "--dir", str(state), "--snapshots", str(snaps), "--kind", "harness",
                    "--iteration", "1"]) == 0
    rows = [json.loads(line) for line in (snaps / "ledger.jsonl").read_text().splitlines()]
    assert rows[0]["kind"] == "harness"
    (state / "f.txt").write_text("drifted")
    assert hc.main(["snapshot", "--dir", str(state), "--snapshots", str(snaps), "--kind", "harness",
                    "--iteration", "2"]) == 0
    restore = d / "restore"
    assert hc.main(["rollback", "--snapshots", str(snaps), "--to", rows[0]["id"], "--into", str(restore)]) == 0
    assert (restore / "f.txt").read_text() == "x"

    store = hc.SnapshotStore(snaps)
    post = d / "post"
    post.mkdir()
    (post / "prompt.md").write_text("harness")
    rollouts = [rollout(snapshot_id=store.snapshot(post, "harness", 3).id)]
    labels_path, tasks_path, rollouts_path = d / "l.jsonl", d / "t.jsonl", d / "r.jsonl"
    for path, rows in ((labels_path, [label(start=0)]), (tasks_path, [task()]), (rollouts_path, rollouts)):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert hc.main(["build", "--rollouts", str(rollouts_path), "--labels", str(labels_path),
                    "--tasks", str(tasks_path), "--snapshots", str(snaps), "--sft-out", str(d / "sft.jsonl"),
                    "--rlvr-out", str(d / "rlvr.jsonl"), "--window-size", "2", "--iteration", "3"]) == 0
    sft = [json.loads(line) for line in (d / "sft.jsonl").read_text().splitlines()]
    assert sft and 0 < sft[0]["weight"] < 1
    rlvr = [json.loads(line) for line in (d / "rlvr.jsonl").read_text().splitlines()]
    assert rlvr[0]["replay"] is True
    assert hc.main(["build", "--rollouts", str(rollouts_path), "--labels", str(d / "none.jsonl"),
                    "--tasks", str(tasks_path), "--snapshots", str(snaps), "--sft-out", str(d / "s2.jsonl"),
                    "--rlvr-out", str(d / "r2.jsonl")]) == hc.REFUSE
    assert "refused" not in (d / "sft.jsonl").read_text()
