"""Tests for scripts/fineenvs.py: FineEnvs -> Gen-5 task/trajectory records.

Runs offline on tests/fixtures/fineenvs, which is laid out like the
Hugging Face snapshots the CLI downloads.
"""
import json
import shutil
import sys
from pathlib import Path

import pytest
import torch

# No .resolve(): mutation runners symlink the tree, and resolving would
# import the unmutated original.
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import fineenvs as fe
from delight import group_advantages

FIX = Path(__file__).resolve().parent / "fixtures" / "fineenvs"


def _tasks(name):
    return {t["task_id"]: t for t in fe.load_tasks(f"FineEnvs/{name}", FIX / name)}


def _instruction(name, task_dir):
    return (FIX / name / "tasks" / task_dir / "instruction.md").read_text()


# ---------------- task records ----------------

def test_multiharness_tasks_take_split_from_dataset_and_verified_list():
    train = _tasks("SmolDataEnvs-harbor-train")
    held = _tasks("SmolDataEnvs-harbor-test")
    t = train["multiharness/0000_324_324276_qa_3"]
    assert t["split"] == "train" and t["validated"] is None
    assert t["verifier"] == {"kind": "harbor", "reward_mode": "flexible",
                             "answer": "Web Development"}
    assert held["multiharness/0000_324_324293_qa_2"]["split"] == "heldout"
    assert held["multiharness/0000_324_324293_qa_2"]["validated"] is True
    assert held["multiharness/0000_340_340599_qa_1"]["validated"] is False


def test_prompt_is_exactly_the_instruction_and_never_the_answer():
    t = _tasks("SmolDataEnvs-harbor-train")["multiharness/0000_324_324276_qa_3"]
    assert t["prompt"] == [{"role": "user", "content": _instruction(
        "SmolDataEnvs-harbor-train", "0000_324_324276_qa_3")}]
    assert "Web Development" not in t["prompt"][0]["content"]


def test_lean_task_is_validated_by_its_oracle_and_graded_by_comparator():
    t = _tasks("openai-math")["lean/abhyankar-sathaye"]
    assert t["family"] == "lean" and t["split"] == "train"
    assert t["validated"] is True
    assert t["verifier"] == {"kind": "harbor", "grader": "lean-comparator"}
    assert "Lean 4" in t["prompt"][0]["content"]


def test_repo2rlenv_validation_is_kept_or_marked_unknown():
    pr = _tasks("repo2rlenv-pr-runtime")["pr_runtime/encode__httpx-3367"]
    assert pr["validated"] is True and pr["difficulty"] == "medium"
    assert pr["verifier"]["reward_kinds"] == ["test_execution", "diff_similarity"]
    eq = _tasks("repo2rlenv-equivalence-tests")[
        "equivalence_tests/Suor__funcy-eqv-1697f88e"]
    assert eq["validated"] is None and eq["difficulty"] is None


def test_repo2rlenv_failed_oracle_is_not_validated(tmp_path):
    root = tmp_path / "repo2rlenv-pr-runtime"
    shutil.copytree(FIX / "repo2rlenv-pr-runtime", root)
    m = json.loads((root / "manifest.json").read_text())
    m["tasks"][0]["validation"]["resolved"] = False
    (root / "manifest.json").write_text(json.dumps(m))
    [t] = fe.load_tasks("FineEnvs/repo2rlenv-pr-runtime", root)
    assert t["validated"] is False


def test_every_task_names_its_pinned_source():
    t = _tasks("openai-math")["lean/abhyankar-sathaye"]
    assert t["source"] == {"dataset": "FineEnvs/openai-math",
                           "revision": fe.SOURCES["FineEnvs/openai-math"][2],
                           "path": "tasks/abhyankar-sathaye"}


def test_empty_instruction_is_rejected(tmp_path):
    root = tmp_path / "openai-math"
    shutil.copytree(FIX / "openai-math", root)
    (root / "tasks" / "abhyankar-sathaye" / "instruction.md").write_text("  \n")
    with pytest.raises(ValueError, match="empty instruction"):
        fe.load_tasks("FineEnvs/openai-math", root)


# ---------------- trajectory records ----------------

def _trajs():
    return fe.load_trajectories(FIX / "qwen38-27b-harbor-rollouts")


def test_trajectory_keeps_the_last_request_as_the_whole_episode():
    by_id = {t["source"]["rollout_id"]: t for t in _trajs()}
    cc = by_id["fx-cc-1"]
    assert cc["messages"][-1] == {"role": "assistant", "content": "Web Development"}
    assert [m["role"] for m in cc["messages"]] == [
        "system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert cc["task_id"] == "multiharness/0000_324_324276_qa_3"
    assert cc["harness"] == "claude-code" and cc["policy"] == "Qwen/Qwen3.8-27B"
    assert cc["reward"] == 1.0 and cc["selection"] == "success_only"


def test_trajectories_join_to_task_records():
    tasks = _tasks("SmolDataEnvs-harbor-train") | _tasks("SmolDataEnvs-harbor-test")
    assert {t["task_id"] for t in _trajs()} <= set(tasks)


def test_heldout_rollouts_never_reach_training():
    tasks = list(_tasks("SmolDataEnvs-harbor-test").values())
    kept, dropped = fe.drop_heldout(_trajs(), tasks)
    assert dropped == 1
    assert "fx-cc-heldout" not in {t["source"]["rollout_id"] for t in kept}


def test_success_only_rollouts_give_flat_grpo_groups():
    groups = {}
    for t in _trajs():
        groups.setdefault(t["task_id"], []).append(t["reward"])
    rewards = torch.tensor([groups["multiharness/0000_324_324276_qa_3"]])
    adv, flat = group_advantages(rewards)
    assert bool(flat.all()) and float(adv.abs().sum()) == 0.0


def test_failed_rollout_with_zero_reward_loads():
    import pyarrow.parquet as pq
    row = pq.read_table(FIX / "qwen38-27b-harbor-rollouts" / "data" / "codex"
                        / "train-00000.parquet").to_pylist()[0]
    row["correctness"] = 0.0
    assert fe.traj_record(row, "rev")["reward"] == 0.0


@pytest.mark.parametrize("mutate, msg", [
    (lambda r: r.update(correctness=1.5), "reward must be"),
    (lambda r: r.update(correctness=float("nan")), "reward must be"),
    (lambda r: r.update(conversations_json=json.dumps(
        [{"messages": [{"role": "user", "content": "q"},
                       {"role": "tool", "content": "x"}]}])), "assistant turn"),
    (lambda r: r.update(conversations_json=json.dumps(
        [{"messages": [{"role": "assistant", "content": "a"}]}])), "no user"),
])
def test_bad_rollouts_are_rejected(mutate, msg):
    import pyarrow.parquet as pq
    row = pq.read_table(FIX / "qwen38-27b-harbor-rollouts" / "data" / "codex"
                        / "train-00000.parquet").to_pylist()[0]
    mutate(row)
    with pytest.raises(ValueError, match=msg):
        fe.traj_record(row, "rev")


# ---------------- CLI ----------------

def test_cli_writes_records_and_report_offline(tmp_path):
    out = tmp_path / "out"
    assert fe.main(["--root", str(FIX), "--out", str(out), "--offline"]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["tasks"] == {
        "multiharness/train": {"n": 1, "validated": 0, "unknown": 1},
        "multiharness/heldout": {"n": 2, "validated": 1, "unknown": 0},
        "pr_runtime/train": {"n": 1, "validated": 1, "unknown": 0},
        "equivalence_tests/train": {"n": 1, "validated": 0, "unknown": 1},
        "lean/train": {"n": 1, "validated": 1, "unknown": 0},
    }
    assert report["trajectories"] == 2
    assert report["trajectories_dropped_heldout"] == 1
    assert report["sources"][fe.ROLLOUTS] == fe.ROLLOUTS_REVISION
    tasks = [json.loads(x) for x in (out / "tasks.jsonl").read_text().splitlines()]
    trajs = [json.loads(x) for x in (out / "trajectories.jsonl").read_text().splitlines()]
    assert {t["schema"] for t in tasks} == {fe.TASK_SCHEMA}
    assert {t["schema"] for t in trajs} == {fe.TRAJ_SCHEMA}
    import hashlib
    assert report["files"]["tasks.jsonl"] == hashlib.sha256(
        (out / "tasks.jsonl").read_bytes()).hexdigest()


def test_cli_tasks_only_into_nested_dir_twice(tmp_path):
    out = tmp_path / "a" / "b"
    for _ in range(2):
        assert fe.main(["--root", str(FIX), "--out", str(out), "--offline",
                        "--no-rollouts"]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["trajectories"] == 0
    assert report["trajectories_dropped_heldout"] == 0
    assert fe.ROLLOUTS not in report["sources"]
    assert (out / "trajectories.jsonl").read_text() == ""


@pytest.mark.parametrize("drop", ["--root", "--out"])
def test_cli_requires_root_and_out(tmp_path, drop):
    args = {"--root": str(FIX), "--out": str(tmp_path / "o")}
    del args[drop]
    with pytest.raises(SystemExit):
        fe.main([x for kv in args.items() for x in kv] + ["--offline"])


def test_cli_offline_refuses_to_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="--offline"):
        fe.main(["--root", str(tmp_path), "--out", str(tmp_path / "o"), "--offline"])
