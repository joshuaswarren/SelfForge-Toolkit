"""Tests for scripts/gen5_dataset.py: FineEnvs records -> the Gen-5 training dataset.

The builder reads scripts/fineenvs.py output (tasks.jsonl, trajectories.jsonl) and writes the
prepare_corpus.py layout that gen5_train.sh takes. These tests build synthetic FineEnvs outputs so
every rule (held-out leakage, reward gate, task-grouped split, determinism) is exercised on its own.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import gen5_dataset as ds
import prepare_corpus as pc


def _task(name, split="train", family="multiharness", validated=True):
    return {"schema": "gen5-task/1", "task_id": f"{family}/{name}", "family": family, "split": split,
            "prompt": [{"role": "user", "content": f"solve {name}"}],
            "verifier": {"kind": "harbor"}, "validated": validated, "difficulty": None,
            "source": {"dataset": "FineEnvs/x", "revision": "r", "path": f"tasks/{name}"}}


def _msgs(name, answer="done"):
    return [{"role": "system", "content": "be brief"}, {"role": "user", "content": f"solve {name}"},
            {"role": "assistant", "content": answer}]


def _traj(name, harness="codex", reward=1.0, messages=None, family="multiharness"):
    return {"schema": "gen5-traj/1", "task_id": f"{family}/{name}", "family": family, "policy": "teacher",
            "harness": harness, "messages": messages if messages is not None else _msgs(name, f"a-{harness}"),
            "reward": reward, "selection": "success_only",
            "source": {"dataset": "FineEnvs/r", "revision": "r", "rollout_id": f"{name}-{harness}",
                       "policy_revision": "p"}}


def _write(tmp_path, tasks, trajs):
    src = tmp_path / "fe"
    src.mkdir()
    (src / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    (src / "trajectories.jsonl").write_text("".join(json.dumps(t) + "\n" for t in trajs))
    return src


def _corpus(n_tasks=6, harnesses=("codex", "claude-code")):
    names = [f"t{i}" for i in range(n_tasks)]
    return [_task(n) for n in names], [_traj(n, h) for n in names for h in harnesses]


def _build(tmp_path, tasks, trajs, **kw):
    return ds.build(_write(tmp_path, tasks, trajs), tmp_path / "out", **kw)


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _task_ids_in(path):
    return {m[1]["content"] for m in (r["messages"] for r in _rows(path))}


def test_heldout_trajectories_never_reach_any_output(tmp_path):
    tasks, trajs = _corpus()
    tasks.append(_task("secret", split="heldout"))
    trajs.append(_traj("secret", "codex", messages=_msgs("secret", "leaked")))
    rep = _build(tmp_path, tasks, trajs)
    out = tmp_path / "out"
    for f in ("train.jsonl", "mlx/train.jsonl", "mlx/valid.jsonl"):
        assert "leaked" not in (out / f).read_text()
    assert rep["sft"]["dropped"]["heldout"] == 1


def test_a_trajectory_for_an_unknown_task_is_dropped_not_trusted(tmp_path):
    tasks, trajs = _corpus()
    trajs.append(_traj("ghost", "codex", messages=_msgs("ghost", "unverifiable")))
    rep = _build(tmp_path, tasks, trajs)
    assert "unverifiable" not in (tmp_path / "out" / "train.jsonl").read_text()
    assert rep["sft"]["dropped"]["unknown_task"] == 1


def test_reward_gate_defaults_to_success_only_and_can_be_relaxed(tmp_path):
    tasks, trajs = _corpus()
    trajs.append(_traj("t0", "opencode", reward=0.5, messages=_msgs("t0", "half-right")))
    rep = _build(tmp_path, tasks, trajs)
    assert rep["sft"]["dropped"]["below_min_reward"] == 1
    assert "half-right" not in (tmp_path / "out" / "train.jsonl").read_text()
    rep2 = ds.build(tmp_path / "fe", tmp_path / "out2", min_reward=0.5)
    assert rep2["sft"]["dropped"]["below_min_reward"] == 0
    assert rep2["sft"]["kept"] == rep["sft"]["kept"] + 1


@pytest.mark.parametrize("bad", [
    [{"role": "user", "content": "q"}],                                              # one message
    [{"role": "user", "content": "q"}, {"role": "tool", "content": "x"}],           # no final assistant turn
    [{"role": "user", "content": "q"}, {"role": "assistant", "content": ""}],       # empty answer
    [{"role": "user", "content": "q"}, {"role": "robot", "content": "x"}],          # unknown role
    [{"role": "user", "content": "q"}, {"role": "assistant", "content": ["x"]}],    # non-string content
])
def test_malformed_episodes_are_dropped_and_counted(tmp_path, bad):
    tasks, trajs = _corpus()
    trajs.append(_traj("t0", "opencode", messages=bad))
    rep = _build(tmp_path, tasks, trajs)
    assert rep["sft"]["dropped"]["malformed"] == 1
    assert rep["sft"]["kept"] == len(_corpus()[1])


def test_identical_episodes_are_deduplicated(tmp_path):
    tasks, trajs = _corpus()
    trajs.append(_traj("t0", "codex"))  # same messages as the existing t0/codex rollout
    rep = _build(tmp_path, tasks, trajs)
    assert rep["sft"]["dropped"]["duplicate"] == 1


def test_split_is_grouped_by_task_so_no_task_spans_train_and_valid(tmp_path):
    tasks, trajs = _corpus(n_tasks=10, harnesses=("codex", "claude-code", "opencode", "mini-swe-agent"))
    rep = _build(tmp_path, tasks, trajs, valid_frac=0.2)
    out = tmp_path / "out"
    train = _task_ids_in(out / "mlx" / "train.jsonl")
    valid = _task_ids_in(out / "mlx" / "valid.jsonl")
    assert valid and train and not (train & valid)
    assert rep["split"]["valid_tasks"] == 2 and rep["split"]["train_tasks"] == 8
    assert rep["split"]["valid_rows"] + rep["split"]["train_rows"] == rep["sft"]["kept"]


def test_a_single_task_cannot_be_split_and_is_refused(tmp_path):
    tasks, trajs = _corpus(n_tasks=1)
    with pytest.raises(SystemExit, match="at least 2 tasks"):
        _build(tmp_path, tasks, trajs)


def test_output_is_the_layout_gen5_train_consumes(tmp_path):
    tasks, trajs = _corpus()
    rep = _build(tmp_path, tasks, trajs)
    out = tmp_path / "out"
    for f in ("train.jsonl", "mlx/train.jsonl", "mlx/valid.jsonl", "rl_prompts.jsonl", "report.json"):
        assert (out / f).is_file(), f
    assert (out / "train.jsonl").read_text() == (out / "mlx" / "train.jsonl").read_text()
    for row in _rows(out / "train.jsonl"):  # prepare_corpus's reader recovers every row unchanged
        assert pc.row_to_messages(row) == row["messages"]
    for rel, digest in rep["files"].items():
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == digest, rel


def test_rl_prompts_are_train_tasks_the_source_does_not_mark_invalid(tmp_path):
    tasks, trajs = _corpus()
    tasks += [_task("held", split="heldout"), _task("bad", validated=False), _task("unk", validated=None)]
    rep = _build(tmp_path, tasks, trajs)
    ids = {r["task_id"] for r in _rows(tmp_path / "out" / "rl_prompts.jsonl")}
    assert "multiharness/held" not in ids and "multiharness/bad" not in ids
    assert "multiharness/unk" in ids and "multiharness/t0" in ids
    assert rep["rl"]["prompts"] == len(ids)
    assert rep["rl"]["dropped"] == {"heldout": 1, "invalid": 1}


def test_rl_prompts_flag_zero_variance_groups_for_routing(tmp_path):
    tasks, trajs = _corpus(n_tasks=3, harnesses=("codex", "claude-code"))
    trajs.append(_traj("t0", "opencode", reward=0.0, messages=_msgs("t0", "wrong")))
    _build(tmp_path, tasks, trajs, min_reward=1.0)
    rl = {r["task_id"]: r for r in _rows(tmp_path / "out" / "rl_prompts.jsonl")}
    assert rl["multiharness/t0"]["rollouts"] == {"n": 3, "zero_variance": False}
    assert rl["multiharness/t1"]["rollouts"] == {"n": 2, "zero_variance": True}


def test_a_task_with_no_published_rollouts_still_gets_an_rl_prompt(tmp_path):
    tasks, trajs = _corpus()
    tasks.append(_task("fresh"))
    _build(tmp_path, tasks, trajs)
    rl = {r["task_id"]: r for r in _rows(tmp_path / "out" / "rl_prompts.jsonl")}
    assert rl["multiharness/fresh"]["rollouts"] == {"n": 0, "zero_variance": False}


def test_zero_variance_rule_matches_delight_group_advantages():
    torch = pytest.importorskip("torch")
    from delight import group_advantages
    for rewards in ([1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [0.0, 0.0], [0.3, 0.3000001], [1.0]):
        _, flat = group_advantages(torch.tensor([rewards]))
        assert ds.zero_variance(rewards) == bool(flat[0]), rewards


def test_report_records_the_rl_and_target_contract_without_overclaiming(tmp_path):
    tasks, trajs = _corpus()
    rep = _build(tmp_path, tasks, trajs)
    assert rep["target_base"] == ds.HERETIC_BASE
    assert rep["rl"]["delight"] == {"eta": 1.0, "logp_clip": None, "whiten": False, "filter_threshold": None}
    assert rep["rl"]["invariant_kernel"]["dataset_effect"] == "none"
    assert "scripts/invariant_kernel.py" in rep["rl"]["invariant_kernel"]["trainer_side"]
    assert rep["lengths"]["chars"]["max"] >= rep["lengths"]["chars"]["p50"] > 0
    assert set(rep["lengths"]["rows_within_chars"]) == {"4096", "8192", "16384"}


def test_two_builds_of_the_same_input_are_byte_identical(tmp_path):
    tasks, trajs = _corpus(n_tasks=8)
    src = _write(tmp_path, tasks, trajs)
    a = ds.build(src, tmp_path / "a")
    b = ds.build(src, tmp_path / "b")
    assert a["files"] == b["files"]


def _run_gen5_train(tmp_path, backend, corpus):
    """gen5_train.sh with a fake nvidia-smi and an argv-recording python3 / train_mac.sh: the real argument
    handling runs, nothing launches."""
    bin_dir, stub = tmp_path / "bin", tmp_path / "stub"
    bin_dir.mkdir()
    stub.mkdir()
    (bin_dir / "nvidia-smi").write_text("#!/bin/sh\necho 24000\n")
    for p in (bin_dir / "python3", stub / "train_mac.sh"):
        p.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$G5_REC"\n')
    for p in (bin_dir / "nvidia-smi", bin_dir / "python3", stub / "train_mac.sh"):
        p.chmod(0o755)
    runner = Path(__file__).parent.parent / "scripts" / "gen5_train.sh"
    shutil.copy(runner, stub / "gen5_train.sh")
    rec = tmp_path / f"rec-{backend}"
    env = {**os.environ, "G5_REC": str(rec), "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    r = subprocess.run(["bash", str(stub / "gen5_train.sh"), "--backend", backend, "--model", str(model),
                        "--corpus", str(corpus), "--out", str(tmp_path / "run")],
                       capture_output=True, text=True, env=env, check=False)
    return r, (rec.read_text().splitlines() if rec.exists() else [])


@pytest.mark.parametrize("backend, expect", [("cuda", "train.jsonl"), ("mlx", "mlx")])
def test_built_dataset_is_accepted_by_the_gen5_train_runner(tmp_path, backend, expect):
    tasks, trajs = _corpus()
    _build(tmp_path, tasks, trajs)
    r, rec = _run_gen5_train(tmp_path, backend, tmp_path / "out")
    assert r.returncode == 0, r.stderr
    assert str(tmp_path / "out" / expect) in rec, rec


def test_main_prints_the_report_and_exits_zero(tmp_path, capsys):
    tasks, trajs = _corpus()
    src = _write(tmp_path, tasks, trajs)
    assert ds.main(["--fineenvs", str(src), "--out", str(tmp_path / "o")]) == 0
    assert json.loads(capsys.readouterr().out)["schema"] == "gen5-dataset/1"
