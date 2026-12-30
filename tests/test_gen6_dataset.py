"""Tests for scripts/gen6_dataset.py: FineEnvs records + replay pool -> the
Gen-6 Stage-1 SFT corpus.

The contract under test: >=30% replay mix tagged for sft_overfit_guard
(Gen-5's 0%-replay forgetting cannot recur), reasoning_effort tags in the
Matilda Quokka 1 convention on every row, the build self-gating with the
same check the launch runs. Synthetic FineEnvs outputs, same shapes as
tests/test_gen5_dataset.py.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import gen6_dataset as ds
import sft_overfit_guard as guard


def _task(name, split="train", family="multiharness", validated=True):
    return {"schema": "gen5-task/1", "task_id": f"{family}/{name}", "family": family,
            "split": split, "prompt": [{"role": "user", "content": f"solve {name}"}],
            "verifier": {"kind": "harbor"}, "validated": validated, "difficulty": None,
            "source": {"dataset": "FineEnvs/x", "revision": "r", "path": f"tasks/{name}"}}


def _msgs(name, answer="done"):
    return [{"role": "system", "content": "be brief"},
            {"role": "user", "content": f"solve {name}"},
            {"role": "assistant", "content": answer}]


def _traj(name, harness="codex", reward=1.0, messages=None, family="multiharness"):
    return {"schema": "gen5-traj/1", "task_id": f"{family}/{name}", "family": family,
            "policy": "teacher", "harness": harness,
            "messages": messages if messages is not None else _msgs(name, f"a-{harness}"),
            "reward": reward, "selection": "success_only",
            "source": {"dataset": "FineEnvs/r", "revision": "r",
                       "rollout_id": f"{name}-{harness}", "policy_revision": "p"}}


def _replay_row(i):
    return {"messages": [{"role": "user", "content": f"general question {i}"},
                         {"role": "assistant", "content": f"general answer {i}"}]}


def _write(tmp_path, tasks, trajs, n_replay=0):
    src = tmp_path / "fe"
    src.mkdir()
    (src / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    (src / "trajectories.jsonl").write_text("".join(json.dumps(t) + "\n" for t in trajs))
    pool = None
    if n_replay:
        pool = tmp_path / "replay.jsonl"
        pool.write_text("".join(json.dumps(_replay_row(i)) + "\n" for i in range(n_replay)))
    return src, pool


def _corpus(n_tasks=6, harnesses=("codex", "claude-code")):
    names = [f"t{i}" for i in range(n_tasks)]
    return [_task(n) for n in names], [_traj(n, h) for n in names for h in harnesses]


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


# --- replay mix ----------------------------------------------------------

def test_replay_floor_met_and_marked(tmp_path):
    tasks, trajs = _corpus()
    src, pool = _write(tmp_path, tasks, trajs, n_replay=8)
    rep = ds.build(src, tmp_path / "out", replay=pool)
    train = _rows(tmp_path / "out" / "train.jsonl")
    replay_rows = [r for r in train if r["replay"] is True]
    assert rep["replay_frac"] >= 0.30
    assert len(replay_rows) == rep["replay"]["kept"] >= 5
    assert all(guard.is_replay(r) for r in replay_rows)
    assert not any(guard.is_replay(r) for r in train if r["replay"] is False)


def test_replay_count_covers_rl_prompts_denominator(tmp_path):
    """The guard scans every top-level *.jsonl — rl_prompts.jsonl counts in the
    denominator, so the pool must be sized against train + prompts, not train alone."""
    tasks, trajs = _corpus()
    src, pool = _write(tmp_path, tasks, trajs, n_replay=30)
    rep = ds.build(src, tmp_path / "out", replay=pool)
    verdict = guard.check_corpus(tmp_path / "out", 0.30, 0.05, strict=True)
    assert verdict["ok"] is True
    assert rep["guard"]["ok"] is True and rep["ok"] is True


def test_underfloor_pool_refuses_44(tmp_path):
    tasks, trajs = _corpus()
    src, pool = _write(tmp_path, tasks, trajs, n_replay=2)
    with pytest.raises(SystemExit) as e:
        ds.build(src, tmp_path / "out", replay=pool)
    assert "replay pool too small" in str(e.value)


def test_no_pool_with_default_floor_refuses(tmp_path):
    tasks, trajs = _corpus()
    src, _ = _write(tmp_path, tasks, trajs)
    with pytest.raises(SystemExit):
        ds.build(src, tmp_path / "out")


def test_replay_pool_rows_are_validated_and_deduped(tmp_path):
    tasks, trajs = _corpus()
    src, _ = _write(tmp_path, tasks, trajs)
    pool = tmp_path / "replay.jsonl"
    pool.write_text(json.dumps({"messages": [{"role": "user", "content": "q"}]}) + "\n" +  # malformed
                    "\n" + "not json\n" +                                                  # torn
                    "".join(json.dumps(_replay_row(0)) + "\n" for _ in range(3)) +         # dups
                    "".join(json.dumps(_replay_row(i)) + "\n" for i in range(1, 12)))
    rows, notes = ds.replay_pool(pool, False)
    assert len(rows) == 12  # 1 deduped trio + 11 distinct
    assert notes["dropped"]["malformed"] == 2 and notes["dropped"]["duplicate"] == 2


# --- reasoning_effort ----------------------------------------------------

def test_every_row_tagged_and_steered(tmp_path):
    tasks, trajs = _corpus()
    src, pool = _write(tmp_path, tasks, trajs, n_replay=10)
    ds.build(src, tmp_path / "out", replay=pool)
    train = _rows(tmp_path / "out" / "train.jsonl")
    fresh = [r for r in train if r["replay"] is False]
    assert all(r["reasoning_effort"] == "xhigh" for r in fresh)
    assert all(r["reasoning_effort"] == "medium" for r in train if r["replay"])
    # xhigh rows carry the Quokka steering text merged into the system block
    r = fresh[0]
    assert r["messages"][0]["role"] == "system"
    assert r["messages"][0]["content"].startswith(ds.EFFORT_INSTRUCTIONS["xhigh"])
    assert "be brief" in r["messages"][0]["content"]  # merged, not replaced
    # medium replay rows get no steering text (the Quokka convention)
    rep_row = next(r for r in train if r["replay"])
    assert rep_row["messages"][0]["role"] == "user"


def test_row_without_system_gets_one_inserted(tmp_path):
    tagged = ds.tag_effort([{"role": "user", "content": "q"},
                            {"role": "assistant", "content": "a"}], "low")
    assert tagged[0] == {"role": "system", "content": ds.EFFORT_INSTRUCTIONS["low"]}
    assert tagged[1]["role"] == "user"


def test_medium_emits_no_steering(tmp_path):
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    assert ds.tag_effort(msgs, "medium") == msgs


def test_effort_mix_assigns_all_levels_deterministically(tmp_path):
    mix = ds.parse_effort_mix("xhigh=0.5,medium=0.3,low=0.2")
    a = ds.assign_efforts(100, mix, 7)
    b = ds.assign_efforts(100, mix, 7)
    assert a == b
    from collections import Counter
    c = Counter(a)
    assert c["xhigh"] == 50 and c["medium"] == 30 and c["low"] == 20


def test_bad_effort_refused(tmp_path):
    tasks, trajs = _corpus()
    src, pool = _write(tmp_path, tasks, trajs, n_replay=10)
    with pytest.raises(SystemExit):
        ds.build(src, tmp_path / "out", replay=pool, effort="max")
    with pytest.raises(SystemExit):
        ds.parse_effort_mix("xhigh=0.5,huge=0.5")


def test_quokka_instruction_strings_verbatim():
    """The tags only mean anything if they match the convention they borrow."""
    assert ds.EFFORT_INSTRUCTIONS["xhigh"].startswith("Reasoning effort is set to xhigh.")
    assert ds.EFFORT_INSTRUCTIONS["low"].startswith("Reasoning effort is set to low.")
    assert "medium" not in ds.EFFORT_INSTRUCTIONS


# --- the corpus contract -------------------------------------------------

def test_heldout_never_reaches_output(tmp_path):
    tasks, trajs = _corpus()
    tasks.append(_task("secret", split="heldout"))
    trajs.append(_traj("secret", "codex", messages=_msgs("secret", "leaked")))
    src, pool = _write(tmp_path, tasks, trajs, n_replay=10)
    rep = ds.build(src, tmp_path / "out", replay=pool)
    for f in ("train.jsonl", "mlx/train.jsonl", "mlx/valid.jsonl", "rl_prompts.jsonl"):
        assert "leaked" not in (tmp_path / "out" / f).read_text()
    assert rep["sft"]["dropped"]["heldout"] == 1


def test_valid_is_task_grouped_and_replay_free(tmp_path):
    tasks, trajs = _corpus()
    src, pool = _write(tmp_path, tasks, trajs, n_replay=10)
    ds.build(src, tmp_path / "out", replay=pool)
    valid = _rows(tmp_path / "out" / "mlx" / "valid.jsonl")
    assert valid and all(r["replay"] is False for r in valid)


def test_deterministic_build(tmp_path):
    tasks, trajs = _corpus()
    src, pool = _write(tmp_path, tasks, trajs, n_replay=15)
    ds.build(src, tmp_path / "out1", replay=pool)
    ds.build(src, tmp_path / "out2", replay=pool)
    assert (tmp_path / "out1" / "train.jsonl").read_bytes() == \
           (tmp_path / "out2" / "train.jsonl").read_bytes()


def test_replay_is_not_a_suffix_block(tmp_path):
    tasks, trajs = _corpus()
    src, pool = _write(tmp_path, tasks, trajs, n_replay=10)
    ds.build(src, tmp_path / "out", replay=pool)
    train = _rows(tmp_path / "out" / "train.jsonl")
    flags = [r["replay"] for r in train]
    assert any(f for f in flags[: len(flags) // 2]) and \
           any(not f for f in flags[len(flags) // 2:])


def test_banned_teacher_row_trips_the_self_gate(tmp_path):
    tasks, trajs = _corpus()
    # distinct rows (identical ones dedup to a single banned hit)
    for i in range(6):
        trajs.append(_traj(f"t{i}", "mini-swe-agent", messages=[
            {"role": "user", "content": f"write kernel {i}"},
            {"role": "assistant",
             "content": f"```python\nimport torch\nout{i} = torch.matmul(a, b)\n```"}]))
    src, pool = _write(tmp_path, tasks, trajs, n_replay=10)
    with pytest.raises(SystemExit) as e:
        ds.build(src, tmp_path / "out", replay=pool)
    assert e.value.code == ds.REFUSE


def test_report_declares_what_the_guard_reads(tmp_path):
    tasks, trajs = _corpus()
    src, pool = _write(tmp_path, tasks, trajs, n_replay=10)
    ds.build(src, tmp_path / "out", replay=pool)
    rep = json.loads((tmp_path / "out" / "report.json").read_text())
    assert rep["schema"] == "gen6-dataset/1"
    assert rep["replay_frac"] == rep["guard"]["replay_frac"]
    assert rep["guard"]["ok"] is True
    assert rep["reasoning_effort"]["by_effort"]["xhigh"] > 0


def test_cli_end_to_end(tmp_path):
    tasks, trajs = _corpus()
    src, pool = _write(tmp_path, tasks, trajs, n_replay=10)
    r = subprocess.run(
        [sys.executable, str(Path(__file__).parent.parent / "scripts" / "gen6_dataset.py"),
         "--fineenvs", str(src), "--replay", str(pool), "--out", str(tmp_path / "out")],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rep = json.loads(r.stdout)
    assert rep["ok"] is True and rep["replay_frac"] >= 0.30
