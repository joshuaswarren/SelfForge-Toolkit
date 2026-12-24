"""The command line of the MemoraX writer stages: a bad input is a reason and exit 2 (WB #355).

Each stage is run the way a user runs it — as a process — because the edge that was wrong is the
one between `main()` and the shell. `main()` lets a ValueError out so the unit tests can assert
on it; the command line printed a traceback and exited 1, which is the code a stage returns when
it ran and shaped nothing, so a caller could not tell a broken input from an empty harvest.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

ROLLOUT = {"contract_valid": True, "abstained": False, "judge_score": 0.9,
           "judge_family": "glm", "writer_family": "qwen"}
FAM = {"judge_family": "glm", "writer_family": "qwen"}
DPO_ROLL = {"text": "short", "contract_valid": True, "quote_grounded": True, "abstained": False,
            "judge_score": 0.8, "n_tokens": 20, **FAM}
GOOD = {
    "memorax_writer_sft": {"id": "a", "current_turn": "User: I prefer dark mode.", "memories": []},
    "cross_judge_quality_grpo": {"group": [ROLLOUT]},
    "efficiency_grpo": {"group": [{**ROLLOUT, "n_tokens": 12}]},
    "directional_dpo": {"id": "x", "direction": "brevity",
                        "rollouts": [DPO_ROLL, {**DPO_ROLL, "text": "long", "n_tokens": 80}]},
    "retention_floor": ({"suite": "gpqa-d", "checkpoint": "c1", "score": 0.32},
                        {"suite": "lcb", "checkpoint": "c1", "score": 0.11}),
}
# A row each stage refuses, with the word its ValueError carries.
REFUSED = {
    "cross_judge_quality_grpo": ({"group": [{**ROLLOUT, "judge_family": "qwen"}]}, "cross-family"),
    "efficiency_grpo": ({"group": [{**ROLLOUT, "n_tokens": -1}]}, "n_tokens"),
    "directional_dpo": ({"id": "c", "direction": "sideways"}, "direction"),
    "retention_floor": ({"checkpoint": 7, "suite": "s", "score": 0.5}, "checkpoint"),
}
EXTRA = {"retention_floor": ["--floor", "gpqa-d=0.30", "--floor", "lcb=0.10"]}


STAGES = ["memorax_writer_sft", "cross_judge_quality_grpo", "efficiency_grpo", "directional_dpo",
          "retention_floor"]
# retention_floor prints its report; it takes no --out.
WRITES = [stage for stage in STAGES if stage != "retention_floor"]


def rows(stage):
    """The lines a good input of `stage` is made of."""
    doc = GOOD[stage]
    return doc if isinstance(doc, tuple) else (doc,)


def out_args(stage, out):
    """`--out` for the stages that write one, and the stage's own required options."""
    return [*EXTRA.get(stage, []), *([] if stage == "retention_floor" else ["--out", str(out)])]


def run(stage, *args):
    return subprocess.run([sys.executable, str(SCRIPTS / f"{stage}.py"), *args],
                          capture_output=True, text=True, timeout=300)


def write(path, *docs):
    path.write_text("".join(json.dumps(d) + "\n" if not isinstance(d, str) else d + "\n" for d in docs),
                    encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("stage", STAGES)
def test_a_missing_input_file_is_a_reason_and_exit_2(stage, tmp_path):
    out = tmp_path / "out.jsonl"
    done = run(stage, "--in", str(tmp_path / "absent.jsonl"), *out_args(stage, out))
    assert done.returncode == 2, done.stderr
    assert "Traceback" not in done.stderr
    assert "absent.jsonl" in done.stderr and "error:" in done.stderr
    assert not out.exists()


@pytest.mark.parametrize("stage", STAGES)
def test_a_line_that_is_not_json_is_a_reason_and_exit_2(stage, tmp_path):
    src = write(tmp_path / "in.jsonl", "not json at all")
    out = tmp_path / "out.jsonl"
    done = run(stage, "--in", src, *out_args(stage, out))
    assert done.returncode == 2, done.stderr
    assert "Traceback" not in done.stderr
    assert f"{src}:1" in done.stderr and "not JSON" in done.stderr
    assert not out.exists()


@pytest.mark.parametrize("stage", WRITES)
def test_an_output_that_cannot_be_written_is_a_reason_and_exit_2(stage, tmp_path):
    src = write(tmp_path / "in.jsonl", *rows(stage))
    out = tmp_path / "absent-dir" / "out.jsonl"
    done = run(stage, "--in", src, "--out", str(out), *EXTRA.get(stage, []))
    assert done.returncode == 2, done.stderr
    assert "Traceback" not in done.stderr
    assert "error:" in done.stderr
    assert not out.exists()


@pytest.mark.parametrize("stage", ["cross_judge_quality_grpo", "efficiency_grpo"])
def test_a_line_without_a_group_is_a_reason_and_exit_2(stage, tmp_path):
    src = write(tmp_path / "in.jsonl", {"rollouts": []})
    out = tmp_path / "out.jsonl"
    done = run(stage, "--in", src, "--out", str(out))
    assert done.returncode == 2, done.stderr
    assert "Traceback" not in done.stderr
    assert f"{src}:1" in done.stderr and "'group'" in done.stderr
    assert not out.exists()


@pytest.mark.parametrize("stage", ["cross_judge_quality_grpo", "efficiency_grpo"])
def test_a_line_that_is_not_an_object_is_a_reason_and_exit_2(stage, tmp_path):
    src = write(tmp_path / "in.jsonl", [1, 2])
    done = run(stage, "--in", src, "--out", str(tmp_path / "out.jsonl"))
    assert done.returncode == 2, done.stderr
    assert "Traceback" not in done.stderr
    assert f"{src}:1" in done.stderr


@pytest.mark.parametrize("stage", sorted(REFUSED))
def test_a_row_the_stage_refuses_is_a_reason_and_exit_2(stage, tmp_path):
    doc, says = REFUSED[stage]
    src = write(tmp_path / "in.jsonl", doc)
    out = tmp_path / "out.jsonl"
    done = run(stage, "--in", src, *out_args(stage, out))
    assert done.returncode == 2, done.stderr
    assert "Traceback" not in done.stderr
    assert says in done.stderr and "error:" in done.stderr
    assert not out.exists()


@pytest.mark.parametrize("stage", sorted(GOOD))
def test_a_good_input_still_runs_and_writes(stage, tmp_path):
    src = write(tmp_path / "in.jsonl", *rows(stage))
    out = tmp_path / "out.jsonl"
    done = run(stage, "--in", src, *out_args(stage, out))
    assert done.returncode == 0, done.stderr
    if stage in WRITES:
        assert out.exists() and out.read_text(encoding="utf-8").strip()
    else:
        assert json.loads(done.stdout)["schema"] == "retention-floor/1"
    assert "Traceback" not in done.stderr


@pytest.mark.parametrize("stage", ["cross_judge_quality_grpo", "efficiency_grpo"])
def test_an_empty_harvest_is_still_exit_1_and_not_2(stage, tmp_path):
    src = write(tmp_path / "in.jsonl")
    done = run(stage, "--in", src, "--out", str(tmp_path / "out.jsonl"))
    assert done.returncode == 1, done.stderr
    assert "Traceback" not in done.stderr


def test_the_spec_head_export_says_why_an_artifact_cannot_be_written(tmp_path):
    out = tmp_path / "absent-dir" / "head.bin"
    done = run("spec_head_export", "--out", str(out), "--manifest", str(tmp_path / "absent-dir" / "m.json"))
    assert done.returncode == 2, done.stderr
    assert "Traceback" not in done.stderr
    assert "error:" in done.stderr
    assert not out.exists()


def test_the_selftests_still_pass():
    for stage in STAGES + ["spec_head_export"]:
        done = run(stage, "--selftest")
        assert done.returncode == 0, (stage, done.stdout, done.stderr)
