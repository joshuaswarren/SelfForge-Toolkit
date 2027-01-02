"""ci.yml: the always-on gates close the python job, and a standalone job holds only its own gate.

#709 inserted the g27-kv-sizer job right after the python job's kernel spec step.
That silently moved the five gates that used to close the python job (G08 count
gate, G08 SFT holdout, G27 12B quant profile, G43 model cards, CloudRift
launcher) into the new job: no test venv, and a 5-minute budget instead of 30.
They kept passing only because each is stdlib-only today. Each gate's own test
asserts just that its script name appears somewhere in ci.yml, so nothing caught
the move. This file pins the structure itself.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CI = ROOT / ".github" / "workflows" / "ci.yml"

# Steps that must run inside the python job: they were written against its
# environment (the .venv on PATH, fetch-depth 0, a 30-minute budget) and its
# contract that Squeal may select no pytest file for the edits they cover.
PYTHON_JOB_GATES = (
    "kernel spec proof verification",
    "G44 Gen-8.3 no-k_proj configs and r=6 model graph load gate",  # needs GEN83_REQUIRE_PEFT and the venv
    "G08 harvest receipt must reproduce and count honestly",
    "G08 SFT holdout receipt integrity",
    "G27 12B 16 GB quant profile receipt integrity",
    "G43 model cards render from the fixed fact-only template with zero manual edits",
    "CloudRift launcher checks (stub rift, no GPU)",
)
# A standalone always-on job may check out and set up Python, and run its own gate.
STANDALONE_SETUP = ("actions/checkout@v4", "actions/setup-python@v5")
STANDALONE_GATES = {
    "g27-kv-sizer": "committed G27 receipt recomputes; viable plans are zero-OOM",
}


def workflow():
    return yaml.safe_load(CI.read_text(encoding="utf-8"))


def step_label(step):
    return step.get("name") or step.get("uses")


def job_steps(name):
    return [step_label(step) for step in workflow()["jobs"][name]["steps"]]


def test_the_always_on_gates_close_the_python_job():
    """After the pytest steps, unconditional: Squeal may select nothing for the edits they cover."""
    steps = job_steps("python")
    pytest_at = steps.index("pytest (full suite)")
    for gate in PYTHON_JOB_GATES:
        assert gate in steps[pytest_at + 1:], f"{gate!r} is not a step of the python job after pytest"
    for step in workflow()["jobs"]["python"]["steps"]:
        if step_label(step) in PYTHON_JOB_GATES:
            assert "if" not in step, f"{step_label(step)!r} must never be skipped"


def test_a_standalone_always_on_job_holds_only_its_own_gate():
    """A new job inserted mid-step-list swallows the steps below it; this names every step it may have."""
    for job, gate in STANDALONE_GATES.items():
        assert job_steps(job) == [*STANDALONE_SETUP, gate], f"{job} carries steps that are not its own"


def test_no_python_job_gate_runs_inside_another_job():
    """A gate that moved (not copied) is caught above; a gate pasted into a second job runs twice
    under two budgets. Generic actions (checkout, upload-artifact) are shared by design."""
    for job, spec in workflow()["jobs"].items():
        if job == "python":
            continue
        copied = set(PYTHON_JOB_GATES) & {step_label(s) for s in spec["steps"]}
        assert not copied, f"{job} also runs {sorted(copied)}"


def test_no_duplicated_consecutive_comment_line():
    """The tell-tale of a block pasted into the middle of another: the same comment twice in a row."""
    lines = CI.read_text(encoding="utf-8").splitlines()
    doubled = [i + 1 for i, (a, b) in enumerate(zip(lines, lines[1:]))
               if a == b and a.strip().startswith("#")]
    assert not doubled, f"duplicated comment lines at {doubled}"
