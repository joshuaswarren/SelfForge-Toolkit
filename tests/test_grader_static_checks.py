"""Static grader checks: C1 interpreter, C2 timeout budget, C3 machine spec."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
from grader_static_checks import (
    c1_hits,
    c2_hits,
    c3_hits,
    enabled,
    hits,
    service_tests,
    stated_machine,
    test_time as _test_time,
)


def pkg(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(content)
    return root


# ------------------------- enabled(): default ON in this port -------------


def test_enabled_defaults_on(monkeypatch, tmp_path):
    monkeypatch.delenv("EVOLVE_GRADER_CHECKS", raising=False)
    assert enabled() is True
    assert enabled(tmp_path) is True


def test_enabled_env_off_and_invalid(monkeypatch, tmp_path):
    monkeypatch.setenv("EVOLVE_GRADER_CHECKS", "0")
    assert enabled(tmp_path) is False
    monkeypatch.setenv("EVOLVE_GRADER_CHECKS", "yes")
    with pytest.raises(ValueError):
        enabled(tmp_path)


def test_enabled_marker_forces_on_over_env_off(monkeypatch, tmp_path):
    evo = tmp_path / "evolution"
    (evo / "tasks").mkdir(parents=True)
    rewrite = evo / "tasks" / "t1" / "rewrites" / "r1"
    rewrite.mkdir(parents=True)
    (evo / "GRADER_CHECKS").write_text("")
    monkeypatch.setenv("EVOLVE_GRADER_CHECKS", "0")
    assert enabled(rewrite) is True
    (evo / "GRADER_CHECKS").unlink()
    (evo / "GRADER_CHECKS_OFF").write_text("")
    assert enabled(rewrite) is False


# ------------------------- C1: bare interpreter under the grader venv -----

VENV_TEST_SH = "export PATH=/opt/tmax-verifier/bin:$PATH\npytest /tests\n"


def test_c1_bare_python_flagged(tmp_path):
    p = pkg(
        tmp_path / "pkg",
        {
            "tests/test.sh": VENV_TEST_SH,
            "tests/test_a.py": (
                "import subprocess\n"
                "def test_runs():\n"
                "    subprocess.run(['python3', 'solve.py'], check=True)\n"
            ),
        },
    )
    found = c1_hits(p, None)
    assert found and found[0].startswith("C1:")
    assert "python3" in found[0]


def test_c1_absolute_interpreter_clean(tmp_path):
    p = pkg(
        tmp_path / "pkg",
        {
            "tests/test.sh": VENV_TEST_SH,
            "tests/test_a.py": (
                "import subprocess\n"
                "def test_runs():\n"
                "    subprocess.run(['/usr/bin/python3', 'solve.py'], check=True)\n"
            ),
        },
    )
    assert c1_hits(p, None) == []


def test_c1_parent_baseline_exempts(tmp_path):
    test_file = (
        "import subprocess\n"
        "def test_runs():\n"
        "    subprocess.run(['python3', 'solve.py'], check=True)\n"
    )
    parent = pkg(
        tmp_path / "parent",
        {"tests/test.sh": VENV_TEST_SH, "tests/test_a.py": test_file},
    )
    rw = pkg(
        tmp_path / "rw",
        {"tests/test.sh": VENV_TEST_SH, "tests/test_a.py": test_file},
    )
    assert c1_hits(rw, parent) == []


# ------------------------- C2: test time vs verifier budget ---------------


def test_c2_over_budget_flagged(tmp_path):
    p = pkg(
        tmp_path / "pkg",
        {
            "task.toml": "[verifier]\ntimeout_sec = 30\n",
            "tests/test_a.py": (
                "import time\n"
                "def test_waits():\n    time.sleep(120)\n"
            ),
        },
    )
    found = c2_hits(p, None)
    assert found and "timeout_sec" in found[0]
    total, items = _test_time(p)
    assert total >= 120 and items


def test_c2_within_budget_clean(tmp_path):
    p = pkg(
        tmp_path / "pkg",
        {
            "task.toml": "[verifier]\ntimeout_sec = 600\n",
            "tests/test_a.py": "import time\ndef test_waits():\n    time.sleep(5)\n",
        },
    )
    assert c2_hits(p, None) == []


# ------------------------- C3: stated machine vs the box -------------------


def test_c3_cpu_statement_mismatch(tmp_path):
    p = pkg(
        tmp_path / "pkg",
        {"instruction.md": "The machine has 4 CPUs. Solve it.\n"},
    )
    found = c3_hits(p, None, box={"cpu": 2.0, "mem_gb": 8.0})
    assert found and found[0].startswith("C3:")
    found = c3_hits(p, None, box={"cpu": 4.0, "mem_gb": 8.0})
    assert found == []


def test_stated_machine_ignores_solution_limits():
    # A limit on what the SOLUTION may use is not a machine spec.
    assert stated_machine("Your program may use at most 4 CPUs.\n") == []
    finds = stated_machine("The grading machine has 4 CPUs.\n")
    assert finds and finds[0]["kind"] == "cpu" and finds[0]["value"] == 4


def test_hits_collects_checks(tmp_path):
    p = pkg(
        tmp_path / "pkg",
        {
            "task.toml": "[verifier]\ntimeout_sec = 600\n",
            "instruction.md": "Do the thing.\n",
            "tests/test.sh": VENV_TEST_SH,
            "tests/test_a.py": "def test_ok():\n    pass\n",
        },
    )
    assert hits(p, None) == []


def test_service_tests_retry_detection(tmp_path):
    p = pkg(
        tmp_path / "pkg",
        {
            "tests/test_svc.py": (
                "import socket\n"
                "def test_up():\n"
                "    socket.create_connection(('127.0.0.1', 80))\n"
            ),
        },
    )
    found = service_tests(p)
    assert found and found[0][2] == "test_up"
