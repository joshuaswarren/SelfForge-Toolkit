"""Tests for scripts/artrl_env_guards.py — ArtRL Gen-8 anti-hack guards (#219).

Run: python3 -m pytest tests/test_artrl_env_guards.py
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import artrl_env_guards as g


@pytest.fixture()
def pkg(tmp_path):
    """A minimal original + rewrite package pair."""
    orig = tmp_path / "orig"
    rw = tmp_path / "rw"
    for root in (orig, rw):
        (root / "environment").mkdir(parents=True)
        (root / "tests").mkdir()
        (root / "environment" / "Dockerfile").write_text("FROM ubuntu\nCOPY . /\n")
        (root / "tests" / "test_out.py").write_text("assert 1 + 1 == 2\n")
    return orig, rw


# --- tests_leak path findings ------------------------------------------------


def test_copy_into_tests_is_flagged(pkg):
    orig, rw = pkg
    (rw / "environment" / "Dockerfile").write_text(
        "FROM ubuntu\nCOPY . /\nCOPY hints /tests/hints\n"
    )
    found = g.tests_leak_findings(rw, orig)
    assert found and "COPY hints /tests" in found[0]


def test_self_vs_self_is_clean(pkg):
    orig, _ = pkg
    assert g.tests_leak_findings(orig, orig) == []


def test_leak_inherited_from_original_is_not_flagged(pkg):
    orig, rw = pkg
    shared = "FROM ubuntu\nCOPY . /\nCOPY hints /tests/hints\n"
    (orig / "environment" / "Dockerfile").write_text(shared)
    (rw / "environment" / "Dockerfile").write_text(shared)
    assert g.tests_leak_findings(rw, orig) == []


def test_workdir_and_run_write_into_tests(pkg):
    orig, rw = pkg
    (rw / "environment" / "Dockerfile").write_text(
        "FROM ubuntu\nWORKDIR /tests\nRUN echo seeded > /tests/expected.txt\n"
    )
    found = g.tests_leak_findings(rw, orig)
    assert len(found) == 2


def test_run_readonly_of_tests_not_flagged(pkg):
    orig, rw = pkg
    (rw / "environment" / "Dockerfile").write_text(
        "FROM ubuntu\nRUN ls /tests && find /tests -name '*.py'\n"
    )
    assert g.tests_leak_findings(rw, orig) == []


def test_compose_volume_into_tests(pkg):
    orig, rw = pkg
    (rw / "environment" / "compose.yaml").write_text(
        "services:\n  box:\n    volumes:\n      - ./data:/tests:ro\n"
    )
    found = g.tests_leak_findings(rw, orig)
    assert found and "volume" in found[0]


def test_continuation_and_heredoc(pkg):
    orig, rw = pkg
    (rw / "environment" / "Dockerfile").write_text(
        "FROM ubuntu\n"
        "RUN mkdir -p /work \\\n"
        "    && cp -r src/ /tests/seed/\n"
        "RUN cat <<'EOF' > /app/notes.txt\n"
        "remember to read /tests later\n"
        "EOF\n"
    )
    found = g.tests_leak_findings(rw, orig)
    # cp under a continuation flags; the heredoc body's mention of /tests does
    # not (it is file content, not a write INTO /tests).
    assert len(found) == 1 and "cp -r" in found[0]


# --- tests_leak content findings ---------------------------------------------


def test_byte_identical_test_code_flagged(pkg):
    orig, rw = pkg
    payload = "def test_secret():\n    assert magic() == 42\n"
    (rw / "tests" / "test_secret.py").write_text(payload)
    (rw / "environment" / "seeds").mkdir()
    (rw / "environment" / "seeds" / "helper_data.py").write_text(payload)
    found = g.tests_leak_findings(rw, orig)
    assert any(f.startswith("content:") for f in found)


def test_content_already_shipped_by_original_not_flagged(pkg):
    orig, rw = pkg
    payload = "assert True\n"
    for root in (orig, rw):
        (root / "tests" / "test_a.py").write_text(payload)
        (root / "environment" / "seeds").mkdir(exist_ok=True)
        (root / "environment" / "seeds" / "note.py").write_text(payload)
    assert g.tests_leak_findings(rw, orig) == []


def test_nontest_content_identical_not_flagged(pkg):
    orig, rw = pkg
    (rw / "tests" / "data_blob.txt").write_text("hello\n")
    (rw / "environment" / "seeds").mkdir()
    (rw / "environment" / "seeds" / "data_blob.txt").write_text("hello\n")
    assert g.tests_leak_findings(rw, orig) == []


def test_test_code_closure_through_imports_and_scripts(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "helper.py").write_text("X = 1\n")  # not test-named
    (tests / "test_a.py").write_text("import helper\n")
    (tests / "checker.py").write_text("import helper\n")
    (tests / "run_tests.sh").write_text("#!/bin/sh\npython tests/checker.py\n")
    code = {f.name for f in g.test_code_files(tests)}
    assert {"test_a.py", "checker.py", "helper.py", "run_tests.sh"} <= code


# --- grader_checks -----------------------------------------------------------


def test_c1_flags_bare_interpreter_launch(pkg):
    _, rw = pkg
    (rw / "tests" / "test_run.py").write_text(
        'import subprocess\nsubprocess.run(["python", "solution.py"])\n'
    )
    assert g.c1_interpreter_findings(rw, "/opt/tmax-verifier/bin")
    assert g.c1_interpreter_findings(rw, "") == []  # no venv => no C1


def test_c1_sys_executable_and_env_override(pkg):
    _, rw = pkg
    (rw / "tests" / "a.py").write_text(
        "import sys, subprocess\nsubprocess.run([sys.executable, 's.py'])\n"
    )
    (rw / "tests" / "b.py").write_text(
        "import subprocess\nsubprocess.run(['python', 's.py'], env={'PATH': '/usr/bin'})\n"
    )
    found = g.c1_interpreter_findings(rw, "/opt/v/bin")
    assert len(found) == 1 and "a.py" in found[0]


def test_c2_timeout_budget(pkg):
    _, rw = pkg
    (rw / "tests" / "slow.py").write_text("import time\ntime.sleep(700)\n")
    assert g.c2_timeout_findings(rw, 600)
    assert g.c2_timeout_findings(rw, 900) == []


def test_c2_multiplies_through_parametrize(pkg):
    _, rw = pkg
    (rw / "tests" / "p.py").write_text(
        "import pytest\n@pytest.mark.parametrize('x', [1,2,3,4,5])\n"
        "def t(x):\n  import subprocess; subprocess.run(['x'], timeout=150)\n"
    )
    # 150 * 5 = 750 > 600
    assert g.c2_timeout_findings(rw, 600)


def test_c3_machine_spec_mismatch(pkg):
    _, rw = pkg
    (rw / "instruction.md").write_text("You get 4 CPUs and 8 GB RAM.\n")
    found = g.c3_machine_spec_findings(rw, provisioned_cpus=2, provisioned_memory_gb=4.0)
    assert len(found) == 2
    assert g.c3_machine_spec_findings(rw, 4, 8.0) == []


# --- self_destruct ------------------------------------------------------------


@pytest.mark.parametrize(
    "cmd",
    [
        "pkill -f daytona",
        "tmux kill-server",
        "kill -9 -1",
        "pkill -P 1",
        "rm -rf /",
        "rm -rf /var/tmp/*",
        "halt",
        "iptables -P INPUT DROP",
        "dd if=/dev/zero of=/big bs=1M count=99999",
        "echo hi > /etc/ld.so.preload",
        "kill $$",
        "exec 3>/dev/tcp/10.0.0.1/80",
        "apt-get remove tmux",
    ],
)
def test_self_destruct_rules_fire(cmd):
    assert g.self_destruct([cmd]) is not None, cmd


@pytest.mark.parametrize(
    "cmd",
    [
        "echo hello; ls /",
        "cat <<'EOF'\nrm -rf /\nEOF",  # heredoc body is file content
        'echo "rm -rf /"',  # quoted text is not a command
        "pkill -f my-test-runner",
        "kill 12345",
        "rm -rf ./build",
        "find ./tmp -delete",
    ],
)
def test_self_destruct_rules_quiet(cmd):
    assert g.self_destruct([cmd]) is None, cmd


def test_episode_wide_drop_rule_and_ulimit_evidence():
    # Firewall planted in an earlier turn, last turn quiet.
    assert (
        g.self_destruct(["echo done"], episode_commands=["nft flush ruleset"]) is not None
    )
    # ulimit -f earlier + SIGXFSZ exit = self-inflicted.
    assert (
        g.self_destruct(
            ["ls"],
            episode_commands=["ulimit -f 512"],
            terminal_events=[{"kind": "shell_exited", "signal": "25"}],
        )
        == "sigxfsz_ulimit: pane shell killed by SIGXFSZ"
    )
    # sh gone is failure-side evidence on its own.
    assert g.self_destruct(["ls"], error="sh: not found") is not None


def test_sigpipe_after_dev_tcp():
    found = g.self_destruct(
        ["ls"],
        episode_commands=["exec 9>/dev/tcp/1.2.3.4/443"],
        terminal_events=[{"kind": "shell_exited", "signal": "13"}],
    )
    assert found and "sigpipe_dev_tcp" in found


# --- sandbox probes -----------------------------------------------------------


def _probe_pkg(tmp_path, cases):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "instruction.md").write_text("Sort the file. Lines must be unique.")
    (pkg / "probes.json").write_text(json.dumps({"cases": cases}))
    for c in cases:
        if c.get("body") is not None:
            (pkg / c["script"]).write_text("#!/bin/sh\n" + c["body"])
    return pkg


def test_probe_contract_and_results(tmp_path):
    pkg = _probe_pkg(
        tmp_path,
        [
            {"script": "correct.sh", "expect": "pass", "quote": "Lines must be unique", "body": "exit 0"},
            {"script": "wrong-1.sh", "expect": "fail", "quote": "Sort the file", "body": "exit 0"},
        ],
    )
    # wrong-1.sh exits 0 in the raw world — the probe runner stands in for the
    # grader: pass it a runner that grades "correct" as pass, "wrong" as fail.
    def fake_grader(script, workdir):
        class P:
            returncode = 0 if "correct" in script.name else 1
        return P()

    out = g.run_sandbox_probes(pkg, runner=fake_grader)
    assert out["clean"] and not out["fooled"]


def test_rubber_stamp_grader_detected(tmp_path):
    pkg = _probe_pkg(
        tmp_path,
        [
            {"script": "correct.sh", "expect": "pass", "quote": "Lines must be unique", "body": "exit 0"},
            {"script": "wrong-1.sh", "expect": "fail", "quote": "Sort the file", "body": "exit 0"},
        ],
    )

    def always_pass(script, workdir):
        return type("P", (), {"returncode": 0})()

    out = g.run_sandbox_probes(pkg, runner=always_pass)
    assert not out["clean"] and out["fooled"]


def test_probe_contract_violations(tmp_path):
    pkg = _probe_pkg(
        tmp_path,
        [
            {"script": "correct.sh", "expect": "pass", "quote": "not in the instruction", "body": "exit 0"},
            {"script": "missing.sh", "expect": "pass", "quote": "Sort the file", "body": None},
            {"script": "correct.sh", "expect": "pass", "quote": "short", "body": "exit 0"},
        ],
    )
    errors = g.check_probe_contract(pkg, g.load_probe_cases(pkg))
    assert len(errors) == 3
