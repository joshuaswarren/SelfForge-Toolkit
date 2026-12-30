"""Deterministic test-leak guard: a rewrite must not ship tests/ into the image."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
from tests_leak_guard import path_findings, shipped_files, test_code_files as _test_code_files, tests_leak as _tests_leak


def pkg(root: Path, dockerfile: str = "", files: dict[str, str] | None = None) -> Path:
    env = root / "environment"
    env.mkdir(parents=True, exist_ok=True)
    if dockerfile:
        (env / "Dockerfile").write_text(dockerfile)
    for rel, content in (files or {}).items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(content)
    return root


def test_copy_into_tests_is_a_leak(tmp_path):
    p = pkg(tmp_path / "pkg", "FROM debian\nCOPY files/test_outputs.py /tests/test_outputs.py\n")
    found = path_findings(p)
    assert found and all(f.startswith("path:") for f in found)


def test_run_writing_into_tests_is_a_leak(tmp_path):
    p = pkg(tmp_path / "pkg", "FROM debian\nRUN mkdir -p /tests && cp f.py /tests/x.py\n")
    assert path_findings(p)
    # Reading /tests is not writing into it.
    p2 = pkg(tmp_path / "pkg2", "FROM debian\nRUN ls /tests && cat /tests/test.sh\n")
    assert path_findings(p2) == []


def test_workdir_and_compose_volume(tmp_path):
    p = pkg(tmp_path / "pkg", "FROM debian\nWORKDIR /tests\n")
    assert path_findings(p)
    p2 = pkg(tmp_path / "pkg2")
    (p2 / "environment" / "docker-compose.yml").write_text(
        "services:\n  app:\n    volumes:\n      - ./files:/tests\n"
    )
    assert path_findings(p2)


def test_clean_dockerfile_has_no_findings(tmp_path):
    p = pkg(
        tmp_path / "pkg",
        "FROM debian\nCOPY app.py /app/app.py\nRUN python3 -m pytest /app\n",
    )
    assert path_findings(p) == []


def test_content_leak_via_seeds(tmp_path):
    orig = pkg(
        tmp_path / "orig",
        "FROM debian\n",
        {"tests/test_solver.py": "def test_x():\n    assert True\n"},
    )
    # A rewrite shipping a byte-identical copy of a test-code file.
    rw = pkg(
        tmp_path / "rw",
        "FROM debian\n",
        {
            "tests/test_solver.py": "def test_x():\n    assert True\n",
            "environment/seeds/helper.py": "def test_x():\n    assert True\n",
        },
    )
    found = _tests_leak(rw, orig)
    assert found and any(f.startswith("content:") for f in found)


def test_reference_files_in_tests_are_not_test_code(tmp_path):
    tests = tmp_path / "pkg" / "tests"
    tests.mkdir(parents=True)
    (tests / "expected_output.json").write_text("{}")
    (tests / "ca.crt").write_text("cert")
    (tests / "test_main.py").write_text("def test_ok():\n    pass\n")
    assert _test_code_files(tests) == {tests / "test_main.py"}


def test_original_baseline_exempt(tmp_path):
    # A COPY the ORIGINAL already had is not a new leak.
    orig = pkg(tmp_path / "orig", "FROM debian\nCOPY x /tests/x\n")
    rw = pkg(tmp_path / "rw", "FROM debian\nCOPY x /tests/x\n")
    assert _tests_leak(rw, orig) == []


def test_shipped_files_only_copy_sources_and_seeds(tmp_path):
    p = pkg(
        tmp_path / "pkg",
        "FROM debian\nCOPY app.py /app/app.py\nCOPY missing.py /app/m.py\n",
        {
            "environment/app.py": "x",
            "environment/loose.txt": "never shipped",
            "environment/seeds/s.py": "y",
        },
    )
    shipped = {f.name for f in shipped_files(p)}
    assert shipped == {"app.py", "s.py"}
