#!/usr/bin/env python3
"""Traceability gate: requirement -> verify criterion -> test -> commit (WB #295).

A requirement counts as done only when the whole chain resolves. Two Markdown
tables carry it, matched by column name (extra columns are ignored):

  docs/REQUIREMENTS.md   | ID | Requirement |
  docs/VERIFY.md         | ID | Criterion | Test | Commit | Verdict |

  Test     tests/test_x.py::test_name, or ::TestClass::test_name; separate
           several with commas
  Commit   a full or abbreviated SHA, reachable from HEAD; every test in the
           row must already exist in that commit
  Verdict  exactly ``pass``

The gate fails on a requirement without a verify row, a verify row without a
requirement, a duplicate requirement ID, a row that is not a pass, and a test
or commit that does not resolve. One requirement may have several verify rows,
one per criterion; all of them must pass. A document it cannot parse is a
failure, not an empty result.

The verdict column is the author's own statement; ``--junit REPORT`` also
requires each named test to have run and passed in that pytest report, so a
skipped or absent test cannot count.

    python3 scripts/trace_check.py --root .
    python3 -m pytest --junitxml=report.xml && \\
        python3 scripts/trace_check.py --junit report.xml
    python3 scripts/trace_check.py --negative-control

Stdlib only. Exit codes: 0 pass, 1 fail, 2 usage.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from itertools import pairwise
from pathlib import Path
from typing import Any, Sequence

SCHEMA = "selfforge-trace-check/1"
REQUIREMENT_COLUMNS = ("id", "requirement")
VERIFY_COLUMNS = ("id", "criterion", "test", "commit", "verdict")
PLACEHOLDERS = {"", "-", "tbd", "todo", "n/a", "none", "..."}

_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
_DELIMITER_CELL = re.compile(r":?-+:?")
_TEST_FILE = re.compile(r"(test_.*|.*_test)\.py")


class TraceError(ValueError):
    """A document or reference that does not resolve."""


# ---- Markdown tables ----------------------------------------------------------


def _cells(line: str) -> list[str]:
    line = line.strip().removeprefix("|")
    parts = re.split(r"(?<!\\)\|", line)
    if not parts[-1].strip():
        parts.pop()
    return [part.replace("\\|", "|").strip() for part in parts]


def _is_delimiter(cells: Sequence[str]) -> bool:
    return all(_DELIMITER_CELL.fullmatch(cell) for cell in cells)


def _visible_lines(text: str) -> list[str]:
    """Lines outside HTML comments and code fences; fenced lines become blank."""
    out: list[str] = []
    fence = ""
    for line in re.sub(r"<!--.*?-->", "", text, flags=re.S).splitlines():
        mark = _FENCE.match(line)
        if fence:
            if mark and mark[1].startswith(fence) and not mark[2].strip():
                fence = ""
            line = ""
        elif mark:
            fence, line = mark[1], ""
        out.append(line)
    if fence or any("<!--" in line for line in out):
        raise TraceError("unterminated code fence or HTML comment")
    return out


def read_rows(path: Path, columns: Sequence[str]) -> list[dict[str, str]]:
    """Rows of every table that has an ID column, keyed by lower-case header.

    A table runs to the next blank line, as in GitHub Markdown, so a row that
    lost its pipes raises instead of vanishing."""
    try:
        lines = _visible_lines(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise TraceError(f"cannot read: {exc}") from exc
    rows: list[dict[str, str]] = []
    header: list[str] = []
    at_delimiter = False
    for line, after in pairwise([*lines, ""]):
        if at_delimiter:
            at_delimiter = False
            continue
        if not line.strip():
            header = []
        cells = _cells(line)
        if not header:
            following = _cells(after)
            if "|" in line and len(following) == len(cells) and _is_delimiter(following):
                header = [cell.lower() for cell in cells]
                at_delimiter = True
                missing = [c for c in columns if c not in header]
                if "id" in header and missing:
                    raise TraceError(f"table is missing columns {missing}: {line.strip()}")
            elif line.lstrip().startswith("|"):
                raise TraceError(f"table row without a header: {line.strip()}")
            continue
        if "id" not in header:
            continue
        if len(cells) != len(header):
            raise TraceError(f"expected {len(header)} cells, got {len(cells)}: {line.strip()}")
        row = dict(zip(header, cells))
        if row["id"].lower() in PLACEHOLDERS:
            raise TraceError(f"row without an ID: {line.strip()}")
        rows.append(row)
    if not rows:
        raise TraceError("no table rows with an ID column")
    return rows


# ---- references -----------------------------------------------------------------


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """git in `root`, ignoring the GIT_* variables a hook exports: those would
    point the command at the hook's repository instead."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["git", "-C", str(root), *args], env=env,
                          capture_output=True, encoding="utf-8", check=False)


def resolve_commit(root: Path, ref: str) -> str:
    """Full SHA of `ref`. Branch names, HEAD and ambiguous prefixes are refused
    because they move; so is a commit that HEAD does not contain."""
    found = _git(root, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    sha = found.stdout.strip()
    if found.returncode or not sha.startswith(ref):
        raise TraceError(f"{ref!r} is not the SHA of a commit in this repository")
    if _git(root, "merge-base", "--is-ancestor", sha, "HEAD").returncode:
        raise TraceError(f"commit {ref} is not reachable from HEAD")
    return sha


def _defines_test(source: str, names: Sequence[str]) -> bool:
    """Whether `source` defines the test at class path `names`, using pytest's
    default Test*/test* collection names."""
    body = ast.parse(source).body
    for name in names[:-1]:
        body = [node for cls in body if isinstance(cls, ast.ClassDef)
                and cls.name == name and name.startswith("Test") for node in cls.body]
    return names[-1].startswith("test") and any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == names[-1]
        for node in body)


def split_test(ref: str) -> tuple[str, list[str]]:
    path, *names = ref.split("::")
    if not names or not _TEST_FILE.fullmatch(Path(path).name):
        raise TraceError(f"test {ref!r} must look like tests/test_x.py::test_name")
    return path, names


def resolve_test(root: Path, ref: str, sha: str | None) -> None:
    """`ref` must be defined in the working tree and, given `sha`, in that commit."""
    path, names = split_test(ref)
    try:
        sources = {"the working tree": (root / path).read_text(encoding="utf-8")}
        if sha:
            sources[f"commit {sha[:12]}"] = _git(root, "show", f"{sha}:./{path}").stdout
        for where, source in sources.items():
            if not _defines_test(source, names):
                raise TraceError(f"test {ref} is not defined in {where}")
    except TraceError:
        raise
    except (OSError, SyntaxError, ValueError) as exc:
        raise TraceError(f"cannot read test {ref}: {exc}") from exc


# ---- JUnit evidence ---------------------------------------------------------------


def read_junit(path: Path) -> dict[tuple[str, str], list[str]]:
    """(classname, test name without parameters) -> outcome of every case."""
    try:
        cases = list(ET.parse(path).iter("testcase"))
    except (OSError, ET.ParseError) as exc:
        raise TraceError(f"cannot read: {exc}") from exc
    outcomes: dict[tuple[str, str], list[str]] = {}
    for case in cases:
        key = (case.get("classname", ""), case.get("name", "").partition("[")[0])
        bad = [child.tag for child in case if child.tag in ("failure", "error", "skipped")]
        outcomes.setdefault(key, []).append(bad[0] if bad else "passed")
    return outcomes


def require_passed(outcomes: dict[tuple[str, str], list[str]], ref: str) -> None:
    path, names = split_test(ref)
    classname = ".".join([*Path(path).with_suffix("").parts, *names[:-1]])
    seen = outcomes.get((classname, names[-1]), ["absent"])
    if set(seen) != {"passed"}:
        raise TraceError(f"test {ref} did not pass in the JUnit report: {sorted(set(seen))}")


# ---- gate ---------------------------------------------------------------------------


def check(root: Path, requirements: Path, verify: Path,
          junit: Path | None = None) -> dict[str, Any]:
    """Resolve every chain; the verdict is ``pass`` only with zero findings."""
    findings: list[dict[str, str]] = []
    chains: list[dict[str, Any]] = []

    def finding(kind: str, rid: str, detail: object) -> None:
        findings.append({"kind": kind, "id": rid, "detail": str(detail)})

    def load(path: Path, reader: Any) -> Any:
        try:
            return reader(path)
        except TraceError as exc:
            finding("malformed", path.name, exc)
            return None

    wanted = load(requirements, lambda p: read_rows(p, REQUIREMENT_COLUMNS)) or []
    claimed = load(verify, lambda p: read_rows(p, VERIFY_COLUMNS)) or []
    outcomes = load(junit, read_junit) if junit else None

    ids: set[str] = set()
    for row in wanted:
        if row["id"] in ids:
            finding("duplicate_id", row["id"], "requirement ID is used twice")
        if row["requirement"].lower() in PLACEHOLDERS:
            finding("malformed", row["id"], "requirement has no text")
        ids.add(row["id"])
    for rid in sorted(ids - {row["id"] for row in claimed}):
        finding("orphan_requirement", rid, "no verify row")

    for row in claimed:
        rid = row["id"]
        before = len(findings)
        if rid not in ids:
            finding("orphan_verify", rid, "no such requirement")
        if row["criterion"].lower() in PLACEHOLDERS:
            finding("unverified", rid, "no verify criterion")
        if row["verdict"].lower() != "pass":
            finding("unverified", rid, f"verdict is {row['verdict']!r}, not 'pass'")
        sha = None
        try:
            sha = resolve_commit(root, row["commit"].strip("`"))
        except TraceError as exc:
            finding("broken_commit", rid, exc)
        tests = [ref.strip().strip("`") for ref in row["test"].split(",")]
        for ref in tests:
            try:
                resolve_test(root, ref, sha)
            except TraceError as exc:
                finding("broken_test", rid, exc)
                continue
            if outcomes is not None:
                try:
                    require_passed(outcomes, ref)
                except TraceError as exc:
                    finding("unverified", rid, exc)
        if len(findings) == before:
            chains.append({"id": rid, "criterion": row["criterion"],
                           "tests": tests, "commit": sha})
    return {"schema": SCHEMA, "verdict": "fail" if findings else "pass",
            "requirements": len(ids), "junit": str(junit) if junit else None,
            "findings": findings, "chains": chains}


# ---- negative control -----------------------------------------------------------------


def negative_control() -> dict[str, Any]:
    """Break one link at a time in a throwaway repository. Each break must be
    caught under its own finding kind, and the intact chain must pass."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "test_demo.py").write_text("def test_adds():\n    assert 1 + 1 == 2\n",
                                           encoding="utf-8")
        for args in (["init", "-q"], ["add", "test_demo.py"],
                     ["-c", "user.name=control", "-c", "user.email=control@invalid",
                      "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
                      "commit", "-q", "-m", "demo"]):
            done = _git(root, *args)
            if done.returncode:
                raise TraceError(f"control repository: {done.stderr.strip()}")
        sha = _git(root, "rev-parse", "HEAD").stdout.strip()
        need = "| ID | Requirement |\n|---|---|\n| R1 | adds |\n"
        proof = ("| ID | Criterion | Test | Commit | Verdict |\n|---|---|---|---|---|\n"
                 f"| R1 | 1 + 1 is 2 | test_demo.py::test_adds | {sha} | pass |\n")
        cases = [
            ("intact", need, proof, None),
            ("requirement without verify row", need + "| R2 | subtracts |\n", proof,
             "orphan_requirement"),
            ("verify row without requirement", need, proof + proof.splitlines()[2]
             .replace("R1", "R9") + "\n", "orphan_verify"),
            ("pending verdict", need, proof.replace("| pass |", "| pending |"), "unverified"),
            ("missing test", need, proof.replace("test_adds", "test_gone"), "broken_test"),
            ("missing commit", need, proof.replace(sha, "0" * 40), "broken_commit"),
            ("empty documents", "", "", "malformed"),
        ]
        results = []
        for name, need_text, proof_text, expected in cases:
            (root / "need.md").write_text(need_text, encoding="utf-8")
            (root / "proof.md").write_text(proof_text, encoding="utf-8")
            report = check(root, root / "need.md", root / "proof.md")
            kinds = sorted({f["kind"] for f in report["findings"]})
            results.append({"case": name, "expected": expected, "got": kinds,
                            "ok": kinds == ([expected] if expected else [])})
    return {"negative_control": results, "gate_caught": all(r["ok"] for r in results)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path("."), help="repository root")
    ap.add_argument("--requirements", type=Path, default=Path("docs/REQUIREMENTS.md"),
                    help="relative to --root")
    ap.add_argument("--verify", type=Path, default=Path("docs/VERIFY.md"),
                    help="relative to --root")
    ap.add_argument("--junit", type=Path,
                    help="pytest --junitxml report, relative to the current directory")
    ap.add_argument("--negative-control", action="store_true",
                    help="prove that the gate rejects known-bad chains")
    args = ap.parse_args(argv)
    if args.negative_control:
        report = negative_control()
        ok = report["gate_caught"]
    else:
        report = check(args.root, args.root / args.requirements,
                       args.root / args.verify, args.junit)
        ok = report["verdict"] == "pass"
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
