#!/usr/bin/env python3
"""RSI-3 in-band loop-field stamper — close the provenance gap at turn time.

The verified-trajectory harvester (`scripts/rsi3_stage_verified_wins.py`) closes a
``selfforge-rd-trajectory/1`` row only for turns whose trace carries the four loop
fields: ``hypothesis``, ``commit_sha``, ``coreglass_profile`` and a hardware label.
Traces harvested before that schema carry none of them, so the harvest stays at 0 no
matter how many wins the loop verifies — re-measuring nothing, the stager fills in
nothing the loop did not record.

A loop runner calls :func:`stamp` on each row *before it is written*, while the turn's
facts still exist. Every field is verified, never invented:

* ``hypothesis`` — the runner passes the claim the turn actually tested (what it asked
  the proposer for, or what the verifier measured). The fingerprint is derived at
  harvest time by ``selfforge.rd_trajectory``.
* ``commit_sha`` — the commit the patch applies to (the "before" side). The stamper
  resolves the harness checkout's ``HEAD`` and *proves the before side is there*:
  ``baseline_text`` must appear verbatim in the file ``baseline_path`` as committed at
  that commit, and no tracked file of the harness may be dirty. A harness whose
  baselines are not committed cannot name a commit — the stamp is refused, not faked.
* ``coreglass_profile`` — ``report_sha256`` is the SHA-256 of a real report file the
  caller passes (bytes, not a re-serialization), and ``counters`` are copied verbatim
  from its ``counters`` object. The file must exist, parse, and carry at least one
  finite number. The stamper never measures anything itself and never fabricates a
  counter.
* ``hardware_id`` — a one-line label of the measured device. A bare GPU model name is
  not a hardware id (``docs/rd-trajectory.md``); the stamper refuses labels that are
  nothing but a vendor/model string.

Library use::

    from rsi3_loop_fields import stamp
    row = stamp(row, hypothesis=claim, hardware_id="jw16-linux-m1max-vulkan",
                harness_repo=Path(__file__).parent, baseline_path="run_loop.py",
                baseline_text=task.baseline_glsl, coreglass_report=Path("coreglass-report.json"))

Command line (one row per call; exit 1 prints every problem, nothing is written)::

    python3 scripts/rsi3_loop_fields.py stamp --row row.json --hypothesis "..." \
        --hardware-id HOST-DEVICE --harness-repo . --baseline-path run_loop.py \
        --baseline-file baseline.glsl --coreglass-report coreglass-report.json

Stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

SCHEMA = "selfforge-rsi3-loop-fields/1"


class LoopFieldError(ValueError):
    """Every reason the stamp was refused, one string per problem."""

    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=False)


# Vendor/model-only labels — a GPU model name is not a hardware id. A real id names
# the measured host or host+device, so "m4-max" or "jw16-linux-m1max-vulkan" passes
# and "NVIDIA GeForce RTX 5060 Ti" does not.
_VENDOR_ONLY = (
    "nvidia", "geforce", "radeon", "amd ", "intel arc", "apple m1", "apple m2",
    "apple m3", "apple m4", "rtx", "gtx", "tesla", "quadro",
)


def check_hardware_id(hardware_id: Any) -> str | None:
    """None when the label is acceptable, else the problem text."""
    if not isinstance(hardware_id, str) or hardware_id == "" or hardware_id != hardware_id.strip():
        return "hardware_id must be a one-line label with no surrounding space"
    if not hardware_id.isprintable() or "\n" in hardware_id:
        return "hardware_id must be one printable line"
    low = hardware_id.lower()
    if any(low.startswith(v) for v in _VENDOR_ONLY):
        return ("hardware_id is a bare GPU model name, not a hardware id — "
                "name the measured host (e.g. host-device)")
    return None


def resolve_commit(harness_repo: Path, baseline_path: str, baseline_text: str) -> tuple[str | None, list[str]]:
    """The harness HEAD, proven to carry the before side — or every reason it cannot.

    The commit the patch applies to means: checking out this commit gives back the exact
    text the patch diffs from. That holds when the file ``baseline_path`` at HEAD contains
    ``baseline_text`` verbatim and no tracked file is dirty (a dirty tree means the running
    harness is not the committed one)."""
    problems: list[str] = []
    repo = Path(harness_repo)
    if not repo.is_dir():
        return None, [f"harness_repo {repo} is not a directory"]
    head = _git(repo, "rev-parse", "HEAD")
    if head.returncode != 0:
        return None, [f"harness_repo {repo} has no git HEAD — commit the harness first"]
    commit = head.stdout.decode().strip()
    if not commit or len(commit) != 40:
        return None, [f"harness_repo {repo}: git rev-parse HEAD gave {commit!r}"]
    # A dirty tracked file anywhere means the running harness is not the recorded commit.
    dirty = _git(repo, "status", "--porcelain", "--untracked-files=no")
    if dirty.returncode != 0:
        problems.append(f"harness_repo {repo}: git status failed")
    elif dirty.stdout.decode().strip():
        first = dirty.stdout.decode().splitlines()[0].strip()
        problems.append(f"harness_repo {repo} has dirty tracked files ({first}…) — commit before stamping")
    if not isinstance(baseline_text, str) or not baseline_text.strip():
        problems.append("baseline_text must be the non-empty before-side source the patch diffs from")
    else:
        show = _git(repo, "show", f"{commit}:{baseline_path}")
        if show.returncode != 0:
            problems.append(f"{baseline_path} is not in the harness tree at {commit[:12]} — "
                            "the before side is not committed, so no commit can be named")
        elif baseline_text.encode() not in show.stdout:
            problems.append(f"the before side does not appear verbatim in {baseline_path} at {commit[:12]} — "
                            "the committed harness is not what this turn measured against")
    return (None if problems else commit), problems


def read_coreglass_report(path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    """A Coreglass profile from a real report file: its byte hash plus verbatim counters."""
    p = Path(path)
    problems: list[str] = []
    try:
        raw = p.read_bytes()
    except OSError:
        return None, [f"coreglass report {p} does not exist — capture one first, never invent one"]
    try:
        report = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as why:
        return None, [f"coreglass report {p} is not JSON: {why}"]
    counters = report.get("counters") if isinstance(report, dict) else None
    if not isinstance(counters, dict) or not counters:
        problems.append(f"coreglass report {p} carries no 'counters' object")
    else:
        bad = [k for k, v in counters.items()
               if not isinstance(k, str) or not k.strip() or isinstance(v, bool)
               or not isinstance(v, (int, float)) or v != v or v in (float("inf"), float("-inf"))]
        if bad:
            problems.append(f"coreglass report {p}: counters {bad[:3]} are not finite numbers")
    if problems:
        return None, problems
    return {"report_sha256": _sha256_bytes(raw), "counters": dict(counters)}, []


def stamp(row: dict[str, Any], *, hypothesis: str, hardware_id: str, harness_repo: Path,
          baseline_path: str, baseline_text: str, coreglass_report: Path) -> dict[str, Any]:
    """A copy of ``row`` with the four loop fields, or LoopFieldError with every problem.

    Nothing is overridden: a row already carrying a field keeps it when it is identical,
    and a conflict is a problem, never a silent rewrite."""
    problems: list[str] = []
    if not isinstance(hypothesis, str) or not hypothesis.strip():
        problems.append("hypothesis must be the non-empty claim the turn tested")
    hw_problem = check_hardware_id(hardware_id)
    if hw_problem:
        problems.append(hw_problem)
    commit, commit_problems = resolve_commit(harness_repo, baseline_path, baseline_text)
    problems.extend(commit_problems)
    profile, profile_problems = read_coreglass_report(coreglass_report)
    problems.extend(profile_problems)
    if problems:
        raise LoopFieldError(problems)
    out = dict(row)
    fields: dict[str, Any] = {
        "hypothesis": hypothesis.strip(),
        "commit_sha": commit,
        "coreglass_profile": profile,
        "hardware_id": hardware_id,
    }
    for key, value in fields.items():
        prior = row.get(key)
        if prior not in (None, "") and prior != value:
            raise LoopFieldError([f"row already carries a different {key} — refusing to overwrite"])
        out[key] = value
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("stamp", help="stamp one trace row JSON object with the four loop fields")
    st.add_argument("--row", required=True, type=Path, help="JSON object of the trace row")
    st.add_argument("--hypothesis", required=True)
    st.add_argument("--hardware-id", required=True)
    st.add_argument("--harness-repo", required=True, type=Path)
    st.add_argument("--baseline-path", required=True,
                    help="path inside the harness repo whose committed content carries the before side")
    st.add_argument("--baseline-file", required=True, type=Path,
                    help="file with the exact before-side text the patch diffs from")
    st.add_argument("--coreglass-report", required=True, type=Path)
    st.add_argument("--out", type=Path, help="where the stamped row goes (default: stdout)")
    args = parser.parse_args(argv)
    if args.cmd == "stamp":
        try:
            row = json.loads(args.row.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as why:
            print(f"row file unreadable: {why}", file=sys.stderr)
            return 1
        try:
            baseline_text = args.baseline_file.read_text(encoding="utf-8")
        except OSError as why:
            print(f"baseline file unreadable: {why}", file=sys.stderr)
            return 1
        try:
            stamped = stamp(row, hypothesis=args.hypothesis, hardware_id=args.hardware_id,
                            harness_repo=args.harness_repo, baseline_path=args.baseline_path,
                            baseline_text=baseline_text, coreglass_report=args.coreglass_report)
        except LoopFieldError as why:
            for problem in why.problems:
                print(f"refused: {problem}", file=sys.stderr)
            return 1
        line = json.dumps(stamped, sort_keys=True) + "\n"
        if args.out is not None:
            args.out.write_text(line, encoding="utf-8")
        else:
            print(line, end="")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
