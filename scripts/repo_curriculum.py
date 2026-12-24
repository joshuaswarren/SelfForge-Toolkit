#!/usr/bin/env python3
"""Repo-as-curriculum slicer and joint long/short SFT mixer (WB #347, RIEMANN-8K).

A repository's change history is a curriculum: every landed change is a worked
example of a task plus its solution. This tool walks a git history (or an
exported ``slices.jsonl``), cuts it into slices at two granularities, and emits
each slice in five training formats:

  pr       one slice per commit on --first-parent; a merge commit diffs against
           its first parent, so a merged PR is one slice.
  kernel   one slice per (commit, kernel file); a file counts as kernel work by
           its suffix (.cu/.cuh/.hip/.metal/.glsl/.comp/.wgsl/.cl/.mojo) or by
           kernel markers in the patch body (__global__, @triton.jit, ...).

Formats (one SFT row each):
  whole     task -> the complete unified diff.
  resume    task + the first half of the change -> the remaining half.
  plan      task -> the numbered per-file plan the diff implies.
  discover  task + the repository file list -> the paths the change touches.
  repair    task + the pre-change code -> the post-change code; skipped for a
            pure addition, where there is nothing broken to repair.

``mix`` then builds the joint long/short SFT mix: rows at or above
``--long-chars`` of message text are "long", the rest "short", and a
Bresenham-style credit schedule interleaves the two pools at the target
``--long-share`` so a batch always carries both. The mix is deterministic:
pools are seeded-shuffled, positions are computed, and the report records the
target share next to the share actually achieved (a pool too small to honour
the target is drained, never padded).

    python3 scripts/repo_curriculum.py slice --repo . --range main~50..main \
        --granularity all --out slices.jsonl
    python3 scripts/repo_curriculum.py emit --slices slices.jsonl \
        --out curriculum.jsonl
    python3 scripts/repo_curriculum.py mix --in curriculum.jsonl \
        --long-chars 8192 --long-share 0.25 --seed 0 --outdir mixed/

Zero fabricated content: a slice with no diff or no task text is skipped with
a reason, a format row whose required material is missing is skipped with a
reason, and every skipped name lands in the report. Stdlib only.
Exit codes: 0 pass, 1 nothing written / unreadable input, 2 usage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SCHEMA_SLICE = "selfforge-repo-slice/1"
SCHEMA_ROW = "selfforge-curriculum-row/1"
FORMATS = ("whole", "resume", "plan", "discover", "repair")
GRANULARITIES = ("pr", "kernel")

KERNEL_SUFFIXES = (".cu", ".cuh", ".hip", ".metal", ".glsl", ".vert", ".frag",
                   ".comp", ".wgsl", ".cl", ".mojo")
KERNEL_PATCH = re.compile(
    r"__global__|__kernel|@triton\.jit|\bkernel void\b|\[\[kernel\]\]|#version\s+\d+"
    r"|\bfn\s+\w+\s*\(\s*@builtin|@compute\b|\btriton\.language\b", re.IGNORECASE)

_HUNK = re.compile(r"^@@ ", re.M)
MAX_REPO_FILES = 4000


class Refused(ValueError):
    """The input or output is not usable; the run stops rather than guessing."""


# ---- git source ------------------------------------------------------------------------------

def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if done.returncode != 0:
        raise Refused(f"git -C {repo} {' '.join(args)}: {done.stderr.strip() or 'exit %d' % done.returncode}")
    return done.stdout


EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def _task_text(message: str) -> tuple[str, str]:
    """(title, description) from a commit message; the title is its first non-empty line."""
    lines = message.splitlines()
    for i, ln in enumerate(lines):
        if ln.strip():
            return ln.strip(), "\n".join(lines[i + 1:]).strip()
    return "", ""


def commit_slices(repo: Path, rev_range: str | None, granularity: str,
                  max_slices: int | None = None) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Slice ``repo`` history. The diff of every first-parent commit against its
    first parent is one PR slice; kernel granularity keeps only kernel files,
    one slice per file."""
    repo = Path(repo)
    if not (repo / ".git").exists():
        raise Refused(f"{repo}: not a git work tree")
    revs = _git(repo, "rev-list", "--first-parent", "--reverse",
                *([rev_range] if rev_range else ["HEAD"])).split()
    slices: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    for i, sha in enumerate(revs):
        if max_slices is not None and len(slices) >= max_slices:
            skipped["max-slices reached"] += len(revs) - i
            break
        parents = _git(repo, "rev-list", "--parents", "-n", "1", sha).split()
        parent = parents[1] if len(parents) > 1 else EMPTY_TREE
        title, description = _task_text(_git(repo, "show", "-s", "--format=%B", sha))
        if not title:
            skipped["no task text"] += 1
            continue
        files = parse_diff_files(_git(repo, "diff", parent, sha))
        if not files:
            skipped["empty diff"] += 1
            continue
        repo_files = _git(repo, "ls-tree", "-r", "--name-only", parent).splitlines()[:MAX_REPO_FILES]
        if granularity in ("all", "pr"):
            slices.append({"schema": SCHEMA_SLICE, "slice_id": f"pr-{sha[:12]}",
                           "granularity": "pr", "sha": sha, "title": title,
                           "description": description, "files": files, "repo_files": repo_files})
        if granularity in ("all", "kernel"):
            for j, f in enumerate(f for f in files if kernel_file(f["path"], f["patch"])):
                slices.append({"schema": SCHEMA_SLICE, "slice_id": f"kernel-{sha[:12]}-f{j}",
                               "granularity": "kernel", "sha": sha, "title": title,
                               "description": description, "files": [f], "repo_files": repo_files})
    return slices, skipped


def parse_diff_files(diff: str) -> list[dict[str, Any]]:
    """Per-file patches of a unified diff, keeping the ``diff --git`` header.
    A deleted file keeps its ``--- a/`` name — removal is a change too."""
    files: list[dict[str, Any]] = []
    cur: list[str] = []
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            if cur:
                files.append({"path": _path_of(cur), "patch": "\n".join(cur)})
            cur = [line]
        elif cur:
            cur.append(line)
    if cur:
        files.append({"path": _path_of(cur), "patch": "\n".join(cur)})
    return [f for f in files if f["path"]]


def _path_of(lines: Sequence[str]) -> str:
    new = old = ""
    for line in lines:
        if line.startswith("+++ "):
            new = line[4:].strip().removeprefix("b/")
            break
        if line.startswith("--- "):
            old = line[4:].strip().removeprefix("a/")
    if new and new != "/dev/null":
        return new
    if old and old != "/dev/null":
        return old
    m = re.match(r"diff --git a/\S+ b/(\S+)", lines[0])
    return m.group(1) if m else ""


def kernel_file(path: str, patch: str) -> bool:
    return path.endswith(KERNEL_SUFFIXES) or bool(KERNEL_PATCH.search(patch))


# ---- five formats ----------------------------------------------------------------------------

def _hunks(patch: str) -> list[str]:
    marks = [m.start() for m in _HUNK.finditer(patch)]
    return [patch[a:b] for a, b in zip(marks, marks[1:] + [len(patch)])]


def _task_prompt(row: Mapping[str, Any]) -> str:
    text = f"Task: {row['title']}"
    if row.get("description"):
        text += f"\n\n{row['description']}"
    return text


def _full_diff(row: Mapping[str, Any]) -> str:
    return "\n".join(f["patch"] for f in row["files"])


def emit_rows(row: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The five SFT rows for one slice; ``skipped`` names a dropped format and why."""
    if row.get("schema") not in (None, SCHEMA_SLICE):
        raise Refused(f"{row.get('slice_id')}: schema {row.get('schema')!r} is not {SCHEMA_SLICE!r}")
    if not row.get("title") or not row.get("files"):
        return [], {"slice": "no task text or no diff"}
    task, out, skipped = _task_prompt(row), [], {}
    sid, gran = row["slice_id"], row.get("granularity", "pr")

    def add(fmt: str, user: str, answer: str) -> None:
        out.append({"schema": SCHEMA_ROW, "slice_id": sid, "granularity": gran, "format": fmt,
                    "messages": [{"role": "user", "content": user},
                                 {"role": "assistant", "content": answer}]})

    add("whole", task + "\n\nProduce the complete patch.", _full_diff(row))

    halves = _split_change(row)
    add("resume", task + "\n\nWork on the change stopped mid-way. The part done so far:\n\n"
        f"```diff\n{halves[0]}\n```", halves[1])

    steps = [f"{i}. edit {f['path']} — {len(_hunks(f['patch']))} hunk(s)"
             for i, f in enumerate(row["files"], 1)]
    add("plan", task + "\n\nPlan the change before writing code: name the files to touch in order.",
        "\n".join(steps))

    candidates = row.get("repo_files") or []
    if candidates:
        add("discover", task + "\n\nThe repository's files:\n" + "\n".join(candidates) +
            "\n\nName the paths the change touches.",
            "\n".join(f["path"] for f in row["files"]))
    else:
        skipped["discover"] = "no candidate file list"

    old, new = _pre_post(row)
    if old.strip():
        add("repair", task + "\n\nThe code in place is broken:\n\n```\n" + old + "\n```", new)
    else:
        skipped["repair"] = "pure addition, nothing broken to repair"
    return out, skipped


def _split_change(row: Mapping[str, Any]) -> tuple[str, str]:
    """The change's first half for ``resume``: by file, then by hunk, then by line."""
    files = [f["patch"] for f in row["files"]]
    if len(files) > 1:
        mid = len(files) // 2 or 1
        return "\n".join(files[:mid]), "\n".join(files[mid:])
    lines = files[0].splitlines()
    mid = len(lines) // 2 or 1
    return "\n".join(lines[:mid]), "\n".join(lines[mid:])


def _pre_post(row: Mapping[str, Any]) -> tuple[str, str]:
    """The old- and new-side code of the slice, one labelled block per file."""
    olds, news = [], []
    for f in row["files"]:
        before, after, in_hunk = [], [], False
        for line in f["patch"].splitlines():
            if line.startswith("@@") or line.startswith("diff --git "):
                in_hunk = line.startswith("@@")
            elif not in_hunk:
                continue
            elif line.startswith("-"):
                before.append(line[1:])
            elif line.startswith("+"):
                after.append(line[1:])
            elif line.startswith(" "):
                before.append(line[1:])
                after.append(line[1:])
        if before:
            olds.append(f"--- {f['path']} ---\n" + "\n".join(before))
        if after:
            news.append(f"--- {f['path']} ---\n" + "\n".join(after))
    return "\n\n".join(olds), "\n\n".join(news)


# ---- joint long/short mix ---------------------------------------------------------------------

def row_chars(row: Mapping[str, Any]) -> int:
    messages = row.get("messages") or []
    return sum(len(str(m.get("content") or "")) for m in messages if isinstance(m, dict))


def joint_mix(rows: Sequence[Mapping[str, Any]], *, long_chars: int = 8192,
              long_share: float = 0.25, seed: int = 0) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    """Interleave long and short rows at ``long_share`` by a deterministic credit
    schedule: every emitted position accrues ``long_share`` of credit and a long
    row is emitted whenever credit reaches one. When a pool runs out the other
    drains in order — the achieved share is reported, never fudged."""
    if not 0 < long_share < 1:
        raise Refused(f"--long-share {long_share} is not in (0, 1)")
    rng = random.Random(seed)
    pools = {"long": [r for r in rows if row_chars(r) >= long_chars],
             "short": [r for r in rows if row_chars(r) < long_chars]}
    for pool in pools.values():
        rng.shuffle(pool)
    order, credit = [], 0.0
    while pools["long"] or pools["short"]:
        credit += long_share
        want_long = credit >= 1.0
        if want_long and pools["long"]:
            order.append(pools["long"].pop(0))
            credit -= 1.0
        elif pools["short"]:
            order.append(pools["short"].pop(0))
        elif pools["long"]:
            order.append(pools["long"].pop(0))
    achieved = sum(row_chars(r) >= long_chars for r in order) / len(order) if order else 0.0
    report = {"schema": "selfforge-joint-mix/1", "seed": seed, "long_chars": long_chars,
              "target_long_share": long_share, "achieved_long_share": round(achieved, 4),
              "rows": len(order), "long_rows": sum(row_chars(r) >= long_chars for r in order),
              "short_rows": sum(row_chars(r) < long_chars for r in order),
              "by_format": dict(Counter(r.get("format", "?") for r in order))}
    return order, report


# ---- cli --------------------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="repo_curriculum", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("slice", help="git history -> slices.jsonl")
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--range", dest="rev_range", default=None)
    p.add_argument("--granularity", choices=GRANULARITIES + ("all",), default="pr")
    p.add_argument("--max-slices", type=int, default=None)
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("emit", help="slices -> 5-format curriculum.jsonl")
    p.add_argument("--slices", required=True, type=Path)
    p.add_argument("--formats", default=",".join(FORMATS))
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("mix", help="curriculum -> joint long/short train mix")
    p.add_argument("--in", dest="inputs", required=True, nargs="+", type=Path)
    p.add_argument("--long-chars", type=int, default=8192)
    p.add_argument("--long-share", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--holdout", type=int, default=0,
                   help="last N mixed rows go to valid.jsonl instead of train.jsonl")
    p.add_argument("--outdir", required=True, type=Path)
    args = ap.parse_args(argv)

    try:
        if args.cmd == "slice":
            slices, skipped = commit_slices(args.repo, args.rev_range, args.granularity, args.max_slices)
            if not slices:
                raise Refused("no slices produced: " + ", ".join(f"{k}={v}" for k, v in skipped.items()))
            _write_jsonl(args.out, slices)
            print(json.dumps({"slices": len(slices), "skipped": dict(skipped), "out": str(args.out)}))
        elif args.cmd == "emit":
            wanted = set(args.formats.split(","))
            unknown = wanted - set(FORMATS)
            if unknown:
                raise Refused(f"unknown formats: {', '.join(sorted(unknown))}")
            rows, skipped = [], Counter()
            for s in _read_jsonl(args.slices):
                emitted, why = emit_rows(s)
                rows += [r for r in emitted if r["format"] in wanted]
                for fmt, reason in why.items():
                    skipped[f"{fmt}: {reason}"] += 1
            if not rows:
                raise Refused("no curriculum rows emitted: " +
                              ", ".join(f"{k}={v}" for k, v in skipped.items()))
            _write_jsonl(args.out, rows)
            print(json.dumps({"rows": len(rows), "by_format": dict(Counter(r["format"] for r in rows)),
                              "skipped": dict(skipped), "out": str(args.out)}))
        else:
            rows = [r for path in args.inputs for r in _read_jsonl(path)]
            if not rows:
                raise Refused("no input rows")
            mixed, report = joint_mix(rows, long_chars=args.long_chars,
                                      long_share=args.long_share, seed=args.seed)
            train, valid = (mixed[:-args.holdout] if args.holdout else mixed,
                            mixed[-args.holdout:] if args.holdout else [])
            _write_jsonl(args.outdir / "train.jsonl", train)
            if args.holdout:
                _write_jsonl(args.outdir / "valid.jsonl", valid)
            report["sha256"] = {
                name: hashlib.sha256((args.outdir / name).read_bytes()).hexdigest()
                for name in ("train.jsonl", "valid.jsonl") if (args.outdir / name).exists()}
            (args.outdir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
            print(json.dumps(report))
        return 0
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
