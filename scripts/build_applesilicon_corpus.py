#!/usr/bin/env python3
"""build_applesilicon_corpus.py -- #13975 Apple Silicon specialist corpus.

Collects our merged M5/M6 work for LoRA training: every commit reachable
from --ref (default origin/main) since --since (full message; the diff
bodies are not included -- patches blew the row size past what a
specialist tune can absorb) plus tracked receipts/ blobs at that same
ref, up to --max-receipt-bytes. Does not checkout; side branches and
untracked working-tree receipts are excluded unless merged into --ref.

Rows are JSONL: {"repo", "kind": "commit"|"receipt", "id"/"path",
"date"?, "title"?, "text"}. Duplicate (kind, repo, id/path) rows are
dropped; --match keeps only rows whose title/text match the regex.

Usage:
    python3 scripts/build_applesilicon_corpus.py --out corpus.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_REPOS = {
    "omarchy-mlx": Path.home() / "src/omarchy-mlx",
    "omarchy-ane": Path.home() / "src/omarchy-ane",
    "mesa-1": Path.home() / "src/mesa-1",
    "coreglass": Path.home() / "src/coreglass",
}
DEFAULT_SINCE = "2026-09-01"
DEFAULT_REF = "origin/main"
DEFAULT_RECEIPT_CAP = 16 * 1024


def _git(root: Path, *args, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=root, check=check,
                          capture_output=True, text=True)


def _git_stdout(root: Path, *args) -> str:
    return _git(root, *args).stdout or ""


def _git_bytes(root: Path, *args, check: bool = True) -> bytes:
    p = subprocess.run(["git", *args], cwd=root, check=check,
                       capture_output=True)
    return p.stdout or b""


def resolve_ref(root: Path, ref: str) -> str | None:
    """Resolve a named ref to a commit object; None if missing or ambiguous."""
    p = _git(root, "rev-parse", "--verify", "--end-of-options",
             f"{ref}^{{commit}}", check=False)
    if p.returncode != 0:
        return None
    return (p.stdout or "").strip()


def _iter_ls_tree_blobs(root: Path, ref: str, prefix: str):
    """Yield (mode, oid, size, path) for blobs under prefix at ref."""
    data = _git_bytes(root, "ls-tree", "-r", "-l", "-z", ref, "--", prefix)
    for entry in data.split(b"\0"):
        if not entry or b"\t" not in entry:
            continue
        meta, _, raw_path = entry.partition(b"\t")
        parts = meta.split()
        if len(parts) < 4:
            continue
        mode, typ, oid, size_s = parts[0], parts[1], parts[2], parts[3]
        if typ != b"blob":
            continue
        if not mode.startswith(b"100"):
            continue  # regular file only (100644/100755)
        path = raw_path.decode("utf-8", errors="surrogateescape")
        yield mode.decode(), oid.decode(), int(size_s), path


def commit_rows(root: Path, since: str, ref: str, repo_name: str) -> list[dict]:
    # \x1e separates records, \x00 separates fields, so multi-line
    # bodies stay inside one row.
    out = _git_stdout(root, "log", ref, f"--since={since}", "--date=short",
                       "--pretty=format:%x1e%H%x00%ad%x00%s%x00%b")
    rows = []
    for rec in out.split("\x1e"):
        if not rec.strip():
            continue
        sha, date, title, *body = rec.split("\x00", 3)
        text = title if not body else title + "\n" + body[0].strip()
        rows.append({"repo": repo_name, "kind": "commit", "id": sha,
                     "date": date, "title": title, "text": text})
    return rows


def _receipt_blob_ok(raw: bytes, cap: int) -> bool:
    if len(raw) > cap or b"\x00" in raw:
        return False
    ctrl = sum(b < 9 or 13 < b < 32 or b == 127 for b in raw)
    return not (raw and ctrl / len(raw) > 0.02)


def receipt_rows(root: Path, cap: int, ref: str, repo_name: str
                 ) -> tuple[list[dict], int]:
    rows, skipped = [], 0
    blobs = sorted(_iter_ls_tree_blobs(root, ref, "receipts/"),
                   key=lambda t: t[3])
    for _mode, oid, size, relpath in blobs:
        if size > cap:
            skipped += 1
            continue
        p = subprocess.run(["git", "cat-file", "blob", oid], cwd=root,
                           capture_output=True, check=False)
        if p.returncode != 0:
            skipped += 1
            continue
        raw = p.stdout or b""
        if not _receipt_blob_ok(raw, cap):
            skipped += 1
            continue
        rows.append({"repo": repo_name, "kind": "receipt", "path": relpath,
                     "text": raw.decode("utf-8", errors="replace")})
    return rows, skipped


def filter_rows(rows: list[dict], match: str) -> list[dict]:
    if not match:
        return rows
    rx = re.compile(match)
    return [r for r in rows
            if rx.search(r.get("title", "")) or rx.search(r.get("text", ""))]


def dedup(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in rows:
        key = (r["kind"], r["repo"], r.get("id") or r.get("path"))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", action="append", default=[],
                    help="name=root (repeatable; default: the four "
                         "M5/M6 program repos under ~/src)")
    ap.add_argument("--since", default=DEFAULT_SINCE)
    ap.add_argument("--ref", default=DEFAULT_REF,
                    help="git ref for commits and tracked receipts "
                         f"(default: {DEFAULT_REF})")
    ap.add_argument("--match", default="",
                    help="regex; keep only rows matching it")
    ap.add_argument("--max-receipt-bytes", type=int,
                    default=DEFAULT_RECEIPT_CAP)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    # --repo replaces the default set entirely; merging would quietly walk
    # every real repo on top of the caller's picks.
    repos = {}
    for spec in a.repo:
        name, _, root = spec.partition("=")
        if not root:
            ap.error(f"--repo {spec}: expected name=root")
        repos[name] = Path(root).expanduser()
    if not repos:
        repos = DEFAULT_REPOS

    bad = [n for n, r in repos.items()
           if not (r / ".git").exists() and not (r / ".git").is_dir()]
    if bad:
        print(f"refusing: not a git repo (or missing): {', '.join(bad)}",
              file=sys.stderr)
        return 2

    rows: list[dict] = []
    skipped = 0
    for name, root in sorted(repos.items()):
        resolved = resolve_ref(root, a.ref)
        if resolved is None:
            print(f"refusing: ref {a.ref!r} not found in {name}",
                  file=sys.stderr)
            return 2
        # Pin both walks to the same commit object (named ref may move).
        crows = commit_rows(root, a.since, resolved, name)
        rrows, nskip = receipt_rows(root, a.max_receipt_bytes, resolved, name)
        skipped += nskip
        rows += crows + rrows
        print(f"[{name}@{resolved[:7]}] {len(crows)} commits, "
              f"{len(rrows)} receipts")
    rows = dedup(filter_rows(rows, a.match))

    with a.out.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {a.out}"
          + (f" ({skipped} receipts skipped: too big or unreadable)"
             if skipped else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
