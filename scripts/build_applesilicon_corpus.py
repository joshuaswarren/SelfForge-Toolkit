#!/usr/bin/env python3
"""build_applesilicon_corpus.py -- #13975 Apple Silicon specialist corpus.

Collects our merged M5/M6 work for LoRA training: every commit on the
current branch since --since (full message; the diff bodies are not
included -- patches blew the row size past what a specialist tune can
absorb) plus each repo's receipts/ files up to --max-receipt-bytes.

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
DEFAULT_RECEIPT_CAP = 16 * 1024


def _git(root: Path, *args) -> str:
    p = subprocess.run(["git", *args], cwd=root, check=True,
                       capture_output=True, text=True)
    return p.stdout or ""


def commit_rows(root: Path, since: str) -> list[dict]:
    # \x1e separates records, \x00 separates fields, so multi-line
    # bodies stay inside one row.
    out = _git(root, "log", f"--since={since}", "--date=short",
               "--pretty=format:%x1e%H%x00%ad%x00%s%x00%b")
    rows = []
    for rec in out.split("\x1e"):
        if not rec.strip():
            continue
        sha, date, title, *body = rec.split("\x00", 3)
        text = title if not body else title + "\n" + body[0].strip()
        rows.append({"repo": root.name, "kind": "commit", "id": sha,
                     "date": date, "title": title, "text": text})
    return rows


def receipt_rows(root: Path, cap: int) -> tuple[list[dict], int]:
    rec = root / "receipts"
    if not rec.is_dir():
        return [], 0
    rows, skipped = [], 0
    for p in sorted(rec.rglob("*")):
        if not p.is_file():
            continue
        try:
            raw = p.read_bytes()
        except OSError:
            skipped += 1
            continue
        if len(raw) > cap or b"\x00" in raw:
            skipped += 1
            continue
        ctrl = sum(b < 9 or 13 < b < 32 or b == 127 for b in raw)
        if raw and ctrl / len(raw) > 0.02:
            skipped += 1  # binary masquerading as text (.npy, .bin, ...)
            continue
        rows.append({"repo": root.name, "kind": "receipt",
                     "path": str(p.relative_to(root)),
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
        crows = commit_rows(root, a.since)
        rrows, nskip = receipt_rows(root, a.max_receipt_bytes)
        skipped += nskip
        rows += crows + rrows
        print(f"[{name}] {len(crows)} commits, {len(rrows)} receipts")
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
