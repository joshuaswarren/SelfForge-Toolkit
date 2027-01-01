#!/usr/bin/env python3
"""CI gate: every ``formal_lan`` math task needs a real Lean 4 kernel receipt.

Finds every ``selfforge-math-suite/1`` manifest in the repository, and for
each split holding a task with ``"verification": "formal_lan"`` runs
``math_eval.py`` on the ``responses.jsonl`` next to the manifest in a fresh
Lake workspace. Nothing is taken from a committed receipt: Lean checks each
proof in this run, and ``--check-dir`` additionally requires the committed
receipts to match what this run produced, byte for byte.

A marked task with no recorded proof, a refused proof, or no Lean toolchain
fails the gate. So does finding no marked task at all: a gate with nothing to
check proves nothing.

Exit codes: 0 pass, 44 refuse/fail, 3 inconclusive (e.g. no ``lake``).

Usage:
    python3 scripts/math_formal_gate.py --out-dir out \\
        --check-dir data/receipts/math_formal
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import math_eval  # noqa: E402

RESPONSES = "responses.jsonl"

# No Mathlib: the pinned CI toolchain is bare Lean 4.
LAKEFILE = """import Lake
open Lake DSL

package selfforge_math_eval

lean_lib Submission
"""


# Directories a suite manifest is never found in on a filesystem walk, on top
# of what ``.gitignore`` names. The git listing leaves these out for us; the
# walk has to say so itself or it would grade a venv's copy of a suite. This is
# a floor, not the whole rule: an export that carries no ``.gitignore`` still
# skips the model and run trees that must never hold a graded manifest.
_WALK_SKIP = frozenset({
    ".git", "__pycache__", ".venv", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".tox", "node_modules", "vendor", "runs", "models",
    "squeal-parts",
})

# Nested run trees that must stay out of a walk even with no `.gitignore` to
# read. Kept as components so they are matched with the same anchored rule the
# parsed entries use.
_WALK_SKIP_PATHS = frozenset({("data", "run")})


def _ignored_dirs(root: Path) -> frozenset[tuple[tuple[str, ...], bool]]:
    """``.gitignore`` directory entries as ``(components, anchored)`` pairs.

    The walk cannot evaluate gitignore patterns in full -- and does not try.
    It honours the form that actually hides a suite in practice: a *directory*
    entry, a line ending in ``/``. Each entry is kept as components plus whether
    git would anchor it at the repository root, because git treats these three
    differently and flattening them silently grades the wrong trees:

    * ``build/``    -- no slash, applies at every depth;
    * ``a/b/``      -- has a slash, anchored at the root;
    * ``/build/``   -- a leading slash, anchored at the root too (stripping it
      and then treating the entry as depth-free would hide ``sub/build/``,
      which git does not ignore).

    A line ending in ``/`` describes a directory, so it never hides a *file*
    that happens to share the name: ``manifest.json/`` ignores the directory
    ``manifest.json``, not the suite file ``manifest.json``.
    """
    try:
        text = (root / ".gitignore").read_text(encoding="utf-8")
    except OSError:
        return frozenset()
    dirs = set()
    for line in text.splitlines():
        entry = line.strip()
        if not entry or entry.startswith(("#", "!")) or not entry.endswith("/"):
            continue
        body = entry.rstrip("/")
        anchored = "/" in body
        parts = tuple(p for p in body.split("/") if p)
        if parts:
            dirs.add((parts, anchored))
    return frozenset(dirs)


def _hidden(rel_parts: tuple[str, ...],
            ignored: frozenset[tuple[tuple[str, ...], bool]]) -> bool:
    """Does ``.gitignore`` exclude the *file* at ``rel_parts``?

    ``rel_parts`` includes the filename, so an entry is compared against the
    leading path components only -- a directory entry never matches the file it
    names. Three git rules, all needed:

    * a **bare** entry (``build/``) carries no slash and applies at every
      depth -- ``sub/build/`` is ignored too;
    * a **nested** entry (``data/run/``) is anchored at the repository root, so
      it matches only as a leading prefix;
    * a **leading-slash** entry (``/build/``) is anchored as well, and must not
      become depth-free when the slash is stripped.
    """
    dirs = rel_parts[:-1]
    for entry, anchored in ignored:
        if not anchored:
            if entry[0] in dirs or dirs[:len(entry)] == entry:
                return True
        elif dirs[:len(entry)] == entry:
            return True
    return False


def _is_suite(path: Path) -> bool:
    """Is ``path`` a ``selfforge-math-suite/1`` manifest?"""
    try:
        return f'"{math_eval.SUITE_SCHEMA}"' in path.read_text(
            encoding="utf-8", errors="replace")
    except OSError:
        return False


def _walk_suites(root: Path) -> list[Path]:
    """Suite manifests under ``root`` without git: a source export, not a clone."""
    ignored = _ignored_dirs(root) | frozenset(
        (entry, True) for entry in _WALK_SKIP_PATHS)
    found = []
    for path in root.rglob("*.json"):
        parts = path.relative_to(root).parts
        if not _WALK_SKIP.intersection(parts) and not _hidden(parts, ignored):
            if _is_suite(path):
                found.append(path)
    return sorted(found)


def find_suites(root: Path) -> list[Path]:
    """Every suite manifest git knows about or would add under ``root``.

    Falls back to a filesystem walk when ``root`` is not a git checkout -- a
    source tarball or an exported subtree, which is how a reader reproduces a
    run without cloning. A gate that refused to run because the tree was
    unpacked instead of cloned would be a gate that cannot be reproduced.

    The two listings are not identical, and the difference is stated rather
    than papered over: git honours every ``.gitignore`` pattern, the walk only
    the bare ``name/`` form plus a fixed tooling set. A suite hidden behind a
    glob or a negation would be found in a checkout and missed in an export.
    No suite in this repository is in that position -- a test pins that both
    listings return the same files here -- so an export reproduces the same
    gate, and a future tree that does not will fail that test rather than
    silently grade less.
    """
    try:
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
             "--", "*.json"],
            cwd=root, check=True, capture_output=True, text=True).stdout
        paths = sorted({root / rel for rel in listed.split("\0") if rel})
    except (OSError, subprocess.CalledProcessError):
        paths = _walk_suites(root)
    return [p for p in paths if p.is_file() and _is_suite(p)]


def formal_splits(manifest: Path) -> list[str]:
    """Splits of ``manifest`` that hold at least one formal task.

    Raises ``ValueError`` on a manifest that is malformed in any way: a mark
    that cannot be read must not be a mark that is skipped.
    """
    suite = json.loads(manifest.read_text(encoding="utf-8"))
    refusals = math_eval.check_suite(suite, manifest.parent)
    if refusals:
        raise ValueError("; ".join(refusals))
    return sorted({t["split"] for t in suite["tasks"]
                   if t.get("verification") in math_eval.FORMAL_MARKS})


def run_gate(root: Path, out_dir: Path, check_dir: Path | None = None) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    codes, produced = [], set()
    for manifest in find_suites(root):
        rel = manifest.relative_to(root)
        try:
            splits = formal_splits(manifest)
        except ValueError as e:
            print(f"[formal-gate] FAIL {rel}: {e}", file=sys.stderr)
            codes.append(math_eval.REFUSE)
            continue
        for split in splits:
            name = f"{'_'.join(rel.with_suffix('').parts)}.{split}.json"
            produced.add(name)
            out = out_dir / name
            with tempfile.TemporaryDirectory(prefix="math-formal-") as tmp:
                workspace = Path(tmp)
                (workspace / "lakefile.lean").write_text(LAKEFILE,
                                                         encoding="utf-8")
                rc = math_eval.main([
                    "--suite", str(manifest), "--split", split,
                    "--responses", str(manifest.parent / RESPONSES),
                    "--workspace", str(workspace), "--out", str(out)])
            if rc == 0 and check_dir is not None:
                committed = check_dir / name
                if (not committed.is_file()
                        or committed.read_bytes() != out.read_bytes()):
                    print(f"[formal-gate] {committed} is missing or stale; "
                          f"commit the receipt this run wrote to {out}",
                          file=sys.stderr)
                    rc = math_eval.REFUSE
            print(f"[formal-gate] {'PASS' if rc == 0 else 'FAIL'} {rel} "
                  f"split={split} exit={rc}")
            codes.append(rc)
    if check_dir is not None:
        for p in sorted(check_dir.glob("*.json")):
            if p.name not in produced:
                print(f"[formal-gate] FAIL {p}: no formal task produces this "
                      "receipt", file=sys.stderr)
                codes.append(math_eval.REFUSE)
    if not produced and not codes:
        print("[formal-gate] FAIL: no task is marked formal_lan",
              file=sys.stderr)
        return math_eval.REFUSE
    if math_eval.REFUSE in codes:
        return math_eval.REFUSE
    return max(codes)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path,
                    default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="where this run's receipts are written")
    ap.add_argument("--check-dir", type=Path,
                    help="committed receipts that must match this run")
    a = ap.parse_args(argv)
    return run_gate(a.root.resolve(), a.out_dir, a.check_dir)


if __name__ == "__main__":
    sys.exit(main())
