"""Build tasks from merged GitHub PRs and verified local diffs."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import PurePosixPath
from statistics import median
from typing import TypeGuard
from urllib.parse import quote

from .reverse_query import QueryWriter, check_public

REPO = re.compile(r"[\w-]+/[A-Za-z0-9_][A-Za-z0-9_.-]*", re.ASCII)
COMMIT = re.compile(r"[a-f0-9]{40}")


def text(value) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def check_names(names):
    if not isinstance(names, list) or not names or not all(map(text, names)) or len(set(names)) != len(names):
        raise ValueError("required_checks must be a nonempty list of distinct check names")
    return names


def _source_spec(spec):
    repo = spec.get("repo") if isinstance(spec, dict) else None
    if not isinstance(repo, str) or REPO.fullmatch(repo) is None:
        raise ValueError("deliverable needs a GitHub owner/repo")
    pr, check = spec.get("pr"), spec.get("source_check")
    if type(pr) is not int or pr < 1 or not text(check):
        raise ValueError("deliverable needs a positive PR number and a named source_check")
    return repo, pr, check


def _verified_commit(metadata, check):
    if not isinstance(metadata, dict) or metadata.get("state") != "MERGED":
        raise ValueError("deliverable is not a verified merged PR")
    rollup = metadata.get("statusCheckRollup") or []
    results = {c.get("conclusion") for c in rollup if c.get("name") == check}
    results.discard("CANCELLED")
    merge = metadata.get("mergeCommit") or {}
    oid = merge.get("oid", "")
    if results != {"SUCCESS"} or not COMMIT.fullmatch(oid):
        raise ValueError("deliverable lacks a verified merge commit and successful source check")
    return oid


def _artifact(repo, pr, path, oid, files, github):
    if path is None:
        return github(["pr", "diff", str(pr), "--repo", repo])
    if (not text(path) or PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts
            or path not in {file["path"] for file in files}):
        raise ValueError("artifact path must be a changed repository file in the merged PR")
    return github(["api", f"repos/{repo}/contents/{quote(path)}?ref={oid}",
                   "-H", "Accept: application/vnd.github.raw+json"])


def _validate_diff(diff: str) -> None:
    # Parse hunks without applying the patch, reading the target files, or altering the index.
    if not diff.startswith(("diff --git ", "--- ")) or re.search(r"^\+(?:<<<<<<<|=======|>>>>>>>)", diff, re.M):
        raise ValueError("expected a clean unified diff")
    result = subprocess.run(["git", "apply", "--numstat", "--no-index", "-"], input=diff.encode(),
                            capture_output=True, timeout=30)
    stats = result.stdout.splitlines()
    if result.returncode or not stats or any(not re.match(rb"(?!0\t0\t)\d+\t\d+\t", line) for line in stats):
        raise ValueError("expected a clean text diff with valid hunks")


def _local_diff(spec):
    if set(spec) != {"kind", "diff", "verification", "required_checks"}:
        raise ValueError("a local deliverable needs only kind, diff, verification and required_checks")
    kind, diff, receipt = spec["kind"], spec["diff"], spec["verification"]
    if kind not in ("kernel_patch", "config_diff") or not text(diff) or not isinstance(receipt, dict):
        raise ValueError("expected a verified kernel_patch or config_diff")
    repo, base, check = receipt.get("repo"), receipt.get("base_commit"), receipt.get("source_check")
    if (not text(repo) or not REPO.fullmatch(repo) or not text(base) or not COMMIT.fullmatch(base)
            or not text(check) or receipt.get("conclusion") != "SUCCESS"
            or receipt.get("sha256") != hashlib.sha256(diff.encode()).hexdigest()):
        raise ValueError("expected a verified source check, pinned checkout and matching diff digest")
    _validate_diff(diff)
    return {"repo": repo, "base_commit": base, "source_check": check,
            "kind": kind, "sha256": receipt["sha256"]}, diff


def _deliverable(spec, github):
    if isinstance(spec, dict) and spec.keys() & {"kind", "diff", "verification"}:
        return _local_diff(spec)
    repo, pr, check = _source_spec(spec)
    metadata = json.loads(github(["pr", "view", str(pr), "--repo", repo,
                                  "--json", "state,mergeCommit,files,statusCheckRollup"]))
    oid = _verified_commit(metadata, check)
    parents = json.loads(github(["api", f"repos/{repo}/git/commits/{oid}"])).get("parents", [])
    # shortcut: first parent assumes merge/squash or single-commit rebase; require an explicit base for larger rebases.
    base = parents[0].get("sha", "") if parents else ""
    if not COMMIT.fullmatch(base) or base == oid:
        raise ValueError("deliverable lacks a verified pre-merge parent commit")
    path = spec.get("path")
    artifact = _artifact(repo, pr, path, oid, metadata.get("files", []), github)
    if not text(artifact):
        raise ValueError("empty verified deliverable")
    source = {"repo": repo, "pr": pr, "merge_commit": oid, "base_commit": base, "source_check": check}
    if path is not None:
        source["path"] = path
    return source, artifact


def reverse_queries(manifest, seed_prompts, generate, github, *, candidates=1):
    """Return task rows and measured word-count stats; never export the oracle or seeds."""
    writer = QueryWriter(seed_prompts, generate, candidates)
    if isinstance(manifest, dict):
        manifest = manifest.get("deliverables")
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("deliverable manifest must be a nonempty JSON array")
    tasks = []
    for spec in manifest:
        source, artifact = _deliverable(spec, github)
        checks = check_names(spec.get("required_checks"))
        for value in (*source.values(), *checks):
            if isinstance(value, str):
                check_public(value)
        tasks.append({"source": source, "query": writer.write(artifact), "required_checks": checks})
    return tasks, {"queries": len(tasks), "median_words": median(len(t["query"].split()) for t in tasks)}
