#!/usr/bin/env python3
"""OptBench-Apple publish gate: stage, schema-validate and upload the HF dataset (#15987).

The pipeline is fail-closed, in order:

1. **Stage** — ``optbench_apple_hf.export_hf_dataset`` writes the publish-ready
   layout (``data/public_benchmark.jsonl`` + parquet shard, per-task dirs,
   LICENSE, README card, ``MANIFEST.json`` sha256 receipt).
2. **Validate** — the export's own schema check plus an independent
   ``validate_public_jsonl`` replay that requires the written JSONL to be
   row-for-row identical to the pinned manifest. Any failed gate exits
   non-zero and ``--upload`` never fires — a bad artifact cannot publish.
3. **Upload** (only with ``--upload``) — ``huggingface_hub`` pushes the
   staged tree to ``joshuaswarren/OptBench-Apple``. The hub is a lazy import
   so the staging + validation gate runs on boxes without ``datasets``.

``--dry-run`` runs the identical gate in a throwaway staging dir: same
export, same validation, same receipt — but nothing lands at ``--out`` and
no network call is ever made; an ``--upload`` under dry-run reports
``skipped`` in the receipt instead of pushing.

Usage:
    python3 scripts/publish_optbench_apple.py --dry-run
    python3 scripts/publish_optbench_apple.py --out exports/optbench-apple
    python3 scripts/publish_optbench_apple.py --out exports/optbench-apple --upload
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optbench_apple_hf as hf_export  # noqa: E402

SCHEMA = "optbench-apple-publish/1"
DEFAULT_OUT = Path("exports/optbench-apple")
DEFAULT_REPO = hf_export.HF_REPO


def _hub_upload(folder: Path, repo: str) -> str:
    """Push the staged folder to the hub; returns the commit URL."""
    from huggingface_hub import HfApi  # lazy: datasets/hub are optional deps
    api = HfApi()
    return str(api.upload_folder(
        folder_path=str(folder), repo_id=repo, repo_type="dataset"))


def run_publish(
    out_dir: str | Path,
    *,
    dry_run: bool = False,
    upload: bool = False,
    repo: str = DEFAULT_REPO,
    uploader: Callable[[Path, str], str] = _hub_upload,
) -> dict[str, Any]:
    """Stage, validate and (optionally) upload. Returns the publish receipt."""
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "dry_run": bool(dry_run), "repo": repo,
        "out_dir": str(out_dir), "upload": None, "ok": False,
    }

    def _gate(stage: Path) -> dict[str, Any]:
        export = hf_export.export_hf_dataset(stage)
        check = hf_export.validate_public_jsonl(
            stage / "data" / "public_benchmark.jsonl")
        receipt["export"] = export
        receipt["validation"] = check
        problems = []
        if not check.get("ok"):
            where = check.get("first_bad_row")
            problems.append("validation refused the staged jsonl"
                            + (f" at row {where}" if where is not None else ""))
        if "validation_ok" not in export:
            # an export result without the verdict is a shape change, not a
            # pass: guessing True would publish whatever went wrong
            problems.append("export result carried no validation_ok; refusing to guess")
        elif not export.get("validation_ok"):
            problems.append("export failed")
        rows = check.get("rows", export.get("rows"))
        if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
            # validate_public_jsonl ok=True says the file parses, not that it
            # has content: a syntactically valid empty export must not upload
            problems.append(f"staged export has {rows!r} rows; refusing to publish an empty benchmark")
        receipt["refusal"] = "; ".join(problems) if problems else None
        receipt["ok"] = not problems
        return receipt

    if dry_run:
        with tempfile.TemporaryDirectory(prefix="optbench-apple-dryrun-") as td:
            _gate(Path(td))
        receipt["staging"] = "ephemeral"
    else:
        _gate(Path(out_dir))
        receipt["staging"] = str(out_dir)

    if upload and not dry_run and receipt["ok"]:
        try:
            receipt["upload"] = {
                "status": "uploaded",
                "commit_url": uploader(Path(receipt["staging"]), repo),
            }
        except Exception as exc:  # hub errors surface in the receipt, not a traceback
            receipt["upload"] = {"status": "error", "error": str(exc)}
            receipt["ok"] = False
    else:
        reason = ("dry-run" if dry_run else
                  "validation failed" if not receipt["ok"] else "not requested")
        receipt["upload"] = {"status": "skipped", "reason": reason}
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OptBench-Apple HF publish gate")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help=f"staging dir for the export (default: {DEFAULT_OUT})")
    ap.add_argument("--upload", action="store_true",
                    help=f"push the staged tree to {DEFAULT_REPO} after validation")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="HF dataset repo id")
    ap.add_argument("--dry-run", action="store_true",
                    help="full export + validation in a temp dir; writes nothing, uploads nothing")
    args = ap.parse_args(argv)

    try:
        receipt = run_publish(args.out, dry_run=args.dry_run,
                              upload=args.upload, repo=args.repo)
    except (OSError, ValueError) as exc:
        # a refused staging dir or unreadable export is a gate failure with a
        # message, not a traceback; nothing uploads either way
        print(f"publish_optbench_apple: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
