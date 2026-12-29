#!/usr/bin/env python3
"""Colab G4 notebook entry point for the scheduled SelfForge training trigger.

The external ``colab-g4`` scheduler runs this file in the notebook runtime. It
only delegates to ``gen6_pipeline.py`` so the notebook cannot drift away from
the reviewed stage-chain implementation. ``--dry-run`` maps to the pipeline's
``--dryrun`` rehearsal: preflight checks and the launch plan are real, while no
training, upload, or promotion step is executed.
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "scripts" / "gen6_pipeline.py"


def build_command(args: argparse.Namespace) -> list[str]:
    cmd = [
        sys.executable,
        str(PIPELINE),
        "--ttsp-gate",
        str(args.ttsp_gate),
        "--corpus",
        str(args.corpus),
        "--work-root",
        str(args.work_root),
        "--model",
        args.model,
    ]
    if args.hf_repo:
        cmd += ["--hf-repo", args.hf_repo]
    cmd += ["--disk-need-gb", str(args.disk_need_gb)]
    if args.skip_gpu_check:
        cmd.append("--skip-gpu-check")
    if args.allow_root_disk:
        cmd.append("--allow-root-disk")
    if not args.upload:
        cmd.append("--no-upload")
    if not args.gguf:
        cmd.append("--no-gguf")
    if args.paid_fallback_usd is not None:
        cmd += ["--paid-fallback-usd", args.paid_fallback_usd]
    if args.dry_run:
        cmd.append("--dryrun")
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ttsp-gate", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--hf-repo", default="")
    parser.add_argument("--disk-need-gb", type=float, default=120.0)
    parser.add_argument("--skip-gpu-check", action="store_true")
    parser.add_argument("--allow-root-disk", action="store_true")
    parser.add_argument("--upload", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gguf", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--paid-fallback-usd",
        help="exact paid fallback cost forwarded to the promotion gate; use 0 for the free fallback",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="run the pipeline's dry-run rehearsal without training or publishing",
    )
    args = parser.parse_args(argv)
    cmd = build_command(args)
    print(f"[colab-g4] notebook invoking training pipeline: {shlex.join(cmd)}")
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
