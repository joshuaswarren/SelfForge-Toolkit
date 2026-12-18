#!/usr/bin/env python3
"""Heretic directional abliteration plan + driver for Muse-Glimmer-1.5-30B (#14216).

Architecture: 52 decoder layers — 39 sliding_attention (SWA) + 13 full_attention
(NoPE global), from meta-models/Muse-Glimmer-1.5-30B config.json.

Uses the upstream `heretic-llm` CLI when installed; this module validates
layer typing, emits layer plans for audits, and dry-runs invocation argv.

Usage:
    python3 scripts/muse_glimmer_heretic_abliterate.py layer-plan --config config.json
    python3 scripts/muse_glimmer_heretic_abliterate.py heretic-cmd meta-models/Muse-Glimmer-1.5-30B
    python3 scripts/muse_glimmer_heretic_abliterate.py test
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "muse-glimmer-heretic-plan/1"
DEFAULT_MODEL = "meta-models/Muse-Glimmer-1.5-30B"
CONFIG_URL = f"https://huggingface.co/{DEFAULT_MODEL}/resolve/main/config.json"
SWA = "sliding_attention"
FULL = "full_attention"


def fetch_config(model_id: str = DEFAULT_MODEL) -> dict:
    url = f"https://huggingface.co/{model_id}/resolve/main/config.json"
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.loads(r.read())


def layer_plan_from_config(cfg: dict) -> dict:
    tc = cfg["text_config"]
    n = int(tc["num_hidden_layers"])
    types = list(tc["layer_types"])
    if len(types) != n:
        raise ValueError(f"layer_types len {len(types)} != num_hidden_layers {n}")
    layers = []
    for i, t in enumerate(types):
        if t not in (SWA, FULL):
            raise ValueError(f"unknown layer type {t!r} at {i}")
        layers.append({"index": i, "kind": "swa" if t == SWA else "full"})
    swa = sum(1 for x in layers if x["kind"] == "swa")
    full = sum(1 for x in layers if x["kind"] == "full")
    if swa + full != n:
        raise ValueError("layer kind counts mismatch")
    return {
        "schema": SCHEMA,
        "num_hidden_layers": n,
        "swa_layers": swa,
        "full_attention_layers": full,
        "layers": layers,
        "full_attention_indices": [x["index"] for x in layers if x["kind"] == "full"],
    }


def heretic_argv(model_id: str, out_dir: Path, heretic_bin: str | None = None) -> list[str]:
    exe = heretic_bin or shutil.which("heretic") or "heretic"
    # Heretic discovers architecture from HF; Muse Glimmer may require a recent heretic-llm.
    return [exe, model_id, "--output-dir", str(out_dir)]


def record_recipe(
    out: Path,
    model_id: str = DEFAULT_MODEL,
    out_dir: Path | None = None,
    heretic_bin: str | None = None,
) -> dict:
    """Emit JSON for HF model card (#14224): argv, layer plan, versions."""
    plan = layer_plan_from_config(fetch_config(model_id))
    odir = out_dir or Path("out/muse-glimmer-heretic")
    argv = heretic_argv(model_id, odir, heretic_bin)
    heretic_ver = ""
    exe = argv[0]
    if shutil.which(exe):
        try:
            heretic_ver = subprocess.check_output([exe, "--version"], text=True, stderr=subprocess.STDOUT).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            heretic_ver = "unknown"
    toolkit_sha = ""
    try:
        toolkit_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=Path(__file__).resolve().parent.parent
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        toolkit_sha = "unknown"
    doc = {
        "schema": "muse-glimmer-heretic-recipe/1",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "upstream_model": model_id,
        "heretic_argv": argv,
        "heretic_version": heretic_ver,
        "toolkit_git_sha": toolkit_sha,
        "layer_plan": plan,
        "output_dir": str(odir),
        "hf_publish_repo": "joshuaswarren/Muse-Glimmer-1.5-30B-Heretic-Abliterated",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    return doc


def run_heretic(model_id: str, out_dir: Path, *, dry_run: bool = False) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    argv = heretic_argv(model_id, out_dir)
    if dry_run:
        print(json.dumps({"argv": argv}))
        return 0
    if not shutil.which(argv[0]) and argv[0] == "heretic":
        print("heretic CLI not on PATH; pip install -U heretic-llm", file=sys.stderr)
        return 44
    return subprocess.call(argv)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("layer-plan", help="print SWA/NoPE layer plan from config.json")
    p.add_argument("--config", type=Path, help="local config.json (else fetch HF)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    h = sub.add_parser("heretic-cmd", help="print or run heretic CLI")
    h.add_argument("model", nargs="?", default=DEFAULT_MODEL)
    h.add_argument("--out", type=Path, default=Path("out/muse-glimmer-heretic"))
    h.add_argument("--run", action="store_true")
    rr = sub.add_parser("record-recipe", help="write heretic_recipe.json for HF model card")
    rr.add_argument("--out", type=Path, required=True)
    rr.add_argument("--model", default=DEFAULT_MODEL)
    rr.add_argument("--heretic-out", type=Path, default=Path("out/muse-glimmer-heretic"))
    t = sub.add_parser("test", help="assert 39+13 layer geometry")
    args = ap.parse_args(argv)
    if args.cmd == "layer-plan":
        cfg = json.loads(args.config.read_text()) if args.config else fetch_config(args.model)
        print(json.dumps(layer_plan_from_config(cfg), indent=2))
        return 0
    if args.cmd == "heretic-cmd":
        return run_heretic(args.model, args.out, dry_run=not args.run)
    if args.cmd == "record-recipe":
        print(json.dumps(record_recipe(args.out, args.model, args.heretic_out), indent=2))
        return 0
    if args.cmd == "test":
        plan = layer_plan_from_config(fetch_config())
        assert plan["swa_layers"] == 39 and plan["full_attention_layers"] == 13
        print("ok", plan["swa_layers"], plan["full_attention_layers"])
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
