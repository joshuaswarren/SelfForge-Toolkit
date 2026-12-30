#!/usr/bin/env python3
"""Nemotron Cascade-3 Heretic layer plan + Run-6 biprojection recipe recorder (#14371)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "nemotron-cascade-heretic-plan/1"
DEFAULT_MODEL = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
HF_PUBLISH = "joshuaswarren/Nemotron-Labs-Cascade-3-30B-A3B-Heretic-Abliterated"
RUN6_REFERENCE = "colab-sf-gen7-r6-harvest/muse_glimmer_heretic_recipe_r6b.json"
RUN6_WINNER = {
    "name": "od_bi_all52@1.0",
    "bank": "bi",
    "formula": "W_new = W - a1 * outer(r1, r1 @ W)",
    "alpha1_default": 1.0,
}


def fetch_config(model_id: str = DEFAULT_MODEL) -> dict:
    url = f"https://huggingface.co/{model_id}/resolve/main/config.json"
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.loads(r.read())


def layer_plan_from_config(cfg: dict) -> dict:
    pat = cfg.get("hybrid_override_pattern")
    n = int(cfg.get("num_hidden_layers", len(pat or [])))
    if not pat or len(pat) != n:
        raise ValueError("hybrid_override_pattern missing or length mismatch")
    layers = []
    attn_idx = []
    for i, ch in enumerate(pat):
        kind = "full_attention" if ch == "*" else ("mamba" if ch == "M" else "other")
        layers.append({"index": i, "kind": kind, "symbol": ch})
        if ch == "*":
            attn_idx.append(i)
    return {
        "schema": SCHEMA,
        "num_hidden_layers": n,
        "hybrid_override_pattern": pat,
        "full_attention_indices": attn_idx,
        "full_attention_layers": len(attn_idx),
        "layers": layers,
    }


def record_recipe(out: Path, *, model_id: str = DEFAULT_MODEL) -> dict:
    plan = layer_plan_from_config(fetch_config(model_id))
    n = plan["num_hidden_layers"]
    a1 = {str(i): RUN6_WINNER["alpha1_default"] for i in range(n)}
    try:
        toolkit_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=Path(__file__).resolve().parent.parent
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        toolkit_sha = "unknown"
    doc = {
        "schema": "nemotron-cascade-heretic-recipe/1",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "upstream_model": model_id,
        "hf_publish_repo": HF_PUBLISH,
        "engine": "native_pytorch_heretic_pareto_run6_biproj",
        "run6_muse_reference": RUN6_REFERENCE,
        "winner_template": RUN6_WINNER,
        "layer_plan": plan,
        "planned_winner": {
            **RUN6_WINNER,
            "active_layers": list(range(n)),
            "alpha1_o_proj": a1,
            "alpha1_down_proj": a1,
        },
        "toolkit_git_sha": toolkit_sha,
        "colab_driver": "scripts/colab_r6_nemotron_cascade_heretic.py",
        "trust_remote_code_required": True,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("layer-plan")
    rr = sub.add_parser("record-recipe")
    rr.add_argument("--out", type=Path, required=True)
    rr.add_argument("--model", default=DEFAULT_MODEL)
    sub.add_parser("test")
    args = ap.parse_args(argv)
    if args.cmd == "layer-plan":
        print(json.dumps(layer_plan_from_config(fetch_config()), indent=2))
        return 0
    if args.cmd == "record-recipe":
        print(json.dumps(record_recipe(args.out, model_id=args.model), indent=2))
        return 0
    if args.cmd == "test":
        plan = layer_plan_from_config(fetch_config())
        assert plan["num_hidden_layers"] == 52
        assert plan["full_attention_layers"] == 6
        assert plan["full_attention_indices"] == [5, 12, 19, 26, 33, 42]
        print("ok", plan["full_attention_layers"], plan["num_hidden_layers"])
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
