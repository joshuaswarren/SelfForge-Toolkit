#!/usr/bin/env python3
r"""Build two local LoRA merges, then compare recorded OptBench runs to the SFT anchor.

    python scripts/lora_merge_eval.py build --sft sft --rl step20 --rl step40 --out-dir grid
    python scripts/lora_merge_eval.py score --grid-dir grid --baseline sft/eval.json \
        --candidate dare_ties=dare/eval.json --candidate slerp=slerp/eval.json

Each eval.json names family, artifact_sha256, config_sha256 and eval_summary
(relative to eval.json). See docs/advanced-souping-guide.md. No model inference,
network access or selection on the held-out split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors import SafetensorError
from safetensors.torch import load_file

if __package__:
    from . import adapter_soup_lab as soup, gen83_compare_and_promote as gate, lora_merge_scores as scores
    from .calibflow_lora import _module_scale
    from .lora_rank_allocation import rank_diagnostic
else:
    import adapter_soup_lab as soup
    import gen83_compare_and_promote as gate
    import lora_merge_scores as scores
    from calibflow_lora import _module_scale
    from lora_rank_allocation import rank_diagnostic

METHODS = ("dare_ties", "slerp")
SCHEMA = "lora-merge/1"


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _evidence(path: Path) -> dict:
    return {"artifact_sha256": _sha(path / scores.WEIGHTS), "config_sha256": _sha(path / scores.CONFIG)}


def _parent(path: Path):
    cfg = gate._object((path / scores.CONFIG).read_text(encoding="utf-8"))
    soup.validate_plain_lora_config(cfg, source=str(path))
    base = cfg.get("base_model_name_or_path")
    if not isinstance(base, str) or not base.strip() or not {"r", "lora_alpha", "peft_type"} <= cfg.keys():
        raise ValueError(f"{path}: expected a base model, peft_type, r and lora_alpha")
    state = load_file(path / scores.WEIGHTS)
    for key, tensor in state.items():
        if not tensor.is_floating_point() or tensor.ndim != 2 or not tensor.numel():
            raise ValueError(f"{path}: expected a nonempty floating-point matrix for {key}")
    _module_scale(cfg, str(path), soup.lora_parent_rank(state))
    return state, cfg


def _factorize(delta, meta, rank, basis=None):
    """Keep the pre-truncation spectrum from the same SVD that emits unit-scale factors."""
    a = torch.zeros((rank, meta["in_dim"]), dtype=meta["dtype"])
    b = torch.zeros((meta["out_dim"], rank), dtype=meta["dtype"])
    if not delta.numel():
        return a, b, delta.new_empty(0)
    u, values, vh = torch.linalg.svd(delta, full_matrices=False)
    k = min(rank, values.numel())
    left, right = u[:, :k], vh[:k]
    if basis is not None:
        qb, qa = basis
        left, right = qb @ left, right @ qa.T
    root = values[:k].sqrt()
    a[:k] = root[:, None] * right
    b[:, :k] = left * root
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError(f"{meta['key_A']}: non-finite merged factors")
    return a, b, values


def _slerp(name, factors, weights, meta, rank):
    """Fold in command-line order. Orthonormal coordinates preserve angles and lengths."""
    qb, qa, cores = soup._qr_core_basis(factors, name)
    merged, mass = cores[0], weights[0]
    for core, weight in zip(cores[1:], weights[1:], strict=True):
        mass += weight
        merged, _ = soup._merge_slerp_tensor(merged, core, t=weight / mass, dot_threshold=0.9995)
    return _factorize(merged, meta, rank, (qb, qa))


def _dare_ties(factors, weights, meta, rank, args, generator):
    deltas = ((b.double() @ a.double()).mul_(scale) for b, a, scale in factors)
    merged, *_ = soup._merge_ties_tensor(
        deltas, weights, density=args.density, base_tensor=None, anchor_idx=0, scale=1.0,
        out_dtype=torch.float64, dare_keep_prob=1 - args.drop_rate, dare_gen=generator,
    )
    return _factorize(merged, meta, rank)


def _merge(method, factors, meta, weights, rank, args, dest, config):
    generator = torch.Generator().manual_seed(args.seed)
    state, spectra = {}, {}
    for name, module in meta.items():
        if method == "dare_ties":
            a, b, spectra[name] = _dare_ties(factors[name], weights, module, rank, args, generator)
        else:
            a, b, spectra[name] = _slerp(name, factors[name], weights, module, rank)
        state[module["key_A"]], state[module["key_B"]] = a, b
    diagnostic = rank_diagnostic(spectra, rank, args.rank_budget)
    soup.save_adapter_dir(state, dest, template_dir=args.sft, cfg_override=dict(config, r=rank, lora_alpha=rank))
    return {"evidence": _evidence(dest), "rank_allocation": diagnostic}


def _recipe(args):
    paths = [args.sft, *args.rl]
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("duplicate checkpoint directory")
    if not 0.30 <= args.density <= 1 or not 0 <= args.drop_rate < 1:
        raise ValueError("density must be in [0.30, 1] and drop-rate in [0, 1)")
    if not 0 <= args.seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    w = args.sft_weight
    weights = soup._normalize_weights([w] + [(1 - w) / len(args.rl)] * len(args.rl), len(paths))
    return paths, weights


def build(args) -> dict:
    paths, weights = _recipe(args)
    states, configs = zip(*map(_parent, paths))
    anchor = configs[0]
    for cfg in configs[1:]:
        if any(cfg.get(k) != anchor.get(k) for k in ("base_model_name_or_path", "revision")):
            raise ValueError("checkpoints must share a base model and revision")
    rank = anchor["r"] if args.rank is None else args.rank
    if rank < 1:
        raise ValueError("rank must be positive")
    _, factors, meta = soup._extract_lora_parents(
        states, [cfg["lora_alpha"] for cfg in configs], active_count=len(paths))
    parents = [{"name": path.name, "r": cfg["r"], "lora_alpha": cfg["lora_alpha"], "evidence": _evidence(path)}
               for path, cfg in zip(paths, configs, strict=True)]
    report = {"schema": SCHEMA, "parents": parents, "weights": weights, "target_rank": rank,
              "density": args.density, "drop_rate": args.drop_rate, "seed": args.seed, "candidates": {}}
    with soup.staged_grid(args.out_dir) as stage:
        for method in METHODS:
            report["candidates"][method] = _merge(method, factors, meta, weights, rank, args, stage / method, anchor)
        (stage / "merge.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return {"manifest": str(args.out_dir / "merge.json"), "candidates": METHODS}


def _matched_run(path, expected):
    run = scores.read_run(path)
    for key in ("artifact_sha256", "config_sha256"):
        if run["evidence"][key] != expected[key]:
            raise ValueError(f"{path}: {key} does not match the merge")
    return run


def _manifest(grid_dir: Path):
    text, digest = gate._load(grid_dir / "merge.json", "merge manifest")
    manifest = gate._object(text)
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"expected {SCHEMA} manifest")
    try:
        anchor = manifest["parents"][0]["evidence"]
        entries = {method: manifest["candidates"][method] for method in METHODS}
        for entry in entries.values():
            if not isinstance(entry["rank_allocation"], dict) or not isinstance(entry["evidence"], dict):
                raise ValueError("invalid merge manifest entry")
        if not isinstance(anchor, dict) or not {"config_sha256", "artifact_sha256"} <= anchor.keys():
            raise ValueError("invalid anchor in merge manifest")
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("incomplete merge manifest") from exc
    return anchor, entries, digest


def score(args) -> dict:
    anchor, entries, digest = _manifest(args.grid_dir)
    baseline = _matched_run(args.baseline, anchor)
    results = {}
    for item in args.candidate:
        method, _, path = item.partition("=")
        if method not in METHODS or method in results or not path:
            raise ValueError("expected a unique dare_ties=EVAL or slerp=EVAL")
        entry = entries[method]
        if _evidence(args.grid_dir / method) != entry["evidence"]:
            raise ValueError(f"{method}: adapter changed after merge")
        run = _matched_run(Path(path), entry["evidence"])
        results[method] = {**entry, "scores": run["scores"], "evidence": run["evidence"],
                           "comparison": scores.compare(run, baseline)}
    return {"schema": "lora-merge-eval/1", "manifest_sha256": digest, "family": baseline["family"],
            "baseline": {"scores": baseline["scores"], "evidence": baseline["evidence"]}, "candidates": results}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    merge = commands.add_parser("build", help="write local PEFT adapters and merge.json")
    merge.set_defaults(run=build)
    merge.add_argument("--sft", type=Path, required=True)
    merge.add_argument("--rl", type=Path, required=True, action="append", help="repeat in SLERP order")
    merge.add_argument("--sft-weight", type=float, default=0.8, help="remaining weight splits equally across RL parents")
    merge.add_argument("--density", type=float, default=0.4)
    merge.add_argument("--drop-rate", type=float, default=0.5)
    merge.add_argument("--seed", type=int, default=42)
    merge.add_argument("--rank", type=int, help="uniform output rank (default: SFT rank)")
    merge.add_argument("--rank-budget", type=int, help="sum of module ranks for the diagnostic only")
    merge.add_argument("--out-dir", type=Path, required=True)
    evaluate = commands.add_parser("score", help="compare recorded v4 and v5h runs and print JSON")
    evaluate.set_defaults(run=score)
    evaluate.add_argument("--grid-dir", type=Path, required=True)
    evaluate.add_argument("--baseline", type=Path, required=True, help="SFT eval.json")
    evaluate.add_argument("--candidate", required=True, action="append", metavar="METHOD=EVAL")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(args.run(args), indent=2, allow_nan=False))
    except (ValueError, OSError, OverflowError, RuntimeError, SafetensorError) as exc:
        print(f"lora_merge_eval: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
