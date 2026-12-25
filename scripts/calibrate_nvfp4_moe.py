#!/usr/bin/env python3
"""NVFP4/AWQ calibration of a SelfForge MoE checkpoint via
modelopt-fast-moe (AEON-7, Apache-2.0 — vendored at
vendor/modelopt-fast-moe).

Stock ModelOpt examples feed calibration samples one at a time
(``for ids in calib_data: model(ids)``); on per-expert Python-dispatch
MoE stacks that leaves the GPU at ~25-30% utilization and turns a
35B-A3B NVFP4 pass into a ~50h job. The vendored adaptive loop probes
VRAM at bs=1/bs=2, fits an overhead model, picks the largest safe
batch, and halves on OOM — the same 3-10x calibration speedup the
upstream measured on this hardware class.

The calibration corpus here always folds in the agentic-safety slice
(`data/agentic_safety_calib.jsonl`, Workbook #183) at --safety-frac so
tool-boundary and refusal behavior is represented in every AWQ pass.

Usage:

    python3 scripts/calibrate_nvfp4_moe.py \
        --model /mnt/offload/wB2-gen4/g4-merged \
        --corpus corpus.txt --samples 128 --seq-len 512 \
        --max-memory 24GiB --offload-folder /mnt/offload/moe-offload \
        --out out/g4-nvfp4 --receipt out/calib-receipt.json

    # Preflight only (no torch/modelopt import):
    python3 scripts/calibrate_nvfp4_moe.py --dry-run \
        --model <hf-dir> --corpus corpus.txt
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "modelopt-fast-moe" / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import quant_laws     # noqa: E402
import safety_calib  # noqa: E402


def _cfg_format(cfg_name: str) -> str:
    """mtq config name -> microscaling format ('NVFP4_*' -> 'nvfp4')."""
    n = cfg_name.strip().lower()
    for fmt in quant_laws.FORMATS:
        if n.startswith(fmt):
            return fmt
    return n.split("_", 1)[0]


def build_corpus(corpus_paths: list[Path], slice_path: Path,
                 safety_frac: float, samples: int, seed: int = 0) -> list[str]:
    """Corpus lines + deterministic safety-slice interleave, then truncate."""
    lines: list[str] = []
    for p in corpus_paths:
        lines += [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
    if not lines:
        raise SystemExit("calibration corpus is empty")
    if not math.isfinite(safety_frac) or safety_frac < 0:
        # NaN compares false against > 0, so it used to skip the safety mix
        # silently while the receipt still recorded the flag.
        raise SystemExit(
            f"--safety-frac must be a finite number >= 0, got {safety_frac!r}")
    if safety_frac > 0:
        lines = safety_calib.interleave(
            lines, safety_calib.load_slice(slice_path), safety_frac, seed)
    return lines[:samples]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, required=True,
                    help="HF checkpoint dir (bf16/fp16 safetensors)")
    ap.add_argument("--corpus", type=Path, action="append", default=[],
                    required=True, help="calibration text file (repeatable)")
    ap.add_argument("--safety-slice", type=Path,
                    default=safety_calib.DEFAULT_SLICE)
    ap.add_argument("--safety-frac", type=float, default=0.10)
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--cfg", default="NVFP4_AWQ_FULL_CFG",
                    help="mtq config name (e.g. NVFP4_AWQ_FULL_CFG, "
                         "NVFP4_DEFAULT_CFG)")
    ap.add_argument("--transform", default="none",
                    help="rotation transform the quant plan declares "
                         "(e.g. hadamard); quant-physics-lab Law 2 "
                         "refuses rotations on NVFP4 — MXFP4 B32/E8M0 "
                         "only")
    ap.add_argument("--affine-scale-dtype", default="auto",
                    help="affine quant scale dtype; 'auto' resolves fp16 "
                         "over bf16 where supported")
    ap.add_argument("--scale-dtype-supported", default="fp16,bf16",
                    help="comma list of affine scale dtypes the backend "
                         "supports")
    ap.add_argument("--max-bs", type=int, default=16)
    ap.add_argument("--max-memory", default=None,
                    help="accelerate device_map cap, e.g. '24GiB'")
    ap.add_argument("--offload-folder", type=Path, default=None,
                    help="disk offload dir for weights past --max-memory")
    ap.add_argument("--out", type=Path, default=None,
                    help="export dir (mtq.export); skip export when unset")
    ap.add_argument("--receipt", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    cfg = json.load(open(a.model / "config.json"))
    fmt = _cfg_format(a.cfg)
    try:
        spec = quant_laws.FORMATS.get(fmt, {})
        resolved = quant_laws.enforce_law2(
            fmt, a.transform,
            block_size=spec.get("block_size"),
            scale_dtype=spec.get("scale_dtype"))
        affine_dtype = quant_laws.default_scale_dtype(
            a.affine_scale_dtype,
            supported=tuple(s for s in a.scale_dtype_supported.split(",")
                            if s.strip()))
    except quant_laws.QuantLawError as exc:
        raise SystemExit(str(exc)) from exc
    corpus = build_corpus(a.corpus, a.safety_slice, a.safety_frac,
                          a.samples)
    plan = {
        "model": str(a.model),
        "model_type": cfg.get("model_type"),
        "architectures": cfg.get("architectures"),
        "mtq_cfg": a.cfg,
        "format": resolved["format"],
        "transform": a.transform,
        "affine_scale_dtype": affine_dtype,
        "corpus_lines": len(corpus),
        "samples": a.samples,
        "seq_len": a.seq_len,
        "safety_frac": a.safety_frac,
        "max_memory": a.max_memory,
        "offload_folder": str(a.offload_folder) if a.offload_folder else None,
    }
    print(json.dumps({"plan": plan}, indent=1))
    if a.dry_run:
        return 0

    import torch  # noqa: E402
    import modelopt.torch.quantization as mtq  # noqa: E402
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
    from modelopt_fast_moe import make_adaptive_calibrate_loop  # noqa: E402

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    model_kwargs = {"torch_dtype": torch.bfloat16,
                    "device_map": "auto",
                    "low_cpu_mem_usage": True}
    if a.max_memory:
        model_kwargs["max_memory"] = {0: a.max_memory, "cpu": "96GiB"}
    if a.offload_folder:
        a.offload_folder.mkdir(parents=True, exist_ok=True)
        model_kwargs["offload_folder"] = str(a.offload_folder)
    model = AutoModelForCausalLM.from_pretrained(a.model, **model_kwargs)
    load_s = time.time() - t0

    calib = [
        tok(line, return_tensors="pt",
            truncation=True, max_length=a.seq_len).input_ids
        for line in corpus
    ]
    forward_loop = make_adaptive_calibrate_loop(
        calib, max_bs=a.max_bs, verbose=True)

    t1 = time.time()
    mtq_cfg = getattr(mtq, a.cfg)
    mtq.quantize(model, mtq_cfg, forward_loop=forward_loop)
    calib_s = time.time() - t1

    receipt = {
        **plan,
        "load_s": round(load_s, 1),
        "calib_s": round(calib_s, 1),
        "device": str(next(model.parameters()).device),
        "torch": torch.__version__,
    }
    if a.out:
        t2 = time.time()
        a.out.mkdir(parents=True, exist_ok=True)
        mtq.export(model, str(a.out))
        tok.save_pretrained(a.out)
        receipt["export_s"] = round(time.time() - t2, 1)
        receipt["out"] = str(a.out)
    print(json.dumps({"receipt": receipt}, indent=1))
    if a.receipt:
        a.receipt.parent.mkdir(parents=True, exist_ok=True)
        a.receipt.write_text(json.dumps(receipt, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
