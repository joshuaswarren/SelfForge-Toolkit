#!/usr/bin/env python3
"""Wall-clock benchmark: unsloth gguf_packed=True attention-LoRA on two GPU budgets (Workbook #212).

Measures what a Qwen4 GGUF + attention-LoRA training run actually costs in
wall time and memory on a 16 GB card versus a 128 GB card, so the workbook
can quote measured numbers instead of Unsloth's published ones.

LICENSE RULE (hard): this script only *invokes* the external, unmodified
``unsloth`` PyPI package through its public ``FastLanguageModel`` API —
the same call surface scripts/train_gguf_unsloth.py already uses. ZERO
code is copied or vendored from unsloth / unsloth-zoo (LGPL-3.0): no
kernels, no patches, no source snippets. ``--install`` shells out to the
stock ``pip install`` line and nothing else.

What it measures, each as an honest wall-clock leg:

  load_model   — FastLanguageModel.from_pretrained(gguf_packed=True,
                 offload_layers="auto")
  attach_lora  — get_peft_model on the workbook #125 attention targets
                 (q/k/v/o_proj, r=32, alpha=64)
  train_steps  — N real SFT steps on a synthetic fixed corpus; per-step
                 times recorded via a TrainerCallback, so p50/max are real
  memory       — peak CUDA bytes (torch) + peak RSS (getrusage)

Every leg lands in a bench-gguf-packed/1 receipt keyed by the *measured*
GPU (name + total VRAM read from torch, never from the --gpu-profile
label — the label only picks the preset flags). Legs that cannot run
record a SKIP with the reason instead of a fabricated number.

GPU profiles (preset flag bundles, not claims about the machine):
  16gb   — the consumer target: seq_len 1024, grad_accum 4, 12 steps,
           offload_layers auto (VRAM -> RAM -> SSD spill expected)
  128gb  — the workstation target: seq_len 2048, grad_accum 4, 12 steps,
           same packed-GGUF path (measures what big VRAM buys back)

Usage:
    python3 scripts/bench_gguf_packed_lora.py --gpu-profile 16gb \
        --corpus data/run/train.jsonl --out runs/bench-16gb
    python3 scripts/bench_gguf_packed_lora.py --gpu-profile 128gb \
        --corpus data/run/train.jsonl --out runs/bench-128gb
    python3 scripts/bench_gguf_packed_lora.py --plan --gpu-profile 16gb  # no GPU, prints the run plan
    python3 scripts/bench_gguf_packed_lora.py --install                 # stock pip install line, then exit
"""
from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_gguf_unsloth import resolve_lora  # noqa: E402
from train_qlora import load_rows, log       # noqa: E402

SCHEMA = "bench-gguf-packed/1"

# Unmodified external pip invocation (license rule): the stock upstream
# packages are installed as published; nothing is vendored or patched.
PIP_INSTALL_ARGS = (
    "unsloth", "unsloth_zoo", "transformers>=5.18", "gguf>=0.17.0", "tiktoken",
)

GPU_PROFILES: dict[str, dict[str, Any]] = {
    "16gb": {
        "seq_len": 1024,
        "grad_accum": 4,
        "steps": 12,
        "warmup_steps": 2,
        "offload_layers": "auto",
    },
    "128gb": {
        "seq_len": 2048,
        "grad_accum": 4,
        "steps": 12,
        "warmup_steps": 2,
        "offload_layers": "auto",
    },
}

DEFAULT_MODEL = "unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_GGUF = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"


@dataclass
class Leg:
    """One measured leg: seconds, plus an optional skip reason or detail."""

    seconds: float | None
    detail: dict[str, Any] = field(default_factory=dict)
    skipped: str | None = None


def bench_leg(fn: Callable[[], Any], *,
              clock: Callable[[], float] = time.perf_counter) -> tuple[Any, Leg]:
    """Wall-clock one callable. Exceptions propagate; the caller decides SKIP."""
    t0 = clock()
    out = fn()
    return out, Leg(seconds=round(clock() - t0, 6))


def _peak_rss_gib() -> float:
    # ru_maxrss is KiB on Linux, bytes on macOS.
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 ** 3 if sys.platform == "darwin" else 1024 ** 2
    return round(raw / divisor, 4)


def _gpu_facts(torch_mod) -> dict[str, Any]:
    """Measured GPU identity for the receipt — the profile label is not trusted."""
    if not torch_mod.cuda.is_available():
        return {"available": False}
    i = torch_mod.cuda.current_device()
    props = torch_mod.cuda.get_device_properties(i)
    return {
        "available": True,
        "device_index": i,
        "name": props.name,
        "total_vram_gib": round(props.total_memory / (1024 ** 3), 3),
    }


def run_benchmark(
    *,
    model_name: str,
    gguf_file: str,
    corpus_rows: Sequence[Mapping[str, Any]],
    seq_len: int,
    steps: int,
    grad_accum: int,
    offload_layers: str,
    lora_mode: str,
    seed: int,
    out_dir: Path,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Run every benchmark leg and return the receipt payload.

    The unsloth/trl/datasets/torch imports happen inside so --plan and the
    tests can exercise this module on machines without the GPU stack — and
    torch alone precedes the CUDA check, so a GPU-less box still records a
    SKIP receipt instead of dying on the unsloth import.
    """
    import torch  # noqa: PLC0415

    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "model": model_name,
        "gguf_file": gguf_file,
        "lora_mode": lora_mode,
        "seq_len": seq_len,
        "steps": steps,
        "grad_accum": grad_accum,
        "offload_layers": offload_layers,
        "seed": seed,
        "gpu": _gpu_facts(torch),
        "legs": {},
    }
    if not torch.cuda.is_available():
        receipt["legs"]["load_model"] = {"skipped": "no CUDA device"}
        receipt["verdict"] = "SKIP"
        return receipt

    # Unsloth must bind first: its patches need to be in place before
    # datasets/transformers/trl load their own copies of the modules it
    # monkeypatches.
    from unsloth import FastLanguageModel  # noqa: PLC0415 - must precede trl use
    from datasets import Dataset  # noqa: PLC0415
    from transformers import TrainerCallback  # noqa: PLC0415
    from trl import SFTConfig, SFTTrainer  # noqa: PLC0415

    torch.cuda.reset_peak_memory_stats()

    # Leg 1 — packed-GGUF model load.
    try:
        (model, tok), leg = bench_leg(lambda: FastLanguageModel.from_pretrained(
            model_name=model_name,
            gguf_file=gguf_file,
            gguf_packed=True,
            offload_layers=offload_layers,
            max_seq_length=seq_len,
        ), clock=clock)
    except Exception as err:  # noqa: BLE001
        receipt["legs"]["load_model"] = {"skipped": f"load failed: {err!r}"}
        receipt["verdict"] = "SKIP"
        return receipt
    leg.detail["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 4)
    receipt["legs"]["load_model"] = leg.__dict__

    # Leg 2 — attention LoRA attach (workbook #125 target set).
    targets, lora_r, lora_alpha = resolve_lora(lora_mode, None, None)
    try:
        model, leg = bench_leg(lambda: FastLanguageModel.get_peft_model(
            model,
            r=lora_r,
            target_modules=targets,
            lora_alpha=lora_alpha,
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=seed,
        ), clock=clock)
    except Exception as err:  # noqa: BLE001
        receipt["legs"]["attach_lora"] = {"skipped": f"peft attach failed: {err!r}"}
        receipt["verdict"] = "SKIP"
        return receipt
    leg.detail = {"targets": targets, "r": lora_r, "alpha": lora_alpha}
    receipt["legs"]["attach_lora"] = leg.__dict__

    # Leg 3 — real train steps, per-step wall times via a trainer callback.
    from train_gguf_unsloth import encode_rows  # noqa: PLC0415

    data = encode_rows(corpus_rows, tok, seq_len)
    if not data:
        receipt["legs"]["train_steps"] = {"skipped": "no corpus rows fit seq_len"}
        receipt["verdict"] = "SKIP"
        return receipt

    step_times: list[float] = []

    class _StepClock(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):  # noqa: ARG002
            step_times.append(clock())

    t_train0 = clock()
    try:
        SFTTrainer(
            model=model,
            processing_class=tok,
            train_dataset=Dataset.from_list(data),
            callbacks=[_StepClock()],
            args=SFTConfig(
                output_dir=str(out_dir / "bench_trainer"),
                max_length=seq_len,
                packing=False,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=grad_accum,
                warmup_steps=0,
                max_steps=steps,
                learning_rate=2e-4,
                optim="adamw_8bit",
                weight_decay=0.001,
                logging_steps=steps + 1,
                seed=seed,
                report_to="none",
            ),
        ).train()
    except Exception as err:  # noqa: BLE001
        receipt["legs"]["train_steps"] = {"skipped": f"train failed: {err!r}"}
        receipt["verdict"] = "SKIP"
        return receipt
    train_seconds = round(clock() - t_train0, 6)

    marks = [t_train0] + step_times
    per_step = [round(b - a, 6) for a, b in zip(marks, marks[1:])]
    receipt["legs"]["train_steps"] = {
        "seconds": train_seconds,
        "encoded_rows": len(data),
        "optimizer_steps": len(per_step),
        "per_step_seconds": per_step,
        "step_p50_s": sorted(per_step)[len(per_step) // 2] if per_step else None,
        "step_max_s": max(per_step) if per_step else None,
        "steps_per_s": round(len(per_step) / train_seconds, 6) if train_seconds else None,
    }

    receipt["memory"] = {
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 4),
        "peak_rss_gib": _peak_rss_gib(),
    }
    receipt["verdict"] = "MEASURED"
    return receipt


def run_plan(args: argparse.Namespace) -> dict[str, Any]:
    """The exact run plan --plan prints: profile, flags, legs. No imports."""
    profile = GPU_PROFILES[args.gpu_profile]
    return {
        "schema": SCHEMA,
        "kind": "plan",
        "gpu_profile": args.gpu_profile,
        "model": args.model,
        "gguf_file": args.gguf_file,
        "lora_mode": args.lora_mode,
        "corpus": args.corpus,
        "flags": {
            "gguf_packed": True,
            "offload_layers": profile["offload_layers"],
            "seq_len": args.seq_len or profile["seq_len"],
            "grad_accum": args.grad_accum or profile["grad_accum"],
            "steps": args.steps or profile["steps"],
        },
        "legs": ["load_model", "attach_lora", "train_steps", "memory"],
        "license_note": (
            "external unmodified `unsloth` pip package invoked via its public "
            "API only; zero code copied from unsloth-zoo (LGPL-3.0)"
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--gpu-profile", choices=sorted(GPU_PROFILES), default="16gb")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--gguf-file", default=DEFAULT_GGUF)
    ap.add_argument("--corpus", default=None, help="jsonl corpus (required unless --plan)")
    ap.add_argument("--out", default=None, help="receipt dir (default runs/bench-<profile>)")
    ap.add_argument("--lora-mode", choices=("all", "attention"), default="attention")
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--seed", type=int, default=10815)
    ap.add_argument("--plan", action="store_true",
                    help="print the run plan and exit (no GPU, no imports)")
    ap.add_argument("--install", action="store_true",
                    help="run the stock `pip install` line for unsloth et al., then exit")
    args = ap.parse_args(argv)

    if args.install:
        cmd = [sys.executable, "-m", "pip", "install", "-U", *PIP_INSTALL_ARGS]
        log("running stock pip install: " + " ".join(cmd[2:]))
        return subprocess.call(cmd)

    if args.plan:
        print(json.dumps(run_plan(args), indent=2))
        return 0

    if not args.corpus:
        ap.error("--corpus is required unless --plan")
    profile = GPU_PROFILES[args.gpu_profile]
    seq_len = args.seq_len or profile["seq_len"]
    steps = args.steps or profile["steps"]
    grad_accum = args.grad_accum or profile["grad_accum"]

    rows = load_rows(Path(args.corpus))
    if not rows:
        log("empty corpus; aborting before the model download")
        return 1
    out_dir = Path(args.out or f"runs/bench-{args.gpu_profile}")
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"bench profile={args.gpu_profile} seq_len={seq_len} steps={steps} "
        f"grad_accum={grad_accum} lora={args.lora_mode}")
    rec = run_benchmark(
        model_name=args.model,
        gguf_file=args.gguf_file,
        corpus_rows=rows,
        seq_len=seq_len,
        steps=steps,
        grad_accum=grad_accum,
        offload_layers=profile["offload_layers"],
        lora_mode=args.lora_mode,
        seed=args.seed,
        out_dir=out_dir,
    )
    rec["gpu_profile"] = args.gpu_profile
    (out_dir / "receipt.json").write_text(json.dumps(rec, indent=2) + "\n")
    log(f"receipt written to {out_dir / 'receipt.json'}")
    if rec.get("verdict") == "SKIP":
        log(f"SKIP: {json.dumps(rec['legs'])}")
        return 2
    ts = rec["legs"].get("train_steps", {})
    log(f"MEASURED: load={rec['legs']['load_model']['seconds']}s "
        f"lora={rec['legs']['attach_lora']['seconds']}s "
        f"train={ts.get('seconds')}s ({ts.get('optimizer_steps')} steps, "
        f"p50={ts.get('step_p50_s')}s) peak_vram={rec['memory']['peak_vram_gib']} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
