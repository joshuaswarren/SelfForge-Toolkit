#!/usr/bin/env python3
"""End-to-end free-tier rollout smoke: Fireworks client x zero-contamination loader (G21).

Sample ``--count`` rollouts (default 10) from Inkling 2 Small — the
594B-parameter MoE Fireworks serves free — through the verified free-run
sampler in ``selfforge.fireworks_free``, with every prompt and every reply
screened by ``clean_trace_loader`` against the training set:

1. Screen the candidate pairs against ``--train`` and pick ``--count`` clean
   prompts. A prompt that shares a 13-word window, a task id, or half its
   windows with the training set is refused before any model call.
2. Open one explicitly free LoRA run (dedicated key, tier re-read from the
   control plane), save a sampler checkpoint from that run while it is
   active, and draw one rollout per request from that checkpoint alone.
   Per Fireworks' free contract, sampling a base model or an expired run's
   checkpoint bills at paid sampler rates, so the smoke never does either;
   every request is bracketed by a fresh READY + trainingTier=free re-read,
   recorded in the receipt.
3. Recheck every drawn reply against the same training snapshot and count
   the violations.

    export FIREWORKS_FREE_API_KEY=fw_...           # a dedicated Fireworks key
    python3 scripts/fireworks_rollout_smoke.py \
        --tasks data/lxe_inference_techniques_pairs.jsonl \
        --train corpus/train.jsonl \
        --tokenizer auto:moonshotai/Inkling-2-Small \
        --out receipts/fireworks-rollout-smoke.json

``--screen-only`` runs step 1 alone: no key, no network, same receipt
fields for the loader side. ``--tokenizer byte`` encodes prompts as UTF-8
bytes for offline plumbing checks; the live smoke should pass
``auto:<model or path>`` so the ids match the base model's tokenizer.

One JSON receipt on stdout. Exit 0 when the draws are sampled, screened
clean and free; 1 when a drawn reply overlaps the training set; 2 on bad
input; 3 when the free-tier boundary refuses the run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_trace_loader as traces  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfforge import fireworks_free as fw  # noqa: E402

SCHEMA = "selfforge-fireworks-rollout-smoke/1"
# The goal's 594B model: Inkling 2 Small, one of the two serverless models
# Fireworks trains and samples for free.
DEFAULT_MODEL = "accounts/fireworks/models/inkling-2-small"
MAX_COUNT = 100  # requests per smoke run; the free tier needs no more


class ByteTokenizer:
    """Deterministic offline tokenizer: ids are the prompt's UTF-8 bytes.

    The live smoke must pass ``--tokenizer auto:...`` instead, so the ids
    are the base model's own; ``byte`` exists for offline plumbing checks
    where the sampling endpoint is a mock anyway.
    """

    name = "byte"

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Sequence[int]) -> str:
        return bytes(min(max(int(i), 0), 255) for i in ids).decode("utf-8", errors="replace")


def load_tokenizer(spec: str):
    if spec == "byte":
        return ByteTokenizer()
    if spec.startswith("auto:"):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(spec[len("auto:"):], trust_remote_code=False)
    raise traces.Refused(f"--tokenizer must be 'byte' or 'auto:ID_OR_PATH', got {spec!r}")


def screen_tasks(tasks: str, train_paths: Sequence[str], count: int, *, seed: int):
    """Screen the candidate pairs, then pick ``count`` clean prompts.

    Only rows that passed the loader and carry a usable prompt and response
    are eligible; the pick is seeded so a rerun draws the same prompts.
    """
    train = traces.train_hashes(train_paths)
    rows: list[dict[str, Any]] = []
    report = traces.screen({"inference": [tasks]}, train, clean=rows)
    eligible = [
        row for row in rows
        if str(row.get("prompt", "")).strip() and str(row.get("response", "")).strip()
    ]
    if len(eligible) < count:
        raise traces.Refused(
            f"only {len(eligible)} clean, screened rollout prompts; {count} requested"
        )
    picked = random.Random(seed).sample(eligible, count)
    audit = {
        "read": report["read"],
        "eligible_screened": len(rows),
        "usable": len(eligible),
        "overlapping": report["overlapping"],
        "unscreened": report["kinds"]["inference"]["unscreened"],
        "files": report["kinds"]["inference"]["files"],
        "picked_ids": [row.get("id") for row in picked],
    }
    return train, report, audit, picked


def draw_rollouts(args, train, picked, receipt: dict[str, Any]) -> list[dict[str, Any]]:
    """Sample one rollout per picked prompt; returns the receipt rows.

    Raises ``fw.FreeTierError`` when the free-tier boundary refuses; the
    draws recorded so far stay in ``receipt`` for the exit-3 receipt.
    """
    tokenizer = load_tokenizer(args.tokenizer)
    draws: list[dict[str, Any]] = []
    with fw.FireworksFreeClient(base_model=args.model) as client:
        checkpoint = client.save_sampler_checkpoint(args.checkpoint)
        receipt["checkpoint"] = checkpoint
        sampler = client.rollout_sampler(checkpoint, tokenizer=tokenizer, cap=args.count)
        try:
            for index, row in enumerate(picked):
                prompt = row["prompt"]
                ids = tokenizer.encode(prompt)
                draw = sampler.sample(
                    ids,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
                text = tokenizer.decode(draw["tokens"])
                checked = traces.check(
                    [(index + 1, {**row, "response": text})],
                    "rollout-draw",
                    "inference",
                    train,
                )
                draws.append({
                    "row_id": row.get("id"),
                    "prompt_chars": len(prompt),
                    "prompt_digest": hashlib.sha256(prompt.encode()).hexdigest(),
                    "text_chars": len(text),
                    "text_digest": hashlib.sha256(text.encode()).hexdigest(),
                    "request": {
                        key: draw[key]
                        for key in (
                            "index", "checkpoint", "prompt_tokens", "rollout_tokens",
                            "stop_reason", "tokens_digest", "sampling_params", "pre", "post",
                        )
                    },
                    "contaminated": bool(checked.overlaps or checked.unscreened),
                    "overlap": checked.overlaps,
                    "unscreened": checked.unscreened,
                })
                receipt["draws"] = draws
        finally:
            sampler.close()
    return draws


def run(args) -> tuple[int, dict[str, Any]]:
    """(exit code, receipt). A free-tier refusal keeps the draws recorded so far."""
    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "model": args.model,
        "count": args.count,
        "tokenizer": args.tokenizer,
        "seed": args.seed,
    }
    try:
        if not 1 <= args.count <= MAX_COUNT:
            raise traces.Refused(f"--count must be 1..{MAX_COUNT}, got {args.count}")
        train, report, audit, picked = screen_tasks(
            args.tasks, args.train, args.count, seed=args.seed
        )
        receipt["tasks"] = audit
        receipt["train"] = report["train"]
        if args.screen_only:
            receipt["mode"] = "screen-only"
            receipt["ok"] = True
            return 0, receipt
        receipt["mode"] = "live"
        draws = draw_rollouts(args, train, picked, receipt)
    except fw.FreeTierError as error:
        receipt["ok"] = False
        receipt["error"] = f"free-tier refusal: {error}"
        return 3, receipt
    receipt["requests"] = len(draws)
    receipt["rollouts"] = len(draws)
    receipt["contaminated"] = sum(1 for draw in draws if draw["contaminated"])
    receipt["ok"] = len(draws) == args.count and receipt["contaminated"] == 0
    return 0 if receipt["ok"] else 1, receipt


def _emit(receipt: dict[str, Any], out: str | None) -> None:
    payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    print(payload, end="")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(payload, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        code, receipt = run(args)
    except (traces.Refused, ImportError) as error:
        code, receipt = 2, {"schema": SCHEMA, "model": args.model, "count": args.count,
                            "ok": False, "error": str(error)}
    except OSError as error:
        code, receipt = 2, {"schema": SCHEMA, "model": args.model, "count": args.count,
                            "ok": False, "error": str(error)}
    _emit(receipt, args.out)
    return code


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Free-tier Fireworks rollout smoke over the zero-contamination loader (G21)."
    )
    ap.add_argument("--tasks", required=True, metavar="JSONL",
                    help="candidate rollout pairs: JSON objects with prompt and response")
    ap.add_argument("--train", nargs="+", required=True, metavar="PATH",
                    help="training set the loader screens every prompt and reply against")
    ap.add_argument("--count", type=int, default=10, metavar="N",
                    help=f"rollouts to sample, 1..{MAX_COUNT} (default 10)")
    ap.add_argument("--model", default=DEFAULT_MODEL, metavar="ID",
                    help="Fireworks base model approved for the free tier")
    ap.add_argument("--tokenizer", required=True, metavar="SPEC",
                    help="'byte' (offline plumbing) or 'auto:ID_OR_PATH' (real model tokenizer)")
    ap.add_argument("--seed", type=int, default=210121, help="seed for the prompt pick")
    ap.add_argument("--max-tokens", type=int, default=256, dest="max_tokens",
                    help="completion budget per rollout (default 256)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=1.0, dest="top_p")
    ap.add_argument("--checkpoint", default="g21smoke", metavar="NAME",
                    help="sampler checkpoint name, 1-17 safe characters (default g21smoke)")
    ap.add_argument("--screen-only", action="store_true",
                    help="loader screening only: no key, no model calls")
    ap.add_argument("--out", metavar="PATH", help="also write the receipt JSON here")
    return ap


if __name__ == "__main__":
    raise SystemExit(main())
