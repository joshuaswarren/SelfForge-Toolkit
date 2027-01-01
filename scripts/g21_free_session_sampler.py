#!/usr/bin/env python3
"""Queue G21 Inkling 2 Small checkpoint rollouts locally; never contact Fireworks.

    python3 scripts/g21_free_session_sampler.py --out-dir /tmp/g21
    python3 scripts/g21_free_session_sampler.py --check /tmp/g21/receipt.json

This is a rehearsal of the free training endpoint, not a live dispatch. The
provider can bill sampling after the training run ends, so preflight checks
alone are not sufficient to offer a zero-paid live mode.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from selfforge import fireworks_594b, fireworks_free  # noqa: E402
from selfforge.teacher_rollout_verifier import TEACHER_PARAMETER_COUNT  # noqa: E402
from tools.fireworks_sampler import MAX_ROLLOUTS, RolloutSession  # noqa: E402

CONFIG_PATH = ROOT / "configs/g21-free-session-rollouts.toml"
MIN_ROLLOUTS = 300
SCHEMA = "g21-free-session-dry-run/1"


def _jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode("utf-8")


def rehearse(config_path: Path) -> tuple[bytes, dict]:
    """Reserve actual local slots under the shared G21 cap and UTC cutoff."""
    cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if set(cfg) != {"base_model", "training_tier", "sampling", "samples_per_prompt",
                    "max_tokens", "prompts"}:
        raise ValueError("unexpected or missing G21 config keys")
    if (cfg["base_model"], cfg["training_tier"], cfg["sampling"]) != (
        fireworks_594b.MODEL, "free", "active-run-checkpoint"
    ):
        raise ValueError("G21 requires free Inkling 2 Small sampling from an active run's checkpoint")
    prompts = cfg["prompts"]
    if not isinstance(prompts, list) or not prompts or any(
        not isinstance(prompt, str) or not prompt.strip() for prompt in prompts
    ) or len(set(prompts)) != len(prompts):
        raise ValueError("prompts must be a nonempty list of distinct, nonblank strings")
    repeats, max_tokens = cfg["samples_per_prompt"], cfg["max_tokens"]
    if type(repeats) is not int or repeats < 1 or type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("samples_per_prompt and max_tokens must be positive integers")
    count = len(prompts) * repeats
    if not MIN_ROLLOUTS <= count <= MAX_ROLLOUTS:
        raise ValueError(f"G21 requires {MIN_ROLLOUTS}..{MAX_ROLLOUTS} rollout slots")
    promo_end = f"{fireworks_free.FIREWORKS_FREE_PROMO_END}T00:00:00Z"
    if not fireworks_free.free_promo_active():
        raise fireworks_free.FreeTierError(
            f"the free training window has closed (ended {promo_end})")

    training = fireworks_594b.load_config().plan()
    endpoint = training["base_url"]
    pending = (
        {"slot": p * repeats + draw, "endpoint": endpoint, "base_model": cfg["base_model"],
         "model_source": cfg["sampling"], "prompt": prompt, "num_samples": 1,
         "max_tokens": max_tokens}
        for p, prompt in enumerate(prompts) for draw in range(repeats)
    )
    # This sink accepts local queue entries only. No transport, credential,
    # shell hook, SDK import, checkpoint creation or synthetic completions.
    with closing(sqlite3.connect(":memory:")) as db:
        session = RolloutSession(db, count)
        rows = list(session.sample(pending, lambda entry: entry))
        status = session.status()
    if status["expired"] or len(rows) != count or status["used"] != count:
        raise fireworks_free.FreeTierError("free training window closed before the queue was sealed")

    queue = _jsonl(rows)
    return queue, {
        "schema": SCHEMA,
        "mode": "offline-dry-run",
        "endpoint": endpoint,
        "base_model": cfg["base_model"],
        "parameter_count": TEACHER_PARAMETER_COUNT,
        "training_tier": training["kwargs"]["training_tier"],
        "sdk_plan": [training["method"], "save_weights_for_sampler", "create_sampling_client", "sample"],
        "model_source": cfg["sampling"],
        "live_session_verified": False,
        "promo_expires_at_utc": status["expires_at"],
        "prompt_count": len(prompts),
        "samples_per_prompt": repeats,
        "max_rollouts": status["max_rollouts"],
        "rollout_slots_queued_locally": len(rows),
        "queue_file": "queue.jsonl",
        "queue_sha256": hashlib.sha256(queue).hexdigest(),
        "requests_sent": 0,
        "rollouts_completed": 0,
        "paid_token_debit": 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--out-dir", type=Path, help="write queue.jsonl and receipt.json")
    modes.add_argument("--check", type=Path, metavar="RECEIPT", help="rehearse and compare without writing")
    args = parser.parse_args(argv)
    try:
        queue, receipt = rehearse(args.config)
        encoded = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        if args.check is not None:
            if args.check.read_bytes() != encoded.encode("utf-8"):
                print("error: receipt differs from the current rehearsal", file=sys.stderr)
                return 1
        else:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / receipt["queue_file"]).write_bytes(queue)
            (args.out_dir / "receipt.json").write_text(encoded, encoding="utf-8")
    except (OSError, ValueError, sqlite3.Error, fireworks_free.FreeTierError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Dry run: {receipt['rollout_slots_queued_locally']} slots queued locally; "
          "0 requests sent; 0 paid tokens debited.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
