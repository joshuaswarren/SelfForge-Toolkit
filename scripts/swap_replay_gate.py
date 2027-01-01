#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["tokenizers==0.23.3"]
# ///
"""The whole four-model swap replay in one command (G07).

    uv run scripts/swap_replay_gate.py --out parity.json

Exports the frozen reference to a pack, fetches the pinned Llama-3-8B, Qwen2-7B, Qwen4-35B-A3B and
Gemma-4-12B-it tokenizers (kept in --tokenizer-dir, checked by SHA-256 on every run), replays the pack under
all four swaps with selfforge/swap_replay.py and writes that receipt with a `gate` block added.

`python3 -m selfforge.swap_replay` exits 0 on parity, which a reproduced frozen failure satisfies. This
command also needs every eval, failure record and recall probe to pass on every swap.

No model is run. The `gate` reference is curated, with three verdicts corrected; `original` is the
same suite before that correction and must fail at 155/158. The models' own answers are measured by
.github/workflows/swap-live-replay.yml.

Exit 0: 100% on every swap. 1: refused, reason on stderr, no receipt. 2: wrong arguments. 4: the replay
ran and something is below 100%; the receipt is still written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from selfforge import swap_replay as sr  # noqa: E402
from selfforge import upgrade_pack as up  # noqa: E402

DATA = ROOT / "data"
PROBES = DATA / "swap-replay" / "recall-probes.jsonl"
# name -> (request, the directory its paths start from)
REFERENCES = {
    "gate": (DATA / "swap-replay-gate" / "request.json", DATA),
    "original": (DATA / "swap-replay" / "request.json", DATA / "swap-replay"),
}
# model -> (file name, URL at a pinned revision, SHA-256). swap-replay.yml pins the same files.
TOKENIZERS = {
    "meta-llama/Meta-Llama-3-8B": (
        "llama3.json",
        "https://huggingface.co/NousResearch/Meta-Llama-3-8B/resolve/"
        "315b20096dc791d381d514deb5f8bd9c8d6d3061/tokenizer.json",
        "e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7"),
    "Qwen/Qwen2-7B": (
        "qwen2.json",
        "https://huggingface.co/Qwen/Qwen2-7B/resolve/453ed1575b739b5b03ce3758b23befdb0967f40e/tokenizer.json",
        "f7c9b2dba4a296b1aa76c16a34b8225c0c118978400d4bb66bff0902d702f5b8"),
    "Qwen/Qwen4-35B-A3B": (
        "qwen4.json",
        "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/"
        "tokenizer-compat/tokenizer.json",
        "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"),
    "google/gemma-4-12B-it": (
        "gemma4.json",
        "https://huggingface.co/google/gemma-4-12B-it/resolve/43c9d014b231474fa7212dbb48a762566c2b255d/tokenizer.json",
        "9788bdb6a021b3170357cd3587b5d622b1177561ad3c5bf43d73728fd71aeacb"),
}


def fetch_tokenizers(folder: Path) -> dict[str, str]:
    """Each swap model's tokenizer.json in `folder`, downloaded when absent, refused on another digest."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for model, (name, url, want) in TOKENIZERS.items():
        path = folder / name
        present = path.exists()
        if present:
            data = path.read_bytes()
        else:
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            raise up.PackError(f"{path if present else url}: SHA-256 is {got}, the pinned tokenizer is {want}")
        if not present:
            partial = path.with_name(f"{name}.{os.getpid()}.part")
            partial.write_bytes(data)
            partial.replace(path)
        paths[model] = str(path)
    return paths


def verified_swaps(receipt: dict[str, Any]) -> list[str]:
    """The swaps at parity on which every eval, failure record and recall probe also passed."""
    cases = receipt["evals"]["cases"]
    return [entry["model"] for entry in receipt["swaps"]
            if entry["pass"] and entry["tokenization"]["evals"]["passed"] == cases
            == entry["tokenization"]["evals"]["cases"] > 0
            and all(suite["failed"] == 0 for suite in entry["suites"])]


def full_pass(receipt: dict[str, Any]) -> bool:
    """Exactly the swaps in TOKENIZERS ran, and every one is verified."""
    return ([entry["model"] for entry in receipt["swaps"]] == verified_swaps(receipt) == list(TOKENIZERS)
            and receipt["aggregate"]["passed"] == receipt["aggregate"]["total"])


def run_gate(reference: str, tokenizer_dir: Path, created_at: str | None = None) -> dict[str, Any]:
    """The swap-replay receipt for `reference` under every swap in TOKENIZERS, with a `gate` block."""
    request_path, base = REFERENCES[reference]
    request = json.loads(request_path.read_text(encoding="utf-8"))
    tokenizers = fetch_tokenizers(tokenizer_dir)
    with tempfile.TemporaryDirectory(prefix="swap-replay-gate-") as scratch:
        pack = Path(scratch) / "g07.tar"
        up.export_pack(request, pack, base=base)
        receipt = sr.replay_pack(pack, list(TOKENIZERS), PROBES, created_at, True, tokenizers)
    receipt["pack"]["path"] = pack.name  # the scratch directory is gone
    receipt["gate"] = {
        "reference": reference,
        "request": request_path.relative_to(ROOT).as_posix(),
        "reference_descriptions": [entry["description"] for entry in request["baselines"]],
        "models_run": False,
        "required_pass_rate": 1.0,
        "required_swaps": len(TOKENIZERS),
        "verified_swaps": len(verified_swaps(receipt)),
        "pass": full_pass(receipt),
    }
    return receipt


def main(argv: list[str] | None = None) -> int:
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "selfforge" / "swap-tokenizers"
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--out", type=Path, help="write the receipt here instead of to stdout")
    parser.add_argument("--reference", choices=REFERENCES, default="gate",
                        help="gate (default) must pass; original is the negative control, 155/158")
    parser.add_argument("--tokenizer-dir", type=Path, default=cache,
                        help="holds llama3.json, qwen2.json, qwen4.json and gemma4.json; absent files are "
                             "downloaded (default: %(default)s)")
    parser.add_argument("--created-at", help="UTC, as 2026-12-24T20:00:00Z; pins the receipt (default: now)")
    arguments = parser.parse_args(argv)
    try:
        if arguments.out:
            arguments.out.unlink(missing_ok=True)  # a refused run must not leave an earlier receipt behind
        receipt = run_gate(arguments.reference, arguments.tokenizer_dir, arguments.created_at)
        text = json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
        if arguments.out:
            arguments.out.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    except Exception as error:  # noqa: BLE001 - an unforeseen error must not read as a pass
        print(f"REFUSED: {type(error).__name__}: {error}", file=sys.stderr)
        return sr.EXIT_REFUSED
    for entry in receipt["swaps"]:
        evals = entry["tokenization"]["evals"]
        print(f"{entry['model']}: workflow evals {evals['passed']}/{evals['cases']}, "
              f"failure records {entry['failures']['passed']}/{entry['failures']['records']}, "
              f"recall probes {entry['memory']['passed']}/{entry['memory']['probes']}, "
              f"parity {entry['parity']:.4f}", file=sys.stderr)
    passed = receipt["gate"]["pass"]
    verified = receipt["gate"]["verified_swaps"]
    print(f"{'PASS' if passed else 'FAIL'}: {arguments.reference} reference, {verified}/{len(TOKENIZERS)} swaps verified, "
          "100% required on each; curated verdicts, no model was run", file=sys.stderr)
    return sr.EXIT_OK if passed else sr.EXIT_PARITY_MISSED


if __name__ == "__main__":
    raise SystemExit(main())
