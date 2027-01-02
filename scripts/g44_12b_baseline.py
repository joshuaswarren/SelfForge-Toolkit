#!/usr/bin/env python3
"""Build the G44 receipt from a matched BF16 12B evaluation and full logits.

Pass two full-157 eval bundles from one matched evaluation of the pinned base
and the archived Gen-8.2 adapter. In addition to the regular Gen-8.3 eval bundle
format, each receipt must carry base, revision, dtype='bf16', adapter_sha256
(explicit null for the un-adapted arm), base_weights_sha256, tokenizer_sha256,
harness_bundle_sha256, settings_sha256 (digest of the shared decode and verifier
settings), summary_sha256 (digest of the summary JSON), rows_sha256 (map of
suite name to its JSONL digest), logits_sha256 (digest of the arm's NPZ), and
prompt_token_ids (map of task ID to the actual first-turn input IDs observed by
the evaluator). Archived Gen-8.2 outcomes alone cannot verify shared prompts.

For each logits NPZ, export task_ids, prefix_sha256 (one hex SHA-256 of the
UTF-8 JSON array of input token IDs per task, compact separators), logits
(float32, one full-vocabulary row per task), and zero-dimensional string arrays
base_weights_sha256 and adapter_sha256 (empty string for no adapter). Export
raw logits at the final input position of each task's first-turn chat prompt,
including its generation marker, before generation or sampling. Do not score
each arm on its own generated continuations. Both exports' prefix hashes must
match the evaluator's input IDs by task.

This reducer does not run inference. Its inputs are evaluator artifacts.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

if __package__:
    from . import gen83_compare_and_promote as gate
else:
    import gen83_compare_and_promote as gate

SCHEMA = "selfforge-g44-12b-baseline/1"
ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path("data/receipts/gen83-12b-dense-evidence/gen82-12b-dense/receipt.json")
BASE = "google/gemma-4-12B-it"
REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"
WEIGHTS_SHA = "5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d"
TOKENIZER_SHA = "9788bdb6a021b3170357cd3587b5d622b1177561ad3c5bf43d73728fd71aeacb"
ADAPTER_SHA = "2d836286be8bd4d7ba3adbb8cdad066e7fb94daa78ba987aee9651b49bc5a26f"
HARNESS_SHA = "e5775db3f69ae5cb99f0e2fb61d26eea00aebb2cdac1ba34d97b64f4ed31631b"
VOCAB_SIZE = 262144
TASK_IDS = frozenset().union(*gate.EXPECTED.values())


def _npz_array(data: np.lib.npyio.NpzFile, name: str, path: Path) -> np.ndarray:
    field = data[name]
    if not isinstance(field, np.ndarray):
        raise ValueError(f"{path}: expected {name} to be a NumPy array")
    return field


def _load_logits(path: Path, run: gate.EvalRun, adapter: str) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != run.receipt.get("logits_sha256"):
        raise ValueError(f"{path}: logits digest does not match the evaluator receipt")
    data = np.load(BytesIO(raw), allow_pickle=False)
    if not isinstance(data, np.lib.npyio.NpzFile):
        raise ValueError(f"{path}: expected an NPZ archive")
    with data:
        for name, value in (("base_weights_sha256", WEIGHTS_SHA), ("adapter_sha256", adapter)):
            field = _npz_array(data, name, path)
            if field.ndim != 0 or field.item() != value:
                raise ValueError(f"{path}: unexpected {name}")
        ids, prefixes, logits = (_npz_array(data, name, path) for name in ("task_ids", "prefix_sha256", "logits"))
    n = len(TASK_IDS)
    if ids.shape != (n,) or ids.dtype.kind != "U" or set(ids.tolist()) != TASK_IDS:
        raise ValueError(f"{path}: logits must cover the 157 unique task IDs")
    if (prefixes.shape != (n,) or prefixes.dtype.kind != "U"
            or any(re.fullmatch(r"[0-9a-f]{64}", digest) is None for digest in prefixes)):
        raise ValueError(f"{path}: missing tokenized prefix digests")
    if logits.shape != (n, VOCAB_SIZE) or logits.dtype != np.float32 or not np.isfinite(logits).all():
        raise ValueError(f"{path}: expected finite float32 logits for the full vocabulary")
    prompts = run.receipt.get("prompt_token_ids")
    if not isinstance(prompts, dict) or prompts.keys() != TASK_IDS:
        raise ValueError("evaluator receipt must record the tokenized first-turn prompt for each task")
    for tid, prefix in zip(ids, prefixes, strict=True):
        tokens = prompts[tid]
        if not isinstance(tokens, list) or not tokens or any(
            type(token) is not int or not 0 <= token < VOCAB_SIZE for token in tokens
        ):
            raise ValueError(f"{tid}: invalid evaluator prompt tokens")
        if prefix != sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest():
            raise ValueError(f"{tid}: logits prefix differs from the evaluator prompt")
    return dict(zip(ids, logits, strict=True))


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    centered = logits.astype(np.float64) - float(logits.max())
    return centered - np.log(np.exp(centered).sum())


def forward_kl(unadapted: np.ndarray, adapted: np.ndarray) -> float:
    """Compute KL(P_unadapted || P_adapted) in nats without cancellation near equality."""
    p, q = _log_softmax(unadapted), _log_softmax(adapted)
    r = q - p
    # E_p[exp(r) - 1 - r] = -E_p[r]. Use a Taylor expansion for tiny r,
    # and exp(q) rather than exp(r) when the ratio could overflow.
    tiny = np.abs(r) < 1e-4
    moderate = (np.abs(r) < 1) & ~tiny
    large = ~(tiny | moderate)
    t = r[tiny]
    total = np.dot(np.exp(p[tiny]), t * t * (0.5 + t * (1 / 6 + t / 24)))
    m = r[moderate]
    total += np.dot(np.exp(p[moderate]), np.expm1(m) - m)
    total += np.sum(np.exp(q[large]) - np.exp(p[large]) * (1 + r[large]))
    if not np.isfinite(total) or total < 0:
        raise ValueError("invalid KL divergence")
    return float(total)


def _load_run(path: Path, adapter: str | None) -> gate.EvalRun:
    run = gate.load_eval_run(path)
    for name, value in {"schema": gate.INPUT_SCHEMA, "family": "12B-Dense", "base": BASE,
                        "revision": REVISION, "adapter_sha256": adapter, "dtype": "bf16",
                        "artifact_sha256": adapter or WEIGHTS_SHA, "base_weights_sha256": WEIGHTS_SHA,
                        "tokenizer_sha256": TOKENIZER_SHA, "harness_bundle_sha256": HARNESS_SHA}.items():
        if name not in run.receipt or run.receipt[name] != value:
            raise ValueError(f"{path}: expected {name}={value!r}")
    for name in ("summary_sha256", "rows_sha256"):
        if run.receipt.get(name) != run.evidence[name]:
            raise ValueError(f"{path}: {name} differs from evaluator receipt")
    return run


def build_receipt(unadapted_eval: Path, adapted_eval: Path, unadapted_logits: Path, adapted_logits: Path) -> dict:
    base_run = _load_run(unadapted_eval, None)
    adapted_run = _load_run(adapted_eval, ADAPTER_SHA)
    settings = base_run.receipt.get("settings_sha256")
    if not isinstance(settings, str) or re.fullmatch(r"[0-9a-f]{64}", settings) is None:
        raise ValueError("un-adapted eval lacks a settings digest")
    if settings != adapted_run.receipt.get("settings_sha256"):
        raise ValueError("eval settings differ between arms")
    if base_run.receipt.get("prompt_token_ids") != adapted_run.receipt.get("prompt_token_ids"):
        raise ValueError("evaluator prompts differ between arms")
    base_logits = _load_logits(unadapted_logits, base_run, "")
    reference_logits = _load_logits(adapted_logits, adapted_run, ADAPTER_SHA)
    divergences = [forward_kl(base_logits[task], reference_logits[task]) for task in sorted(TASK_IDS)]

    adapted = {tid: passed for suite in gate.EXPECTED for tid, passed in adapted_run.outcomes(suite).items()}
    unadapted = {tid: passed for suite in gate.EXPECTED for tid, passed in base_run.outcomes(suite).items()}
    comparison = gate._compare(adapted, unadapted)
    return {
        "schema": SCHEMA, "goal": "G44", "status": "measured",
        "unadapted": {"repo": BASE, "revision": REVISION, "adapter_sha256": None, **base_run.evidence},
        "adapted": {"release_receipt_path": REFERENCE.as_posix(), "generation": "8.2", **adapted_run.evidence},
        "evaluation": {"dtype": "bf16", "harness_bundle_sha256": HARNESS_SHA, "settings_sha256": settings,
                       "tokenizer_sha256": TOKENIZER_SHA,
                       "outcome": "final verifier pass (up to two turns)", "suites": list(gate.EXPECTED)},
        "mcnemar": {"method": "exact two-sided", "pairs": comparison["n_paired"],
                    "both_passed": comparison["both_passed"], "both_failed": comparison["neither_passed"],
                    "adapted_only": comparison["candidate_only"], "unadapted_only": comparison["baseline_only"],
                    "p_value": comparison["mcnemar_p_two_sided_exact"]},
        "kl_divergence": {"direction": "KL(unadapted || adapted)", "units": "nats", "mean": float(np.mean(divergences)),
                          "positions": len(divergences), "vocab_size": VOCAB_SIZE,
                          "position": "next token after each task's first-turn chat prompt",
                          "unadapted_logits_sha256": base_run.receipt["logits_sha256"],
                          "adapted_logits_sha256": adapted_run.receipt["logits_sha256"]},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("unadapted-eval", "adapted-eval", "unadapted-logits", "adapted-logits", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args(argv)
    temporary = None
    try:
        receipt = build_receipt(args.unadapted_eval, args.adapted_eval, args.unadapted_logits, args.adapted_logits)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.out.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.out)
    except (OSError, ValueError, KeyError, BadZipFile, EOFError) as exc:
        print(f"g44_12b_baseline: {exc}", file=sys.stderr)
        return 1
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
