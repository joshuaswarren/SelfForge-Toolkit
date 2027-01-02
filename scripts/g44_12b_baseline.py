#!/usr/bin/env python3
"""Build the G44 receipt from a matched BF16 12B evaluation and full logits.

Pass the un-adapted full-157 eval bundle used by gen83_compare_and_promote
(with an explicit null adapter_sha256, base, revision, dtype='bf16' and
harness_bundle_sha256). The comparator is the archived Gen-8.2 release, not a
synthetic control. The same harness, prompts, decoding and verifier settings
must be used for both arms.

For each logits NPZ, export task_ids, prefix_sha256 (one hex SHA-256 of the
UTF-8 JSON array of input token IDs per task, compact separators), logits
(float32, one full-vocabulary row per task), and zero-dimensional string arrays
base_weights_sha256 and adapter_sha256 (empty string for no adapter). Export
raw logits at the final input position of each task's first-turn chat prompt,
including its generation marker, before generation or sampling. Use the same
pinned base, tokenizer and BF16 setup for both exports; do not score each arm
on its own generated continuations. Prefix hashes must match by task ID.

This reducer does not run inference. Its inputs are evaluator artifacts.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from hashlib import file_digest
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
ADAPTER_SHA = "2d836286be8bd4d7ba3adbb8cdad066e7fb94daa78ba987aee9651b49bc5a26f"
HARNESS_SHA = "e5775db3f69ae5cb99f0e2fb61d26eea00aebb2cdac1ba34d97b64f4ed31631b"
VOCAB_SIZE = 262144
TASK_IDS = frozenset().union(*gate.EXPECTED.values())


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _load_logits(path: Path, weights: str, adapter: str) -> dict[str, tuple[str, np.ndarray]]:
    data = np.load(path, allow_pickle=False)
    if not isinstance(data, np.lib.npyio.NpzFile):
        raise ValueError(f"{path}: expected an NPZ archive")
    with data:
        for name, value in (("base_weights_sha256", weights), ("adapter_sha256", adapter)):
            field = data[name]
            if field.ndim != 0 or field.item() != value:
                raise ValueError(f"{path}: unexpected {name}")
        ids, prefixes, logits = data["task_ids"], data["prefix_sha256"], data["logits"]
    n = len(TASK_IDS)
    if ids.shape != (n,) or ids.dtype.kind != "U" or set(ids.tolist()) != TASK_IDS:
        raise ValueError(f"{path}: logits must cover the 157 unique task IDs")
    if (prefixes.shape != (n,) or prefixes.dtype.kind != "U"
            or any(re.fullmatch(r"[0-9a-f]{64}", digest) is None for digest in prefixes)):
        raise ValueError(f"{path}: missing tokenized prefix digests")
    if logits.shape != (n, VOCAB_SIZE) or logits.dtype != np.float32 or not np.isfinite(logits).all():
        raise ValueError(f"{path}: expected finite float32 logits for the full vocabulary")
    return {tid: (prefix, row) for tid, prefix, row in zip(ids, prefixes, logits, strict=True)}


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    centered = logits.astype(np.float64) - float(logits.max())
    return centered - np.log(np.exp(centered).sum())


def forward_kl(unadapted: np.ndarray, adapted: np.ndarray) -> float:
    """Compute KL(P_unadapted || P_adapted) in nats, clipping roundoff at zero."""
    p, q = _log_softmax(unadapted), _log_softmax(adapted)
    return max(0.0, float(np.dot(np.exp(p), p - q)))


def build_receipt(unadapted_eval: Path, unadapted_logits: Path, adapted_logits: Path) -> dict:
    base_run = gate.load_eval_run(unadapted_eval)
    for name, value in {"schema": gate.INPUT_SCHEMA, "family": "12B-Dense", "base": BASE,
                        "revision": REVISION, "adapter_sha256": None, "dtype": "bf16",
                        "harness_bundle_sha256": HARNESS_SHA}.items():
        if name not in base_run.receipt or base_run.receipt[name] != value:
            raise ValueError(f"un-adapted eval: expected {name}={value!r}")
    adapted_run = gate.load_eval_run(ROOT / REFERENCE)
    weights = base_run.evidence["artifact_sha256"]
    if adapted_run.evidence["artifact_sha256"] != ADAPTER_SHA or weights == ADAPTER_SHA:
        raise ValueError("unexpected identity for the base or adapted artifact")

    base_logits = _load_logits(unadapted_logits, weights, "")
    reference_logits = _load_logits(adapted_logits, weights, ADAPTER_SHA)
    divergences = []
    for task in sorted(TASK_IDS):
        prefix, logits = base_logits[task]
        ref_prefix, ref_logits = reference_logits[task]
        if prefix != ref_prefix:
            raise ValueError(f"{task}: un-adapted and adapted logits prefixes differ")
        divergences.append(forward_kl(logits, ref_logits))

    adapted = {tid: passed for suite in gate.EXPECTED for tid, passed in adapted_run.outcomes(suite).items()}
    unadapted = {tid: passed for suite in gate.EXPECTED for tid, passed in base_run.outcomes(suite).items()}
    comparison = gate._compare(adapted, unadapted)
    return {
        "schema": SCHEMA, "goal": "G44", "status": "measured",
        "unadapted": {"repo": BASE, "revision": REVISION, "adapter_sha256": None, **base_run.evidence},
        "adapted": {"receipt_path": REFERENCE.as_posix(), "generation": "8.2", **adapted_run.evidence},
        "evaluation": {"dtype": "bf16", "harness_bundle_sha256": HARNESS_SHA,
                       "outcome": "final verifier pass (up to two turns)", "suites": list(gate.EXPECTED)},
        "mcnemar": {"method": "exact two-sided", "pairs": comparison["n_paired"],
                    "both_passed": comparison["both_passed"], "both_failed": comparison["neither_passed"],
                    "adapted_only": comparison["candidate_only"], "unadapted_only": comparison["baseline_only"],
                    "p_value": comparison["mcnemar_p_two_sided_exact"]},
        "kl_divergence": {"direction": "KL(unadapted || adapted)", "units": "nats", "mean": float(np.mean(divergences)),
                          "positions": len(divergences), "vocab_size": VOCAB_SIZE,
                          "position": "next token after each task's first-turn chat prompt",
                          "unadapted_logits_sha256": _sha256(unadapted_logits),
                          "adapted_logits_sha256": _sha256(adapted_logits)},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("unadapted-eval", "unadapted-logits", "adapted-logits", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args(argv)
    temporary = None
    try:
        receipt = build_receipt(args.unadapted_eval, args.unadapted_logits, args.adapted_logits)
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
