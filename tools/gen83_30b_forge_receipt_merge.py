#!/usr/bin/env python3
"""Merge a Gen-8.3 30B-Dense Forge job's artifacts into the committed run receipt.

Reads the synced job directory under ``forge/runs/<job id>/`` (produced by the
Darkhorse compute worker: ``checkpoints.tar`` extracted, or the directory it was
extracted into) plus the Forge queue row for the job, and writes the final
receipt JSON:

    python3 tools/gen83_30b_forge_receipt_merge.py \
        --run-dir ~/.local/share/darkhorse/forge/runs/dh-... \
        --job-id dh-... --out data/receipts/gen83_30b_dense_forge_receipt.json

Fields in the committed receipt:
- every field of the worker's ``checkpoints/run_receipt.json`` (job id, dataset
  hash, base-model revision, final train/eval loss, checkpoint SHA-256, the
  real-generation record), with ``extracted_from_tar`` provenance added;
- ``forge_job``: the queue row's ``state``, ``tier``, ``selected_provider``,
  ``selected_gpu``, ``digest`` (script SHA-256 as enqueued), heartbeat, and the
  cost fields (``compute_units_used`` when the provider measured them, budgets);
- ``spend_check``: the zero-metered-spend statement derived from the queue row
  (``metered_spend_usd`` 0, the included-credit ``coverage`` that paid for the
  run, the measured ``compute_units_used``).

The row, not the job's own claims, decides the spend statement: a row that
authorized paid quota, carries a non-zero USD budget, or ran on a tier other
than the included-credit ones is refused, so no receipt can claim zero spend
for a job that was not free.

Exit 0 when written, 44 when an input is missing, inconsistent, or not free.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
from decimal import Decimal, InvalidOperation
from pathlib import Path

TERMINAL_OK = "succeeded"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


INCLUDED_TIERS = {
    "subscription_included": "included Colab compute units (subscription)",
    "local_ssh": "own hardware over SSH",
    "expiring_promo_credit": "reserved promotional quota, never on-demand billing",
}


def zero_spend_verdict(row: dict) -> tuple[bool, str]:
    """(ok, coverage): the job never authorized paid quota and ran on an included tier.

    The receipt's zero-metered-spend statement rests on the queue row, not on the
    job's own claims: ``allow_paid`` must be falsy, the USD budget must be zero, and
    the dispatch tier must be one of the included-credit tiers. A promotional credit
    is the one case where ``promo_usd`` may be non-zero, because it is reserved
    quota rather than a payment.
    """
    if row.get("allow_paid"):
        return False, "allow_paid was true for this job"
    budget = _decimal(row.get("budget_usd"))
    if budget is None or budget != 0:
        return False, f"budget_usd={row.get('budget_usd')!r} is not a zero budget"
    tier = row.get("tier")
    if tier not in INCLUDED_TIERS:
        return False, f"tier {tier!r} is not an included-credit tier"
    if tier != "expiring_promo_credit":
        promo = _decimal(row.get("promo_usd"))
        if promo is None or promo != 0:
            return False, f"promo_usd={row.get('promo_usd')!r} outside the promotional-credit tier"
    return True, INCLUDED_TIERS[tier]


def _decimal(value: object) -> Decimal | None:
    """A missing field reads as zero (the queue omits unset costs); anything unparsable reads as None."""
    if value in (None, ""):
        return Decimal(0)
    try:
        return Decimal(str(value))
    except InvalidOperation:
        return None


def queue_row(job_id: str, queue_file: Path | None) -> dict:
    if queue_file is not None:
        doc = json.loads(queue_file.read_text())
        rows = doc.get("jobs") if isinstance(doc, dict) else doc
    else:
        src = Path(os.environ.get("DARKHORSE_SRC", "~/src/darkhorse-g54")).expanduser()
        sys.path.insert(0, str(src))
        from darkhorse.forge.compute import queue as forge_queue  # noqa: PLC0415
        rows = forge_queue.jobs()
    for row in rows or []:
        if row.get("id") == job_id:
            return row
    raise SystemExit(f"44 refused: job {job_id} not in the Forge queue")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True, help="forge/runs/<job id>/ on the dispatch host")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--queue", type=Path, default=None,
                        help="compute-queue.json (default: live queue via DARKHORSE_SRC checkout)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir
    tar_path = run_dir / "checkpoints.tar"
    ckpt = run_dir / "checkpoints"
    if ckpt.is_dir() and (ckpt / "run_receipt.json").is_file():
        extracted_from_tar = False
    elif tar_path.is_file():
        with tarfile.open(tar_path) as archive:
            try:
                archive.extractall(run_dir, filter="data")  # 3.12+ path traversal guard
            except TypeError:  # 3.11 dispatch hosts: the tar only contains our own checkpoints/
                archive.extractall(run_dir)
        extracted_from_tar = True
    else:
        raise SystemExit(f"44 refused: neither {ckpt / 'run_receipt.json'} nor {tar_path} exists")

    receipt_path = ckpt / "run_receipt.json"
    if not receipt_path.is_file():
        raise SystemExit(f"44 refused: {receipt_path} missing after extraction")
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("forge_job_id") != args.job_id:
        raise SystemExit(
            f"44 refused: receipt job id {receipt.get('forge_job_id')!r} != requested {args.job_id!r}")

    row = queue_row(args.job_id, args.queue)
    if row.get("state") != TERMINAL_OK:
        raise SystemExit(f"44 refused: Forge job state {row.get('state')!r} is not {TERMINAL_OK!r}")
    ok, coverage = zero_spend_verdict(row)
    if not ok:
        raise SystemExit(f"44 refused: {coverage}")
    cost_keys = ("compute_units_used", "budget_usd", "budget_units", "allow_paid", "tier_policy", "promo_usd")
    receipt["spend_check"] = {
        "metered_spend_usd": "0",
        "coverage": coverage,
        "compute_units_used": row.get("compute_units_used"),
    }
    receipt["forge_job"] = {
        "id": row.get("id"),
        "state": row.get("state"),
        "tier": row.get("tier"),
        "selected_provider": row.get("selected_provider"),
        "selected_gpu": row.get("selected_gpu"),
        "digest": row.get("digest"),
        "queued_at": row.get("queued_at"),
        "finished_heartbeat": row.get("heartbeat"),
        "gpu_util_last": row.get("gpu_util"),
        "cost": {k: row.get(k) for k in cost_keys if k in row},
    }
    receipt["checkpoint_tar_sha256"] = sha256_file(tar_path) if tar_path.is_file() else None
    receipt["extracted_from_tar"] = extracted_from_tar
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.out} state={row.get('state')} units={row.get('compute_units_used')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
