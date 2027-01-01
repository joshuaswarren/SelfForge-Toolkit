#!/usr/bin/env python3
"""Prove a Forge CloudRift job's cost was settled from included credit, from the provider ledger.

Read-only: ``account/info``, ``account/transactions/list`` and ``instances/list`` by status
(filtered by the job tag; a terminated rental drops out of the by-tag selector).
Nothing here rents, terminates or changes anything. The output is what
``tools/gen83_forge_receipt_merge.py --credit-evidence`` attaches to a receipt as
``included_credit``, so a budgeted rental's coverage is shown from the ledger instead of
being asserted:

- the account balance before the dispatch (recorded by the operator) and after,
- every rental tagged with the Forge job id, and the usage debits the provider posted
  against them,
- the ledger's credit entries by kind: a promotional grant is included credit; any card
  payment or top-up is counted, and ``covered_by_included_credit`` is true only when the
  balance has no other source.

Usage::

    python3 tools/gen83_cloudrift_credit_evidence.py --job-id dh-... \\
        --balance-before 42200 --balance-before-at 2027-01-01T04:25:00Z \\
        --out data/receipts/gen83_35b_a3b_credit.json

``CLOUDRIFT_API_KEY``, or ``--key-file`` (default
``~/.config/homelab-secrets/cloudrift-api-key``), names the same key the Forge's CloudRift
provider reads. Exit 0 when written, 44 when the job has no rental on the account.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

API = "https://api.cloudrift.ai/api/v1/"
SCHEMA = "selfforge-cloudrift-included-credit/1"
DEFAULT_KEY_FILE = Path("~/.config/homelab-secrets/cloudrift-api-key").expanduser()


def _post(key: str, action: str, data, version: str = "2026-12-28") -> dict:
    body = json.dumps({"version": version, "data": data}).encode()
    request = urllib.request.Request(API + action, data=body, headers={"Content-Type": "application/json"})
    request.add_unredirected_header("X-API-Key", key)
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["data"]


def entry_kind(info) -> str:
    """Ledger entry kind: a 'PromoCode: ...' text, or the single key of a structured entry."""
    if isinstance(info, str):
        return info.split(":", 1)[0].strip() or "text"
    if isinstance(info, dict) and info:
        return next(iter(info))
    return "unknown"


def summarize(job_id: str, balance_before: int, balance_before_at: str, info: dict,
              transactions: list[dict], instances: list[dict]) -> dict:
    """The evidence document from three read-only responses plus the operator's 'before' reading."""
    credits: dict[str, list] = {}
    usage_total = 0
    for entry in transactions:
        amount = int(entry.get("amount") or 0)
        kind = entry_kind(entry.get("info"))
        if amount > 0:
            credits.setdefault(kind, []).append({"created_at": entry.get("created_at"), "amount": amount})
        elif kind == "Usage":
            usage_total += amount
    rentals = {str(vm.get("id")): vm for vm in instances if job_id in (vm.get("tags") or [])}
    # The ledger's resource_id is the billed executor, not the instance id the rental list
    # returns (they differ: 5c6ee25c... vs 5c6d8cae... for dh-57db786d), so the rental's
    # generated name is the join key as well.
    names = {str(vm.get("instance_name")) for vm in rentals.values()}
    debits = [entry for entry in transactions
              if entry_kind(entry.get("info")) == "Usage"
              and (str((entry.get("info") or {}).get("Usage", {}).get("resource_id")) in rentals
                   or str((entry.get("info") or {}).get("Usage", {}).get("resource_name")) in names)]
    after = int(info.get("balance") or 0)
    non_promo_credits = sorted(kind for kind in credits if kind != "PromoCode")
    return {
        "schema": SCHEMA,
        "forge_job_id": job_id,
        "provider": "cloudrift",
        "balance_before_cents": balance_before,
        "balance_before_at": balance_before_at,
        "balance_after_cents": after,
        "pending": info.get("pending"),
        "holds": info.get("holds") or [],
        "observed_delta_cents": balance_before - after,
        "job_rentals": [{"id": vm.get("id"), "name": vm.get("instance_name"), "status": vm.get("status"),
                         "created_at": vm.get("created_at"), "resources_released": vm.get("resources_released")}
                        for vm in rentals.values()],
        "job_usage_debits": [{"created_at": e.get("created_at"), "amount": int(e.get("amount") or 0)} for e in debits],
        "job_usage_total_cents": sum(int(e.get("amount") or 0) for e in debits),
        "ledger": {
            "credit_entries_by_kind": credits,
            "credit_total_cents": sum(c["amount"] for rows in credits.values() for c in rows),
            "usage_debits": sum(1 for e in transactions if entry_kind(e.get("info")) == "Usage"),
            "usage_total_cents": usage_total,
            "card_payment_entries": sum(len(credits.get(kind, [])) for kind in non_promo_credits),
        },
        # Included credit means the balance has no source other than promotional grants: a card
        # payment or top-up anywhere in the ledger flips this to false, whatever the job cost.
        "covered_by_included_credit": bool(credits) and not non_promo_credits and after >= 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--balance-before", type=int, required=True, help="account balance in cents read before the dispatch")
    parser.add_argument("--balance-before-at", required=True, help="when that reading was taken (ISO 8601)")
    parser.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    key = (os.environ.get("CLOUDRIFT_API_KEY") or args.key_file.read_text()).strip()
    info = _post(key, "account/info", None)
    transactions = _post(key, "account/transactions/list", None)["transactions"]
    # A terminated rental drops out of the by-tag selector, so read the status listings
    # (most recent first) and keep the ones tagged with the job.
    instances = []
    for statuses in (["Active", "Initializing", "Deactivating"], ["Inactive", "Failed"]):
        data = {"selector": {"ByStatus": {"statuses": statuses, "limit": 100}}}
        instances += [vm for vm in _post(key, "instances/list", data)["instances"]
                      if args.job_id in (vm.get("tags") or [])]
    if not instances:
        print(f"44 refused: no rental tagged {args.job_id} on the account", file=sys.stderr)
        return 44
    evidence = summarize(args.job_id, args.balance_before, args.balance_before_at, info, transactions, instances)
    args.out.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.out}: job usage {evidence['job_usage_total_cents']} cents, "
          f"covered_by_included_credit={evidence['covered_by_included_credit']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
