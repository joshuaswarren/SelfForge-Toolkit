#!/usr/bin/env python3
"""One parity receipt, with a pass or fail per suite, from two or more swap receipts of one pack (G07).

    python3 scripts/swap_parity_receipt.py swap-a.json swap-b.json [...] --out parity.json

Each input is the output of selfforge.swap_replay or scripts/swap_replay_gate.py, or a committed
run record that holds that output under `receipt`. No pack is read and nothing is replayed again.

A suite passes when every swap in every input replayed it, over the same number of checks, and every
check matched its frozen verdict. The counts come from each input's per-suite detail, not its summary.
The receipt passes when every suite does and every swap is recorded at parity 1.0.

Exit 0: pass. 1: refused (an input cannot be read, or the inputs cannot be compared), reason on stderr
and no receipt. 2: wrong arguments. 4: the receipt was written and something is below parity.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

SCHEMA = "selfforge/swap-parity-receipt/v1"
REPLAY, RUN = "selfforge/swap-replay/v1", "selfforge/swap-replay-run/v1"
SCOPE = ("Replay parity over recorded swap receipts: frozen verdicts re-derived under each swap. A reproduced "
         "frozen failure counts as a match. No model was run. Where `tokenized` is false, the swap's tokenizer "
         "was not applied to that suite, so its result does not depend on the model.")
# part of a replay receipt -> (suite kind, total field, matched field) of its `detail` entries
PARTS = {"evals": ("workflow_eval", "cases", "matched"),
         "failures": ("failure_dataset", "records", "passed"),
         "memory": ("memory_recall", "probes", "passed")}


def load(path: Path) -> dict[str, Any]:
    """{path, sha256, receipt} of the swap-replay receipt in `path`, unwrapped from a run record."""
    raw = path.read_bytes()
    document = receipt = json.loads(raw)
    if isinstance(document, dict) and document.get("schema") == RUN:
        receipt = document.get("receipt")
    if not isinstance(receipt, dict) or receipt.get("schema") != REPLAY:
        raise ValueError(f"{path}: holds no {REPLAY} receipt")
    line = json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    digest = hashlib.sha256(line.encode()).hexdigest()
    if receipt is not document and document.get("receipt_sha256", digest) != digest:
        raise ValueError(f"{path}: the receipt does not match its receipt_sha256")
    if not isinstance(receipt.get("swaps"), list) or not receipt["swaps"]:
        raise ValueError(f"{path}: the receipt lists no swap")
    if not isinstance(receipt.get("pack"), dict) or not receipt["pack"].get("manifest_sha256"):
        raise ValueError(f"{path}: the receipt does not name the pack it replayed")
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "replay_sha256": digest, "receipt": receipt}


def suites_of(receipt: dict[str, Any], swap: dict[str, Any], where: str) -> dict[tuple[str, str], dict[str, Any]]:
    """(kind, suite) -> matched, total and tokenized for one swap. Baselines of the same suite are summed."""
    counts: dict[tuple[str, str], dict[str, Any]] = {}
    for part, (kind, total_key, matched_key) in PARTS.items():
        # Older receipts have no failures or memory per swap: one untokenized result stood for every swap.
        own = (swap.get("tokenization") or {}).get("evals") if part == "evals" else swap.get(part)
        result = own or receipt[part]
        if result["parity"] is None:
            continue  # the pack has no such part
        if not result.get("detail"):
            raise ValueError(f"{where}: no per-suite detail for {part}")
        for name, detail in result["detail"].items():
            matched, total = detail[matched_key], detail[total_key]
            if type(matched) is not int or type(total) is not int or not 0 <= matched <= total:
                raise ValueError(f"{where}: {part} {name!r} has impossible counts {matched!r}/{total!r}")
            count = counts.setdefault((kind, detail.get("suite", name)), {"matched": 0, "total": 0})
            count["matched"] += matched
            count["total"] += total
            count["tokenized"] = bool(own and swap.get("tokenization"))
    return counts


def combine(inputs: list[dict[str, Any]], created_at: str) -> dict[str, Any]:
    """The parity receipt for the loaded `inputs`; refuses inputs that cannot be compared."""
    if len(inputs) < 2:
        raise ValueError("needs two or more swap receipts")
    seen: dict[str, str] = {}
    for entry in inputs:
        if entry["replay_sha256"] in seen:
            raise ValueError(f"{entry['path']} holds the same replay as {seen[entry['replay_sha256']]}")
        seen[entry["replay_sha256"]] = entry["path"]
    packs = {entry["path"]: entry["receipt"]["pack"]["manifest_sha256"] for entry in inputs}
    if len(set(packs.values())) != 1:
        raise ValueError("the inputs replay different packs: " + ", ".join(f"{k} {v}" for k, v in packs.items()))

    ran = []
    for entry in inputs:
        for swap in entry["receipt"]["swaps"]:
            where = f"{entry['path']}: {swap['model']}"
            ran.append({"receipt": entry["path"], "model": swap["model"],
                        "pass": swap["pass"] is True and swap["parity"] == 1.0,
                        "suites": suites_of(entry["receipt"], swap, where)})
    suites = []
    for kind, name in dict.fromkeys(key for swap in ran for key in swap["suites"]):
        rows = []
        for swap in ran:
            count = swap["suites"].get((kind, name), {"matched": 0, "total": 0, "tokenized": False})
            rows.append({"receipt": swap["receipt"], "model": swap["model"], **count,
                         "parity": count["matched"] / count["total"] if count["total"] else None})
        reasons = [f"{row['model']} in {row['receipt']}: "
                   + (f"{row['matched']}/{row['total']} matched" if row["total"] else "not replayed")
                   for row in rows if row["parity"] != 1.0]
        totals = sorted({row["total"] for row in rows if row["total"]})
        if len(totals) > 1:
            reasons.append(f"the swaps replayed different numbers of checks: {totals}")
        suites.append({"kind": kind, "suite": name, "parity": min(row["parity"] or 0.0 for row in rows),
                       "pass": not reasons, "reasons": reasons, "swaps": rows})
    swaps = [{key: swap[key] for key in ("receipt", "model", "pass")} for swap in ran]
    return {"schema": SCHEMA, "created_at": created_at, "scope": SCOPE,
            "pack_manifest_sha256": next(iter(packs.values())),
            "inputs": [{key: entry[key] for key in ("path", "sha256")} for entry in inputs],
            "swaps": swaps, "suites": suites,
            "pass": bool(suites) and all(entry["pass"] for entry in (*suites, *swaps))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("receipts", nargs="+", type=Path, metavar="RECEIPT", help="two or more swap receipts of one pack")
    parser.add_argument("--out", type=Path, required=True, help="write the parity receipt here")
    parser.add_argument("--created-at", help="UTC, as 2026-12-24T20:00:00Z; pins the receipt (default: now)")
    args = parser.parse_args(argv)
    if len(args.receipts) < 2:
        parser.error("needs two or more swap receipts")
    if args.out.resolve() in [path.resolve() for path in args.receipts]:
        parser.error("--out is one of the inputs")
    stamp_format = "%Y-%m-%dT%H:%M:%SZ"
    try:
        args.out.unlink(missing_ok=True)  # a refused run must not leave an earlier receipt behind
        if args.created_at:
            datetime.datetime.strptime(args.created_at, stamp_format)
        stamp = args.created_at or datetime.datetime.now(datetime.timezone.utc).strftime(stamp_format)
        result = combine([load(path) for path in args.receipts], stamp)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except Exception as error:  # noqa: BLE001 - an unforeseen error must not read as a pass
        print(f"REFUSED: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    for suite in result["suites"]:
        print(f"{'PASS' if suite['pass'] else 'FAIL'} {suite['kind']} {suite['suite']}: parity {suite['parity']:.4f} "
              f"over {len(suite['swaps'])} swap replays" + "".join(f"\n  {reason}" for reason in suite["reasons"]))
    for swap in result["swaps"]:
        if not swap["pass"]:
            print(f"FAIL {swap['model']} in {swap['receipt']}: recorded below parity 1.0")
    print(f"{'PASS' if result['pass'] else 'FAIL'}: {len(result['inputs'])} swap receipts -> {args.out}")
    return 0 if result["pass"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
