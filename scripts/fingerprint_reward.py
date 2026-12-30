#!/usr/bin/env python3
"""fingerprint_reward.py -- anti-farming, fingerprint-keyed delta reward
(ported from argus-vr-agent's XP/fingerprint progression, site mine
Joshua #14477).

A finding earns credit only for verification gates it has newly passed.
Re-logging the same finding -- same fingerprint -- under a new candidate
id, a new run, or a cosmetic rewrite pays zero: the ledger keys on the
fingerprint, not on who submitted it or when.

  credit = number of gates in `gates_passed` the fingerprint had not
           passed in any earlier sighting.

The ledger is a plain dict (JSON-persistable) so a nightly loop can keep
it on disk; load/save helpers do the JSON round-trip. Keys are the
fingerprint hex; values record the union of gates passed and sighting
count.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def fingerprint(*parts: str) -> str:
    """Stable identity of a finding: sha256 over its canonical parts
    (e.g. cluster signature + normalized rule text), truncated to 16 hex.
    Normalization is the caller's job -- the fingerprint must key on what
    the finding IS, not on how the candidate spells it."""
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


def record(ledger: dict, fp: str, gates_passed, ts: str | None = None) -> dict:
    """Register one sighting of `fp` with the gates it passed this time.

    Returns {new_gates, credit, sightings, first_seen}: ``credit`` is the
    count of newly-passed gates -- zero for a re-logged duplicate --
    ``new_gates`` names them. ``gates_passed`` may be any iterable of
    gate names; unknown-vs-known is by exact string."""
    entry = ledger.setdefault(
        fp, {"gates": [], "sightings": 0,
             "first_seen": ts, "last_seen": ts})
    gates_now = {str(g) for g in gates_passed}
    new = sorted(gates_now - set(entry["gates"]))
    entry["sightings"] += 1
    if ts is not None:
        entry["last_seen"] = ts
        if entry["first_seen"] is None:
            entry["first_seen"] = ts
    entry["gates"] = sorted(set(entry["gates"]) | gates_now)
    return {"fingerprint": fp, "new_gates": new, "credit": len(new),
            "sightings": entry["sightings"],
            "first_seen": entry["first_seen"]}


def _entry_ok(entry) -> bool:
    """The shape record() needs: without it, a string 'gates' silently
    spreads into per-character gates and pays duplicate credit, and a
    string 'sightings' crashes record() unnamed."""
    return (isinstance(entry, dict)
            and isinstance(entry.get("gates"), list)
            and all(isinstance(g, str) for g in entry["gates"])
            and type(entry.get("sightings")) is int and entry["sightings"] >= 0
            and (entry.get("first_seen") is None or isinstance(entry["first_seen"], str))
            and (entry.get("last_seen") is None or isinstance(entry["last_seen"], str)))


def load(path: str | Path) -> dict:
    """The ledger dict, or {} for a missing file. A corrupt ledger is a
    loud failure -- silently resetting it would un-record every gate and
    let farmed duplicates re-earn credit."""
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"fingerprint ledger {p} is not a JSON object")
    for fp, entry in data.items():
        if not _entry_ok(entry):
            raise ValueError(
                f"fingerprint ledger {p}: entry {fp!r} is not a ledger entry "
                "(need gates: [str], sightings: int >= 0, str-or-null seen stamps)")
    return data


def save(ledger: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n")
