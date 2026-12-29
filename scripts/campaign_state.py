#!/usr/bin/env python3
"""Persistent multi-day campaign controller for per-GPU optimization work.

Joshua #15831 (OpenVoyager pillar 3): a GPU optimization campaign runs for
days or weeks across many agent sessions. Without a shared journal every
session starts cold: it re-tries ideas that were already falsified, loses
the counter history that justifies a promotion, and forgets which kernel
descended from which. This module is the persistent journal one campaign
directory carries:

  campaigns.json          registry: one campaign per (gpu, name)
  deadends.jsonl          append-only corpus of FALSIFIED hypotheses,
                          fingerprinted so a later session can ask
                          "was this idea already killed?" before spending
  counters/<cid>.jsonl    Coreglass counter snapshots, one row per capture
  ancestry/<cid>.jsonl    promoted-kernel ancestry DAG (node -> parents)
  gates/<cid>.jsonl       Winner's-Curse gate verdicts (single-shot)
  trajectories/<cid>.jsonl  closed loop turns, one selfforge-rd-trajectory/1
                          row each (selfforge/rd_trajectory.py): hypothesis,
                          Coreglass profile, patch, bit parity, matched ABBA
                          and the keep/revert decision
  memory.jsonl            Remnic-shaped memory records emitted per event

Remnic memory-store hooks: every mutation also emits a record shaped like a
memory-store ingest row ({id, ts, kind, subject, body, tags, source}) into
the memory store — the campaign's own ``memory.jsonl`` by default, or a
shared store via ``--memory PATH`` / ``REMNIC_MEMORY``. ``resume`` reads the
corpus back and prints the briefing an agent needs to continue without a
cold start.

Winner's-Curse gating (workbook #203 policy): promotion requires ALL of —
  - confirm score >= dev score - --confirm-max-drop   (confirm is
    single-shot; it was never selected on)
  - paired McNemar vs --baseline-results significant at the adjusted alpha
    over the cumulative candidate count --trials
  - the observed score delta exceeds the A/A noise floor
    (k * sigma_null from --aa-ratios), when a floor was measured

Selection happens on dev only; the gate fails closed on missing inputs.

    python3 scripts/campaign_state.py new --gpu m4-max --name gen9-fp8
    python3 scripts/campaign_state.py deadend add --campaign gen9-fp8-a1b2 \
        --hypothesis "transpose KV before quant" --falsified-by "bench: -4% tok/s"
    python3 scripts/campaign_state.py deadend check --hypothesis "transpose kv  before quant"
    python3 scripts/campaign_state.py counters add --campaign gen9-fp8-a1b2 \
        --phase prefill --counters '{"tok_s": 412.5, "gpu_w": 38.2}'
    python3 scripts/campaign_state.py promote --campaign gen9-fp8-a1b2 \
        --kernel qmm_v3 --parents qmm_v2,qmm_v1 --score 412.5
    python3 scripts/campaign_state.py gate --campaign gen9-fp8-a1b2 \
        --candidate qmm_v3 --dev-score 0.91 --confirm-score 0.90 \
        --trials 7 --cand-results c.jsonl --baseline-results b.jsonl \
        --aa-ratios 1.012,0.998,1.004
    python3 scripts/campaign_state.py trajectory --campaign gen9-fp8-a1b2 --row turn.json
    python3 scripts/campaign_state.py resume --campaign gen9-fp8-a1b2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import winners_curse as wc  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfforge import rd_trajectory as rd  # noqa: E402

SCHEMA = 1
SOURCE = "selfforge.campaign"


# ---- storage ----------------------------------------------------------------


def _jsonl_append(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def _jsonl_rows(path: Path) -> list[dict[str, Any]]:
    """Rows of a JSONL file; a corrupt tail line fails closed (raise)."""
    rows = []
    if not path.is_file():
        return rows
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{number} is not a JSON object")
        rows.append(row)
    return rows


def _now() -> float:
    return round(time.time(), 3)


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:  # an int too big for a double, e.g. 10**400
        return False


# ---- campaigns --------------------------------------------------------------


def _registry_path(root: Path) -> Path:
    return root / "campaigns.json"


def load_registry(root: Path) -> dict[str, dict[str, Any]]:
    path = _registry_path(root)
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError(f"{path}: unsupported or missing schema")
    return data["campaigns"]


def save_registry(root: Path, campaigns: Mapping[str, Any]) -> None:
    path = _registry_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"schema": SCHEMA, "campaigns": campaigns}, indent=1, sort_keys=True),
                   encoding="utf-8")
    os.replace(tmp, path)


def campaign_id(name: str, gpu: str) -> str:
    """Human-readable stable id: <name-slug>-<4 hex>. Re-running `new` on the same
    (gpu, name) returns the existing campaign, never a duplicate."""
    slug = "".join(ch if ch.isalnum() else "-" for ch in name.lower()).strip("-")
    slug = "-".join(part for part in slug.split("-") if part) or "campaign"
    return f"{slug}-{secrets.token_hex(2)}"


def new_campaign(root: Path, name: str, gpu: str) -> dict[str, Any]:
    campaigns = load_registry(root)
    for cid, row in campaigns.items():
        if row["name"] == name and row["gpu"] == gpu:
            return {"id": cid, **row, "resumed": True}
    cid = campaign_id(name, gpu)
    row = {"name": name, "gpu": gpu, "created": _now(), "status": "active"}
    campaigns[cid] = row
    save_registry(root, campaigns)
    return {"id": cid, **row, "resumed": False}


def require_campaign(root: Path, cid: str) -> dict[str, Any]:
    campaigns = load_registry(root)
    if cid not in campaigns:
        raise KeyError(f"no campaign {cid!r} under {root}")
    return {"id": cid, **campaigns[cid]}


# ---- Remnic-shaped memory hook ----------------------------------------------

REMNIC_KIND = "campaign_event"


def emit_memory(root: Path, event: str, subject: str, body: str, data: Mapping[str, Any],
                store_path: Path | None = None) -> dict[str, Any]:
    """One ingest-shaped memory record per campaign event. `kind`/`subject`/`tags`
    follow the memory-store contract so a Remnic store ingests the file as-is;
    `resume` reads it back as the campaign's short-term memory."""
    record = {
        "id": f"cm_{secrets.token_hex(6)}",
        "ts": _now(),
        "kind": REMNIC_KIND,
        "event": event,
        "subject": subject,
        "body": body,
        "tags": sorted({"campaign", event, *(data.get("tags") or [])}),
        "source": SOURCE,
        "data": dict(data),
    }
    _jsonl_append(store_path or (root / "memory.jsonl"), record)
    return record


def memory_path(root: Path, explicit: str | None) -> Path:
    """The store the hook writes to: --memory, $REMNIC_MEMORY, else the
    campaign's own memory.jsonl."""
    if explicit:
        return Path(explicit)
    env = os.environ.get("REMNIC_MEMORY")
    if env:
        return Path(env)
    return root / "memory.jsonl"


# ---- falsified dead-end corpus ----------------------------------------------


def deadends_path(root: Path) -> Path:
    return root / "deadends.jsonl"


def fingerprint(hypothesis: str) -> str:
    """A dead end survives re-phrasing: lowercase, collapse whitespace, sha256."""
    norm = " ".join(hypothesis.lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def add_deadend(root: Path, cid: str, hypothesis: str, falsified_by: str,
                evidence: str | None = None, memory: Path | None = None,
                closure: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """`closure` is the measured or physical proof that self_review.py validates;
    a proof that differs from the recorded one is a new row, not a duplicate."""
    fp = fingerprint(hypothesis)
    for row in _jsonl_rows(deadends_path(root)):
        if row["fingerprint"] == fp and row["campaign"] == cid \
                and closure in (None, row.get("closure")):
            return {**row, "duplicate": True}
    row = {"id": f"de_{fp}", "ts": _now(), "campaign": cid, "fingerprint": fp,
           "hypothesis": hypothesis, "falsified_by": falsified_by,
           "evidence": evidence, "kind": "dead_end"}
    if closure is not None:
        row["closure"] = dict(closure)
    _jsonl_append(deadends_path(root), row)
    emit_memory(root, "dead_end", cid,
                f"falsified: {hypothesis} ({falsified_by})", row, memory)
    return row


def check_deadend(root: Path, hypothesis: str, cid: str | None = None) -> list[dict[str, Any]]:
    """Every falsified row matching the hypothesis (any campaign unless scoped) —
    the pre-flight an agent runs before spending a day on a dead idea."""
    fp = fingerprint(hypothesis)
    return [row for row in _jsonl_rows(deadends_path(root))
            if row["fingerprint"] == fp and (cid is None or row["campaign"] == cid)]


# ---- Coreglass counter history -----------------------------------------------


def counters_path(root: Path, cid: str) -> Path:
    return root / "counters" / f"{cid}.jsonl"


def add_counters(root: Path, cid: str, counters: Mapping[str, Any],
                 phase: str | None = None, source: str = "coreglass",
                 memory: Path | None = None) -> dict[str, Any]:
    if not counters:
        raise ValueError("counters must be a non-empty mapping")
    for key, value in counters.items():
        if not isinstance(key, str) or not isinstance(value, (int, float)) \
                or isinstance(value, bool) or not _finite(value):
            raise ValueError(f"counter {key!r} must map a string key to a finite number")
    row = {"id": f"ct_{secrets.token_hex(6)}", "ts": _now(), "campaign": cid,
           "phase": phase, "source": source, "kind": "counters",
           "counters": dict(counters)}
    _jsonl_append(counters_path(root, cid), row)
    emit_memory(root, "counters", cid,
                f"counters[{phase or 'run'}]: " + ", ".join(
                    f"{k}={v}" for k, v in sorted(counters.items())), row, memory)
    return row


def counter_trend(root: Path, cid: str, key: str | None = None) -> dict[str, dict[str, Any]]:
    """Per-key series summary across the campaign's whole history."""
    series: dict[str, list[float]] = {}
    for row in _jsonl_rows(counters_path(root, cid)):
        for k, v in (row.get("counters") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) \
                    and _finite(v) and (key is None or k == key):
                series.setdefault(k, []).append(v)
    return {k: {"n": len(vs), "first": vs[0], "last": vs[-1],
                "min": min(vs), "max": max(vs)} for k, vs in sorted(series.items())}


# ---- R&D trajectories ----------------------------------------------------------


def trajectories_path(root: Path, cid: str) -> Path:
    return root / "trajectories" / f"{cid}.jsonl"


def add_trajectory(root: Path, cid: str, row: Mapping[str, Any],
                   memory: Path | None = None) -> dict[str, Any]:
    """Record one closed loop turn. The row must conform to selfforge-rd-trajectory/1
    and be measured on this campaign's GPU. A turn tagged a dead end also enters the
    dead-end corpus, so `deadend check` finds its hypothesis. Recording the same row
    again changes nothing; the same trajectory_id with other content is refused."""
    campaign = require_campaign(root, cid)
    turn = rd.check(dict(row))
    if turn["hardware_id"] != campaign["gpu"]:
        raise ValueError(f"trajectory {turn['trajectory_id']!r} was measured on "
                         f"{turn['hardware_id']!r}; campaign {cid} is for {campaign['gpu']!r}")
    path = trajectories_path(root, cid)
    for old in rd.load(path) if path.is_file() else []:
        if old["trajectory_id"] == turn["trajectory_id"]:
            if old != turn:
                raise ValueError(f"trajectory {turn['trajectory_id']!r} is already recorded "
                                 "with different content")
            return {**turn, "duplicate": True}
    tag, abba = turn["decision"]["dead_end"], turn["matched_abba"]
    if tag:
        # First, so a crash before the append leaves a row a retry completes.
        measured = f": {abba['before_median']} -> {abba['after_median']} {abba['unit']}" if abba else ""
        add_deadend(root, cid, turn["hypothesis"]["text"], tag + measured,
                    f"trajectory {turn['trajectory_id']}", memory)
    rd.append(path, turn)
    emit_memory(root, "trajectory", cid,
                f"{turn['decision']['verdict']}: {turn['hypothesis']['text']}",
                {"trajectory_id": turn["trajectory_id"], "verdict": turn["decision"]["verdict"],
                 "dead_end": tag, "fingerprint": turn["hypothesis"]["fingerprint"]}, memory)
    return dict(turn)


# ---- promoted-kernel ancestry DAG --------------------------------------------


def ancestry_path(root: Path, cid: str) -> Path:
    return root / "ancestry" / f"{cid}.jsonl"


def _ancestry_nodes(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["kernel"]: r for r in rows}


def promote(root: Path, cid: str, kernel: str, parents: Sequence[str],
            score: float | None = None, notes: str | None = None,
            memory: Path | None = None) -> dict[str, Any]:
    """Record a promoted kernel and its parents. Append-only: a name is promoted
    once — a descendant variant is a new node, keeping the DAG acyclic."""
    rows = _jsonl_rows(ancestry_path(root, cid))
    nodes = _ancestry_nodes(rows)
    if kernel in nodes:
        raise ValueError(f"{kernel!r} is already promoted under {cid}")
    unknown = [p for p in parents if p not in nodes and p != "base"]
    if unknown:
        raise ValueError(f"unknown parents {unknown}: promote them first or use 'base'")
    row = {"id": f"pk_{secrets.token_hex(6)}", "ts": _now(), "campaign": cid,
           "kernel": kernel, "parents": list(parents), "score": score,
           "notes": notes, "kind": "promotion"}
    _jsonl_append(ancestry_path(root, cid), row)
    emit_memory(root, "promotion", cid,
                f"promoted {kernel} <- {', '.join(parents) or 'base'}"
                + (f" score={score}" if score is not None else ""), row, memory)
    return row


def ancestry(root: Path, cid: str, kernel: str) -> dict[str, Any]:
    """The DAG walk for one kernel: every ancestor in topological (oldest-first)
    order plus depth, cycle-safe via the visited set."""
    nodes = _ancestry_nodes(_jsonl_rows(ancestry_path(root, cid)))
    if kernel not in nodes:
        raise KeyError(f"{kernel!r} is not promoted under {cid}")
    order: list[str] = []
    visited: set[str] = set()

    def collect(name: str) -> None:
        if name in visited:
            return
        visited.add(name)
        node = nodes.get(name)
        if node is None:
            order.append(name)
            return  # 'base' and other sentinels are not promoted levels
        for parent in node["parents"]:
            collect(parent)
        order.append(name)

    collect(kernel)

    # Node depth = longest chain of promoted ancestors, computed per node
    # (memoized) so a diamond DAG's depth cannot depend on parent listing
    # order. The append-only promotion log keeps the graph acyclic; the
    # active set is a defensive guard only.
    heights: dict[str, int] = {}
    active: set[str] = set()

    def height(name: str) -> int:
        node = nodes.get(name)
        if node is None or name in active:
            return 0
        if name in heights:
            return heights[name]
        active.add(name)
        h = max((1 + height(p) for p in node["parents"] if p in nodes),
                default=0)
        active.discard(name)
        heights[name] = h
        return h

    return {"campaign": cid, "kernel": kernel, "depth": height(kernel),
            "ancestors": order, "nodes": [nodes[k] for k in order if k in nodes]}


# ---- Winner's-Curse gate ------------------------------------------------------


def gates_path(root: Path, cid: str) -> Path:
    return root / "gates" / f"{cid}.jsonl"


def gate_verdict(candidate: str, dev_score: float | None, confirm_score: float | None,
                 trials: int, cand_rows: Sequence[Mapping[str, Any]] | None,
                 base_rows: Sequence[Mapping[str, Any]] | None,
                 aa_ratios: Sequence[float] | None = None,
                 confirm_max_drop: float = 0.0, alpha: float = 0.05,
                 method: str = "holm", floor_k: float = 2.0) -> dict[str, Any]:
    """Strict single-shot gate; `promoted` only when every required check passes.
    The verdict names each failing axis in `reasons` — fail-closed on missing
    inputs rather than promoting on partial evidence."""
    checks: list[dict[str, Any]] = []
    reasons: list[str] = []

    if dev_score is None or confirm_score is None:
        reasons.append("missing --dev-score/--confirm-score")
    else:
        held = confirm_score >= dev_score - confirm_max_drop
        checks.append({"name": "confirm_hold", "ok": held,
                       "dev": dev_score, "confirm": confirm_score,
                       "max_drop": confirm_max_drop})
        if not held:
            reasons.append(
                f"confirm {confirm_score} below dev {dev_score} - {confirm_max_drop}")

    mcnemar_ok: bool | None = None
    base_score: float | None = None
    if cand_rows is None or base_rows is None:
        reasons.append("missing --cand-results/--baseline-results")
    else:
        try:
            b, c = wc.paired_pass_fail(cand_rows, base_rows, require_complete=True)
        except ValueError as exc:
            mcnemar_ok = False
            reasons.append(f"invalid paired eval evidence: {exc}")
            checks.append({"name": "mcnemar", "ok": False, "reason": str(exc)})
        else:
            base_score = sum(r["pass"] for r in base_rows) / len(base_rows)
            p = wc.mcnemar_exact_two_sided(b, c)
            threshold = wc.adjusted_alpha(alpha, trials, method)
            # Direction check first: more baseline wins is a regression, not a promote.
            mcnemar_ok = b > c and p < threshold
            checks.append({"name": "mcnemar", "ok": mcnemar_ok, "b": b, "c": c,
                           "p": p, "alpha": threshold, "trials": trials, "method": method})
            if b <= c:
                reasons.append(
                    f"mcnemar direction wrong: b={b} candidate-only wins <= "
                    f"c={c} baseline-only wins")
            elif p >= threshold:
                reasons.append(
                    f"mcnemar p={p:.4g} not below adjusted alpha {threshold:.4g} (N={trials})")

    floor_ok: bool | None = None
    if base_score is not None and confirm_score is not None:
        effect = confirm_score - base_score
        if aa_ratios and len(aa_ratios) >= 2:
            sigma = wc.sigma_null(list(aa_ratios))
            floor = wc.aa_noise_floor(sigma, floor_k)
            floor_ok = effect > floor
            checks.append({"name": "aa_floor", "ok": floor_ok, "effect": effect,
                           "floor": floor, "sigma_null": sigma, "k": floor_k})
            if not floor_ok:
                reasons.append(
                    f"effect {effect:.4g} under the A/A noise floor {floor:.4g}")
        else:
            checks.append({"name": "aa_floor", "ok": None,
                           "effect": effect, "floor": "not-measured"})

    promoted = not reasons
    return {"candidate": candidate, "promoted": promoted, "reasons": reasons,
            "checks": checks, "mcnemar_ok": mcnemar_ok, "floor_ok": floor_ok,
            "ts": _now()}


def record_gate(root: Path, cid: str, verdict: Mapping[str, Any],
                memory: Path | None = None) -> dict[str, Any]:
    row = {"id": f"gt_{secrets.token_hex(6)}", "campaign": cid,
           "kind": "gate", **dict(verdict)}
    _jsonl_append(gates_path(root, cid), row)
    emit_memory(root, "gate", cid,
                f"gate {verdict['candidate']}: "
                + ("promoted" if verdict["promoted"]
                   else "rejected (" + "; ".join(verdict["reasons"]) + ")"),
                row, memory)
    return row


# ---- resume briefing ----------------------------------------------------------


def resume(root: Path, cid: str, limit: int = 8,
           memory: str | Path | None = None) -> dict[str, Any]:
    """The briefing an agent reads at session start: who this campaign is, what
    died, what the counters say, what got promoted, and the last gate calls."""
    campaign = require_campaign(root, cid)
    deadends = [r for r in _jsonl_rows(deadends_path(root)) if r["campaign"] == cid]
    trend = counter_trend(root, cid)
    kernels = _ancestry_nodes(_jsonl_rows(ancestry_path(root, cid)))
    heads = [k for k in kernels
             if not any(k in n["parents"] for n in kernels.values())]
    gates = _jsonl_rows(gates_path(root, cid))
    turns = trajectories_path(root, cid)
    memories = [r for r in _jsonl_rows(memory_path(root, memory))
                if r.get("kind") == REMNIC_KIND and r.get("subject") == cid]
    return {
        "campaign": campaign,
        "deadends": {"n": len(deadends), "recent": deadends[-limit:]},
        "counters": trend,
        "kernels": {"n": len(kernels), "heads": sorted(heads)},
        "gates": {"n": len(gates), "last": gates[-1] if gates else None},
        "trajectories": rd.summary(rd.load(turns) if turns.is_file() else []),
        "memory_records": len(memories),
    }


# ---- CLI ----------------------------------------------------------------------


def _parse_ratios(text: str) -> list[float]:
    return [float(p) for p in text.split(",") if p.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="campaign_state.py",
                                description="Persistent multi-day per-GPU campaign controller")
    p.add_argument("--root", default="campaign", type=Path,
                   help="campaign state directory (default: ./campaign)")
    p.add_argument("--memory", default=None,
                   help="Remnic memory-store JSONL to also write (default: $REMNIC_MEMORY or <root>/memory.jsonl)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("new", help="create (or resume) a campaign")
    s.add_argument("--gpu", required=True)
    s.add_argument("--name", required=True)
    sub.add_parser("list", help="list campaigns")

    s = sub.add_parser("deadend", help="falsified dead-end corpus")
    dsub = s.add_subparsers(dest="action", required=True)
    a = dsub.add_parser("add")
    a.add_argument("--campaign", required=True)
    a.add_argument("--hypothesis", required=True)
    a.add_argument("--falsified-by", required=True)
    a.add_argument("--evidence")
    c = dsub.add_parser("check")
    c.add_argument("--hypothesis", required=True)
    c.add_argument("--campaign")

    s = sub.add_parser("counters", help="Coreglass counter history")
    csub = s.add_subparsers(dest="action", required=True)
    a = csub.add_parser("add")
    a.add_argument("--campaign", required=True)
    a.add_argument("--counters", required=True,
                   help="JSON object of name->number, e.g. '{\"tok_s\": 412.5}'")
    a.add_argument("--phase")
    a.add_argument("--source", default="coreglass")
    t = csub.add_parser("trend")
    t.add_argument("--campaign", required=True)
    t.add_argument("--key")

    s = sub.add_parser("promote", help="record a promoted kernel")
    s.add_argument("--campaign", required=True)
    s.add_argument("--kernel", required=True)
    s.add_argument("--parents", default="", help="comma-separated parent kernels (or 'base')")
    s.add_argument("--score", type=float)
    s.add_argument("--notes")
    s = sub.add_parser("ancestry", help="walk a kernel's promoted ancestry")
    s.add_argument("--campaign", required=True)
    s.add_argument("--kernel", required=True)

    s = sub.add_parser("gate", help="Winner's-Curse holdout gate (single-shot)")
    s.add_argument("--campaign", required=True)
    s.add_argument("--candidate", required=True)
    s.add_argument("--dev-score", type=float)
    s.add_argument("--confirm-score", type=float)
    s.add_argument("--confirm-max-drop", type=float, default=0.0)
    s.add_argument("--trials", type=int, required=True)
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--method", choices=["holm", "sidak"], default="holm")
    s.add_argument("--cand-results", type=Path)
    s.add_argument("--baseline-results", type=Path)
    s.add_argument("--aa-ratios", help="comma-separated identical-seed A/A ratios")
    s.add_argument("--floor-k", type=float, default=2.0)

    s = sub.add_parser("trajectory", help="record one closed loop turn (selfforge-rd-trajectory/1)")
    s.add_argument("--campaign", required=True)
    s.add_argument("--row", required=True, type=Path, help="JSON file holding the one row")

    s = sub.add_parser("resume", help="session-start briefing")
    s.add_argument("--campaign", required=True)
    s.add_argument("--limit", type=int, default=8)

    s = sub.add_parser("memory", help="memory-store records for this campaign")
    s.add_argument("--campaign", required=True)
    s.add_argument("--limit", type=int, default=20)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root: Path = args.root
    mem = memory_path(root, args.memory)

    def out(row: Mapping[str, Any]) -> None:
        print(json.dumps(row, indent=1, sort_keys=True))

    if args.cmd == "new":
        out(new_campaign(root, args.name, args.gpu))
        return 0
    if args.cmd == "list":
        out(load_registry(root))
        return 0

    if args.cmd == "deadend":
        if args.action == "add":
            require_campaign(root, args.campaign)
            row = add_deadend(root, args.campaign, args.hypothesis,
                              args.falsified_by, args.evidence, mem)
            out(row)
            return 0
        hits = check_deadend(root, args.hypothesis, args.campaign)
        out({"hypothesis": args.hypothesis, "falsified": bool(hits), "rows": hits})
        return 1 if hits else 0

    if args.cmd == "counters":
        require_campaign(root, args.campaign)
        if args.action == "add":
            counters = json.loads(args.counters)
            if not isinstance(counters, dict):
                raise SystemExit("--counters must be a JSON object")
            out(add_counters(root, args.campaign, counters, args.phase,
                             args.source, mem))
            return 0
        out(counter_trend(root, args.campaign, args.key))
        return 0

    if args.cmd == "promote":
        require_campaign(root, args.campaign)
        parents = [p.strip() for p in args.parents.split(",") if p.strip()]
        out(promote(root, args.campaign, args.kernel, parents, args.score,
                    args.notes, mem))
        return 0
    if args.cmd == "ancestry":
        out(ancestry(root, args.campaign, args.kernel))
        return 0

    if args.cmd == "gate":
        require_campaign(root, args.campaign)
        cand_rows = wc.load_result_rows(args.cand_results) if args.cand_results else None
        base_rows = wc.load_result_rows(args.baseline_results) if args.baseline_results else None
        aa = _parse_ratios(args.aa_ratios) if args.aa_ratios else None
        verdict = gate_verdict(args.candidate, args.dev_score, args.confirm_score,
                               args.trials, cand_rows, base_rows, aa,
                               args.confirm_max_drop, args.alpha, args.method,
                               args.floor_k)
        out(record_gate(root, args.campaign, verdict, mem))
        return 0 if verdict["promoted"] else 1

    if args.cmd == "trajectory":
        try:
            out(add_trajectory(root, args.campaign,
                               rd.loads(args.row.read_text(encoding="utf-8")), mem))
        except (OSError, ValueError) as why:
            raise SystemExit(f"trajectory not recorded: {why}") from None
        return 0

    if args.cmd == "resume":
        out(resume(root, args.campaign, args.limit, mem))
        return 0
    if args.cmd == "memory":
        require_campaign(root, args.campaign)
        rows = [r for r in _jsonl_rows(mem)
                if r.get("kind") == REMNIC_KIND and r.get("subject") == args.campaign]
        out({"campaign": args.campaign, "records": rows[-args.limit:]})
        return 0
    raise SystemExit(f"unknown command {args.cmd!r}")


if __name__ == "__main__":
    sys.exit(main())
