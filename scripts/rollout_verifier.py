#!/usr/bin/env python3
"""Local rollout verifier harness: score recorded teacher rollouts locally.

Scores a JSONL of recorded rollouts (e.g. outputs distilled from a large
teacher such as the 594B model behind the Gen-8.1 corpora) against the
verifiers this repo already ships, without any API or hosted judge:

  * ``cuda``  -- OptBench-v5 parity (``optbench_v5.verify_v5_pair``): the
    rollout's torch ``forward`` is re-executed against the pinned reference
    on the frozen public task table. Runs on the CUDA device when one is
    present, else on CPU — parity is verified either way; timing gates stay
    off so a CPU host never silently skips a rollout.
  * ``metal`` -- OptBench-Apple held-out verification
    (``optbench_apple_heldout.verify_apple_candidate``): static architecture
    rules plus the rollout's pure-Python twin against the pinned reference
    and golden vectors. No torch, no Apple hardware needed; a live runner
    may be injected on an Apple host and a live failure is final.
  * ``unit``  -- pinned exact-answer checks: ``apl-knw-*`` ids grade the
    reply's JSON letter against the knowledge suite; ``unit-*`` ids grade
    exact_short against answers derived from the pinned verifier manifests.

Every rollout is scored, recorded as an error, or the run fails: a rollout
whose verifier raises is counted in ``n_error`` and never silently dropped,
and the ``rollout-verify/1`` receipt verdict is PASS only when nothing
errored, at least ``--min-rollouts`` rollouts were scored, and (optionally)
the pass rate clears ``--min-pass-rate``.

Usage:
    python3 scripts/rollout_verifier.py --rollouts rollouts.jsonl \\
        --out receipt.json

Record schema (``rollout-record/1``, one JSON object per line):
    rollout_id  unique id
    family      "cuda" | "metal" | "unit"
    task_id     id in the family's pinned table (v5-pub-*, apl-hld-*,
                apl-knw-* or unit-*)
    response    the teacher's raw output (torch source, kernel source,
                or free text answer)
    twin        optional pure-Python twin for metal rollouts
                (the OptBench-Apple ``python_twin`` field)
    note        optional provenance string, carried into the receipt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import optbench_apple_heldout as oah
import optbench_v5 as v5

SCHEMA = "rollout-verify/1"
RECORD_SCHEMA = "rollout-record/1"
FAMILIES = ("cuda", "metal", "unit")
REQUIRED_FIELDS = ("rollout_id", "family", "task_id", "response")


# ---------------------------------------------------------------------------
# pinned unit tasks (answers derived from the pinned verifier manifests)
# ---------------------------------------------------------------------------

def unit_tasks() -> dict[str, dict[str, str]]:
    """Exact-short unit tasks whose answers come from the pinned tables.

    The answers are read from the verifier manifests at call time, so the
    tasks can never drift from what the local verifiers actually pin.
    """
    n_v5 = len(v5._canonical_task_table())
    n_apple = len(oah.load_tasks_apple())
    return {
        "unit-v5-manifest-sha256": {
            "answer": v5.PUBLIC_MANIFEST_SHA256,
            "question": "Reply with the pinned SHA-256 manifest digest that "
                        "load_tasks_v5() enforces for the OptBench-v5 public split.",
        },
        "unit-apple-manifest-sha256": {
            "answer": oah.APPLE_MANIFEST_SHA256,
            "question": "Reply with the pinned SHA-256 manifest digest that "
                        "load_tasks_apple() enforces for the OptBench-Apple held-out split.",
        },
        "unit-v5-task-count": {
            "answer": str(n_v5),
            "question": "Reply with the number of tasks in the frozen OptBench-v5 "
                        "public task table.",
        },
        "unit-apple-task-count": {
            "answer": str(n_apple),
            "question": "Reply with the number of tasks in the OptBench-Apple "
                        "held-out split.",
        },
    }


def grade_unit(task_id: str, response: str) -> dict[str, Any]:
    """Score one unit rollout against the pinned table.

    ``apl-knw-*`` ids grade the reply's JSON letter against the pinned
    knowledge suite; ``unit-*`` ids grade exact_short (case-insensitive
    substring, the harbor contract) against the pinned answer.
    """
    if task_id.startswith("apl-knw-"):
        items = {i["id"]: i for i in
                 oah.grade_knowledge(oah.parse_knowledge_reply(response or ""))["items"]}
        if task_id not in items:
            raise ValueError(f"unit task {task_id!r} is not in the pinned knowledge suite")
        item = items[task_id]
        return {
            "verdict": "pass" if item["pass"] else "fail",
            "reason": None if item["pass"] else
                      f"answered {item['answer']!r}, expected {item['expected']}",
            "answered": item["answer"],
            "expected": item["expected"],
        }
    tasks = unit_tasks()
    if task_id not in tasks:
        raise ValueError(f"unit task {task_id!r} is not pinned; known: {sorted(tasks)}")
    answer = tasks[task_id]["answer"]
    ok = answer.lower() in (response or "").lower()
    return {"verdict": "pass" if ok else "fail",
            "reason": None if ok else f"exact_short miss against pinned {answer[:16]!r}",
            "answered": None, "expected": answer}


# ---------------------------------------------------------------------------
# per-family verifier dispatch
# ---------------------------------------------------------------------------

def cuda_device(requested: str | None = None) -> str:
    """The device CUDA rollouts are verified on: requested CUDA device when
    one is really available, else CPU (parity still runs; timing stays off)."""
    device = requested or "cuda"
    if device.startswith("cuda"):
        try:
            import torch
            if not torch.cuda.is_available():
                return "cpu"
        except ImportError:
            return "cpu"
    return device


def verify_cuda(record: Mapping[str, Any], task: v5.TaskV5, *, device: str = "cpu") -> dict[str, Any]:
    """OptBench-v5 parity verdict for one recorded rollout (no timing gate)."""
    verdict = v5.verify_v5_pair(str(record["response"]), task, device=device, timing_iters=0)
    return {"verdict": verdict["verdict"], "reason": verdict.get("reason"),
            "device": device,
            "max_abs_err": verdict.get("max_abs_err"),
            "failed_dists": [d for d in ("uniform", "sparse", "unaligned")
                             if verdict.get("reason", "") and verdict.get("reason", "").startswith(f"{d}:")]
            or None}


def verify_metal(record: Mapping[str, Any], task: oah.AppleTask, *,
                 live_runner: Callable[[oah.AppleTask, str], Mapping[str, Any]] | None = None,
                 seed: int = 0) -> dict[str, Any]:
    """OptBench-Apple held-out verdict: static rules + numeric oracle (+ live)."""
    verdict = oah.verify_apple_candidate(
        task, str(record["response"]), twin=record.get("twin"),
        live_runner=live_runner, seed=seed)
    return {"verdict": verdict["verdict"], "reason": verdict.get("reason"),
            "oracle_ok": verdict["oracle_ok"], "live_ok": (verdict["live"] or {}).get("ok"),
            "failed_rules": [f["rule"] for f in verdict["failed_rules"]] or None}


def verify_rollout(record: Mapping[str, Any], *, tasks_cuda: Mapping[str, v5.TaskV5],
                   tasks_metal: Mapping[str, oah.AppleTask], device: str = "cpu",
                   live_runner=None, seed: int = 0) -> dict[str, Any]:
    """Dispatch one record to its family verifier; raise on unknown ids."""
    family = record["family"]
    task_id = record["task_id"]
    if family == "cuda":
        if task_id not in tasks_cuda:
            raise ValueError(f"cuda task {task_id!r} is not in the pinned OptBench-v5 table")
        return verify_cuda(record, tasks_cuda[task_id], device=device)
    if family == "metal":
        if task_id not in tasks_metal:
            raise ValueError(f"metal task {task_id!r} is not in the pinned OptBench-Apple table")
        return verify_metal(record, tasks_metal[task_id], live_runner=live_runner, seed=seed)
    if family == "unit":
        return grade_unit(task_id, str(record["response"]))
    raise ValueError(f"unknown verifier family {family!r}")


# ---------------------------------------------------------------------------
# record loading (fail closed on every malformed row)
# ---------------------------------------------------------------------------

def load_rollouts(path: str | Path) -> list[dict[str, Any]]:
    """Parse and validate a ``rollout-record/1`` JSONL file.

    Every structural problem -- bad JSON, missing fields, an unknown family,
    a duplicate rollout_id -- raises immediately naming the offending line;
    nothing is skipped.
    """
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"line {lineno}: not valid JSON: {exc}") from None
        if not isinstance(r, dict):
            raise ValueError(f"line {lineno}: record must be a JSON object")
        missing = [f for f in REQUIRED_FIELDS if not isinstance(r.get(f), str) or not r.get(f)]
        if missing:
            raise ValueError(f"line {lineno}: missing/empty required fields {missing}")
        if r["family"] not in FAMILIES:
            raise ValueError(f"line {lineno}: unknown family {r['family']!r}; expected one of {FAMILIES}")
        if r["rollout_id"] in seen:
            raise ValueError(f"line {lineno}: duplicate rollout_id {r['rollout_id']!r}")
        seen.add(r["rollout_id"])
        rows.append(r)
    if not rows:
        raise ValueError(f"{path}: no rollout records")
    return rows


# ---------------------------------------------------------------------------
# harness + receipt
# ---------------------------------------------------------------------------

def devices_snapshot(device: str) -> dict[str, Any]:
    """What the run actually verified on (torch may be absent: recorded, not hidden)."""
    try:
        import torch
        info = {"torch": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "mps_available": bool(torch.backends.mps.is_available())}
    except ImportError:
        info = {"torch": None, "cuda_available": False, "mps_available": False}
    return {**info, "cuda_verify_device": device}


def run_harness(records: Sequence[Mapping[str, Any]], *, device: str | None = None,
                live_runner: Callable[[oah.AppleTask, str], Mapping[str, Any]] | None = None,
                seed: int = 0, min_rollouts: int = 10,
                min_pass_rate: float | None = None) -> dict[str, Any]:
    """Score every record and build the ``rollout-verify/1`` receipt.

    A verifier that raises turns the rollout into an ``error`` verdict -- it
    is counted and listed, never silently scored. The receipt verdict is
    PASS only when: no rollout errored, at least ``min_rollouts`` rollouts
    were scored, and (when ``min_pass_rate`` is set) the pass rate clears it.
    """
    device = cuda_device(device)
    tasks_cuda = {t.task_id: t for t in v5._canonical_task_table()}
    tasks_metal = {t.task_id: t for t in oah.load_tasks_apple()}
    scored: list[dict[str, Any]] = []
    for r in records:
        row = {k: r.get(k) for k in ("rollout_id", "family", "task_id", "note")}
        try:
            verdict = verify_rollout(r, tasks_cuda=tasks_cuda, tasks_metal=tasks_metal,
                                     device=device, live_runner=live_runner, seed=seed)
        except Exception as exc:  # noqa: BLE001 - an infra error is recorded, never scored
            row.update({"verdict": "error",
                        "reason": f"{type(exc).__name__}: {exc}"})
        else:
            row.update(verdict)
        scored.append(row)
    n_pass = sum(1 for r in scored if r["verdict"] == "pass")
    n_fail = sum(1 for r in scored if r["verdict"] == "fail")
    n_error = sum(1 for r in scored if r["verdict"] == "error")
    scored_n = n_pass + n_fail
    pass_rate = round(n_pass / scored_n, 4) if scored_n else None

    by_family: dict[str, dict[str, Any]] = {}
    for family in FAMILIES:
        rows = [r for r in scored if r["family"] == family]
        p = sum(1 for r in rows if r["verdict"] == "pass")
        f = sum(1 for r in rows if r["verdict"] == "fail")
        e = sum(1 for r in rows if r["verdict"] == "error")
        by_family[family] = {"n": len(rows), "n_pass": p, "n_fail": f, "n_error": e,
                             "pass_rate": round(p / (p + f), 4) if p + f else None}

    failures: list[str] = []
    if n_error:
        failures.append(f"{n_error} rollout(s) errored")
    if scored_n < min_rollouts:
        failures.append(f"only {scored_n} rollout(s) scored, need >= {min_rollouts}")
    if min_pass_rate is not None and (pass_rate is None or pass_rate < min_pass_rate):
        failures.append(f"pass_rate {pass_rate} < required {min_pass_rate}")
    return {
        "schema": SCHEMA,
        "verdict": "PASS" if not failures else "FAIL",
        "failures": failures or None,
        "n_rollouts": len(scored),
        "n_scored": scored_n,
        "n_pass": n_pass,
        "n_fail": n_fail,
        "n_error": n_error,
        "pass_rate": pass_rate,
        "by_family": by_family,
        "devices": devices_snapshot(device),
        "min_rollouts": min_rollouts,
        "min_pass_rate": min_pass_rate,
        "rollouts": scored,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rollouts", type=Path, required=True,
                    help="JSONL of rollout-record/1 records (teacher outputs)")
    ap.add_argument("--out", type=Path, help="write the rollout-verify/1 receipt JSON here")
    ap.add_argument("--device", help="force a torch device for cuda rollouts (default: cuda if available, else cpu)")
    ap.add_argument("--seed", type=int, default=0, help="oracle input seed for metal rollouts")
    ap.add_argument("--min-rollouts", type=int, default=10,
                    help="receipt fails when fewer rollouts were scored (default 10)")
    ap.add_argument("--min-pass-rate", type=float, default=None,
                    help="optional stricter gate on the pass rate")
    args = ap.parse_args(argv)

    try:
        records = load_rollouts(args.rollouts)
    except ValueError as exc:
        print(f"rollout_verifier: {exc}", file=sys.stderr)
        return 2
    receipt = run_harness(records, device=args.device, seed=args.seed,
                          min_rollouts=args.min_rollouts, min_pass_rate=args.min_pass_rate)
    receipt["source"] = {"path": str(args.rollouts),
                         "record_schema": RECORD_SCHEMA,
                         "sha256": _file_sha256(args.rollouts)}
    if args.out:
        args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in
                      ("schema", "verdict", "n_rollouts", "n_pass", "n_fail", "n_error",
                       "pass_rate", "failures", "devices")}, indent=2, sort_keys=True))
    return 0 if receipt["verdict"] == "PASS" else 1


def _file_sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
