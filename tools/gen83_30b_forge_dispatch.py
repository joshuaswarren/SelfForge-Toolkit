#!/usr/bin/env python3
"""Dispatch the Gen-8.3 30B-Dense Forge job through the Darkhorse Forge compute queue.

Runs on the machine that owns the Forge queue state (a box with the ``colab`` CLI
authenticated and the Darkhorse checkout available). The job is pinned to the
included-credit Colab provider (``L4``) under the ``free_only`` tier policy: no paid
quota is ever authorized (``--budget-usd 0``, ``allow_paid`` false), so metered spend
is zero by construction.

Usage (on the dispatch host)::

    python3 tools/gen83_30b_forge_dispatch.py add
    python3 tools/gen83_30b_forge_dispatch.py watch --job dh-... [--interval 30]
    python3 tools/gen83_30b_forge_dispatch.py status [dh-...]

Options via environment::

    DARKHORSE_SRC   Darkhorse checkout with forge.compute (default ~/src/darkhorse-g54)
    PATH            must contain the authenticated ``colab`` CLI

``add`` refuses (exit 2) unless the config's ``forge_dispatch`` block is the
free-only shape — provider ``colab``, ``tier_policy`` ``free_only``,
``allow_paid`` false, ``budget_usd`` ``"0"`` — so a config edit cannot turn this
into a paid job. ``budget_units`` is forwarded to the queue; the Forge Colab
provider stops the job once the observed drop in account compute units reaches
it (a stop threshold, not a purchase). ``add`` prints the queued row (including
the ``dh-...`` Forge job id); ``watch`` ticks the queue until the job reaches a
terminal state, then prints the final row
(``succeeded``/``failed``/``cancelled``/``cleanup_required``).
Exit 0 on success, 1 when the job ends in any non-succeeded state, 2 on refusal.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "gen83_30b_dense_forge_train.py"
CONFIG = REPO / "configs" / "gen83-30b-dense-run.json"
TERMINAL = ("succeeded", "failed", "cancelled", "cleanup_required")


def queue():
    src = Path(os.environ.get("DARKHORSE_SRC", "~/src/darkhorse-g54")).expanduser()
    if not (src / "darkhorse" / "forge" / "compute" / "queue.py").is_file():
        sys.exit(f"Darkhorse checkout with forge.compute not found at {src} (set DARKHORSE_SRC)")
    sys.path.insert(0, str(src))
    from darkhorse.forge.compute import queue as forge_queue  # noqa: PLC0415
    return forge_queue


def config() -> dict:
    return json.loads(CONFIG.read_text())


FREE_ONLY = {"queue_provider": "colab", "tier_policy": "free_only", "allow_paid": False, "budget_usd": "0"}


def require_free_only(dispatch: dict) -> None:
    """Refuse anything but the free-only dispatch shape; exit 2 names the offending field."""
    for key, want in FREE_ONLY.items():
        got = dispatch.get(key)
        if got != want:
            sys.exit(f"refused: configs forge_dispatch.{key}={got!r}; this run only dispatches {want!r} (zero metered spend)")


def add() -> dict:
    cfg = config()
    dispatch = cfg["forge_dispatch"]
    require_free_only(dispatch)
    kwargs = dict(
        gpu=str(dispatch["gpu"]),
        tier_policy=str(dispatch["tier_policy"]),
        allow_cloud=bool(dispatch["allow_cloud"]),
        allow_paid=bool(dispatch["allow_paid"]),
        budget_usd=str(dispatch["budget_usd"]),
        timeout=int(dispatch["timeout_s"]),
    )
    if dispatch.get("budget_units"):
        kwargs["budget_units"] = str(dispatch["budget_units"])
    row = queue().add(str(dispatch["queue_provider"]), SCRIPT, **kwargs)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("verb", choices=("add", "watch", "status", "list"))
    parser.add_argument("--job", default="")
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--max-seconds", type=int, default=9000)
    args = parser.parse_args()
    forge_queue = queue()

    if args.verb == "add":
        print(json.dumps(add(), indent=2, sort_keys=True))
        return 0
    if args.verb == "list":
        print(json.dumps(forge_queue.jobs(), indent=2, sort_keys=True))
        return 0
    if args.verb == "status":
        print(json.dumps(forge_queue.status(args.job), indent=2, sort_keys=True))
        return 0

    # watch: tick until terminal, keeping the queue moving for this job only.
    deadline = time.time() + args.max_seconds
    while True:
        row = forge_queue.status(args.job)
        state = row.get("state")
        if state in TERMINAL:
            print(json.dumps(row, indent=2, sort_keys=True))
            return 0 if state == "succeeded" else 1
        if time.time() > deadline:
            print(json.dumps(row, indent=2, sort_keys=True))
            return 1
        result = forge_queue.tick()
        current = forge_queue.status(args.job)
        if current.get("state") != state or (result and result.get("id") == args.job):
            log = {k: current.get(k) for k in ("id", "state", "tier", "selected_gpu", "waiting", "heartbeat", "gpu_util") if k in current}
            print(json.dumps(log, sort_keys=True), flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
