#!/usr/bin/env python3
"""Dispatch a Gen-8.3 Forge job through the Darkhorse Forge compute queue.

Runs on the machine that owns the Forge queue state (a box with the ``colab`` CLI
authenticated and the Darkhorse checkout available). The job is pinned to the
included-credit Colab provider under the ``free_only`` tier policy: no paid quota is
ever authorized (``--budget-usd 0``, ``allow_paid`` false), so metered spend is zero by
construction.

Families (``--family``, default ``12B-Dense``):

- ``12B-Dense``: ``configs/gen83-12b-dense-run.json`` + ``scripts/gen83_12b_dense_forge_train.py``
- ``30B-Dense``: ``configs/gen83-30b-dense-run.json`` + ``scripts/gen83_30b_dense_forge_train.py``
- ``35B-A3B``:   ``configs/gen83-35b-a3b-run.json`` + ``scripts/gen83_35b_a3b_forge_train.py``

Everything the queue needs (provider, GPU tier, tier policy, budgets, timeout, the
optional artifact/step contract and the crew goal) is read from the family's run
config ``forge_dispatch`` block, so the dispatch policy is pinned beside the recipe.

Usage (on the dispatch host)::

    python3 tools/gen83_forge_dispatch.py add [--family 35B-A3B]
    python3 tools/gen83_forge_dispatch.py add --family 35B-A3B --promo-expires 2027-01-01T12:00:00+00:00
    python3 tools/gen83_forge_dispatch.py add --family 35B-A3B --allow-paid
    python3 tools/gen83_forge_dispatch.py watch --family 35B-A3B --job dh-... [--interval 30]
    python3 tools/gen83_forge_dispatch.py status [dh-...]

Two opt-in automatic-dispatch fallbacks, each declared by the family's run config and never
by the operator: ``--promo-expires`` adds a reserved node-quota slice (server-side coverage
required), ``--allow-paid`` adds the config's hard-budgeted CloudRift rental after the
config's free-wait policy. Both keep offering trusted SSH and the Colab units first.

Options via environment::

    DARKHORSE_SRC   Darkhorse checkout with forge.compute (default ~/src/darkhorse-g54)
    PATH            must contain the authenticated ``colab`` CLI

``add`` prints the queued row (including the ``dh-...`` Forge job id);
``watch`` ticks the queue until the job reaches a terminal state, then prints the
final row (``succeeded``/``failed``/``cancelled``/``cleanup_required``).
Exit 0 on success, 1 when the job ends in any non-succeeded state.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FAMILIES = {
    "12B-Dense": {
        "script": "scripts/gen83_12b_dense_forge_train.py",
        "config": "configs/gen83-12b-dense-run.json",
    },
    "30B-Dense": {
        "script": "scripts/gen83_30b_dense_forge_train.py",
        "config": "configs/gen83-30b-dense-run.json",
    },
    "35B-A3B": {
        "script": "scripts/gen83_35b_a3b_forge_train.py",
        "config": "configs/gen83-35b-a3b-run.json",
    },
}
DEFAULT_FAMILY = "12B-Dense"
TERMINAL = ("succeeded", "failed", "cancelled", "cleanup_required")
# Free-tier by construction; a config that says otherwise is refused before anything is queued.
FREE_ONLY = {"tier_policy": "free_only", "allow_paid": False, "budget_usd": "0"}


def paths(family: str) -> tuple[Path, Path]:
    entry = FAMILIES[family]
    return REPO / entry["script"], REPO / entry["config"]


def queue():
    override = os.environ.get("DARKHORSE_SRC")
    candidates = [Path(override).expanduser()] if override else [
        Path("~/src/darkhorse-g54").expanduser(),
        Path("~/src/darkhorse").expanduser(),
    ]
    for src in candidates:
        if (src / "darkhorse" / "forge" / "compute" / "queue.py").is_file():
            if str(src) not in sys.path:
                sys.path.insert(0, str(src))
            from darkhorse.forge.compute import queue as forge_queue  # noqa: PLC0415
            return forge_queue
    if not override:
        try:
            from darkhorse.forge.compute import queue as forge_queue  # noqa: PLC0415
            return forge_queue
        except ImportError:
            pass
    looked = ", ".join(str(p) for p in candidates)
    sys.exit(f"Darkhorse checkout with forge.compute not found at {looked} (set DARKHORSE_SRC)")


def config(family: str = DEFAULT_FAMILY) -> dict:
    return json.loads(paths(family)[1].read_text())


def enqueue_kwargs(dispatch: dict) -> dict:
    """The queue.add() options for one run config's forge_dispatch block, refusing a paid policy."""
    if any(dispatch.get(key) != value for key, value in FREE_ONLY.items()):
        raise SystemExit("refused: Gen-8.3 Forge jobs are free_only with a 0 USD budget and paid never allowed")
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
    if dispatch.get("expected_artifacts"):
        kwargs["expected_artifacts"] = tuple(str(p) for p in dispatch["expected_artifacts"])
    if dispatch.get("min_steps") is not None:
        kwargs["min_steps"] = int(dispatch["min_steps"])
    return kwargs


def promo_slice(dispatch: dict, expires: str) -> tuple[str, tuple[tuple[str, str, str], ...], dict]:
    """Automatic dispatch with one reserved promo slice, exactly as the config declares it.

    The Forge tries trusted SSH, then the included Colab units, then this slice on every
    tick; it rents only with server-side quota coverage and never allows paid fallback.
    """
    fallback = dispatch.get("promo_credit_fallback") or {}
    if not fallback.get("gpu") or not fallback.get("usd"):
        raise SystemExit("refused: the run config declares no promo_credit_fallback")
    try:
        expiry = datetime.fromisoformat(expires)
    except ValueError as error:
        raise SystemExit(f"refused: --promo-expires must be ISO 8601 ({error})") from None
    if expiry.tzinfo is None or expiry <= datetime.now(UTC) + timedelta(seconds=int(dispatch["timeout_s"])):
        raise SystemExit("refused: the promo slice must carry a timezone and cover the whole job timeout")
    kwargs = enqueue_kwargs(dispatch)
    kwargs.pop("budget_units", None)  # Colab-only; the Forge refuses it on automatic dispatch
    kwargs.pop("gpu")  # automatic dispatch takes the GPU from each offer
    credit = ((str(fallback["gpu"]), str(fallback["usd"]), expires),)
    return "auto", credit, kwargs


def budgeted_fallback(dispatch: dict) -> tuple[str, dict]:
    """Automatic dispatch with the config's budgeted rental as the paid last resort.

    The Forge still offers trusted SSH and the included Colab units first on every tick; the
    config's ``tier_policy`` only sets how long a head start they get (``standard`` 1800 s,
    ``urgent`` none). Only then may it rent ``budgeted_fallback.gpu`` within ``budget_usd``,
    which must cover a whole-timeout rental at the declared price. The run config, not the
    operator, declares that the budget is settled from included credit.
    """
    fallback = dispatch.get("budgeted_fallback") or {}
    required = ("gpu", "budget_usd", "price_usd_per_hour", "tier_policy", "ssh_key", "recipe")
    if not all(fallback.get(key) for key in required):
        raise SystemExit("refused: the run config declares no complete budgeted_fallback")
    if fallback["tier_policy"] not in ("standard", "urgent"):
        raise SystemExit("refused: a budgeted fallback needs a finite free wait (standard or urgent)")
    timeout = int(dispatch["timeout_s"])
    if float(fallback["price_usd_per_hour"]) * 100 * timeout > float(fallback["budget_usd"]) * 100 * 3600:
        raise SystemExit("refused: budget_usd does not cover a whole-timeout rental at price_usd_per_hour")
    kwargs = dict(
        gpu=str(fallback["gpu"]),
        tier_policy=str(fallback["tier_policy"]),
        allow_cloud=bool(dispatch["allow_cloud"]),
        allow_paid=True,
        budget_usd=str(fallback["budget_usd"]),
        timeout=timeout,
    )
    if dispatch.get("expected_artifacts"):
        kwargs["expected_artifacts"] = tuple(str(p) for p in dispatch["expected_artifacts"])
    if dispatch.get("min_steps") is not None:
        kwargs["min_steps"] = int(dispatch["min_steps"])
    return "auto", kwargs


def apply_provider_env(family: str = DEFAULT_FAMILY) -> None:
    """Export what the CloudRift provider reads at allocation, from the run config.

    The worker that ticks the queue is a separate process from the one that enqueued the
    job, and without the recipe and key name every CloudRift allocation raises before
    renting. An operator's explicit environment always wins.
    """
    block = config(family)["forge_dispatch"]
    for fallback in (block.get("budgeted_fallback") or {}, block.get("promo_credit_fallback") or {}):
        if fallback.get("ssh_key"):
            os.environ.setdefault("CLOUDRIFT_SSH_KEY", str(fallback["ssh_key"]))
        if fallback.get("recipe"):
            os.environ.setdefault("CLOUDRIFT_RECIPE", str(fallback["recipe"]))


def plan(family: str = DEFAULT_FAMILY, *, promo_expires: str = "", allow_paid: bool = False) -> dict:
    """Validate the family run config and return the exact Forge queue.add() call plan."""
    script, config_path = paths(family)
    cfg = config(family)
    dispatch = cfg["forge_dispatch"]
    if cfg.get("family") != family or dispatch.get("script") != str(script.relative_to(REPO)):
        raise SystemExit(f"refused: {config_path} is not the {family} run config")
    goal = str(cfg.get("goal") or "").strip() or None
    credits: tuple = ()
    if allow_paid:
        provider, kwargs = budgeted_fallback(dispatch)
    elif promo_expires:
        provider, credits, kwargs = promo_slice(dispatch, promo_expires)
    else:
        provider, kwargs = str(dispatch["queue_provider"]), enqueue_kwargs(dispatch)
    return {
        "family": family,
        "provider": provider,
        "script": script,
        "config": config_path,
        "promo_credits": credits,
        "goal": goal,
        "kwargs": kwargs,
    }


def add(family: str = DEFAULT_FAMILY, *, promo_expires: str = "", allow_paid: bool = False) -> dict:
    spec = plan(family, promo_expires=promo_expires, allow_paid=allow_paid)
    # A Darkhorse Job predating the crew-goal field (the staging copy that owns the
    # 12B/30B queue rows) refuses an unknown keyword: send the goal only when set.
    goal_kwarg = {"goal": spec["goal"]} if spec["goal"] else {}
    return queue().add(
        spec["provider"],
        spec["script"],
        promo_credits=spec["promo_credits"],
        **goal_kwarg,
        **spec["kwargs"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("verb", choices=("add", "watch", "status", "list"))
    parser.add_argument("--family", choices=tuple(FAMILIES), default=DEFAULT_FAMILY)
    parser.add_argument("--job", default="")
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--max-seconds", type=int, default=9000)
    parser.add_argument("--promo-expires", default="",
                        help="ISO 8601 with timezone: also allow the config's promo_credit_fallback rental against "
                             "reserved promotional quota (automatic dispatch; Colab units are still tried first)")
    parser.add_argument("--allow-paid", action="store_true",
                        help="also allow the config's budgeted_fallback rental (automatic dispatch; trusted SSH and "
                             "the Colab units are still offered first; hard budget_usd cap; free wait per the config)")
    args = parser.parse_args()
    apply_provider_env(args.family)
    forge_queue = queue()

    if args.verb == "add":
        print(json.dumps(add(args.family, promo_expires=args.promo_expires, allow_paid=args.allow_paid),
                           indent=2, sort_keys=True))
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
