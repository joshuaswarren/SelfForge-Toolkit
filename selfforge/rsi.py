"""Offline decisions for automated SelfForge runs. No training or publishing side effects."""

import argparse
import json
from decimal import Decimal, InvalidOperation

from .fireworks_free import free_training_available


def _number(text: str) -> Decimal:
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError("expected a number") from exc
    if not value.is_finite():
        raise ValueError("expected a finite number")
    return value


def _route(args: argparse.Namespace) -> dict:
    """Ordered dispatch targets. The paid runner must enforce the returned USD limit."""
    budget = args.paid_budget_usd
    if budget is not None and budget <= 0:
        raise ValueError("paid budget must be positive")
    fallback = ["colab-g4", "local"]
    # Free checkpoints cannot be verified atomically at sampler dispatch.
    if args.operation == "train" and free_training_available(args.base_model):
        return {"backends": ["fireworks-free", *fallback]}
    if budget is not None:
        return {
            "backends": ["fireworks-paid", *fallback],
            "paid_budget_usd": str(budget),
        }
    return {"backends": fallback}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    route = commands.add_parser(
        "route", allow_abbrev=False, help="select backends at dispatch time"
    )
    route.add_argument(
        "--base-model", required=True, help="actual training or sampler model ID"
    )
    route.add_argument("--operation", choices=("train", "rollout"), default="train")
    route.add_argument(
        "--paid-budget-usd", type=_number, help="authorize a capped paid runner"
    )
    args = parser.parse_args(argv)
    try:
        print(json.dumps(_route(args)))
        return 0
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
