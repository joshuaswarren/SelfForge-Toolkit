"""Offline decisions for automated SelfForge runs. No training or publishing side effects."""

import argparse
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .distill_export import _no_duplicate_keys
from .fireworks_free import free_training_available

MODELS = ("30B-Dense", "35B", "12B-Dense")


def _number(text: str) -> Decimal:
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError("expected a number") from exc
    if not value.is_finite() or "_" in text:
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


def _receipt(path: Path, model: str) -> dict:
    data = json.loads(
        path.read_text(encoding="utf-8"),
        parse_float=_number,
        parse_constant=_number,
        object_pairs_hook=_no_duplicate_keys,
    )
    if not isinstance(data, dict) or data.get("model") != model:
        raise ValueError("receipt must match the selected model")
    if type(data.get("candidate_score")) not in (int, Decimal):
        raise ValueError("expected numeric candidate_score")
    canary = data.get("coding_canary")
    if (
        type(canary) is not int
        or not 0 <= canary <= 50
        or data.get("canary_n", 50) != 50
    ):
        raise ValueError("coding_canary must be a pass count out of 50")
    leaks = data.get("prefix_leaks")
    if type(leaks) is not int or leaks < 0:
        raise ValueError("expected nonnegative integer prefix_leaks")
    return data


def _promote(data: dict, incumbent: Decimal) -> bool:
    return (
        data["candidate_score"] > incumbent
        and data["coding_canary"] >= 48
        and data["prefix_leaks"] == 0
    )


def _card(data: dict) -> str:
    model = data["model"]
    architecture = "Mixture of experts" if model == "35B" else "Dense"
    return f"""# SelfForge-{model}

## Specifications

- Parameters: {model.split("-")[0]}
- Architecture: {architecture}

## Measured benchmarks

| Metric | Result |
| --- | ---: |
| Candidate score | {data["candidate_score"]} |
| Coding canary | {data["coding_canary"]}/50 |
| Prefix leaks | {data["prefix_leaks"]} |

## Usage

PEFT

```python
from peft import AutoPeftModelForCausalLM

model = AutoPeftModelForCausalLM.from_pretrained("./adapter")
```

MLX-LM

```sh
mlx_lm.generate --model ./mlx --prompt "Write a Python factorial function."
```

GGUF

```sh
llama-cli -m ./model.gguf -p "Write a Python factorial function."
```"""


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
    gate = commands.add_parser(
        "gate",
        allow_abbrev=False,
        help="exit 0 to promote, 1 to hold, 2 on invalid evidence",
    )
    gate.add_argument("--incumbent-score", type=_number, required=True)
    card = commands.add_parser(
        "card", allow_abbrev=False, help="write a Hugging Face card to stdout"
    )
    for command in (gate, card):
        command.add_argument("--model", choices=MODELS, required=True)
        command.add_argument(
            "--receipt",
            type=Path,
            required=True,
            help="JSON: model, candidate_score, coding_canary (passes out of 50), prefix_leaks",
        )
    args = parser.parse_args(argv)
    try:
        if args.command == "route":
            print(json.dumps(_route(args)))
            return 0
        data = _receipt(args.receipt, args.model)
        if args.command == "card":
            print(_card(data))
            return 0
        promote = _promote(data, args.incumbent_score)
        print(json.dumps({"model": args.model, "promote": promote}))
        return 0 if promote else 1
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
