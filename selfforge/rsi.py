"""Offline decisions for automated SelfForge runs. No training or publishing side effects."""

import argparse
from datetime import date
import json
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .distill_export import _no_duplicate_keys
from .fireworks_free import (
    FIREWORKS_FREE_PROMO_END,
    PAID_FALLBACK_REQUIREMENT,
    free_promo_active,
    free_training_available,
    is_zero_paid_fallback,
)

MODELS = ("30B-Dense", "35B", "12B-Dense")
CANARY_N = 50
# The coding canary floor of the promotion gate (passes out of CANARY_N).
CANARY_FLOOR = 48
# Gate-reason codes, one per evidence check, in the order the gate applies them.
COMBINED_157_BELOW = "combined_157_not_above_incumbent"
CANARY_BELOW_FLOOR = "coding_canary_below_floor"
PREFIX_LEAKS = "prefix_leaks_present"
PROMO_WITHOUT_FALLBACK = "fireworks_promo_ended_without_zero_paid_fallback"
CARD_HEADINGS = ("## Specifications", "## Measured benchmarks", "## Usage")
# A card carries specifications, measurements and usage, nothing else: no
# disclaimers, no hedging, no internal references.
_BANNED_CARD_TEXT = re.compile(
    r"(?i)\b(sorry|apolog\w*|unfortunately|disclaimer|caveat|limitations?|however|"
    r"experimental|only|not|no guarantees?|use at your own risk)\b|"
    r"#\s*\d+|(?:pull request|\bPR)\s*[-:]?\s*\d+|/pull/\d+"
)


def number_arg(text: str) -> Decimal:
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError("expected a number") from exc
    if not value.is_finite() or "_" in text:
        raise ValueError("expected a finite number")
    return value


def route(
    base_model: str,
    operation: str = "train",
    paid_budget_usd: Decimal | None = None,
    *,
    today: date | None = None,
) -> dict:
    """Ordered dispatch targets. The paid runner must enforce the returned USD limit."""
    if paid_budget_usd is not None and paid_budget_usd <= 0:
        raise ValueError("paid budget must be positive")
    fallback = ["colab-g4", "local"]
    # Free checkpoints cannot be verified atomically at sampler dispatch.
    if operation == "train" and free_training_available(base_model, today=today):
        return {"backends": ["fireworks-free", *fallback]}
    if paid_budget_usd is not None:
        return {
            "backends": ["fireworks-paid", *fallback],
            "paid_budget_usd": str(paid_budget_usd),
        }
    return {"backends": fallback}


def _route(args: argparse.Namespace) -> dict:
    return route(args.base_model, args.operation, args.paid_budget_usd)


def read_receipt(path: Path, model: str) -> dict:
    """The candidate's evidence, or ValueError when it cannot be trusted.

    Numbers stay Decimal (never float), duplicate keys and non-finite values
    are refused, and every field the gate reads must be present and in range.
    """
    data = json.loads(
        path.read_text(encoding="utf-8"),
        parse_float=number_arg,
        parse_constant=number_arg,
        object_pairs_hook=_no_duplicate_keys,
    )
    if not isinstance(data, dict) or data.get("model") != model:
        raise ValueError("receipt must match the selected model")
    if type(data.get("candidate_score")) not in (int, Decimal):
        raise ValueError("expected numeric candidate_score")
    canary = data.get("coding_canary")
    if (
        type(canary) is not int
        or not 0 <= canary <= CANARY_N
        or data.get("canary_n", CANARY_N) != CANARY_N
    ):
        raise ValueError(f"coding_canary must be a pass count out of {CANARY_N}")
    leaks = data.get("prefix_leaks")
    if type(leaks) is not int or leaks < 0:
        raise ValueError("expected nonnegative integer prefix_leaks")
    return data


def reasons(data: dict, incumbent: Decimal) -> list[str]:
    """One gate-reason code per failed evidence check, in gate order.

    The Combined-157 score must be strictly above the incumbent's, the coding
    canary must pass CANARY_FLOOR of CANARY_N, and the prefix-leak count must
    be zero. An empty list is the only thing that promotes.
    """
    failed = []
    if data["candidate_score"] <= incumbent:
        failed.append(COMBINED_157_BELOW)
    if data["coding_canary"] < CANARY_FLOOR:
        failed.append(CANARY_BELOW_FLOOR)
    if data["prefix_leaks"] != 0:
        failed.append(PREFIX_LEAKS)
    return failed


def _promo_gate(
    paid_fallback_usd: Decimal | None, today: date | None = None
) -> tuple[bool, str]:
    """(ok, message) for the Fireworks promo on a release that otherwise promotes.

    Before the cutoff nothing is required and the message is empty. From the
    cutoff on, ``route`` no longer offers ``fireworks-free``, so the release
    must declare its paid fallback and that must be $0; unstated or non-zero
    refuses. ``today`` defaults to the UTC clock.
    """
    if free_promo_active(today):
        return True, ""
    ended = f"Fireworks free-training promo ended at the {FIREWORKS_FREE_PROMO_END} 00:00 UTC cutoff"
    if paid_fallback_usd is None:
        return False, f"{ended}: {PAID_FALLBACK_REQUIREMENT} -- declare it with --paid-fallback-usd 0"
    if not is_zero_paid_fallback(paid_fallback_usd):
        return False, f"{ended}: paid fallback is {paid_fallback_usd} USD, but {PAID_FALLBACK_REQUIREMENT}"
    return True, f"{ended}: paid fallback declared at $0"


def decide(
    data: dict,
    incumbent: Decimal,
    *,
    paid_fallback_usd: Decimal | None = None,
    today: date | None = None,
) -> tuple[bool, list[str], str]:
    """The promotion gate's decision: ``(promote, reasons, message)``.

    ``reasons`` holds one code per failed evidence check; the Fireworks promo
    gate only applies to a candidate the evidence checks passed, and its
    refusal is the one reason then. ``message`` is the promo log line (empty
    before the cutoff). ``gate`` and ``scripts/release_tag.py`` both decide
    through this function, so the CLI and the release cannot drift apart.
    """
    failed = reasons(data, incumbent)
    if failed:
        return False, failed, ""
    ok, message = _promo_gate(paid_fallback_usd, today)
    return ok, [] if ok else [PROMO_WITHOUT_FALLBACK], message


def render_card(data: dict) -> str:
    """A Hugging Face card from the validated measurements only."""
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
| Coding canary | {data["coding_canary"]}/{CANARY_N} |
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


def card_problems(text: str, model: str) -> list[str]:
    """Why ``text`` is not a clean model card for ``model``; empty when it is.

    The card's headings are exactly the four ``render_card`` writes, the first
    being the model, and the text carries none of the banned wording or
    internal references. A card that fails this is never published.
    """
    problems = []
    if re.findall(r"^#+ .+$", text, re.M) != [f"# SelfForge-{model}", *CARD_HEADINGS]:
        problems.append("headings are not the fixed card sections")
    match = _BANNED_CARD_TEXT.search(text)
    if match:
        problems.append(f"banned card text: {match.group(0)!r}")
    return problems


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
        "--paid-budget-usd", type=number_arg, help="authorize a capped paid runner"
    )
    gate = commands.add_parser(
        "gate",
        allow_abbrev=False,
        help="exit 0 to promote, 1 to hold, 2 on invalid evidence",
    )
    gate.add_argument("--incumbent-score", type=number_arg, required=True)
    gate.add_argument(
        "--paid-fallback-usd",
        type=number_arg,
        help="cost of the release's paid fallback once the Fireworks free-training "
        "promo is over; required from the cutoff on and it must be 0",
    )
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
        data = read_receipt(args.receipt, args.model)
        if args.command == "card":
            print(render_card(data))
            return 0
        promote, _reasons, message = decide(
            data, args.incumbent_score, paid_fallback_usd=args.paid_fallback_usd
        )
        if message:
            print(f"{'REFUSED:' if not promote else '[gate]'} {message}", file=sys.stderr)
        print(json.dumps({"model": args.model, "promote": promote}))
        return 0 if promote else 1
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
