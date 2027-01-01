"""The fixed fact-only HF model-card template for the SelfForge models.

The template is one constant: four fixed headings, and every value comes from
the fact set. ``verify`` checks the render against the pinned Markdown schema
and checks that the saved card matches the render. The ``cards`` command runs
both checks in CI for all three models.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
from typing import Any

from .distill_export import _no_duplicate_keys

# The three model families a card can name, in the order the loop trains them.
MODELS = ("30B-Dense", "35B", "12B-Dense")
CANARY_N = 50
CARD_HEADINGS = ("## Specifications", "## Measured benchmarks", "## Usage")

# The card carries specifications, measurements and usage, nothing else: no
# disclaimers, no hedging, no internal references.
_BANNED_CARD_TEXT = re.compile(
    r"(?i)\b(sorry|apolog\w*|unfortunately|disclaimer|caveat|limitations?|however|"
    r"experimental|only|not|no guarantees?|use at your own risk)\b|"
    r"#\s*\d+|(?:pull request|\bPR)\s*[-:]?\s*\d+|/pull/\d+"
)

# The fixed fact-only template. Every ``{field}`` is a fact; everything else
# is byte-fixed. The fact set is exactly FACT_FIELDS - no more, no fewer.
TEMPLATE = """# SelfForge-{model}

## Specifications

- Parameters: {parameters}
- Architecture: {architecture}

## Measured benchmarks

| Metric | Result |
| --- | ---: |
| Candidate score | {candidate_score} |
| Coding canary | {coding_canary}/{canary_n} |
| Prefix leaks | {prefix_leaks} |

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

FACT_FIELDS = frozenset(
    {"model", "parameters", "architecture", "candidate_score", "coding_canary", "canary_n", "prefix_leaks"}
)

_CARD_SCHEMA_PATH = Path(__file__).resolve().parents[1] / "specs" / "model_card.v1.schema.md"

# A standing fact sheet: the same measurements a receipt carries, with the
# provenance of the numbers recorded beside them (never rendered).
FACTS_SCHEMA = "selfforge-model-card-facts/1"
_FACTS_FILE_FIELDS = frozenset(
    {"schema", "model", "candidate_score", "coding_canary", "prefix_leaks", "facts_source"}
)


def number_arg(text: str) -> Decimal:
    """The number, or ValueError: a fact is a finite number, never ``1_0``."""
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError("expected a number") from exc
    if not value.is_finite() or "_" in text:
        raise ValueError("expected a finite number")
    return value


def facts_of(data: dict) -> dict:
    """The card facts for a validated receipt or fact sheet, or ValueError.

    Adds the fixed per-model facts (parameters, architecture, canary_n),
    validates the measurements, and returns exactly FACT_FIELDS - so
    ``render`` can trust the fact set is complete and nothing else.
    """
    model = data.get("model")
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    if type(data.get("candidate_score")) not in (int, Decimal):
        raise ValueError("expected numeric candidate_score")
    canary = data.get("coding_canary")
    if type(canary) is not int or not 0 <= canary <= CANARY_N:
        raise ValueError(f"coding_canary must be a pass count out of {CANARY_N}")
    leaks = data.get("prefix_leaks")
    if type(leaks) is not int or leaks < 0:
        raise ValueError("expected nonnegative integer prefix_leaks")
    architecture = "Mixture of experts" if model == "35B" else "Dense"
    return {
        "model": model,
        "parameters": model.split("-")[0],
        "architecture": architecture,
        "candidate_score": data["candidate_score"],
        "coding_canary": canary,
        "canary_n": CANARY_N,
        "prefix_leaks": leaks,
    }


def render(facts: dict) -> str:
    """The fixed template filled with the facts, or ValueError on any other
    fact set: a card carries the seven facts and nothing else."""
    if set(facts) != FACT_FIELDS:
        raise ValueError(
            f"the template takes exactly {sorted(FACT_FIELDS)}, got {sorted(facts)}"
        )
    return TEMPLATE.format(**facts)


def banned_text(text: str) -> str | None:
    """The first banned word or internal reference in ``text``, or ``None``.

    A card carries specifications, measurements and usage, nothing else: no
    disclaimers, no hedging, no internal references. Scaffold documents that
    hold several cards scan their whole text with this before their blocks
    are linted per card."""
    match = _BANNED_CARD_TEXT.search(text)
    return match.group(0) if match else None


def lint(text: str, model: str) -> list[str]:
    """Why ``text`` is not a clean model card for ``model``; empty when it is.

    The card's headings are exactly the four ``TEMPLATE`` writes, the first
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


def verify(text: str, model: str, facts: dict) -> list[str]:
    """Check card lint, the pinned output schema, and byte-exact rendering."""
    problems = lint(text, model)
    rendered = render(facts)
    # Regenerating the standing cards must not implicitly approve new fields.
    schema = _CARD_SCHEMA_PATH.read_text(encoding="utf-8").removesuffix("\n")
    if rendered != schema.format_map(facts):
        problems.append(f"rendered card does not match the pinned fact-only schema ({_CARD_SCHEMA_PATH.name})")
    if text != rendered:
        problems.append("card is not the fixed template's rendering of the facts")
    return problems


def facts_from_file(path: Path, model: str) -> dict:
    """The card facts from a standing fact sheet, or ValueError.

    The file carries the schema, the model, the three measurements and the
    facts' provenance, with no duplicate keys and nothing else; the numbers
    are validated like receipts (finite, never bool, in range).
    """
    data: Any = json.loads(
        path.read_text(encoding="utf-8"),
        parse_float=number_arg,
        parse_constant=number_arg,
        object_pairs_hook=_no_duplicate_keys,
    )
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    if set(data) != _FACTS_FILE_FIELDS:
        raise ValueError(f"fact sheet takes exactly {sorted(_FACTS_FILE_FIELDS)}, got {sorted(data)}")
    if data["schema"] != FACTS_SCHEMA:
        raise ValueError(f"expected schema {FACTS_SCHEMA}, got {data['schema']!r}")
    if data["model"] != model:
        raise ValueError(f"fact sheet must name {model!r}, got {data['model']!r}")
    if not isinstance(data["facts_source"], str) or not data["facts_source"].strip():
        raise ValueError("facts_source must name where the numbers came from")
    return facts_of(data)
