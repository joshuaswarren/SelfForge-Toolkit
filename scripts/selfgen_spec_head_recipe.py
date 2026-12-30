#!/usr/bin/env python3
"""Self-generated hidden-state speculative head recipe for looped models (workbook #355, transfer #3).

Fermion's Neutrino-2 ships a `131 MB` speculative draft head trained on `165M`
of the model's own tokens — and their own scoreboard hides a `-6.82 pp`
GPQA-Diamond drop behind a 98.8% nine-benchmark mean. This recipe plans the
head we can defend: a small hidden-state drafter trained only on
self-generated tokens, sized inside a hard byte budget, verified at depths
`M=1..16`, and silently bypassed above 32,768 context tokens the way every
shipped spec head eventually is — except ours says so up front.

    selfgen_spec_head_recipe.py plan --d-model 1440 --layers 2 \
        --tokens 165000000 --out spec-head-recipe.json
    selfgen_spec_head_recipe.py budget --d-model 1440 --layers 2

The plan refuses (exit 44) any configuration whose head is over budget, whose
token budget leaves the 100M–165M self-generation window, or whose corpus is
not the trunk's own output. Quality is guarded by
`scripts/spec_retention_floor_gate.py`, which this recipe names in its output.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCHEMA = "selfforge-selfgen-spec-head/1"

# The shipped evidence the budget defends against: Neutrino-2's head is
# 131 MB (HF manifest), trained on 165M self-generated tokens; the workbook
# transfer bounds the recipe at 100M–165M tokens.
HEAD_BUDGET_MB = 131.0
TOKEN_FLOOR, TOKEN_CEILING = 100_000_000, 165_000_000
BYTES_PER_PARAM = {"bf16": 2, "fp16": 2, "fp32": 4}
VERIFY_LADDER = tuple(range(1, 17))  # M=1..16 verify depths
BYPASS_CONTEXT_TOKENS = 32_768  # above this, plain decode: spec heads degrade on long context
CORPUS_POLICY = "self-generated"
RETENTION_GATE = "scripts/spec_retention_floor_gate.py"


def head_parameters(d_model: int, layers: int, vocab: int = 0, tied_head: bool = True) -> int:
    """Parameter count of the hidden-state drafter.

    Per layer: attention `4d²` (Q, K, V, O) plus a SwiGLU MLP with a 4d
    hidden width (`3 · d · 4d = 12d²`), so `16d²` per layer, and `2d` of
    norm weights. The token output projection (`vocab · d`) is the trunk's
    own when `tied_head` — a drafter that ships its own `vocab · d` output
    is billed for it, which is how a "small" head doubles in bytes.
    """
    if d_model <= 0 or layers <= 0:
        raise ValueError("d_model and layers must be positive")
    per_layer = 16 * d_model * d_model + 2 * d_model
    total = layers * per_layer
    if not tied_head:
        if vocab <= 0:
            raise ValueError("an untied output head needs a positive vocab")
        total += vocab * d_model
    return total


def budget(d_model: int, layers: int, precision: str = "bf16", vocab: int = 0,
           tied_head: bool = True) -> dict[str, object]:
    """Byte budget of the head: parameters, bytes, MB, and whether it fits."""
    if precision not in BYTES_PER_PARAM:
        raise ValueError(f"precision must be one of {sorted(BYTES_PER_PARAM)}")
    params = head_parameters(d_model, layers, vocab=vocab, tied_head=tied_head)
    byte_w = BYTES_PER_PARAM[precision]
    byte_count = params * byte_w
    mb = byte_count / 1_000_000
    return {
        "d_model": d_model, "layers": layers, "precision": precision,
        "tied_head": tied_head, "vocab": 0 if tied_head else vocab,
        "parameters": params, "bytes": byte_count, "mb": round(mb, 2),
        "budget_mb": HEAD_BUDGET_MB, "within_budget": mb <= HEAD_BUDGET_MB,
    }


def plan_recipe(d_model: int, layers: int, tokens: int, precision: str = "bf16",
                vocab: int = 0, tied_head: bool = True,
                corpus_policy: str = CORPUS_POLICY) -> dict[str, object]:
    """The full recipe, or the list of reasons it is refused.

    A plan that reaches the caller is always inside the byte budget, inside
    the self-generation token window, and trained on the trunk's own output —
    a drafter tuned on outside text optimizes acceptance for someone else's
    distribution, which is exactly how a 9-benchmark mean hides a frontier
    drop.
    """
    problems: list[str] = []
    try:
        head = budget(d_model, layers, precision=precision, vocab=vocab, tied_head=tied_head)
    except ValueError as error:
        head = {}
        problems.append(str(error))
    if head and not head["within_budget"]:
        problems.append(
            f"head is {head['mb']} MB, over the {HEAD_BUDGET_MB} MB budget — "
            "shrink layers or d_model before planning"
        )
    if tokens < TOKEN_FLOOR or tokens > TOKEN_CEILING:
        problems.append(
            f"self-generation token budget {tokens} is outside the "
            f"{TOKEN_FLOOR}-{TOKEN_CEILING} window (Neutrino-2 used 165M)"
        )
    if corpus_policy != CORPUS_POLICY:
        problems.append(
            f"corpus policy is {corpus_policy!r}, must be {CORPUS_POLICY!r}: "
            "the head trains on the trunk's own tokens only"
        )
    if problems:
        return {"schema": SCHEMA, "refused": problems}
    return {
        "schema": SCHEMA,
        "head": head,
        "selfgen": {
            "policy": CORPUS_POLICY,
            "tokens": tokens,
            "window": [TOKEN_FLOOR, TOKEN_CEILING],
        },
        "verify_ladder": list(VERIFY_LADDER),
        "bypass": {"context_tokens": BYPASS_CONTEXT_TOKENS, "action": "plain_decode"},
        "selection": "best checkpoint by held-out acceptance on trunk-generated prompts",
        "quality_gate": RETENTION_GATE,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name, help_text in (("plan", "emit the training recipe JSON"),
                             ("budget", "print the head's byte budget")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--d-model", type=int, required=True)
        p.add_argument("--layers", type=int, required=True)
        p.add_argument("--tokens", type=int, default=TOKEN_CEILING)
        p.add_argument("--precision", choices=sorted(BYTES_PER_PARAM), default="bf16")
        p.add_argument("--vocab", type=int, default=0)
        p.add_argument("--untied-head", action="store_true")
        p.add_argument("--corpus-policy", default=CORPUS_POLICY)
        if name == "plan":
            p.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    vocab, tied = args.vocab, not args.untied_head
    if args.cmd == "budget":
        print(json.dumps(budget(args.d_model, args.layers, precision=args.precision,
                                vocab=vocab, tied_head=tied), indent=2))
        return 0
    recipe = plan_recipe(args.d_model, args.layers, args.tokens, precision=args.precision,
                         vocab=vocab, tied_head=tied, corpus_policy=args.corpus_policy)
    for problem in recipe.get("refused", []):
        print(f"REFUSED: {problem}", file=sys.stderr)
    args.out.write_text(json.dumps(recipe, indent=2) + "\n")
    return 44 if recipe.get("refused") else 0


if __name__ == "__main__":
    raise SystemExit(main())
