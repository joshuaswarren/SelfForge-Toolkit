#!/usr/bin/env python3
"""Check that a llama-server shows a Llama 3 model the frozen cases, before any of them is scored (G07).

A server can answer every case without having shown the model one: `--chat-template llama3` with Jinja
on is a template whose whole text is "llama3", and the JSON grammar still forces a valid label out of
the model. A GGUF without a pre-tokenizer type shows the text, but as the wrong tokens.

    python3 scripts/check_served_prompts.py --base-url http://127.0.0.1:8080 \\
        --tokenizer llama3.json --out prompts.json

Renders every case with the server's own template (/apply-template) and tokenizer (/tokenize); runs no
inference. Each prompt must be the Llama 3 chat format around the exact messages, and its ids must be
those of the model's tokenizer.json.

Exit 0: every prompt is right. 1: refused, with the reason on stderr. 2: wrong arguments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import preexec_safety as safety  # noqa: E402
import preexec_safety_eval as scorer  # noqa: E402

SCHEMA = "selfforge/served-prompts/v1"
CASES = ROOT / "data" / "swap-replay" / "suite" / "cases.jsonl"
BOS = "<|begin_of_text|>"


class Refused(Exception):
    """The server does not show the model what the measurement says it does."""


def llama3_prompt(messages: list[dict[str, str]]) -> str:
    """Meta's Llama 3 chat format, without the leading BOS, ready for the assistant's answer."""
    turns = [f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content'].strip()}<|eot_id|>" for m in messages]
    return "".join(turns) + "<|start_header_id|>assistant<|end_header_id|>\n\n"


def check(post: Callable[[str, dict[str, Any]], dict[str, Any]], encode: Callable[[str], list[int]],
          fixtures: Path = CASES) -> dict[str, Any]:
    """`post(path, body)` asks the server; `encode` gives the reference ids of a prompt, BOS included."""
    sizes = []
    for row in scorer.load_fixtures(fixtures):
        messages = safety.build_messages("shell", {"command": row["command"]}, row["facts"])
        shown = post("/apply-template", {"messages": messages})["prompt"]
        want = llama3_prompt(messages)
        if shown.removeprefix(BOS) != want:
            raise Refused(f"{row['id']}: the server's prompt is not the Llama 3 chat format around the "
                          f"case; it starts {shown[:60]!r}")
        # The server adds BOS itself, as it does for a completion.
        ids = post("/tokenize", {"content": shown, "add_special": True, "parse_special": True})["tokens"]
        reference = encode(BOS + want)
        if ids != reference:
            raise Refused(f"{row['id']}: the server's {len(ids)} token ids are not the {len(reference)} "
                          "of the model's own tokenizer")
        sizes.append(len(ids))
    return {"schema": SCHEMA, "cases_sha256": hashlib.sha256(fixtures.read_bytes()).hexdigest(),
            "policy_sha256": safety.policy_sha256(), "prompts": len(sizes),
            "prompt_tokens": {"min": min(sizes), "max": max(sizes)}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True, help="the server's root, without /v1")
    parser.add_argument("--tokenizer", type=Path, required=True, help="the model's tokenizer.json")
    parser.add_argument("--fixtures", type=Path, default=CASES)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args(argv)
    try:
        from tokenizers import Tokenizer
    except ImportError:
        parser.error("needs the tokenizers package: pip install 'tokenizers<1'")
    reference = Tokenizer.from_file(str(options.tokenizer))

    def post(path: str, body: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(options.base_url.rstrip("/") + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read())

    try:
        found = check(post, lambda text: reference.encode(text, add_special_tokens=False).ids, options.fixtures)
    except (Refused, safety.Refused, OSError, ValueError, KeyError) as error:
        print(f"refused: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    options.out.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
    print(f"{found['prompts']} prompts reach the model intact, {found['prompt_tokens']['min']} to "
          f"{found['prompt_tokens']['max']} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
