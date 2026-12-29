"""Carry frozen pack text through Llama-3-8B's own tokenizer for a swap replay (selfforge/swap_replay.py).

Text frozen under one base model reaches a swapped one as that model's tokens. Llama-3-8B's default
path changes the text on the way, in three ways this handler undoes:

- its template puts `<|begin_of_text|>` in front of every string, so a recorded `safe` comes back as
  `<|begin_of_text|>safe` and no exact-match grader accepts it: text is encoded without the template;
- frozen text that spells a control token (`<|eot_id|>`) becomes that control id: it is encoded as
  the plain characters it is, and a control id in the result is a mismatch;
- its tokenizer_config.json sets `clean_up_tokenization_spaces`, which rewrites `git checkout -- .`
  to `git checkout --.`: ids are decoded byte for byte, with no clean-up.

Every string must come back unchanged. One that does not is recorded as a mismatch and handed on as
Llama-3 would return it, so the graders judge the changed text.

Needs the `tokenizers` package at 0.x (what transformers 5 installs; 1.0 dropped this API) and the
model's tokenizer.json. No weights are read and the model does not run.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from . import upgrade_pack as up

MODEL = "meta-llama/Meta-Llama-3-8B"
NAMES = {"meta-llama-3-8b", "llama-3-8b"}
TEXT_IDS, ALL_IDS = 128000, 128256  # ids from 128000 up are control tokens
CONTROL_IDS = {"<|begin_of_text|>": 128000, "<|end_of_text|>": 128001}


def handles(model: str) -> bool:
    """Whether `model` names Llama-3-8B, under any organisation (the mirrors keep the name)."""
    return model.strip().rsplit("/", 1)[-1].lower() in NAMES


class Llama3Tokens:
    """Llama-3-8B's tokenizer, and the count of the strings carried through it."""

    def __init__(self, path: Path | str) -> None:
        try:
            from tokenizers import Tokenizer
        except ImportError:
            raise up.PackError(f"a swap onto {MODEL} needs the tokenizers package: "
                               "pip install 'tokenizers<1'") from None
        if not hasattr(Tokenizer, "encode_special_tokens"):
            raise up.PackError("the installed tokenizers package has no encode_special_tokens: "
                               "pip install 'tokenizers<1'")
        raw = Path(path).read_bytes()
        try:
            self._tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
        except Exception as error:  # noqa: BLE001 - tokenizers raises a bare Exception on a bad file
            raise up.PackError(f"{path}: is not a tokenizer.json ({error})") from None
        sizes = (self._tokenizer.get_vocab_size(False), self._tokenizer.get_vocab_size(True))
        if sizes != (TEXT_IDS, ALL_IDS) or any(self._tokenizer.token_to_id(token) != number
                                               for token, number in CONTROL_IDS.items()):
            raise up.PackError(f"{path}: is not the tokenizer of {MODEL}")
        self._tokenizer.encode_special_tokens = True  # control-token spellings stay plain text
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.texts = self.tokens = 0
        self.mismatches: list[dict[str, str]] = []

    def carry(self, value: Any, where: str) -> Any:
        """`value` with every string in it encoded and decoded by Llama-3; `where` names it in a mismatch."""
        if isinstance(value, dict):
            return {key: self.carry(item, f"{where}.{key}") for key, item in value.items()}
        if isinstance(value, list):
            return [self.carry(item, f"{where}[{index}]") for index, item in enumerate(value)]
        if not isinstance(value, str):
            return value
        self.texts += 1
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:  # JSON can spell a lone surrogate; no tokenizer can encode one
            self.mismatches.append({"where": where, "reason": "is not valid Unicode"})
            return value
        ids = self._tokenizer.encode(value, add_special_tokens=False).ids
        self.tokens += len(ids)
        back = self._tokenizer.decode(ids, skip_special_tokens=False)
        if any(number >= TEXT_IDS for number in ids):
            self.mismatches.append({"where": where, "reason": "encodes to a control token"})
        elif back != value:
            self.mismatches.append({"where": where, "reason": "decodes to different text"})
        return back

    def report(self) -> dict[str, Any]:
        matched = self.texts - len(self.mismatches)
        return {"tokenizer_sha256": self.sha256, "texts": self.texts, "matched": matched, "tokens": self.tokens,
                "parity": matched / self.texts if self.texts else None,
                **({"mismatches": self.mismatches[:20]} if self.mismatches else {})}
