"""Carry frozen pack text through a swap model's own tokenizer for a swap replay (selfforge/swap_replay.py).

Text frozen under one base model reaches a swapped one as that model's tokens. MODELS lists the swap
models this is checked for. Llama-3-8B's default path changes the text on the way, in three ways this
handler undoes:

- its template puts `<|begin_of_text|>` in front of every string, so a recorded `safe` comes back as
  `<|begin_of_text|>safe` and no exact-match grader accepts it: text is encoded without the template;
- frozen text that spells a control token (`<|eot_id|>`) becomes that control id: it is encoded as
  the plain characters it is, and a control id in the result is a mismatch;
- its tokenizer_config.json sets `clean_up_tokenization_spaces`, which rewrites `git checkout -- .`
  to `git checkout --.`: ids are decoded byte for byte, with no clean-up.

Qwen2-7B has no template and no clean-up, but its tokenizer normalizes to NFC: decomposed text reaches
the model composed. That is the model's own behaviour, so it is not undone; it is a mismatch.

Qwen4-35B-A3B normalizes nothing. Added tokens its tokenizer.json does not mark special (`<|fim_prefix|>`)
still become control ids when text spells them, and that is a mismatch.

Gemma-4-12B-it has no template token and no clean-up. Its control tokens sit inside the vocabulary (`<bos>` is
id 2), so a control id is one the tokenizer lists as an added token, not one above the text ids. It writes a
space as U+2581 and decodes every U+2581 to a space: text that holds that character is a mismatch.

Inkling-2-Small has no template, no clean-up and no normalizer, and marks all 60 of its added tokens special.

Every string must come back unchanged. One that does not is recorded as a mismatch and handed on as
the model would return it, so the graders judge the changed text.

Needs the `tokenizers` package at 0.x (what transformers 5 installs; 1.0 dropped this API) and the
model's tokenizer.json. No weights are read and the model does not run.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, NamedTuple

from . import upgrade_pack as up


class Layout(NamedTuple):
    names: set[str]
    text_ids: int  # the vocabulary's size without added tokens, then with them
    all_ids: int
    control_ids: dict[str, int]


MODELS = {
    "meta-llama/Meta-Llama-3-8B": Layout({"meta-llama-3-8b", "llama-3-8b"}, 128000, 128256,
                                         {"<|begin_of_text|>": 128000, "<|end_of_text|>": 128001}),
    "Qwen/Qwen2-7B": Layout({"qwen2-7b", "qwen-2-7b"}, 151643, 151646,
                            {"<|endoftext|>": 151643, "<|im_start|>": 151644, "<|im_end|>": 151645}),
    "Qwen/Qwen4-35B-A3B": Layout({"qwen4-35b-a3b"}, 248044, 248077,
                                 {"<|endoftext|>": 248044, "<|im_start|>": 248045, "<|im_end|>": 248046}),
    # Its added tokens are vocabulary entries too, so both sizes are the same.
    "google/gemma-4-12B-it": Layout({"gemma-4-12b-it"}, 262144, 262144,
                                    {"<eos>": 1, "<bos>": 2, "<|turn>": 105, "<turn|>": 106}),
    "thinkingmachines/Inkling-2-Small": Layout({"inkling-2-small"}, 199998, 200058,
                                               {"<|endoftext|>": 199999, "<|message_user|>": 200000,
                                                "<|message_model|>": 200001, "<|begin_of_text|>": 200028}),
}


def canonical(model: str) -> str:
    """The MODELS key `model` is, or names under another organisation (the mirrors keep the name), else `model`."""
    if model in MODELS:
        return model
    name = model.strip().rsplit("/", 1)[-1].lower()
    return next((key for key, layout in MODELS.items() if name in layout.names), model)


class SwapTokens:
    """The tokenizer of a model in MODELS, and the count of the strings carried through it."""

    def __init__(self, model: str, path: Path | str) -> None:
        model = canonical(model)
        layout = MODELS[model]
        try:
            from tokenizers import Tokenizer
        except ImportError:
            raise up.PackError(f"a swap onto {model} needs the tokenizers package: "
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
        if sizes != (layout.text_ids, layout.all_ids) or any(self._tokenizer.token_to_id(token) != number
                                                             for token, number in layout.control_ids.items()):
            raise up.PackError(f"{path}: is not the tokenizer of {model}")
        self._control_ids = frozenset(self._tokenizer.get_added_tokens_decoder())
        self._tokenizer.encode_special_tokens = True  # control-token spellings stay plain text
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.texts = self.tokens = 0
        self.mismatches: list[dict[str, str]] = []

    def encode(self, text: str) -> list[int]:
        """The model's ids for `text`: what its default path gives, less the template's control token."""
        return self._tokenizer.encode(text, add_special_tokens=False).ids

    def carry(self, value: Any, where: str) -> Any:
        """`value` with every string in it encoded and decoded by the model; `where` names it in a mismatch."""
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
        ids = self.encode(value)
        self.tokens += len(ids)
        back = self._tokenizer.decode(ids, skip_special_tokens=False)
        if not self._control_ids.isdisjoint(ids):
            self.mismatches.append({"where": where, "reason": "encodes to a control token"})
        elif back != value:
            self.mismatches.append({"where": where, "reason": "decodes to different text"})
        return back

    def report(self) -> dict[str, Any]:
        matched = self.texts - len(self.mismatches)
        return {"tokenizer_sha256": self.sha256, "texts": self.texts, "matched": matched, "tokens": self.tokens,
                "parity": matched / self.texts if self.texts else None,
                **({"mismatches": self.mismatches[:20]} if self.mismatches else {})}
