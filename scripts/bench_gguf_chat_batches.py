#!/usr/bin/env python3
"""Matched ABBA of the GGUF SFT JSONL-to-token-ID path (no model download)."""

import argparse
import importlib.util
import json
import os
import platform
import statistics
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter_ns

import train_gguf_unsloth


def baseline_module(path):
    spec = importlib.util.spec_from_file_location("train_gguf_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_tokenizer():
    # A local byte-level BPE tokenizer with no merges. Real HF chat-template
    # and native tokenizer code, no downloaded vocabulary or model.
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    special = ["[UNK]", "<|user|>", "<|assistant|>", "<|end|>"]
    vocab = {token: i for i, token in enumerate([*special, *sorted(pre_tokenizers.ByteLevel.alphabet())])}
    native = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="[UNK]"))
    native.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    native.add_special_tokens(special)
    tok = PreTrainedTokenizerFast(tokenizer_object=native, unk_token="[UNK]", eos_token="<|end|>")
    tok.chat_template = "{% for m in messages %}{{ '<|' + m.role + '|>' + m.content + eos_token }}{% endfor %}"
    return tok


def write_fixture(path, rows, limit):
    with path.open("w", encoding="utf-8") as stream:
        for i in range(rows):
            prompt = f"Entry {i}: give the short label for Zürich and 東京. "
            prompt += "Treat the next paragraph as context. " * (i % 5)
            answer = f"The short label for entry {i} is a local string."
            if i % 8 == 0:
                answer += " oversize" * (limit // 4 + 2)
            if i % 3 == 0:
                row = {"messages": [{"role": "user", "content": prompt}],
                       "chosen": [{"role": "assistant", "content": answer}],
                       "rejected": [{"role": "assistant", "content": "Not a training target"}]}
            else:
                row = {"prompt": prompt, "response": answer}
            print(json.dumps(row, ensure_ascii=False), file=stream)


def abba(a, b, rounds):
    calls, samples = (a, b), [[], []]
    for _ in range(rounds):
        for i in (0, 1, 1, 0):
            start = perf_counter_ns()
            calls[i]()
            samples[i].append((perf_counter_ns() - start) / 1e6)
    before, after = map(statistics.median, samples)
    return {"before_ms": before, "after_ms": after, "speedup": before / after,
            "before_samples_ms": samples[0], "after_samples_ms": samples[1]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True, help="Base SHA's train_gguf_unsloth.py")
    ap.add_argument("--rows", type=int, default=4096)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()
    if args.rows < 2 or args.max_len < 128 or args.rounds < 1:
        ap.error("rows >= 2, max length >= 128 and positive rounds are required")

    # Cap only the benchmark's thread pool; the trainer respects its
    # environment. Configure Rayon before the first native encode.
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    from tokenizers import __version__ as native_version
    from transformers import __version__ as hf_version

    before = baseline_module(args.baseline)
    tok = build_tokenizer()
    with tempfile.TemporaryDirectory() as directory, open(os.devnull, "w", encoding="utf-8") as quiet:
        path = Path(directory) / "train.jsonl"
        write_fixture(path, args.rows, args.max_len)

        def run(module):
            return module.encode_rows(module.load_rows(path), tok, args.max_len)

        with redirect_stdout(quiet):
            old, new = run(before), run(train_gguf_unsloth)
            assert old == new and 0 < len(new) < args.rows, "fitting conversations or token IDs changed"
            kept, tokens = len(new), sum(len(row["input_ids"]) for row in new)
            del old, new
            timing = abba(lambda: run(before), lambda: run(train_gguf_unsloth), args.rounds)

    print(json.dumps({
        "scope": "warm JSONL read, chat templating, tokenization, and drop-whole filtering; no model load or training",
        "platform": platform.platform(), "tokenizers": native_version, "transformers": hf_version,
        "rayon_threads": os.environ["RAYON_NUM_THREADS"], "tokenizers_parallelism": os.environ["TOKENIZERS_PARALLELISM"],
        "rows": args.rows, "max_len": args.max_len, "kept": kept, "kept_tokens": tokens,
        "order": "ABBA", "rounds": args.rounds, "exact_token_ids_and_row_order": True,
        "pipeline": timing,
    }, indent=2))


if __name__ == "__main__":
    main()
