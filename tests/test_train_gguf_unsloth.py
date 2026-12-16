"""Wiring tests for scripts/train_gguf_unsloth.py.

Unsloth, TRL and datasets are replaced by fakes, so these pin the call
contract taken from Unsloth's Qwen4 GGUF recipe and the script's own
branches. They do not prove a real training run (no GPU, no download).

Run: python3 -m pytest tests/test_train_gguf_unsloth.py   (needs torch only)
"""
import json
import sys
import types
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import train_gguf_unsloth as t

USER = {"role": "user", "content": "a b"}
ROWS = [
    # contrastive: only the chosen completion trains -> 3 tokens
    {"messages": [USER],
     "chosen": [{"role": "assistant", "content": "c"}],
     "rejected": [{"role": "assistant", "content": "x x x x x x x x"}]},
    # flat pair, exactly at the 4-token limit
    {"prompt": "d e", "response": "f g"},
    # 6 tokens: over the limit
    {"messages": [{"role": "user", "content": "one two three"},
                  {"role": "assistant", "content": "four five six"}]},
    {"junk": 1},
    {"messages": [USER]},                       # no assistant turn
    {"messages": [{"role": "user", "content": ""},
                  {"role": "assistant", "content": ""}]},   # zero tokens
]
FITTING = [{"input_ids": [0, 1, 2]}, {"input_ids": [0, 1, 2, 3]}]


class FakeTokenizer:
    """One token per whitespace-separated word, returned the way the recipe
    asks for it: a batch-of-one tensor under input_ids."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt,
                            return_dict, return_tensors):
        assert tokenize and return_dict and not add_generation_prompt
        assert return_tensors == "pt"
        n = sum(len(m["content"].split()) for m in messages)
        return {"input_ids": torch.arange(n).unsqueeze(0)}

    def save_pretrained(self, path):
        pass


@pytest.fixture
def calls(monkeypatch):
    log = []

    class Model:
        def print_trainable_parameters(self):
            pass

        def save_pretrained(self, path):
            log.append(("adapter", path))

        def save_pretrained_gguf(self, path, tokenizer, **kw):
            log.append(("gguf", path, kw))

    class FastLanguageModel:
        @staticmethod
        def from_pretrained(**kw):
            log.append(("load", kw))
            return Model(), FakeTokenizer()

        @staticmethod
        def get_peft_model(model, **kw):
            log.append(("peft", kw))
            return model

    class SFTTrainer:
        def __init__(self, **kw):
            log.append(("trainer", kw))

        def train(self):
            log.append(("train",))

    fakes = {
        "unsloth": {"FastLanguageModel": FastLanguageModel},
        "datasets": {"Dataset": types.SimpleNamespace(from_list=list)},
        "trl": {"SFTConfig": lambda **kw: kw, "SFTTrainer": SFTTrainer},
    }
    for name, attrs in fakes.items():
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))
    return log


def run(tmp_path, rows, *extra):
    corpus = tmp_path / "train.jsonl"
    corpus.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return t.main(["--corpus", str(corpus), "--out", str(tmp_path / "run"),
                   "--seq-len", "4", *extra])


def test_encode_rows_keeps_whole_conversations_that_fit():
    assert t.encode_rows(ROWS, FakeTokenizer(), max_len=4) == FITTING


def test_main_trains_on_the_packed_gguf_and_exports_a_lora(calls, tmp_path):
    assert run(tmp_path, ROWS, "--max-steps", "30") == 0
    by = {c[0]: c for c in calls}

    assert by["load"][1] == {
        "model_name": "unsloth/Qwen4-35B-A3B-GGUF",
        "gguf_file":
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "gguf_packed": True,
        "offload_layers": "auto",
        "max_seq_length": 4,
    }

    peft = by["peft"][1]
    # attention + Gated DeltaNet only: MLP / routed experts stay frozen
    assert not {"gate_proj", "up_proj", "down_proj"} & set(
        peft["target_modules"])
    assert "target_parameters" not in peft
    assert peft["lora_dropout"] == 0

    trainer = by["trainer"][1]
    assert trainer["train_dataset"] == FITTING
    cfg = trainer["args"]
    assert (cfg["max_length"], cfg["max_steps"]) == (4, 30)
    assert cfg["per_device_train_batch_size"] == 1

    # the safetensors adapter is on disk before the GGUF export can fail
    order = [c[0] for c in calls]
    assert order.index("train") < order.index("adapter") < order.index("gguf")
    assert by["adapter"][1] == str(tmp_path / "run" / "adapter")
    assert by["gguf"][1:] == (
        str(tmp_path / "run" / "lora-gguf"),
        {"save_method": "lora", "quantization_method": "q8_0"})


def test_main_stops_before_the_download_on_an_empty_corpus(calls, tmp_path):
    assert run(tmp_path, []) == 1
    assert calls == []


def test_main_refuses_to_train_when_no_conversation_fits(calls, tmp_path):
    assert run(tmp_path, [ROWS[2]]) == 1
    assert [c[0] for c in calls] == ["load"]
