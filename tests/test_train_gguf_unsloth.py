"""Wiring tests for scripts/train_gguf_unsloth.py.

Unsloth, TRL and datasets are replaced by fakes, so these pin the call
contract taken from Unsloth's Qwen4 GGUF recipe and the script's own
branches. They do not prove a real training run (no GPU, no download).

Run: python3 -m pytest tests/test_train_gguf_unsloth.py   (needs torch only)
"""
import hashlib
import json
import re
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
ATTN_TARGETS = tuple(f"model.language_model.layers.1.self_attn.{p}_proj" for p in "qkvo")
OFF_SCOPE = (
    "model.language_model.layers.0.self_attn.q_proj",
    "model.language_model.layers.0.linear_attn.in_proj_qkv",
    "model.language_model.layers.1.mlp.gate_proj",
    "model.visual.layers.1.self_attn.q_proj",
    "model.language_model.mtp.layers.1.self_attn.q_proj",
)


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
def calls(monkeypatch, tmp_path):
    # an empty hub cache: these tests must not hash the one of this machine
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    log = []

    class Model:
        config = {"model_type": "qwen4_moe", "text_config": {
            "model_type": "qwen4_moe_text", "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "indexed_attention"],
        }}

        def named_modules(self):
            for name in (*ATTN_TARGETS, *OFF_SCOPE):
                yield name, types.SimpleNamespace(weight=torch.empty(2, 2))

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


def test_fast_chat_batches_match_scalar_tokens_and_drop_overflow(monkeypatch):
    native = pytest.importorskip("tokenizers")
    hf = pytest.importorskip("transformers")
    vocab = ("[UNK]", "user", "assistant", "a", "b", "c", "d", "e", "f", "g")
    backend = native.Tokenizer(native.models.WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="[UNK]"))
    backend.pre_tokenizer = native.pre_tokenizers.Whitespace()
    tokenizer = hf.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}"
    original = tokenizer.apply_chat_template

    def scalar(row):
        return original(t.row_to_messages(row), tokenize=True, add_generation_prompt=False,
                        return_dict=True, return_tensors="pt")["input_ids"][0].tolist()

    limit = len(scalar(ROWS[1]))
    ids = [scalar(row) for row in ROWS if len(t.row_to_messages(row) or []) >= 2]
    assert len(ids[1]) == limit < len(ids[2])
    expected = [{"input_ids": seq} for seq in ids if 0 < len(seq) <= limit]
    batches = []

    def record(batch, **options):
        batches.append(len(batch))
        assert options["max_length"] == limit + 1
        assert options["truncation"] and not options["padding"]
        assert options.get("return_tensors") is None
        return original(batch, **options)

    monkeypatch.setattr(t, "_CHAT_BATCH_ROWS", 3)
    monkeypatch.setattr(tokenizer, "apply_chat_template", record)
    assert t.encode_rows(iter(ROWS), tokenizer, limit) == expected
    assert batches == [3, 1]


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
    assert (peft["r"], peft["lora_alpha"]) == (32, 64)
    assert all(re.fullmatch(peft["target_modules"], name) for name in ATTN_TARGETS)
    assert not any(re.fullmatch(peft["target_modules"], name) for name in OFF_SCOPE)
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


def test_lora_mode_attention_is_rank32_full_attention_only(calls, tmp_path):
    """Workbook #125: q/k/v/o_proj only — the DeltaNet in_proj_*/out_proj
    modules carry no such names, so they cannot be touched — at r=32,
    alpha=64. Unset rank flags take the recipe defaults."""
    assert run(tmp_path, ROWS, "--lora-mode", "attention") == 0
    peft = {c[0]: c for c in calls}["peft"][1]
    assert all(re.fullmatch(peft["target_modules"], name) for name in ATTN_TARGETS)
    assert not any(re.fullmatch(peft["target_modules"], name) for name in OFF_SCOPE)
    assert (peft["r"], peft["lora_alpha"]) == (32, 64)


def test_lora_mode_all_keeps_the_original_targets_and_rank(calls, tmp_path):
    assert run(tmp_path, ROWS, "--lora-mode", "all") == 0
    peft = {c[0]: c for c in calls}["peft"][1]
    assert sorted(peft["target_modules"]) == [
        "in_proj_qkv", "in_proj_z", "k_proj", "o_proj", "out_proj", "q_proj", "v_proj"]
    assert (peft["r"], peft["lora_alpha"]) == (16, 16)


def test_lora_mode_attention_refuses_rank_drift(tmp_path, capsys):
    """The attention mode IS the rank-32 recipe; an explicit different rank
    or alpha fails before any corpus or model work."""
    for extra in (["--lora-r", "16"], ["--lora-alpha", "32"],
                  ["--lora-r", "16", "--lora-alpha", "32"]):
        with pytest.raises(SystemExit) as stop:
            run(tmp_path, ROWS, "--lora-mode", "attention", *extra)
        assert stop.value.code == 2
        assert "rank-32" in capsys.readouterr().err


def test_lora_mode_attention_accepts_the_recipe_rank(calls, tmp_path):
    assert run(tmp_path, ROWS, "--lora-mode", "attention",
               "--lora-r", "32", "--lora-alpha", "64") == 0
    peft = {c[0]: c for c in calls}["peft"][1]
    assert (peft["r"], peft["lora_alpha"]) == (32, 64)


def test_lora_mode_all_still_takes_a_custom_rank(calls, tmp_path):
    assert run(tmp_path, ROWS, "--lora-mode", "all", "--lora-r", "8", "--lora-alpha", "8") == 0
    peft = {c[0]: c for c in calls}["peft"][1]
    assert (peft["r"], peft["lora_alpha"]) == (8, 8)


def test_lora_mode_rejects_unknown_modes():
    with pytest.raises(ValueError):
        t.lora_target_modules("experts")


# ---- bad input stops the run before the cache is hashed and the model loads ----
@pytest.fixture
def no_hashing(monkeypatch):
    def hashed(*_):
        raise AssertionError("the cache was read first")
    monkeypatch.setattr(t, "cache_is_current", hashed)


@pytest.mark.parametrize("flag, value", [
    ("--epochs", "0"), ("--epochs", "-1"), ("--epochs", "nan"),
    ("--lr", "0"), ("--lr", "-1"), ("--lr", "nan"), ("--lr", "inf"),
    ("--max-steps", "0"), ("--max-steps", "-5"), ("--seq-len", "0"),
    ("--lora-r", "0"), ("--lora-alpha", "-1"),
])
def test_a_number_that_trains_nothing_is_refused(calls, no_hashing, tmp_path,
                                                 capsys, flag, value):
    with pytest.raises(SystemExit) as stop:
        run(tmp_path, ROWS, flag, value)
    assert stop.value.code == 2 and calls == []
    assert flag in capsys.readouterr().err


def test_no_step_limit_can_be_said_out_loud(calls, tmp_path):
    assert run(tmp_path, ROWS, "--max-steps", "-1") == 0


def test_an_out_that_is_a_file_is_refused(calls, no_hashing, tmp_path, capsys):
    (tmp_path / "run").write_text("")
    with pytest.raises(SystemExit) as stop:
        run(tmp_path, ROWS)
    assert stop.value.code == 2 and "--out" in capsys.readouterr().err


@pytest.mark.parametrize("row", [
    None, [1], "text", {"messages": None}, {"messages": "hello"},
    {"messages": [USER], "chosen": None}, {"prompt": "a", "response": None},
    {"messages": [USER, {"role": "assistant", "content": None}]},
    {"messages": [USER, {"content": "no role"}]}, {"text": "[1]"},
])
def test_a_malformed_row_is_named_before_the_load(calls, no_hashing, tmp_path,
                                                  capsys, row):
    assert run(tmp_path, [ROWS[0], row]) == 1 and calls == []
    assert "row 2 is malformed" in capsys.readouterr().out


def test_a_tool_call_needs_no_content_and_content_can_be_parts():
    call = {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]}
    parts = {"role": "user", "content": [{"type": "text", "text": "a"}]}
    assert t.count_conversations([{"messages": [parts, call]}, *ROWS]) == 5


def test_a_line_that_is_not_json_is_named(calls, no_hashing, tmp_path, capsys):
    corpus = tmp_path / "broken.jsonl"
    for data in (b'{"prompt": "a", "response": "b"}\n\n{oops\n', b"\xff\n"):
        corpus.write_bytes(data)
        assert t.main(["--corpus", str(corpus), "--out", str(tmp_path)]) == 1
        assert calls == [] and "broken.jsonl" in (said := capsys.readouterr().out)
        assert "line 3" in said or data[0] == 0xff


def test_rows_without_a_conversation_stop_the_run(calls, no_hashing, tmp_path):
    assert run(tmp_path, [ROWS[3], ROWS[4]]) == 1 and calls == []


# ---- the cache check before the load (WB #338) ----
SHARD = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000{}-of-00002.gguf"
OLD1, NEW1, SHARD2 = b"shard 1, old MTP", b"shard 1, new MTP", b"shard 2"


@pytest.fixture
def release(monkeypatch):
    def entry(n, old, new):
        return {"path": SHARD.format(n), "size": len(new),
                "old_sha256": hashlib.sha256(old).hexdigest(),
                "new_sha256": hashlib.sha256(new).hexdigest()}
    monkeypatch.setattr(t, "load_release", lambda: {
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "files": [entry(1, OLD1, NEW1), entry(2, SHARD2, SHARD2)]})


def put(root, *shards):
    for n, data in enumerate(shards, 1):
        path = root / SHARD.format(n)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


def snapshot(tmp_path, commit):
    return (tmp_path / "hub" / "models--unsloth--Qwen4-35B-A3B-GGUF"
            / "snapshots" / commit)


@pytest.mark.parametrize("shards, code", [
    ((NEW1, SHARD2), 0),
    ((OLD1, SHARD2), 1),
    ((NEW1, b"damaged"), 1),        # the second shard is read too
])
def test_a_local_gguf_is_checked_before_the_load(calls, release, tmp_path,
                                                 shards, code):
    model = str(put(tmp_path / "models", *shards))
    assert run(tmp_path, ROWS, "--model", model) == code
    assert [c[0] for c in calls][:1] == ([] if code else ["load"])
    assert (tmp_path / "run").exists() is (code == 0)


def test_the_hub_cache_is_checked_at_the_revision_main_names(calls, release,
                                                             tmp_path):
    put(snapshot(tmp_path, "older"), OLD1, SHARD2)
    put(snapshot(tmp_path, "newer"), NEW1, SHARD2)
    main = tmp_path / "hub" / "models--unsloth--Qwen4-35B-A3B-GGUF" / "refs"
    main.mkdir()
    (main / "main").write_text("older")
    assert run(tmp_path, ROWS) == 1 and calls == []
    (main / "main").write_text("newer")
    assert run(tmp_path, ROWS) == 0


@pytest.mark.parametrize("flags", [[], ["--skip-cache-check"]])
@pytest.mark.parametrize("shards, said", [((), "00001-of-00002.gguf, "),
                                          ((NEW1,), "have Qwen4-35B-A3B-UD-Q4_K_XL-00002-of")])
def test_a_local_dir_without_every_shard_is_refused(calls, release, tmp_path,
                                                    capsys, shards, said, flags):
    (tmp_path / "models").mkdir()
    model = str(put(tmp_path / "models", *shards))
    assert run(tmp_path, ROWS, "--model", model, *flags) == 1 and calls == []
    assert said in capsys.readouterr().out


def test_the_cache_check_can_be_skipped(calls, release, tmp_path):
    model = str(put(tmp_path / "models", OLD1, SHARD2))
    assert run(tmp_path, ROWS, "--model", model, "--skip-cache-check") == 0


def test_a_gguf_the_table_does_not_know_is_not_checked(calls, release,
                                                       tmp_path, capsys):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "mine.gguf").write_bytes(b"x")
    assert run(tmp_path, ROWS, "--model", str(tmp_path / "models"),
               "--gguf-file", "mine.gguf") == 0
    assert run(tmp_path, ROWS, "--model", "someone/else") == 0
    assert capsys.readouterr().out.count("not checked") == 2


def test_an_unreadable_release_table_stops_the_run(calls, monkeypatch,
                                                   tmp_path):
    def broken():
        raise t.BadInput("release.json: not JSON")
    monkeypatch.setattr(t, "load_release", broken)
    assert run(tmp_path, ROWS) == 1 and calls == []


def test_the_default_gguf_is_in_the_real_release_table(calls, tmp_path):
    names = {f["path"] for f in t.load_release()["files"]}
    assert {SHARD.format(1), SHARD.format(2)} <= names
