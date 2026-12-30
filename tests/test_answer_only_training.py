"""Answer-only loss (train_qlora.py --answer-only, train_mac.sh MASK_PROMPT=1) and an adapter kept unmerged (FUSE=0)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train_qlora  # noqa: E402

ROW = {"messages": [{"role": "user", "content": "ab"}, {"role": "assistant", "content": "cd"}]}


class CharTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "".join(m["content"] for m in messages)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text)}


def test_the_final_turn_becomes_the_completion():
    assert train_qlora.answer_only([ROW], CharTokenizer(), 4) == [
        {"input_ids": list("abcd"), "labels": [-100, -100, "c", "d"]}]


class Gemma4Tokenizer:
    bos_token = "<bos>"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert not tokenize
        rendered = "<bos>"
        for message in messages:
            role = "model" if message["role"] == "assistant" else message["role"]
            rendered += f"<|turn>{role}\n{message['content']}<turn|>\n"
        if add_generation_prompt:
            rendered += "<|turn>model\n<|channel>thought\n<channel|>"
        return rendered

    def __call__(self, text, add_special_tokens=True):
        assert not add_special_tokens
        return {"input_ids": list(text.encode())}


@pytest.mark.parametrize("already_present", [False, True])
def test_gemma4_empty_thought_prompt_has_zero_token_prefix_mismatch(already_present):
    marker = "<|channel>thought\n<channel|>"
    answer = "<hello> there."
    messages = [
        *ROW["messages"],
        {"role": "user", "content": "Say hello."},
        {"role": "assistant", "content": (marker if already_present else "") + answer},
    ]
    tok = Gemma4Tokenizer()
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    completion_ids = list((answer + "<turn|>\n").encode())
    size = len(prompt_ids) + len(completion_ids)
    row = {"messages": messages}
    [example] = train_qlora.answer_only([row], tok, size)
    assert example["input_ids"] == prompt_ids + completion_ids
    assert example["labels"] == [-100] * len(prompt_ids) + completion_ids
    with pytest.raises(SystemExit, match="over --seq-len"):
        train_qlora.answer_only([row], tok, size - 1)


def test_other_generation_suffix_mismatches_are_not_spliced_into_the_answer():
    class Template(CharTokenizer):
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return super().apply_chat_template(messages, tokenize, add_generation_prompt) + (
                "other" if add_generation_prompt else ""
            )

    with pytest.raises(SystemExit, match="cannot isolate"):
        train_qlora.answer_only([ROW], Template(), 100)


@pytest.mark.parametrize("prompt", ["different", "abcd"])
def test_tool_template_must_leave_a_nonempty_answer(prompt):
    class Template(CharTokenizer):
        def apply_chat_template(self, messages, tokenize, add_generation_prompt, tools=None):
            assert tools == []
            return prompt if add_generation_prompt else "abcd"

    with pytest.raises(SystemExit, match="cannot isolate"):
        train_qlora.answer_only([ROW | {"tools": []}], Template(), 4)


def test_a_row_that_would_be_truncated_or_has_no_answer_is_refused():
    with pytest.raises(SystemExit, match="row 1: 4 tokens"):
        train_qlora.answer_only([{"messages": [ROW["messages"][1]]}, ROW], CharTokenizer(), 3)
    with pytest.raises(SystemExit, match="assistant"):
        train_qlora.answer_only([{"messages": ROW["messages"][:1]}], CharTokenizer(), 9)


@pytest.mark.parametrize("env, masked, fused", [({}, False, True), ({"MASK_PROMPT": "1", "FUSE": "0"}, True, False)])
def test_the_mac_trainer_masks_and_skips_the_merge_only_when_asked(tmp_path, env, masked, fused):
    for tool in ("mlx_lm.lora", "mlx_lm.fuse"):
        (tmp_path / tool).write_text(f'#!/bin/sh\necho "{tool} $*" >> {tmp_path}/calls\n')
        (tmp_path / tool).chmod(0o755)
    model = tmp_path / "base"
    model.mkdir()
    (model / "weights.safetensors").touch()
    subprocess.run([str(ROOT / "scripts/train_mac.sh"), str(model), str(tmp_path), str(tmp_path / "run")], check=True,
                   env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", **env})
    calls = (tmp_path / "calls").read_text()
    assert ("--mask-prompt" in calls) == masked and ("mlx_lm.fuse" in calls) == fused
