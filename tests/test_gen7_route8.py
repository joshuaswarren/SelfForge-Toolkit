"""Regression: text-only RL changes the recipient of an image response."""
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gen7_route8 as route8  # noqa: E402
from gen7_dryrun import load_config  # noqa: E402

CFG = load_config(ROOT / "configs/gen7-selfforge-35b.yaml")["muse_route8"]


class Router(nn.Module):
    """An adapter shared by text and image headers with a slight image-only margin."""

    def __init__(self):
        super().__init__()
        self.base = nn.Parameter(torch.tensor([[1., 0., 0.], [0., 1., 0.]]), requires_grad=False)
        self.lora_B = nn.Linear(1, 3, bias=False)
        self.lora_B.weight.data.copy_(torch.tensor([[0.], [0.], [.00016]]))
        self.enabled = True
        self.seen = []

    @contextmanager
    def disable_adapter(self):
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = True

    def forward(self, input_ids, logits_to_keep, use_cache):
        self.seen.append((input_ids[0, 0].item(), logits_to_keep.tolist(), self.enabled))
        scores = self.base[input_ids[:, logits_to_keep]]
        if self.enabled:
            scores = scores + self.lora_B(torch.full_like(scores[..., :1], 100.))
        return SimpleNamespace(logits=scores)

    def image_routes(self):
        return (self.base + torch.tensor([0., 0., .992]) + 100 * self.lora_B.weight.T).argmax(-1).tolist()


def test_eight_updates_repair_both_image_routes_from_text_only():
    model = Router()
    parent = model.base.detach().clone()
    assert model.image_routes() == [2, 2]
    examples = [([i, 0, 5, 1, 9], (1, 3)) for i in range(192)]
    losses = route8.calibrate(model, examples, CFG)
    assert len(losses) == 8 and 0 <= losses[-1] < losses[0]
    assert sorted(i for i, pos, enabled in model.seen if pos == [1, 3] and enabled) == list(range(192))
    assert model.image_routes() == [0, 1]
    assert model.base.grad is None and torch.equal(parent, model.base)
    assert model.enabled


def test_kl_is_forward_over_full_vocabulary_not_two_class_cross_entropy():
    teacher = torch.tensor([[1., 3., -1.], [-2., 2., 0.]], requires_grad=True)
    student = teacher.detach().clone()
    student[:, 2] += 3
    student.requires_grad_()
    loss = route8.header_kl(teacher, student)
    expected = (teacher.softmax(-1) * (teacher.log_softmax(-1) - student.log_softmax(-1))).sum(-1).mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert teacher.grad is None and (student.grad[:, 2] > 0).all()


def test_reject_bad_training_signal_before_update():
    model = Router()
    with pytest.raises(ValueError, match="192"):
        route8.calibrate(model, [([0, 1, 2], (0, 1))] * 191, CFG)
    with pytest.raises(ValueError, match="positions"):
        route8.calibrate(model, [([0, 1, 2], (1, 1))] * 192, CFG)
    with pytest.raises(ValueError, match="text"):
        route8.encode(None, {"prompt": "hello", "reasoning": "think", "answer": "hi", "tools": ["search"]})
    with pytest.raises(ValueError, match="text"):
        route8.encode(None, {"prompt": [{"type": "image"}], "reasoning": "think", "answer": "hi"})
    assert not model.seen


def test_export_refuses_any_broken_or_missing_image_header():
    good = " to=self<|message|>"
    assert route8.check_headers([good, " to=user<|message|>answer", good]) == ["self", "user", "self"]
    for invalid in (" to=tool<|message|>", " to=selfish<|message|>", " to=user", "junk" + good):
        with pytest.raises(ValueError, match="image"):
            route8.check_headers([good, invalid, good])
    with pytest.raises(ValueError, match="image"):
        route8.check_headers([])


def test_local_muse_cli_restores_greedy_image_header(tmp_path, capsys):
    pytest.importorskip("peft")
    pytest.importorskip("torchvision")
    from peft import LoraConfig, PeftModel, get_peft_model
    from PIL import Image
    from tokenizers import Tokenizer, decoders, models
    from transformers import (MuseGlimmerConfig, MuseGlimmerForConditionalGeneration, MuseGlimmerImageProcessor,
                              MuseGlimmerProcessor, MuseGlimmerTextConfig, MuseGlimmerVideoProcessor,
                              MuseGlimmerVisionConfig, PreTrainedTokenizerFast)
    from gen7_recipe import main

    base, adapter, out = tmp_path / "base", tmp_path / "rl", tmp_path / "route8"
    special = ["<unk>", "<|start|>", "<|message|>", "<|patch|>", "<|image_start|>", "<|image_end|>", "<|video|>"]
    words = ["assistant", " to=", "self", "user", "invalid"]
    vocab = {w: i for i, w in enumerate(special + words)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    tok.add_special_tokens({"additional_special_tokens": special})
    tok.add_tokens(words)
    template = ("{% if add_generation_prompt %}<|patch|><|start|>assistant{% else %}"
                "{{ messages[0].content }}<|start|>assistant to=self<|message|>{{ messages[1].reasoning_content }}"
                "<|start|>assistant to=user<|message|>{{ messages[1].content }}{% endif %}")
    processor = MuseGlimmerProcessor(MuseGlimmerImageProcessor(), MuseGlimmerVideoProcessor(), tok, template)
    processor.save_pretrained(base)
    text = MuseGlimmerTextConfig(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                 num_attention_heads=2, num_key_value_heads=1, head_dim=8, eos_token_id=2,
                                 bos_token_id=None, pad_token_id=0, output_multiplier=1.)
    vision = MuseGlimmerVisionConfig(hidden_size=16, intermediate_size=32, num_attention_heads=2, num_hidden_layers=1)
    config = MuseGlimmerConfig(text_config=text, vision_config=vision, tie_word_embeddings=False,
                               out_hidden_size=vision.hidden_size * vision.merge_size**2, projector_hidden_size=16,
                               image_token_id=vocab["<|patch|>"], video_token_id=vocab["<|video|>"])
    model = MuseGlimmerForConditionalGeneration(config)
    with torch.no_grad():
        for p in model.model.language_model.layers.parameters():
            p.zero_()
        model.get_input_embeddings().weight.copy_(torch.eye(16))
        model.lm_head.weight.zero_()
        model.lm_head.weight[vocab[" to="], vocab["assistant"]] = 1
        model.lm_head.weight[vocab["self"], vocab[" to="]] = 1
        model.lm_head.weight[2, vocab["self"]] = 1
    model.save_pretrained(base)
    policy = get_peft_model(model, LoraConfig(r=1, lora_alpha=1, target_modules=["lm_head"], task_type="CAUSAL_LM"))
    with torch.no_grad():
        model.lm_head.lora_A.default.weight.zero_()[0, vocab[" to="]] = 1
        model.lm_head.lora_B.default.weight[vocab["invalid"], 0] = 1.00008
    policy.save_pretrained(adapter, save_embedding_layers=False)
    images = [tmp_path / f"{i}.png" for i in range(3)]
    for i, path in enumerate(images):
        Image.new("RGB", (28, 28), (i * 100, 50, 0)).save(path)
    with pytest.raises(ValueError, match="image response"):
        route8.image_routes(policy, processor, images)
    tasks = tmp_path / "text.jsonl"
    rows = [{"prompt": str(i), "reasoning": "work", "answer": "done"} for i in range(192)]
    ids, positions = route8.encode(processor, rows[0])
    assert [ids[i + 1] for i in positions] == [vocab["self"], vocab["user"]]
    tasks.write_text("\n".join(map(json.dumps, rows)))
    assert main(["--route8", "--model", str(base), "--adapter", str(adapter), "--tasks", str(tasks),
                 "--images", *map(str, images), "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["image_routes"] == ["self"] * 3
    restored = PeftModel.from_pretrained(MuseGlimmerForConditionalGeneration.from_pretrained(base), out)
    assert route8.image_routes(restored, processor, images) == ["self"] * 3


class _CharTokenizer:
    """One token per char so recipient positions are byte offsets."""

    def __call__(self, text, add_special_tokens, return_offsets_mapping):
        n = len(text)
        return SimpleNamespace(
            input_ids=list(range(n)),
            offset_mapping=[(i, i + 1) for i in range(n)],
            char_to_token=lambda i: i if 0 <= i < n else None)


class _TemplateProcessor:
    def __init__(self, text):
        self._text = text
        self.tokenizer = _CharTokenizer()

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return self._text


_ROW = {"prompt": "p", "reasoning": "r", "answer": "a"}


def test_kl_anchor_accepts_tool_call_recipient():
    text = ("u<|start|>assistant to=self<|message|>think"
            "<|start|>assistant to=get_weather<|message|>{}")
    ids, positions = route8.encode(_TemplateProcessor(text), dict(_ROW))
    assert len(positions) == 2
    assert ids[positions[0] + 1] == text.index("self")
    assert ids[positions[1] + 1] == text.index("get_weather")


def test_kl_anchor_still_accepts_user_recipient():
    text = ("u<|start|>assistant to=self<|message|>think"
            "<|start|>assistant to=user<|message|>done")
    ids, positions = route8.encode(_TemplateProcessor(text), dict(_ROW))
    assert ids[positions[1] + 1] == text.index("user")


def test_tool_call_missing_to_recipient_fails_loudly():
    # #15709: a call rendered without its to=<fn_name> header leaves only the
    # reasoning anchor — the encoder must refuse rather than anchor a
    # recipient position that is not a call.
    for broken in (
        "u<|start|>assistant to=self<|message|>think"
        "<|start|>assistant<|message|>{}",
        "u<|start|>assistant to=self<|message|>think"
        "<|start|>assistant to=<|message|>{}",
    ):
        with pytest.raises(ValueError, match="recipient"):
            route8.encode(_TemplateProcessor(broken), dict(_ROW))


def test_second_reasoning_header_is_not_a_delivery_recipient():
    text = ("u<|start|>assistant to=self<|message|>think"
            "<|start|>assistant to=self<|message|>more")
    with pytest.raises(ValueError, match="recipient"):
        route8.encode(_TemplateProcessor(text), dict(_ROW))
