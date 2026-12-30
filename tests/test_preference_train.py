"""Tests for scripts/preference_train.py.

The loss math and R1 reward shapers are pure functions and run without
transformers/peft; the end-to-end test swaps them for fakes around a real
tiny torch module so the training loop exercises real gradients.

Run: python3 -m pytest tests/test_preference_train.py
"""
import json
import math
import sys
import types
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import preference_train as t

USER = {"role": "user", "content": "pick one"}
CHOSE = [{"role": "assistant", "content": "good answer"}]
REJECT = [{"role": "assistant", "content": "bad answer"}]


# ------------------------------------------------------------------ pairs

def test_pairs_from_rows_extracts_contrastive_and_flat():
    rows = [
        {"messages": [USER], "chosen": CHOSE, "rejected": REJECT},
        {"prompt": "p", "chosen": "c", "rejected": "r"},
        {"messages": [USER]},                        # no preference
        {"prompt": "p", "response": "r"},            # flat SFT row
        {"meta": {}, "row_id": "x", "text": "{}"},   # agent-note row
    ]
    pairs, skipped = t.pairs_from_rows(rows)
    assert skipped == 3
    assert pairs[0]["prompt_is_messages"] is True
    assert pairs[0]["prompt"] == [USER]
    assert pairs[0]["chosen"] == "good answer"
    assert pairs[1] == {"prompt": "p", "chosen": "c", "rejected": "r",
                        "prompt_is_messages": False}


def test_load_pairs_reads_files_and_dirs(tmp_path):
    (tmp_path / "a.jsonl").write_text(json.dumps(
        {"messages": [USER], "chosen": CHOSE, "rejected": REJECT}) + "\n")
    pairs, skipped = t.load_pairs(tmp_path)
    assert len(pairs) == 1 and skipped == 0


# ----------------------------------------------------------------- losses

def test_dpo_loss_zero_at_parity():
    z = torch.zeros(4)
    loss, m = t.dpo_loss(z, z, z, z, beta=0.1)
    assert loss.item() == pytest.approx(math.log(2))
    assert m == {"margin": 0.0, "acc": 0.0}


def test_dpo_loss_tracks_the_policy_gap():
    pol_c = torch.tensor([2.0])
    zeros = torch.zeros(1)
    loss, m = t.dpo_loss(pol_c, zeros, zeros, zeros, beta=0.5)
    assert loss.item() == pytest.approx(-torch.nn.functional
                                        .logsigmoid(torch.tensor(1.0))
                                        .item())
    assert m["margin"] == pytest.approx(2.0)
    assert m["acc"] == 1.0


def test_dpo_loss_accepts_a_shaping_margin():
    z = torch.zeros(1)
    loss, _ = t.dpo_loss(z, z, z, z, beta=0.1, margin=torch.tensor([0.4]))
    # the margin is a target to clear: logits = beta*logratio - margin
    assert loss.item() == pytest.approx(
        -torch.nn.functional.logsigmoid(torch.tensor(-0.4)).item())


def _pol_grad(loss, pol_c, pol_r):
    loss.backward()
    return pol_c.grad.item(), pol_r.grad.item()


def test_shaping_margin_is_a_target_the_policy_must_clear():
    """Sign regression: margin > 0 means chosen is better-shaped, so the
    policy log-ratio must clear a larger target -> higher loss and a
    stronger gradient toward chosen, never relieved (Offset-DPO/SimPO
    target-margin convention)."""
    z = torch.zeros(1)

    def dpo(margin):
        pol_c = torch.tensor([0.0], requires_grad=True)
        pol_r = torch.tensor([0.0], requires_grad=True)
        loss, _ = t.dpo_loss(pol_c, pol_r, z, z, beta=0.1,
                           margin=torch.tensor([margin]))
        return loss, _pol_grad(loss, pol_c, pol_r)

    def simpo(margin):
        pol_c = torch.tensor([0.0], requires_grad=True)
        pol_r = torch.tensor([0.0], requires_grad=True)
        loss, _ = t.simpo_loss(pol_c, pol_r, torch.ones(1), torch.ones(1),
                             beta=10.0, gamma=0.0,
                             margin=torch.tensor([margin]))
        return loss, _pol_grad(loss, pol_c, pol_r)

    for fn in (dpo, simpo):
        pos, _ = fn(0.4)
        zero, _ = fn(0.0)
        neg, _ = fn(-0.4)
        # a better-shaped chosen raises the bar; a worse-shaped one lowers it
        assert pos.item() > zero.item() > neg.item()
        # gradient toward chosen is strictly stronger for the higher target
        _, (gc_pos, gr_pos) = fn(0.4)
        _, (gc_zero, gr_zero) = fn(0.0)
        assert gc_pos < gc_zero < 0      # steeper descent on logp(chosen)
        assert gr_pos > gr_zero > 0      # steeper ascent on logp(rejected)


def test_simpo_loss_is_length_normalized():
    # same summed logp, different lengths -> simpo still separates
    pol_c = torch.tensor([4.0])   # avg 1.0 over 4 tokens
    pol_r = torch.tensor([4.0])   # avg 0.5 over 8 tokens
    loss, m = t.simpo_loss(pol_c, pol_r, torch.tensor([4.0]),
                         torch.tensor([8.0]), beta=10.0, gamma=0.5)
    want = -torch.nn.functional.logsigmoid(
        torch.tensor(10.0 * 0.5 - 0.5)).item()
    assert loss.item() == pytest.approx(want)
    assert m["margin"] == pytest.approx(0.5)
    assert m["acc"] == 1.0


# ------------------------------------------------------- R1 reward shapes

def test_language_consistency_reward_matches_prompt_script():
    prompt = "please reason in English"
    assert t.language_consistency_reward(
        prompt, "<think>all english words</think>ok") == pytest.approx(1.0)
    assert t.language_consistency_reward(
        prompt, "<think>中文推理全部</think>ok") == 0.0
    mixed = t.language_consistency_reward(
        prompt, "<think>english 中文</think>ok")
    # 7 latin letters vs 2 CJK letters
    assert mixed == pytest.approx(7 / 9)


def test_language_consistency_scores_whole_completion_without_think():
    assert t.language_consistency_reward("English?", "no tags here") == 1.0
    # no letters at all: nothing to be inconsistent with
    assert t.language_consistency_reward("English?", "12345") == 1.0


def test_think_cap_reward_decays_past_the_cap():
    think = "<think>" + " ".join(["w"] * 30) + "</think>answer"
    assert t.think_cap_reward(think, cap_words=30) == 1.0
    assert t.think_cap_reward("no think at all", cap_words=30) == 1.0
    over = "<think>" + " ".join(["w"] * 45) + "</think>answer"
    assert t.think_cap_reward(over, cap_words=30) == pytest.approx(0.5)
    blown = "<think>" + " ".join(["w"] * 60) + "</think>answer"
    assert t.think_cap_reward(blown, cap_words=30) == 0.0
    with pytest.raises(ValueError):
        t.think_cap_reward("x", cap_words=0)


def test_r1_format_reward_accepts_one_leading_think_and_answer():
    assert t.r1_format_reward("<think>why not</think>the answer") == 1.0
    assert t.r1_format_reward("no think block") == 0.0
    assert t.r1_format_reward("<think>a</think><think>b</think>c") == 0.0
    assert t.r1_format_reward("<think></think>answer") == 0.0
    assert t.r1_format_reward("<think>reason</think>") == 0.0
    assert t.r1_format_reward("lead-in <think>r</think>answer") == 0.0


def test_shaped_reward_combines_the_three_terms():
    prompt = "reason in english"
    good = "<think>short english</think>final answer"
    # format 1 + lang 1 + cap 1 -> 1.0
    assert t.shaped_reward(prompt, good, cap_words=100) == pytest.approx(1.0)
    # format 1 + lang 0 + cap 1 -> (0.25 + 0 + 0.25) / 1.0
    bad_lang = "<think>中文推理在这里</think>final answer"
    assert t.shaped_reward(
        prompt, bad_lang, cap_words=100) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        t.shaped_reward(prompt, good, w_format=0, w_lang=0, w_cap=0)


def test_shaping_margin_prefers_the_better_side():
    prompt = "english please"
    chosen = "<think>clean english</think>answer"
    rejected = "no format and 中文"
    assert t.shaping_margin(prompt, chosen, rejected) > 0
    assert t.shaping_margin(prompt, rejected, chosen) < 0


# ----------------------------------------------------------------- encode

class FakeTokenizer:
    """One id per whitespace-separated word."""

    eos_token_id = 999

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [hash(w) % 5000 + 1 for w in text.split()]}

    def apply_chat_template(self, messages, tokenize,
                            add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True
        return " ".join(m["content"] for m in messages) + " <|im|>"

    def save_pretrained(self, path):
        (Path(path) / "tokenizer.json").write_text("{}")


def test_encode_pair_renders_prompt_appends_eos_and_truncates():
    tok = FakeTokenizer()
    pair = {"prompt": [USER], "chosen": "c text", "rejected": "r text",
            "prompt_is_messages": True}
    enc = t.encode_pair(tok, pair)
    prompt_words = ("pick one <|im|>").split()
    assert enc["prompt_ids"] == [hash(w) % 5000 + 1 for w in prompt_words]
    assert enc["chosen_ids"] == [hash(w) % 5000 + 1
                                 for w in "c text".split()] + [999]
    short = t.encode_pair(tok, {"prompt": "a b c d", "chosen": "x",
                                "rejected": "y", "prompt_is_messages": False},
                          max_prompt=2)
    assert len(short["prompt_ids"]) == 2
    assert t.encode_pair(tok, {"prompt": "", "chosen": "x", "rejected": "y",
                               "prompt_is_messages": False}) is None


# ------------------------------------------------------------- end to end

class TinyLM(torch.nn.Module):
    """Real autograd over a tiny LM so the training loop is exercised."""

    def __init__(self, vocab=6000, dim=8):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, dim)
        self.head = torch.nn.Linear(dim, vocab)

    def forward(self, input_ids):
        return types.SimpleNamespace(
            logits=self.head(self.emb(input_ids)))


@pytest.fixture
def harness(monkeypatch):
    calls = []

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(path, torch_dtype=None):
            calls.append(("load", path))
            m = TinyLM()
            m.save_pretrained = lambda d, calls=calls: (
                Path(d).mkdir(parents=True, exist_ok=True),
                (Path(d) / "w.bin").write_text("w"))
            return m

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(path):
            return FakeTokenizer()

    class FakeLoraConfig:
        def __init__(self, r, lora_alpha, target_modules):
            self.r, self.target_modules = r, target_modules

    def fake_get_peft_model(model, cfg):
        calls.append(("peft", cfg.r))
        return model

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoModelForCausalLM=FakeAutoModel,
        AutoTokenizer=FakeAutoTokenizer))
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(
        LoraConfig=FakeLoraConfig, get_peft_model=fake_get_peft_model))
    return calls


ROWS = [
    {"messages": [USER], "chosen": CHOSE, "rejected": REJECT},
    {"prompt": "p two", "chosen": "good one", "rejected": "bad one"},
    {"messages": [USER]},   # skipped: no preference
]


def _run(tmp_path, *extra):
    corpus = tmp_path / "pairs.jsonl"
    corpus.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    return t.main(["--model", "fake/base", "--corpus", str(corpus),
                   "--out", str(tmp_path / "run"), "--device", "cpu",
                   "--epochs", "1", "--grad-accum", "1", *extra])


def test_main_dpo_trains_and_writes_report(harness, tmp_path):
    assert _run(tmp_path, "--objective", "dpo") == 0
    run = tmp_path / "run"
    assert (run / "adapter" / "w.bin").exists()
    report = json.loads((run / "report.json").read_text())
    assert report["objective"] == "dpo"
    assert report["beta"] == 0.1
    assert report["pairs_in"] == 2 and report["skipped"] == 1
    assert report["encoded"] == 2
    assert report["ref_model"] == "fake/base"   # defaults to a second copy
    assert math.isfinite(report["history"][0]["loss"])
    assert ("peft", 16) in harness              # default --lora 16
    loads = [c for c in harness if c[0] == "load"]
    assert [c[1] for c in loads] == ["fake/base", "fake/base"]


def test_main_dpo_scores_each_frozen_reference_pair_once(harness, monkeypatch, tmp_path):
    forward = TinyLM.forward
    calls = {True: [], False: []}

    def record_forward(self, input_ids):
        calls[self.training].append(tuple(input_ids[0].tolist()))
        return forward(self, input_ids)

    monkeypatch.setattr(TinyLM, "forward", record_forward)
    assert _run(tmp_path, "--objective", "dpo", "--epochs", "3") == 0
    assert len(calls[True]) == 12
    assert calls[False] == calls[True][:4]


def test_main_simpo_skips_the_reference_and_normalizes(harness, tmp_path):
    assert _run(tmp_path, "--objective", "simpo", "--lora", "0") == 0
    report = json.loads(
        (tmp_path / "run" / "report.json").read_text())
    assert report["objective"] == "simpo" and report["beta"] == 10.0
    assert report["ref_model"] is None
    assert (tmp_path / "run" / "model" / "w.bin").exists()
    loads = [c for c in harness if c[0] == "load"]
    assert len(loads) == 1                      # no reference model
    assert not any(c[0] == "peft" for c in harness)


def test_main_shape_weight_and_no_pairs(harness, tmp_path):
    assert _run(tmp_path, "--shape-weight", "1.0") == 0
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    assert t.main(["--model", "fake/base", "--corpus", str(empty),
                   "--out", str(tmp_path / "r2")]) == 1


# ------------------------------------------------------- optimizer selection

def test_make_optimizer_selects_rc_muon_and_steps_on_tokens():
    import rc_muon
    m = TinyLM()
    args = types.SimpleNamespace(optimizer="rc-muon", muon_lr=2e-2, lr=5e-7)
    opt, step = t.make_optimizer(m.named_parameters(), args)
    assert isinstance(opt, rc_muon.RCMuon)
    # TinyLM: emb/head weights are 2D (data-clocked), head.bias 1D (companion)
    matrix_names = {n for n, _ in opt.matrices}
    assert "emb.weight" in matrix_names and "head.weight" in matrix_names
    assert {n for n, _ in opt.companion} == {"head.bias"}
    m.emb.weight.grad = torch.ones_like(m.emb.weight)
    before = m.emb.weight.detach().clone()
    step(128)                       # the token-counted step path
    assert not torch.equal(m.emb.weight.detach(), before)
    assert opt.state[id(m.emb.weight)]["tau"] > 0


def test_make_optimizer_selects_wave_muon_and_ignores_tokens():
    import wave_muon
    m = TinyLM()
    args = types.SimpleNamespace(optimizer="wave-muon", muon_lr=2e-2, lr=5e-7)
    opt, step = t.make_optimizer(m.named_parameters(), args)
    assert isinstance(opt, wave_muon.WaveMuon)
    # TinyLM: emb/head weights are 2D (polar), head.bias 1D (companion)
    assert {n for n, _ in opt.matrices} == {"emb.weight", "head.weight"}
    assert {n for n, _ in opt.companion} == {"head.bias"}
    m.emb.weight.grad = torch.ones_like(m.emb.weight)
    before = m.emb.weight.detach().clone()
    step(128)                       # token count accepted but unused
    assert not torch.equal(m.emb.weight.detach(), before)
    assert "m" in opt.state[id(m.emb.weight)]


def test_make_optimizer_defaults_to_adamw():
    m = TinyLM()
    args = types.SimpleNamespace(optimizer="adamw", lr=1e-3)
    opt, step = t.make_optimizer(m.named_parameters(), args)
    assert isinstance(opt, torch.optim.AdamW)
    m.emb.weight.grad = torch.ones_like(m.emb.weight)
    step(128)                       # tokens ignored on the adamw path
    assert len(opt.param_groups) == 1


def test_main_rc_muon_trains_end_to_end(harness, tmp_path):
    assert _run(tmp_path, "--optimizer", "rc-muon", "--muon-lr", "1e-2") == 0
    report = json.loads(
        (tmp_path / "run" / "report.json").read_text())
    assert math.isfinite(report["history"][0]["loss"])
    assert report["history"][0]["loss"] > 0
    assert (tmp_path / "run" / "adapter" / "w.bin").exists()


def test_main_wave_muon_trains_end_to_end(harness, tmp_path):
    assert _run(tmp_path, "--optimizer", "wave-muon", "--muon-lr", "1e-2") == 0
    report = json.loads(
        (tmp_path / "run" / "report.json").read_text())
    assert math.isfinite(report["history"][0]["loss"])
    assert report["history"][0]["loss"] > 0
    assert (tmp_path / "run" / "adapter" / "w.bin").exists()


def test_main_wave_muon_full_param(harness, tmp_path):
    """--lora 0 keeps every parameter trainable: full-param wave-muon loop."""
    assert _run(tmp_path, "--optimizer", "wave-muon", "--muon-lr", "1e-2",
                "--lora", "0", "--objective", "simpo") == 0
    report = json.loads(
        (tmp_path / "run" / "report.json").read_text())
    assert math.isfinite(report["history"][0]["loss"])
    assert (tmp_path / "run" / "model" / "w.bin").exists()
