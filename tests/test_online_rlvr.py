"""Behavior and numerical parity of online exact-answer RLVR."""

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import online_rlvr as rl  # noqa: E402


class Tokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def __init__(self):
        self.prompts = []

    def apply_chat_template(self, messages, **kwargs):
        self.prompts.append(copy.deepcopy(messages))
        assert kwargs == {"tokenize": True, "add_generation_prompt": True,
                          "return_dict": True, "return_tensors": "pt"}
        return {"input_ids": torch.tensor([[1, 2] + [6, 7, 2] * (len(messages) // 2)])}

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens
        return " ".join({3: "not it", 4: "42", 5: "answer 42"}[i] for i in ids if i != 0)


class Policy(nn.Module):
    def __init__(self, samples=()):
        super().__init__()
        self.embed = nn.Embedding(8, 2)
        self.embed.requires_grad_(False)
        self.logits = nn.Parameter(torch.linspace(-1, 1, 64, dtype=torch.float64).reshape(8, 8))
        self.generation_config = SimpleNamespace(eos_token_id=[0], bos_token_id=1, top_k=9, temperature=0.2)
        self.samples = iter(samples)
        self.generated = []
        self.forwards = []

    def get_input_embeddings(self):
        return self.embed

    def generate(self, *, input_ids, attention_mask, generation_config):
        assert not self.training and not torch.is_grad_enabled()
        assert torch.equal(attention_mask, torch.ones_like(input_ids))
        assert generation_config.do_sample and generation_config.top_k == 0
        assert generation_config.eos_token_id == [0] and generation_config.temperature == 1.0
        self.generated.append((input_ids.clone(), self.logits.detach().clone()))
        return torch.cat((input_ids, torch.tensor([next(self.samples)[:generation_config.max_new_tokens]])), dim=1)

    def forward(self, *, input_ids, attention_mask, use_cache, logits_to_keep=None):
        assert not use_cache
        assert torch.equal(attention_mask, torch.ones_like(input_ids))
        idx = input_ids if logits_to_keep is None else input_ids[:, logits_to_keep]
        self.forwards.append((input_ids.clone(), idx.shape[-1]))
        return SimpleNamespace(logits=self.logits[idx])


def _turn(ids, n):
    return rl.Turn(torch.tensor([ids]), n)


def test_live_multiturn_retries_verify_exact_answer_and_use_latest_policy():
    # Group 1: success on retry vs two failures (including a wrong answer
    # that merely contains the label). Group 2: sample from updated weights.
    model = Policy(([3, 0], [4, 0], [5, 0], [3, 0], [4, 0], [3, 0], [3, 0]))
    tokenizer = Tokenizer()
    task = rl.parse_tasks([{"prompt": "Give the exact result.", "answer": " 42 "}])[0]
    report = rl.train_online(model, tokenizer, [task], rl.OnlineRLVRConfig(
        steps=2, group_size=2, max_turns=2, max_new_tokens=2, max_seq_len=8, lr=.05,
    ))
    first, second = report["groups"]
    assert first["verified"] == [True, False] and first["turns"] == [2, 2]
    assert second["verified"] == [True, False] and second["turns"] == [1, 2]
    assert report["optimizer_steps"] == 2
    assert first["sampled_tokens"] == 8 and second["sampled_tokens"] == 6
    assert tokenizer.prompts[1] == [{"role": "user", "content": "Give the exact result."},
                                    {"role": "assistant", "content": "not it"},
                                    {"role": "user", "content": rl.RETRY_FEEDBACK}]
    assert tokenizer.prompts[2] == tokenizer.prompts[0]  # fresh sibling, not a replay
    weights = [w for _, w in model.generated]
    assert all(torch.equal(w, weights[0]) for w in weights[:4])
    assert not torch.equal(weights[0], weights[4])
    assert all(torch.equal(w, weights[4]) for w in weights[4:])
    assert all(n == 2 for _, n in model.forwards) and len(model.forwards) == 7
    assert model.training  # restore the caller's mode


@pytest.mark.parametrize("short_logits", [False, True])
def test_update_matches_full_softmax_reference_on_exact_sampled_tokens(short_logits):
    model = Policy().eval()
    episodes = [rl.Episode((_turn([1, 2, 3, 0], 2), _turn([1, 2, 6, 7, 2, 4, 0], 5)), True),
                rl.Episode((_turn([1, 2, 3, 0], 2),), False),
                rl.Episode((_turn([1, 2, 5, 0], 2),), False)]
    ref = model.logits.detach().clone().requires_grad_()
    ref_logps = ref.log_softmax(dim=-1)
    # First turns of the first two episodes match; only the sampled
    # completion tokens of the retry are stacked on the positive advantage.
    miss = ref_logps[2, 3] + ref_logps[3, 0]
    hit = miss + ref_logps[2, 4] + ref_logps[4, 0]
    other = ref_logps[2, 5] + ref_logps[5, 0]
    loss = (-2 * hit + miss + other) / (3 * 2**0.5)
    ref_grad, = torch.autograd.grad(loss, ref)
    lr = 0.03
    got = rl.update_group(model, torch.optim.SGD(model.parameters(), lr=lr), episodes,
                          logits_to_keep=short_logits)
    assert got == pytest.approx(loss.item(), abs=1e-12)
    torch.testing.assert_close(model.logits.grad, ref_grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(model.logits, ref - lr * ref_grad, rtol=1e-12, atol=1e-12)
    assert (model.logits.grad[[1, 6, 7]] == 0).all()  # prompt/retry actions masked


def test_flat_group_skips_replay_and_update():
    model = Policy().eval()
    t = _turn([1, 2, 4, 0], 2)
    before = model.logits.detach().clone()
    opt = torch.optim.AdamW(model.parameters())
    assert rl.update_group(model, opt, [rl.Episode((t,), True)] * 2, logits_to_keep=True) is None
    assert not model.forwards and not opt.state and torch.equal(before, model.logits)


def test_context_budget_stops_before_rendered_retry_can_overrun():
    model = Policy(([3, 0],)).eval()
    tok = Tokenizer()
    cfg = rl.OnlineRLVRConfig(max_seq_len=5, max_new_tokens=16)
    episode = rl.rollout(model, tok, rl.Task("Give the result.", "42"), cfg,
                         rl._sampling_config(model, tok), torch.device("cpu"))
    assert not episode.verified and len(episode.turns) == 1 and len(model.generated) == 1
    assert episode.turns[0].tokens == 2
    assert len(tok.prompts) == 2  # initial tokens fit, retry leaves no generation room


def test_transformers_rollout_does_not_inherit_checkpoint_sampling_constraints(monkeypatch):
    from transformers import LlamaConfig, LlamaForCausalLM

    model = LlamaForCausalLM(LlamaConfig(vocab_size=8, hidden_size=8, intermediate_size=16,
                                        num_hidden_layers=1, num_attention_heads=2,
                                        num_key_value_heads=2, pad_token_id=0,
                                        bos_token_id=1, eos_token_id=0))
    original = model.generation_config
    original.forced_eos_token_id = 0
    original.bad_words_ids = [[4]]
    prepare = model._prepare_generation_config

    def inspect_generation(*args, **kwargs):
        chosen, inputs = prepare(*args, **kwargs)
        assert chosen.forced_eos_token_id is None and chosen.bad_words_ids is None
        return chosen, inputs

    monkeypatch.setattr(model, "_prepare_generation_config", inspect_generation)
    tok = Tokenizer()
    monkeypatch.setattr(tok, "decode", lambda *args, **kwargs: "not it")
    report = rl.train_online(model, tok, [rl.Task("Give the result.", "42")], rl.OnlineRLVRConfig(
        steps=1, group_size=2, max_turns=1, max_new_tokens=1, max_seq_len=4,
    ))
    assert report["groups"][0]["sampled_tokens"] == 2
    assert report["optimizer_steps"] == 0  # all-miss is not counted as learning
    assert model.generation_config is original
