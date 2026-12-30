"""Behavior and numerical parity of online exact-answer RLVR."""

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import online_rlvr as rl  # noqa: E402
import train_qlora


class Tokenizer:
    pad_token = "<pad>"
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


def test_screened_sampler_logs_320_rollouts_without_training_traces(tmp_path, monkeypatch, capsys):
    train = tmp_path / "train.jsonl"
    leaked = "the exact sequence of words seen in the prior training corpus must stay out"
    train.write_text(json.dumps({"id": "seen", "text": leaked}))
    prompts = {"Give the exact answer to six times seven as a number without an explanation.",
               "What number is the answer to the ultimate question of life, the universe and everything?"}
    rows = [{"id": "seen", "prompt": "already trained", "response": "42"},
            {"prompt": "text copy", "response": leaked.upper()},
            {"prompt": "too short", "response": "42"},
            *({"prompt": prompt, "response": "42"} for prompt in sorted(prompts))]
    corpus = tmp_path / "pairs.jsonl"
    corpus.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["train_qlora.py", "--online-rlvr", "--model", "local",
                                      "--corpus", str(corpus), "--rlvr-train", str(train), "--out", str(out),
                                      "--rlvr-steps", "80", "--rlvr-group-size", "4", "--rlvr-turns", "1"])
    tok, model = Tokenizer(), Policy([[4, 0]] * 320)
    monkeypatch.setattr(model, "config", SimpleNamespace(), raising=False)
    for method in ("print_trainable_parameters", "gradient_checkpointing_enable", "enable_input_require_grads"):
        monkeypatch.setattr(model, method, lambda: None, raising=False)
    monkeypatch.setattr(train_qlora, "load_nf4", lambda _: model)
    monkeypatch.setattr(train_qlora, "peft_targets", lambda *_: "unused")
    monkeypatch.setattr(train_qlora, "_save_outputs", lambda *_: 0)
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(
        LoraConfig=lambda **kw: kw, get_peft_model=lambda model, _: model))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: tok), GenerationConfig=SimpleNamespace))

    assert train_qlora.main() == 0
    assert len(model.generated) == len(tok.prompts) == 320
    assert {messages[0]["content"] for messages in tok.prompts} == prompts
    report = json.loads((out / "rlvr_receipt.json").read_text())
    audit = report["trace_audit"]
    assert audit["read"] == 5 and audit["eligible"] == 2 and audit["overlapping"] == 2
    assert audit["unscreened"] == 2  # also includes the id-only match
    assert audit["rollouts"] == 320 and audit["contamination_violations"] == 0
    assert all(all(group["verified"]) for group in report["groups"])
    assert json.dumps(audit) in capsys.readouterr().out


@pytest.mark.parametrize("change, message", [
    ({"id": "seen"}, "rollout group 1: contamination_violations=1"),
    ({"prompt": "too short"}, "rollout group 1: contamination_violations=1"),
    ({"prompt": "too short", "id": "seen"}, "rollout group 1: contamination_violations=1"),
    ({"prompt": None}, "rollout:1: inference trace has no prompt"),
])
def test_bad_draw_after_screening_stops_before_generation(tmp_path, change, message):
    corpus = tmp_path / "pairs.jsonl"
    train = tmp_path / "train.jsonl"
    pair = {"prompt": " ".join(map(str, range(20))), "response": "42"}
    corpus.write_text(json.dumps(pair))
    train.write_text(json.dumps({"id": "seen", "text": " ".join(map(str, range(30, 50)))}))
    pool = rl.TracePool(str(corpus), [str(train)])
    # Simulate a bad row reaching the sampling boundary despite preflight.
    pool.rows[0] = {**pair, **change}
    model = Policy()
    with pytest.raises(ValueError, match=message):
        rl.train_online(model, Tokenizer(), pool, rl.OnlineRLVRConfig(steps=1))
    assert not model.generated and model.training


@pytest.mark.parametrize("extra, message", [({"id": "seen"}, "no clean"), ({"response": " "}, "nonempty")])
def test_no_screened_tasks_refuses_before_model_load(tmp_path, monkeypatch, capsys, extra, message):
    corpus = tmp_path / "pairs.jsonl"
    train = tmp_path / "train.jsonl"
    corpus.write_text(json.dumps({"prompt": " ".join(map(str, range(20))), "response": "42", **extra}))
    train.write_text(json.dumps({"id": "seen", "text": " ".join(map(str, range(30, 50)))}))
    monkeypatch.setattr(sys, "argv", ["train_qlora.py", "--online-rlvr", "--model", "local",
                                      "--corpus", str(corpus), "--rlvr-train", str(train), "--out", str(tmp_path / "run")])
    with pytest.raises(SystemExit) as exc:
        train_qlora.main()
    assert exc.value.code == 2 and message in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_live_multiturn_retries_verify_exact_answer_and_use_latest_policy():
    # Group 1: success on retry vs two failures (including a wrong answer
    # that merely contains the label). Group 2: sample from updated weights.
    model = Policy(([3, 0], [4, 0], [5, 0], [3, 0], [4, 0], [3, 0], [3, 0]))
    tokenizer = Tokenizer()
    task = rl.parse_tasks([{"prompt": "Give the exact result.", "answer": " 42 "}])[0]
    report = rl.train_online(model, tokenizer, [task], rl.OnlineRLVRConfig(
        steps=2, group_size=2, max_turns=2, max_new_tokens=4, max_seq_len=8, lr=.05,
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
    # Sibling first turns replay together; the longer retries hit the
    # context budget and still replay separately.
    assert [tuple(ids.shape) for ids, _ in model.forwards] == [(2, 4), (1, 7), (1, 7), (2, 4), (1, 7)]
    assert all(n == 2 for _, n in model.forwards)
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
                          logits_to_keep=short_logits, replay_config=rl.OnlineRLVRConfig())
    assert [tuple(ids.shape) for ids, _ in model.forwards] == [(3, 4), (1, 7)]
    assert got == pytest.approx(loss.item(), abs=1e-12)
    torch.testing.assert_close(model.logits.grad, ref_grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(model.logits, ref - lr * ref_grad, rtol=1e-12, atol=1e-12)
    assert (model.logits.grad[[1, 6, 7]] == 0).all()  # prompt/retry actions masked


@pytest.mark.parametrize(("seq_budget", "completion_budget"), [(10, 8), (64, 4)])
def test_replay_batch_limits_keep_every_row_and_its_prompt(seq_budget, completion_budget):
    # Equal total width with different prompt lengths cannot share the
    # logits-to-keep slice. The three matching turns split 2 + 1 either
    # because of context positions or because of projected positions.
    a = _turn([1, 2, 3, 4, 0], 3)
    b = _turn([1, 2, 3, 5, 0], 3)
    c = _turn([1, 2, 6, 5, 0], 2)
    d = _turn([1, 2, 7, 3, 0], 3)
    episodes = [rl.Episode((a, c), True), rl.Episode((b, d), False)]
    model = Policy().eval()
    scalar = copy.deepcopy(model)
    config = rl.OnlineRLVRConfig(max_seq_len=seq_budget, max_new_tokens=completion_budget)
    measured = rl.update_group(model, torch.optim.SGD(model.parameters(), lr=.03), episodes,
                               logits_to_keep=True, replay_config=config)
    expected = rl.update_group(scalar, torch.optim.SGD(scalar.parameters(), lr=.03), episodes,
                               logits_to_keep=True)
    assert measured == pytest.approx(expected, abs=1e-12)
    torch.testing.assert_close(model.logits.grad, scalar.logits.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(model.logits, scalar.logits, rtol=1e-12, atol=1e-12)
    assert [n for _, n in model.forwards] == [2, 2, 3]
    assert torch.equal(model.forwards[0][0], torch.cat((a.ids, b.ids)))
    assert torch.equal(model.forwards[1][0], d.ids)
    assert torch.equal(model.forwards[2][0], c.ids)


def test_train_mode_retains_scalar_replay_order():
    a, b = _turn([1, 2, 4, 0], 2), _turn([1, 2, 3, 0], 2)
    model = Policy()
    assert model.training
    rl.update_group(model, torch.optim.SGD(model.parameters(), lr=.03),
                    [rl.Episode((a,), True), rl.Episode((b,), False)],
                    logits_to_keep=True, replay_config=rl.OnlineRLVRConfig())
    assert len(model.forwards) == 2
    assert torch.equal(model.forwards[0][0], a.ids)
    assert torch.equal(model.forwards[1][0], b.ids)


def test_flat_group_skips_replay_and_update():
    model = Policy().eval()
    t = _turn([1, 2, 4, 0], 2)
    before = model.logits.detach().clone()
    opt = torch.optim.AdamW(model.parameters())
    assert rl.update_group(model, opt, [rl.Episode((t,), True)] * 2, logits_to_keep=True,
                           replay_config=rl.OnlineRLVRConfig()) is None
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
