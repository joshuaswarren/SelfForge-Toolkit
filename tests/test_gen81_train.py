"""Tests for scripts/gen81_train.py: the Gen-8.1 catalyzed trainer.

The trainer pieces run on a tiny causal model on CPU; the end-to-end tests
drive the real WB #182 tooling (simulate_dir, merge_dirs, catalyst_cache) on
tiny safetensors checkpoints, so the post-step is checked against the same
arithmetic the merge ships with.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import direct_reply as dr  # noqa: E402
import gen81_train as gt  # noqa: E402
import path_credit as pc  # noqa: E402

torch = pytest.importorskip("torch")


# ---- fixtures -------------------------------------------------------------------------------

class TinyLM(torch.nn.Module):
    """A two-layer causal toy: embeddings -> linear -> tanh -> linear."""

    def __init__(self, vocab: int = 32, hidden: int = 16):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, hidden)
        self.fc1 = torch.nn.Linear(hidden, hidden)
        self.fc2 = torch.nn.Linear(hidden, vocab)
        torch.manual_seed(7)
        for m in (self.emb, self.fc1, self.fc2):
            if hasattr(m, "weight") and m.weight is not None:
                torch.nn.init.uniform_(m.weight, -0.5, 0.5)
            if hasattr(m, "bias") and m.bias is not None:
                torch.nn.init.zeros_(m.bias)

    def forward(self, input_ids=None, **_kw):
        h = torch.tanh(self.fc1(self.emb(input_ids)))
        return type("Out", (), {"logits": self.fc2(h)})()


TARGETS = r"fc1$|fc2$"


def rows_plain(n, length=6):
    return [{"text": " ".join(str((i * 7 + j) % 10) for j in range(length))} for i in range(n)]


def make_examples(tokenizer_like, rows, seq_len=64):
    return gt.encode_rows(tokenizer_like, rows, seq_len)


class StubTokenizer:
    """Just enough tokenizer for encode_rows: one id per character, so a
    prompt is always a token-prefix of the full text, exactly the property
    encode_rows checks."""

    eos_token_id = 31

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        user = messages[0]["content"] if messages else ""
        last = messages[-1]["content"] if messages else ""
        prompt = f"<u>{user}</u><|asst|>"
        if add_generation_prompt:
            return prompt
        return prompt + last  # the full text starts with the prompt, by construction

    def __call__(self, text, add_special_tokens=True, **_kw):
        ids = [ord(c) % 16 for c in text]
        return {"input_ids": ids or [1]}


def test_render_direct_reply():
    messages = [{"role": "user", "content": "compute"}]

    class Muse:
        def apply_chat_template(self, turns, *, tokenize, add_generation_prompt, enable_thinking):
            assert turns == messages and add_generation_prompt
            assert not tokenize and not enable_thinking
            return "compute<|eot|><|start|>assistant"

    assert dr.render_direct_reply(Muse(), messages) == "compute<|eot|><|start|>assistant to=user<|message|>"
    assert dr.render_direct_reply(StubTokenizer(), messages) == "<u>compute</u><|asst|>"


def test_direct_reply_prefix_only_prefills_a_bare_muse_header():
    bare = "previous to=user<|message|>text<|eot|><|start|>assistant"
    direct = bare + " to=user<|message|>"
    assert dr.direct_reply_prefix(bare) == direct
    for prompt in (direct, bare + " to=self<|message|>", "<|im_start|>assistant\n", "assistant"):
        assert dr.direct_reply_prefix(prompt) == prompt


@pytest.mark.parametrize("opening,reasoning", [("<think>", ""), ("<think>\n", "\n"), ("<think>", "17*23")])
def test_qwen_masks_only_empty_thinking(opening, reasoning):
    prompt = "<|im_start|>assistant\n" + opening
    completion = reasoning + "</think>391"

    class Qwen(StubTokenizer):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            return prompt if add_generation_prompt else prompt + completion

    tok = Qwen()
    row = {"messages": [{"role": "user", "content": "compute"},
                        {"role": "assistant", "content": "391", "reasoning_content": reasoning}]}
    example, = gt.encode_rows(tok, [row], seq_len=256)
    answer = completion if reasoning.strip() else "391"
    assert example["completion_ids"] == tok(answer)["input_ids"] + [tok.eos_token_id]
    assert example["prompt_ids"] + example["completion_ids"][:-1] == tok(prompt + completion)["input_ids"]
    assert dr.direct_reply_prefix(prompt) == prompt


@pytest.mark.parametrize("recipient", ["user", "self", "commentary", "function"])
def test_muse_recipient_mask_matches_direct_generation(recipient):
    bare = "<|start|>user<|message|>compute<|eot|><|start|>assistant"
    header = f" to={recipient}<|message|>"
    body = "391 to=user"

    class Muse(StubTokenizer):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            return bare if add_generation_prompt else bare + header + messages[-1]["content"]

    tok = Muse()
    row = {"messages": [{"role": "user", "content": "compute"},
                        {"role": "assistant", "content": body}]}
    example, = gt.encode_rows(tok, [row], seq_len=256)
    prompt = dr.direct_reply_prefix(bare) if recipient == "user" else bare
    answer = body if recipient == "user" else header + body
    assert example["prompt_ids"] == tok(prompt)["input_ids"]
    assert example["completion_ids"] == tok(answer)["input_ids"] + [tok.eos_token_id]


def encoded(examples, device="cpu"):
    return [{**ex, "weight": 1.0, "contrast_coeff": 0.0,
             "tensors": gt._example_tensors(ex, device)} for ex in examples]


# ---- windows and planning -------------------------------------------------------------------

def test_plan_windows_keeps_groups_atomic():
    examples = make_examples(StubTokenizer(), rows_plain(5))
    for i, ex in enumerate(examples[:3]):
        ex["group"] = "g"
    windows = gt.plan_windows(examples, batch=4)
    flat = [ex["row"] for w in windows for ex in w]
    assert flat == [ex["row"] for ex in examples]
    assert max(len(w) for w in windows) <= 4
    groups_per_window = [{ex["group"] for ex in w if ex["group"]} for w in windows]
    assert all(len(g) <= 1 for g in groups_per_window)


def test_plan_windows_keeps_first_occurrence_and_original_references():
    groups = ("g", None, "h", "g", None, "h", "g")
    examples = [{"row": i, "group": group, "completion_ids": [i, i + 1]} for i, group in enumerate(groups)]
    windows = gt.plan_windows(examples, batch=4)
    assert [[ex["row"] for ex in window] for window in windows] == [[0, 3, 6, 1], [2, 5, 4]]
    assert all(ex is examples[ex["row"]] for window in windows for ex in window)
    assert [ex["group"] for ex in examples] == list(groups)


def test_plan_windows_refuses_oversized_group():
    examples = make_examples(StubTokenizer(), rows_plain(5))
    for ex in examples:
        ex["group"] = "big"
    with pytest.raises(gt.Refused, match="more than the window"):
        gt.plan_windows(examples, batch=2)


def test_expand_windows_epochs_and_cap():
    windows = [[1], [2], [3], [4]]
    assert [w[0] for w in gt.expand_windows(windows, 2.0, None)] == [1, 2, 3, 4, 1, 2, 3, 4]
    assert [w[0] for w in gt.expand_windows(windows, 1.5, None)] == [1, 2, 3, 4, 1, 2]
    assert [w[0] for w in gt.expand_windows(windows, 2.0, 3)] == [1, 2, 3]
    with pytest.raises(gt.Refused, match="epochs"):
        gt.expand_windows(windows, 0.0, None)
    with pytest.raises(gt.Refused, match="--steps"):
        gt.expand_windows(windows, 1.0, 0)


def test_expand_windows_capped_epochs_preserve_the_exact_prefix():
    windows = [[1], [2], [3], [4]]
    expanded = gt.expand_windows(windows, epochs=50_000.75, cap=6)
    assert expanded == [[1], [2], [3], [4], [1], [2]]
    assert all(window is windows[i % 4] for i, window in enumerate(expanded))
    assert gt.expand_windows(windows, epochs=0.01, cap=6) == [[1]]
    assert gt.expand_windows([], epochs=0.25, cap=1) == []


# ---- encoding -------------------------------------------------------------------------------

def test_encode_chat_supervises_completion_only():
    tok = StubTokenizer()
    row = {"messages": [{"role": "user", "content": "12"},
                        {"role": "assistant", "content": "345"}]}
    ex = gt.encode_rows(tok, [row], 64)[0]
    full_ids = tok(tok.apply_chat_template(row["messages"]))["input_ids"]
    assert ex["prompt_ids"] == full_ids[:len(ex["prompt_ids"])]  # the prompt is a prefix
    assert ex["completion_ids"][:-1] == full_ids[len(ex["prompt_ids"]):]
    assert ex["completion_ids"][-1] == tok.eos_token_id  # EOS appended exactly once
    assert len(ex["prompt_ids"]) + len(ex["completion_ids"]) <= 64


def test_encode_refuses_template_that_loses_prefix():
    class Losing(StubTokenizer):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            if add_generation_prompt:
                return "PREFIX> "
            return "OTHER> "
    with pytest.raises(gt.Refused, match="prefix of the full text"):
        gt.encode_rows(Losing(), [{"messages": [{"role": "user", "content": "x"},
                                                {"role": "assistant", "content": "y"}]}], 64)


def test_encode_truncation_and_group_validation():
    tok = StubTokenizer()
    long = {"text": " ".join(["9"] * 200)}
    ex = gt.encode_rows(tok, [long], 32)[0]
    assert len(ex["prompt_ids"]) + len(ex["completion_ids"]) <= 32
    with pytest.raises(gt.Refused, match="needs its attempt"):
        gt.encode_rows(tok, [{"messages": [{"role": "user", "content": "1"},
                                           {"role": "assistant", "content": "2"}],
                              "group": "g"}], 64)


# ---- fitting --------------------------------------------------------------------------------

def test_fit_converges_on_toy_model():
    torch.manual_seed(3)
    model = TinyLM()
    adapter = gt.attach_lora(model, rank=4, alpha=8.0, target_modules=TARGETS, seed=1)
    examples = encoded(make_examples(StubTokenizer(), rows_plain(8)))
    windows = gt.plan_windows(examples, batch=4)
    train_loss, score = gt.make_loss_fns("cpu")
    history = gt.fit(model, adapter.parameters(), windows * 6,
                     gt.Credit(), train_loss, score,
                     lr=5e-2, warmup=2, schedule="constant", weight_decay=0.0,
                     clip=1.0, seed=5, gen8=False)
    assert history[0]["loss"] > history[-1]["loss"]
    assert history[-1]["loss"] < 0.8 * history[0]["loss"]


def test_micro_accumulation_matches_combined_gradient():
    torch.manual_seed(11)
    model_a, model_b = TinyLM(), TinyLM()
    model_b.load_state_dict(model_a.state_dict())
    adapter_a = gt.attach_lora(model_a, rank=4, alpha=8.0, target_modules=TARGETS, seed=2)
    adapter_b = gt.attach_lora(model_b, rank=4, alpha=8.0, target_modules=TARGETS, seed=2)
    examples = encoded(make_examples(StubTokenizer(), rows_plain(3)))
    train_loss, _ = gt.make_loss_fns("cpu")

    # one window of three examples: grads divided by the window's total tokens
    history_one = gt.fit(model_a, adapter_a.parameters(), [examples], gt.Credit(),
                         train_loss, None, lr=0.0, warmup=0, schedule="constant",
                         weight_decay=0.0, clip=1e18, seed=1, gen8=False)
    assert history_one and math.isfinite(history_one[0]["loss"])
    fit_grads = [p.grad.clone() for p in adapter_a.parameters()]

    # the same window by hand, same normalization
    opt = torch.optim.SGD(adapter_b.parameters(), lr=0.0)
    opt.zero_grad()
    tokens = 0.0
    for ex in examples:
        loss, n = train_loss(model_b, ex)
        loss.backward()
        tokens += n
    for p in adapter_b.parameters():
        if p.grad is not None:
            p.grad.div_(tokens)
    manual = [p.grad.clone() for p in adapter_b.parameters()]
    for got, want in zip(fit_grads, manual):
        assert torch.allclose(got, want, atol=1e-7)


def test_weighted_candidates_match_the_weighted_mean():
    torch.manual_seed(13)
    model = TinyLM()
    adapter = gt.attach_lora(model, rank=4, alpha=8.0, target_modules=TARGETS, seed=4)
    ex0, ex1 = encoded(make_examples(StubTokenizer(), rows_plain(2)))
    train_loss, _ = gt.make_loss_fns("cpu")

    def grads_for(weight):
        opt = torch.optim.SGD(adapter.parameters(), lr=0.0)
        opt.zero_grad()
        item = dict(ex1)
        item["weight"] = weight
        window = [dict(ex0), item]
        tokens = 0.0
        for member in window:
            loss, n = train_loss(model, member)
            loss.backward()
            tokens += n
        for p in adapter.parameters():
            p.grad.div_(tokens)
        return torch.cat([p.grad.flatten().clone() for p in adapter.parameters()])

    heavy, light = grads_for(1.0), grads_for(0.05)
    assert not torch.equal(heavy, light)
    # the exact invariant: per-example grads combined as the weighted mean of
    # their supervised tokens
    solo = []
    for member in (ex0, dict(ex1)):
        opt = torch.optim.SGD(adapter.parameters(), lr=0.0)
        opt.zero_grad()
        loss, _n = train_loss(model, member)
        loss.backward()
        solo.append(torch.cat([p.grad.flatten().clone() for p in adapter.parameters()]))
    n0 = ex0["tensors"]["count"]
    n1 = ex1["tensors"]["count"]
    # fit's normalization: sum(weight_i * grad_i) over sum(weight_i * tokens_i)
    expected = (1.0 * solo[0] + 0.05 * solo[1]) / (1.0 * n0 + 0.05 * n1)
    assert torch.allclose(light, expected, atol=1e-6)
    assert torch.allclose(heavy, (solo[0] + solo[1]) / (n0 + n1), atol=1e-6)


def test_listwise_window_uses_path_credit_coefficients():
    torch.manual_seed(17)
    model = TinyLM()
    adapter = gt.attach_lora(model, rank=4, alpha=8.0, target_modules=TARGETS, seed=6)
    rows = [
        {"id": "a", "group": "g", "parents": [], "outcome": "timeout",
         "messages": [{"role": "user", "content": "1 2"},
                      {"role": "assistant", "content": "3 3 3"}]},
        {"id": "b", "group": "g", "parents": ["a"], "outcome": "ok",
         "messages": [{"role": "user", "content": "1 2"},
                      {"role": "assistant", "content": "4 4 4"}]},
    ]
    tables = pc.compile_path_credit([{k: r[k] for k in ("id", "group", "parents", "outcome")}
                                     for r in rows if r.get("group")])
    train_loss, score = gt.make_loss_fns("cpu")
    credit = gt.Credit(tables, tau=5.0, contrast=1.0)
    examples = gt.encode_rows(StubTokenizer(), rows, 64)
    window = credit.prepare_window(model, examples, score, "cpu")
    weights = {ex["node_id"]: ex["weight"] for ex in window}
    assert weights["a"] == 0.0 and weights["b"] == 1.0  # the failure trains as negative only
    coefficients = {ex["node_id"]: ex["contrast_coeff"] for ex in window}
    # a negative's coefficient is tau * p_a >= 0: lowering its score lowers the
    # loss; the positive's is tau * (p_b - w_b) <= 0: raising its score does.
    assert coefficients["a"] > 0 > coefficients["b"]
    # gradients flow: one step changes the factors
    before = adapter.wraps["fc1"].b.clone()
    history = gt.fit(model, adapter.parameters(), [examples], credit, train_loss, score,
                     lr=1e-1, warmup=0, schedule="constant", weight_decay=0.0,
                     clip=1.0, seed=8, gen8=False)
    assert not torch.equal(before, adapter.wraps["fc1"].b)
    assert math.isfinite(history[0]["loss"])


def test_fit_refuses_nondeterministic_forward():
    class Noisy(TinyLM):
        def forward(self, input_ids=None, **_kw):
            out = super().forward(input_ids=input_ids)
            out.logits = out.logits + torch.rand_like(out.logits)
            return out
    model = Noisy()
    adapter = gt.attach_lora(model, rank=4, alpha=8.0, target_modules=TARGETS, seed=1)
    examples = encoded(make_examples(StubTokenizer(), rows_plain(2)))
    train_loss, score = gt.make_loss_fns("cpu")
    with pytest.raises(gt.Refused, match="two forwards"):
        gt.fit(model, adapter.parameters(), [examples], gt.Credit(), train_loss, score,
               lr=1e-2, warmup=0, schedule="constant", weight_decay=0.0,
               clip=1.0, seed=1, gen8=False)


def test_fit_refuses_empty_and_bad_args():
    model = TinyLM()
    adapter = gt.attach_lora(model, rank=4, alpha=8.0, target_modules=TARGETS, seed=1)
    train_loss, score = gt.make_loss_fns("cpu")
    with pytest.raises(gt.Refused, match="no training windows"):
        gt.fit(model, adapter.parameters(), [], gt.Credit(), train_loss, score,
               lr=1e-2, warmup=0, schedule="constant", weight_decay=0.0,
               clip=1.0, seed=1, gen8=False)
    with pytest.raises(gt.Refused, match="schedule"):
        gt.fit(model, adapter.parameters(), [[[{}]]], gt.Credit(), train_loss, score,
               lr=1e-2, warmup=0, schedule="adamw", weight_decay=0.0,
               clip=1.0, seed=1, gen8=False)


def test_gen8_optimizer_is_default_and_opt_out_matches_adamw():
    model = TinyLM()
    adapter = gt.attach_lora(model, rank=4, alpha=8.0, target_modules=TARGETS, seed=1)
    examples = encoded(make_examples(StubTokenizer(), rows_plain(2)))
    train_loss, score = gt.make_loss_fns("cpu")
    common = dict(warmup=0, schedule="constant", weight_decay=0.01, clip=1.0, seed=1)
    history = gt.fit(model, adapter.parameters(), [examples], gt.Credit(), train_loss, score,
                     lr=1e-3, gen8=True, **common)
    assert history[0]["lr"] == pytest.approx(1e-3)
    # opt-out builds AdamW with the paper's betas
    captured = {}
    real = torch.optim.AdamW

    class Spy(real):
        def __init__(self, params, **kw):
            captured.update(kw)
            super().__init__(params, **kw)
    torch.optim.AdamW = Spy
    try:
        gt.fit(model, adapter.parameters(), [examples], gt.Credit(), train_loss, score,
               lr=1e-3, gen8=False, **common)
    finally:
        torch.optim.AdamW = real
    assert captured["betas"] == (0.9, 0.95)


# ---- the Fisher pass ------------------------------------------------------------------------

def test_activation_fisher_matches_manual_squared_grads():
    torch.manual_seed(19)
    model = TinyLM()
    adapter = gt.attach_lora(model, rank=4, alpha=8.0, target_modules=TARGETS, seed=9)
    train_loss, _score = gt.make_loss_fns("cpu")
    examples = encoded(make_examples(StubTokenizer(), rows_plain(3)))
    fisher, meta = gt.activation_fisher(model, adapter, examples, train_loss)
    assert meta["modules"] == 2 and meta["examples"] == 3
    wrap = adapter.wraps["fc1"]
    manual = torch.zeros_like(fisher["fc1.weight"])
    for ex in examples:
        model.zero_grad()
        loss, _n = train_loss(model, ex)
        loss.backward()
        grad_w = (wrap.b.grad @ wrap.a.grad) * wrap.scale
        manual += grad_w.square()
    assert fisher["fc1.weight"] == pytest.approx(manual / len(examples), abs=1e-6)


def test_fisher_refuses_module_called_twice():
    class Reentrant(TinyLM):
        def forward(self, input_ids=None, **_kw):
            h = self.fc1(self.emb(input_ids))
            h = self.fc1(h)  # the same module twice in one forward
            return type("Out", (), {"logits": self.fc2(torch.tanh(h))})()
    model = Reentrant()
    adapter = gt.attach_lora(model, rank=4, alpha=8.0, target_modules=TARGETS, seed=1)
    train_loss, _score = gt.make_loss_fns("cpu")
    examples = encoded(make_examples(StubTokenizer(), rows_plain(2)))
    with pytest.raises(gt.Refused, match="exactly once"):
        gt.activation_fisher(model, adapter, examples, train_loss)


def test_fisher_needs_examples_and_finite_losses():
    model = TinyLM()
    adapter = gt.attach_lora(model, rank=4, alpha=8.0, target_modules=TARGETS, seed=1)
    train_loss, _score = gt.make_loss_fns("cpu")
    with pytest.raises(gt.Refused, match="at least one example"):
        gt.activation_fisher(model, adapter, [], train_loss)


def test_save_and_read_fisher_file(tmp_path):
    from safetensors.torch import load_file

    torch.manual_seed(23)
    model = TinyLM()
    adapter = gt.attach_lora(model, rank=4, alpha=8.0, target_modules=TARGETS, seed=3)
    train_loss, _score = gt.make_loss_fns("cpu")
    examples = encoded(make_examples(StubTokenizer(), rows_plain(2)))
    fisher, _meta = gt.activation_fisher(model, adapter, examples, train_loss)
    path = gt.save_fisher(fisher, tmp_path / "fisher.safetensors")
    back = load_file(str(path))
    assert set(back) == {"fc1.weight", "fc2.weight"}
    assert back["fc1.weight"].dtype == torch.float32
    assert torch.allclose(back["fc1.weight"], fisher["fc1.weight"])


# ---- adapters round-trip through the WB #182 tooling ----------------------------------------

def _write_checkpoint(path: Path, hidden=16, vocab=32) -> None:
    """A BF16 checkpoint, like the production ones the merge consumes."""
    from safetensors.torch import save_file

    path.mkdir(parents=True)
    model = TinyLM(vocab=vocab, hidden=hidden)
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()},
              str(path / "model.safetensors"), metadata={"format": "pt"})
    (path / "config.json").write_text(json.dumps({"model_type": "tiny"}))


def test_adapter_survives_cache_and_targets(tmp_path):
    """The saved layout must be readable by catalyst_cache's manifest check and
    catalyst_merge's target mapping — the WB #182 tools are the consumers."""
    from catalyst_cache import CatalystCache
    from catalyst_merge import Checkpoint, catalyst_targets
    from adapter_soup_lab import load_adapter_dir

    post = tmp_path / "post"
    _write_checkpoint(post)
    model = TinyLM()
    adapter = gt.attach_lora(model, rank=4, alpha=8.0, target_modules=TARGETS, seed=5)
    train_loss, _score = gt.make_loss_fns("cpu")
    examples = encoded(make_examples(StubTokenizer(), rows_plain(2)))
    gt.fit(model, adapter.parameters(), [examples] * 2, gt.Credit(), train_loss, None,
           lr=1e-1, warmup=0, schedule="constant", weight_decay=0.0, clip=1.0,
           seed=1, gen8=False)
    saved = adapter.save(tmp_path / "adapter")
    weights, config = load_adapter_dir(saved)
    assert len(weights) == 4  # two modules, A and B each
    targets = catalyst_targets(Checkpoint(post), weights, config)
    assert set(targets) == {"fc1.weight", "fc2.weight"}
    recipe = {"stage": "catalyst", "corpus_sha256": "abc", "rank": 4}
    cache = CatalystCache(tmp_path / "cache")
    entry = cache.get_or_build(post, recipe, lambda work: adapter.save(work))
    assert entry.is_dir() and (entry / "catalyst.json").is_file()
    assert cache.find(post, recipe) == entry


def test_simulate_merge_roundtrip_on_toy_checkpoint(tmp_path):
    """The full post-step chain on toy weights: catalyst adapter -> theta_sim ->
    update adapter -> theta_sim_ft -> masked merge. The merged tensor must
    equal post + lambda * mask * delta computed in FP32 by hand."""
    from safetensors.torch import load_file, save_file
    from catalyst_merge import merge_dirs, simulate_dir

    post = tmp_path / "post"
    _write_checkpoint(post)
    model = TinyLM()

    def train_adapter(seed, steps=2):
        adapter = gt.attach_lora(model, rank=4, alpha=8.0, target_modules=TARGETS, seed=seed)
        train_loss, _score = gt.make_loss_fns("cpu")
        examples = encoded(make_examples(StubTokenizer(), rows_plain(2)))
        gt.fit(model, adapter.parameters(), [examples] * steps, gt.Credit(),
               train_loss, None, lr=3e-1, warmup=0, schedule="constant",
               weight_decay=0.0, clip=1.0, seed=seed, gen8=False)
        return adapter

    catalyst = train_adapter(seed=21).save(tmp_path / "catalyst")
    sim = tmp_path / "sim"
    simulate_dir(post, catalyst, sim)

    update = train_adapter(seed=22, steps=3).save(tmp_path / "update")
    sim_ft = tmp_path / "sim-ft"
    simulate_dir(sim, update, sim_ft)

    # a Fisher file that writes everything on fc1 and nothing on fc2
    fisher = tmp_path / "fisher.safetensors"
    save_file({"fc1.weight": torch.ones(16, 16), "fc2.weight": torch.zeros(32, 16)},
              str(fisher), metadata={"format": "pt"})

    merged = tmp_path / "merged"
    receipts = merge_dirs(post, sim, sim_ft, fisher, merged, rho=0.5,
                          fisher_on="retained", lambdas=[1.0])
    assert receipts["lambda-1"]["written"] > 0

    post_w = load_file(str(post / "model.safetensors"))
    sim_w = load_file(str(sim / "model.safetensors"))
    sim_ft_w = load_file(str(sim_ft / "model.safetensors"))
    merged_w = load_file(str(merged / "lambda-1" / "model.safetensors"))
    assert merged_w["fc1.weight"].dtype == torch.bfloat16
    # fc2 has zero Fisher: unwritten entries keep their exact bits
    assert torch.equal(merged_w["fc2.weight"], post_w["fc2.weight"])
    # fc1 is written where the mask says, FP32 arithmetic, BF16 export
    from catalyst_merge import fisher_mask

    delta = sim_ft_w["fc1.weight"].float() - sim_w["fc1.weight"].float()
    assert delta.abs().sum() > 0
    mask = fisher_mask(torch.ones(16, 16), 0.5, "retained")
    expected = torch.where(mask, post_w["fc1.weight"].float() + delta,
                           post_w["fc1.weight"].float()).to(torch.bfloat16)
    assert torch.equal(merged_w["fc1.weight"], expected)
    assert receipts["lambda-1"]["written"] == int(mask.sum())


# ---- CLI ------------------------------------------------------------------------------------

def test_cli_refuses_missing_fisher_source(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps({"text": "1 2 3"}) + "\n")
    with pytest.raises(SystemExit):
        gt.main(["task", "--post", str(tmp_path), "--corpus", str(corpus),
                 "--catalyst-adapter", str(tmp_path), "--out", str(tmp_path / "out")])


def test_cli_returns_44_on_bad_corpus(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("{not json}\n")
    rc = gt.main(["catalyst", "--post", str(tmp_path), "--corpus", str(corpus),
                  "--cache", str(tmp_path / "cache")])
    assert rc == gt.REFUSE


def test_catalyst_recipe_distinguishes_training_overrides(tmp_path, monkeypatch):
    from catalyst_cache import cache_key

    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"text":"1 2 3"}\n')
    (tmp_path / "weights.safetensors").write_bytes(b"test identity only")
    keys = []

    class CaptureCache:
        def __init__(self, root):
            self.root = root

        def get_or_build(self, post, recipe, build):
            keys.append(cache_key(post, recipe))
            return self.root / keys[-1]

    monkeypatch.setattr(gt, "CatalystCache", CaptureCache)
    monkeypatch.setattr(gt, "load_model", lambda *_a, **_kw: pytest.fail("no model work expected"))
    command = ["catalyst", "--post", str(tmp_path), "--corpus", str(corpus),
               "--cache", str(tmp_path / "cache"), "--device", "cpu"]
    assert gt.main(command) == gt.main(command + ["--epochs", "1.0"]) == 0
    assert keys[0] == keys[1]
    for flags in (["--epochs", "2"], ["--steps", "1"], ["--tau", "5"], ["--contrast", "0"]):
        assert gt.main(command + flags) == 0
    assert len(set(keys)) == 5


@pytest.mark.parametrize(("flags", "why"), [
    (["--rho", "0"], "rho"), (["--rho", "1.01"], "rho"), (["--rho", "nan"], "rho"),
    (["--lambdas", "0.5", "0.5"], "lambdas"), (["--lambdas", "1.5"], "lambdas"),
    (["--fisher-file", "missing.safetensors"], "no such Fisher file"),
])
def test_bad_post_step_arguments_are_refused_before_any_model_work(tmp_path, monkeypatch, capsys, flags, why):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps({"text": "1 2 3"}) + "\n")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    monkeypatch.setattr(gt, "simulate_dir", lambda *_: pytest.fail("model work started"))
    source = [] if "--fisher-file" in flags else ["--retained", str(corpus)]
    rc = gt.main(["task", "--post", str(tmp_path), "--corpus", str(corpus),
                  "--catalyst-adapter", str(adapter), *source, *flags, "--out", str(tmp_path / "out")])
    assert rc == gt.REFUSE
    assert why in json.loads(capsys.readouterr().out)["refused"]


def test_rho_of_one_is_allowed(tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps({"text": "1 2 3"}) + "\n")
    (tmp_path / "adapter").mkdir()

    def started(*_):
        raise gt.Refused("model work started")

    monkeypatch.setattr(gt, "simulate_dir", started)
    assert gt.main(["task", "--post", str(tmp_path), "--corpus", str(corpus), "--retained", str(corpus),
                    "--catalyst-adapter", str(tmp_path / "adapter"), "--rho", "1",
                    "--out", str(tmp_path / "out")]) == gt.REFUSE
    assert "model work started" in capsys.readouterr().out


# ---- end to end on the real stack -----------------------------------------------------------

CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def _write_tokenizer(path: Path, vocab_size: int = 64) -> None:
    """A real fast tokenizer, built locally: no downloads, no network."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {f"tok{i}": i for i in range(vocab_size - 1)}
    vocab["<eos>"] = vocab_size - 1
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="tok0"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    path.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<eos>",
        "chat_template": CHAT_TEMPLATE,
    }))


def test_end_to_end_tiny_transformers(tmp_path):
    """catalyst -> simulate -> task (grouped rows, listwise contrast) ->
    Fisher pass -> masked merge, on a real two-layer model. The catalyst
    stage must converge (loss falls), the merged sweep must land, and the
    report must name the gate."""
    transformers = pytest.importorskip("transformers")

    post = tmp_path / "post"
    config = transformers.LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        bos_token_id=63, eos_token_id=63, pad_token_id=63)
    model = transformers.AutoModelForCausalLM.from_config(config)
    model.save_pretrained(str(post))
    _write_tokenizer(post)
    llama_targets = r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"

    corpus = tmp_path / "pretrain.jsonl"
    corpus.write_text("\n".join(json.dumps({"text": "tok1 tok2 tok3 tok4 tok5"})
                                for _ in range(6)) + "\n")
    cache = tmp_path / "cache"
    rc = gt.main(["catalyst", "--post", str(post), "--corpus", str(corpus),
                  "--cache", str(cache),
                  "--device", "cpu", "--dtype", "float32", "--rank", "4",
                  "--alpha", "8", "--batch", "2", "--steps", "4", "--seq-len", "64",
                  "--target-modules", llama_targets, "--no-grad-checkpoint"])
    assert rc == 0
    entry = next(path for path in cache.iterdir() if path.is_dir())
    receipt = json.loads((entry / "train_receipt.json").read_text())
    losses = [h["loss"] for h in receipt["history_tail"]]
    assert losses[-1] < losses[0]  # the catalyst stage converged, on CPU, in seconds

    task = tmp_path / "task.jsonl"
    rows = [
        {"id": "a", "group": "t1", "parents": [], "outcome": "timeout",
         "messages": [{"role": "user", "content": "tok1 tok2"},
                      {"role": "assistant", "content": "tok3"}]},
        {"id": "b", "group": "t1", "parents": ["a"], "outcome": "ok",
         "messages": [{"role": "user", "content": "tok1 tok2"},
                      {"role": "assistant", "content": "tok4 tok5"}]},
        {"messages": [{"role": "user", "content": "tok2 tok3"},
                      {"role": "assistant", "content": "tok5"}]},
    ]
    task.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = tmp_path / "run"
    rc = gt.main(["task", "--post", str(post), "--catalyst-adapter", str(entry),
                  "--corpus", str(task), "--retained", str(corpus), "--out", str(out),
                  "--device", "cpu", "--dtype", "float32", "--rank", "4",
                  "--alpha", "8", "--batch", "3", "--steps", "3", "--seq-len", "64",
                  "--rho", "0.5", "--lambdas", "0.5", "1.0",
                  "--target-modules", llama_targets, "--no-grad-checkpoint"])
    assert rc == 0
    for name in ("sim", "sim-ft", "fisher.safetensors", "report.json",
                 "merged/lambda-0.5", "merged/lambda-1"):
        assert (out / name).exists(), name
    report = json.loads((out / "report.json").read_text())
    assert report["schema"] == gt.SCHEMA
    assert report["fisher_meta"]["examples"] == 6
    assert "lambda-0.5" in report["merged"]
    assert "four_axis_retention_gate" in report["gate"]
