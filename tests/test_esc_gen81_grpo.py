"""ESC with the Gen-8.1 trainer and the Gen-8 GRPO loss (WB #330).

``scripts/esc_skip.py`` keeps its parameters outside the model, so the
question these tests answer is whether the rest of the stack takes them as
they are: ``gen81_train.fit`` next to its own LoRA (path-credit groups,
listwise contrast, both optimizers), the Fisher pass, and a GRPO step built
from ``gated_erl.masked_grpo_loss`` with advantages from
``gated_erl.group_relative_advantages`` and ``prob_weighted_grpo``.

The models come from ``tests/test_esc_skip.py``: a glm_loop-shaped decoder
and a real tiny Qwen4.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import esc_skip as es  # noqa: E402
import gated_erl  # noqa: E402
import gen81_train as gt  # noqa: E402
import path_credit as pc  # noqa: E402
import prob_weighted_grpo as pwg  # noqa: E402
from test_esc_skip import LoopedLM, build_qwen4, randomize  # noqa: E402

torch = pytest.importorskip("torch")

LOOP_TARGETS = r"layers\.\d+\.(mix|ffn)$"


# ---- fixtures -------------------------------------------------------------------------------

class StubTokenizer:
    """One id per character, so a prompt is always a token-prefix of the
    full text, which is the property ``encode_rows`` checks."""

    eos_token_id = 31

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        prompt = f"<u>{messages[0]['content']}</u><|asst|>"
        return prompt if add_generation_prompt else prompt + messages[-1]["content"]

    def __call__(self, text, add_special_tokens=True, **_kw):
        return {"input_ids": [ord(c) % 16 for c in text] or [1]}


def task_rows():
    """Two plain rows and one attempt group: a timeout, then the fix."""
    chat = [{"role": "user", "content": "1 2"}]
    return [
        {"text": "3 1 4 1 5 9 2 6"},
        {"id": "a", "group": "g", "parents": [], "outcome": "timeout",
         "messages": chat + [{"role": "assistant", "content": "3 3 3"}]},
        {"id": "b", "group": "g", "parents": ["a"], "outcome": "ok",
         "messages": chat + [{"role": "assistant", "content": "4 4 4"}]},
        {"text": "2 7 1 8 2 8 1 8"},
    ]


def stage(model, targets, *, batch=4):
    """What ``gen81_train._run_stage`` builds, plus an ESC."""
    rows = task_rows()
    examples = gt.encode_rows(StubTokenizer(), rows, 64)
    tables = pc.compile_path_credit([{k: row[k] for k in ("id", "group", "parents", "outcome")}
                                     for row in rows if row.get("group")])
    adapter = gt.attach_lora(model, rank=4, alpha=8.0, target_modules=targets, seed=6)
    esc = es.attach(model)
    train_loss, score = gt.make_loss_fns("cpu")
    windows = gt.plan_windows(examples, batch)
    return adapter, esc, gt.Credit(tables, tau=5.0, contrast=1.0), train_loss, score, windows


def fit(model, adapter, esc, credit, train_loss, score, windows, *, gen8, lr=1e-3, decay=0.01):
    return gt.fit(model, adapter.parameters() + list(esc.parameters()), windows, credit,
                  train_loss, score, lr=lr, warmup=0, schedule="constant", weight_decay=decay,
                  clip=1.0, seed=3, gen8=gen8)


def models():
    return {"glm_loop": (LoopedLM, LOOP_TARGETS), "qwen4": (build_qwen4, gt.DEFAULT_TARGETS)}


# ---- gen81_train.fit ------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["glm_loop", "qwen4"])
@pytest.mark.parametrize("gen8", [True, False])
def test_fit_starts_at_the_base_model_and_moves_lora_and_esc_in_one_step(kind, gen8):
    build, targets = models()[kind]
    model = build()
    ids = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]])
    with torch.no_grad():
        base = model(input_ids=ids).logits
    adapter, esc, credit, train_loss, score, windows = stage(model, targets)
    assert all(p.requires_grad for p in esc.parameters())   # attach_lora froze only the model
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, base)  # LoRA B = 0 and ESC = 0

    lr = 1e-3
    history = fit(model, adapter, esc, credit, train_loss, score, windows[:1], gen8=gen8, lr=lr)
    assert len(history) == 1
    assert math.isfinite(history[0]["loss"]) and math.isfinite(history[0]["grad_norm"])
    # Adam's first step moves every coordinate that has a gradient by at most
    # lr. The norm gain has none yet (it only multiplies alpha), so it stays
    # at exactly zero, weight decay included.
    for moved in (esc.alpha, esc.scale_delta):
        assert moved.ne(0).all() and float(moved.detach().abs().max()) <= lr * 1.001
    assert torch.equal(esc.gain_delta, torch.zeros_like(esc.gain_delta))
    assert any(wrap.b.ne(0).any() for wrap in adapter.wraps.values())
    with torch.no_grad():
        assert not torch.equal(model(input_ids=ids).logits, base)

    fit(model, adapter, esc, credit, train_loss, score, windows[:1], gen8=gen8, lr=lr)
    assert esc.gain_delta.ne(0).any()                       # open shortcuts reach the gain


@pytest.mark.parametrize("gen8", [True, False])
def test_fit_lowers_the_loss_with_esc_alone(gen8):
    """ESC is a handful of scalars, but it must be able to train by itself:
    the LoRA here is attached and frozen out of the optimizer."""
    model = LoopedLM(streams=2)
    adapter, esc, credit, train_loss, score, windows = stage(model, LOOP_TARGETS)
    history = gt.fit(model, list(esc.parameters()), gt.expand_windows(windows, 12, None), credit,
                     train_loss, score, lr=2e-2, warmup=0, schedule="constant",
                     weight_decay=0.0, clip=1.0, seed=3, gen8=gen8)
    first, last = history[0]["loss"], history[-1]["loss"]
    assert last < first
    assert all(wrap.b.eq(0).all() for wrap in adapter.wraps.values())
    assert all(torch.isfinite(p).all() for p in esc.parameters()) and not esc.is_zero()


def test_alpha_gradient_does_not_depend_on_the_lora_or_the_attach_order():
    ids = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]])

    def alpha_grad(order):
        model = LoopedLM(streams=2).double()
        esc = None
        for step in order:
            if step == "esc":
                esc = es.attach(model).double()
            else:
                gt.attach_lora(model, rank=4, alpha=8.0, target_modules=LOOP_TARGETS, seed=6)
        logits = model(input_ids=ids).logits
        loss = torch.nn.functional.cross_entropy(logits[0, :-1], ids[0, 1:])
        return torch.autograd.grad(loss, esc.alpha)[0]

    alone = alpha_grad(["esc"])
    assert alone.ne(0).all()
    assert torch.allclose(alpha_grad(["esc", "lora"]), alone, rtol=0, atol=1e-13)
    assert torch.allclose(alpha_grad(["lora", "esc"]), alone, rtol=0, atol=1e-13)


def test_the_listwise_scoring_pass_sees_the_trained_shortcut():
    """``Credit.prepare_window`` scores each candidate in its own forward.
    Those forwards run through the hooks, so the coefficients belong to the
    model being trained, not to the base model."""
    model = LoopedLM()
    _adapter, esc, credit, _train_loss, score, windows = stage(model, LOOP_TARGETS)
    group = next(w for w in windows if any(ex["group"] for ex in w))

    def coefficients():
        return {item["node_id"]: item["contrast_coeff"]
                for item in credit.prepare_window(model, group, score, "cpu") if item["group"]}

    base = coefficients()
    with esc.disabled():
        assert coefficients() == base                        # zero-init: the same numbers
    randomize(esc, size=0.5)
    trained = coefficients()
    assert trained != base
    with esc.disabled():
        assert coefficients() == base


def test_a_zero_init_esc_leaves_the_fisher_pass_unchanged():
    def fisher(with_esc):
        model = LoopedLM(cycles=1)                           # the pass needs one call per module
        adapter = gt.attach_lora(model, rank=4, alpha=8.0, target_modules=LOOP_TARGETS, seed=6)
        with torch.no_grad():
            for wrap in adapter.wraps.values():              # a trained adapter: B is not zero
                wrap.b.copy_(torch.linspace(-0.2, 0.2, wrap.b.numel()).view_as(wrap.b))
        esc = es.attach(model) if with_esc else None
        train_loss, _score = gt.make_loss_fns("cpu")
        examples = [{**ex, "weight": 1.0, "contrast_coeff": 0.0,
                     "tensors": gt._example_tensors(ex, "cpu")}
                    for ex in gt.encode_rows(StubTokenizer(), task_rows(), 64)]
        values, meta = gt.activation_fisher(model, adapter, examples, train_loss)
        assert meta["measured"] == meta["modules"]
        assert esc is None or esc.is_zero()
        return values

    plain, attached = fisher(False), fisher(True)
    assert plain.keys() == attached.keys()
    for name in plain:
        assert torch.equal(plain[name], attached[name]), name


# ---- Gen-8 masked GRPO ----------------------------------------------------------------------

PROMPT = [5, 2, 7, 1]
ROLLOUTS = ([3, 3, 9, 4], [4, 4, 4, 8], [6, 1, 6, 1], [2, 2, 5, 5])


def grpo_batch():
    """One prompt, four sampled completions of the same length: the batch
    shape ``masked_grpo_loss`` takes, with the prompt masked out of the loss."""
    ids = torch.tensor([PROMPT + list(completion) for completion in ROLLOUTS])
    labels = ids[:, 1:]
    mask = torch.zeros_like(labels)
    mask[:, len(PROMPT) - 1:] = 1
    return ids, labels, mask


def grpo_loss(model, advantages):
    ids, labels, mask = grpo_batch()
    logits = model(input_ids=ids).logits[:, :-1].float()
    return gated_erl.masked_grpo_loss(logits, labels, mask,
                                      advantages=torch.tensor(advantages, dtype=torch.float32))


def completion_log_probs(model):
    ids, labels, mask = grpo_batch()
    with torch.no_grad():
        token = torch.log_softmax(model(input_ids=ids).logits[:, :-1].float(), dim=-1)
        token = token.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return (token * mask).sum(-1)


def gen8_optimizer(esc, lr, decay=0.0):
    return gated_erl.build_optimizer(list(esc.parameters()), gated_erl.Gen8TrainerConfig(
        learning_rate=lr, weight_decay=decay))


@pytest.mark.parametrize("kind", ["glm_loop", "qwen4"])
def test_a_group_with_no_reward_spread_leaves_a_zero_init_esc_at_zero(kind):
    """Every rollout failed: the group-relative advantages are all zero, the
    ESC gradient is exactly zero, and neither the Gen-8 optimizer nor its
    weight decay may move the model off the pretrained function."""
    model = models()[kind][0]()
    ids, _labels, _mask = grpo_batch()
    with torch.no_grad():
        base = model(input_ids=ids).logits
    esc = es.attach(model)
    advantages = gated_erl.group_relative_advantages([0.0, 0.0, 0.0, 0.0])
    assert advantages == (0.0, 0.0, 0.0, 0.0)
    shaped, receipt = pwg.prob_weighted_advantages(
        [{"reward": 0.0, "n_tokens": 4, "mean_log_prob": -0.3}] * 4)
    assert shaped == [0.0] * 4 and receipt["n_boosted"] == 0
    optimizer = gen8_optimizer(esc, lr=1e-2, decay=0.1)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = grpo_loss(model, advantages)
        loss.backward()
        assert all(torch.equal(p.grad, torch.zeros_like(p)) for p in esc.parameters())
        optimizer.step()
    assert esc.is_zero()
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, base)


@pytest.mark.parametrize("kind", ["glm_loop", "qwen4"])
def test_a_grpo_step_on_esc_alone_moves_probability_toward_the_rewarded_rollout(kind):
    model = models()[kind][0]()
    model.requires_grad_(False)
    esc = es.attach(model)
    rewards = [1.0, 0.0, 0.0, 0.0]
    advantages = gated_erl.group_relative_advantages(rewards)
    before_loss = grpo_loss(model, advantages).item()
    before = completion_log_probs(model)

    # The loss is linear in the advantages, so its ESC gradient is the
    # advantage-weighted sum of the per-rollout gradients.
    total = torch.autograd.grad(grpo_loss(model, advantages), esc.alpha)[0]
    parts = [torch.autograd.grad(grpo_loss(model, [float(i == j) for j in range(4)]),
                                 esc.alpha)[0] for i in range(4)]
    assert total.ne(0).any()
    assert torch.allclose(total, sum(a * part for a, part in zip(advantages, parts)), atol=1e-6)

    optimizer = gen8_optimizer(esc, lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    grpo_loss(model, advantages).backward()
    optimizer.step()
    assert grpo_loss(model, advantages).item() < before_loss
    after = completion_log_probs(model)
    margin = lambda scores: scores[0] - scores[1:].mean()  # noqa: E731
    assert margin(after) > margin(before)                    # the winner gained on its siblings


def test_prob_weighted_compression_reaches_esc_when_plain_grpo_has_no_signal():
    """All four rollouts pass, so plain GRPO has zero advantages; the
    self-damped length boost still prefers the short confident one, and that
    preference is a non-zero ESC gradient."""
    model = LoopedLM(streams=2)
    model.requires_grad_(False)
    esc = es.attach(model)
    group = [{"reward": 1.0, "n_tokens": n, "mean_log_prob": -0.05} for n in (40, 90, 120, 120)]
    assert gated_erl.group_relative_advantages([row["reward"] for row in group]) == (0.0,) * 4
    shaped, receipt = pwg.prob_weighted_advantages(group)
    assert receipt["gate"] == 1.0 and receipt["n_boosted"] == 2
    assert shaped[0] > shaped[1] > shaped[2] == shaped[3] == 0.0
    grads = torch.autograd.grad(grpo_loss(model, shaped), [esc.alpha, esc.gain_delta])
    assert grads[0].ne(0).any()
    assert torch.equal(grads[1], torch.zeros_like(grads[1]))  # still behind alpha = 0
