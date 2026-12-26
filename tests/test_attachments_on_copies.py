"""What the toolkit hooks onto a model has to follow the model through ``copy.deepcopy`` and a PEFT wrapper.

An Embedding Skip Connection (WB #330), a Nested-MoE budget (WB #333) and the Gen-8.1 LoRA live in hooks
or in a replaced ``forward``. ``copy.deepcopy`` shares a plain function, closure included, so a copied
model ran on the original's prompt, router and LoRA, with no error. The WSP gates build their edited and
placebo arms by deep copy, and so does anything that keeps a reference policy.
"""
from __future__ import annotations

import copy
import pickle
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import esc_skip as es  # noqa: E402
import gen7_qwen4 as qwen  # noqa: E402
import gen81_train as gt  # noqa: E402
import nested_moe as nm  # noqa: E402
import wsp_edit as wsp  # noqa: E402
from gen7_dryrun import load_config  # noqa: E402
from test_esc_skip import LoopedLM, build_qwen4, ids_for, randomize  # noqa: E402

PRESET = load_config(ROOT / "configs/gen7-selfforge-35b.yaml")["qwen4_lora"]
MODELS = {"glm_loop": lambda: LoopedLM(streams=2), "qwen4": build_qwen4}


def logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits


def prompts(high=40):
    generator = torch.Generator().manual_seed(1)
    return (torch.randint(5, high, (2, 9), generator=generator) for _ in range(2))


# ---- an ESC on a deep copy -----------------------------------------------------------------

@pytest.mark.parametrize("kind", sorted(MODELS))
def test_a_copy_runs_on_its_own_prompt_and_its_own_esc(kind):
    model = MODELS[kind]()
    esc, (first, second) = es.attach(model), prompts()
    randomize(esc)
    want = logits(model, second)

    twin = copy.deepcopy(model)
    logits(model, first)  # the original has moved on to a prompt of the same shape
    assert torch.equal(logits(twin, second), want)
    with torch.no_grad():
        esc.alpha.mul_(3)  # the original trains on
    assert torch.equal(logits(twin, second), want)
    assert not torch.equal(logits(model, second), want)

    theirs = es.attached(twin)
    assert isinstance(theirs, es.EmbeddingSkip) and theirs is not esc and es.attached(model) is esc
    assert not {id(p) for p in theirs.parameters()} & {id(p) for p in esc.parameters()}


def test_removing_the_esc_of_a_copy_leaves_the_original_attached():
    model = LoopedLM()
    ids, base = ids_for(model), logits(model, ids_for(model))
    esc = es.attach(model)
    randomize(esc)
    trained = logits(model, ids)
    twin = copy.deepcopy(model)
    es.attached(twin).remove()
    assert es.attached(twin) is None and torch.equal(logits(twin, ids), base)
    assert es.attached(model) is esc and torch.equal(logits(model, ids), trained)
    es.attach(twin)  # and the copy takes a new one
    esc.remove()
    assert es.attached(twin) is not None and es.attached(model) is None


def test_a_copy_does_not_inherit_a_forward_or_a_block_it_cannot_leave():
    model = LoopedLM()
    ids = ids_for(model)
    esc = es.attach(model)
    randomize(esc)
    want = logits(model, ids)
    store: dict = {}
    with esc.disabled(), esc.probing(store):
        twin = copy.deepcopy(model)
    assert torch.equal(logits(twin, ids), want) and not store
    # No prompt comes along either: a copy that is given embeddings has to refuse them.
    twin = copy.deepcopy(model)
    with pytest.raises(es.Refused, match="before any token embedding"):
        twin(inputs_embeds=model.embed_tokens(ids).detach())
    # A copy taken after a forward that died, with a graph still on the last lookup.
    handle = model.layers[-1].register_forward_pre_hook(lambda *_: (_ for _ in ()).throw(RuntimeError("stop")))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="stop"):
            model(input_ids=ids)
    handle.remove()
    model.embed_tokens(ids)
    assert torch.equal(logits(copy.deepcopy(model), ids), want)


def test_a_pickled_model_keeps_its_esc():
    model = LoopedLM()
    randomize(es.attach(model))
    ids = ids_for(model)
    want = logits(model, ids)
    twin = pickle.loads(pickle.dumps(model))
    assert torch.equal(logits(twin, ids), want) and es.attached(twin) is not None


def test_the_wsp_sweep_scores_its_copy_and_not_the_model_it_came_from():
    """``wsp_edit.gdn_dt_sweep`` edits a deep copy. With a shared ESC, a score that also runs the original
    (a paired comparison) measured the copy on the original's prompt."""
    model = build_qwen4()
    randomize(es.attach(model))
    first, second = prompts()
    want = logits(model, second)
    seen = {}

    def score(work, offset):
        logits(model, first)
        seen[offset] = logits(work, second)
        return {"recall": 1.0, "drift": float((seen[offset] - want).abs().max())}

    wsp.gdn_dt_sweep(model, score, max_offset=0.25, points=3)
    assert torch.equal(seen[0.0], want)
    assert not torch.equal(seen[0.25], want) and not torch.equal(seen[-0.25], want)


# ---- an ESC and the Gen-7 LoRA wrapper -------------------------------------------------------

@pytest.fixture
def wrapped():
    pytest.importorskip("peft")
    model = build_qwen4()
    return model, lambda: qwen.attach(model, PRESET)


def test_the_wrapper_and_the_model_inside_it_have_one_esc(wrapped):
    """``attached`` said None for the wrapper, and ``attach`` with its layer path added a second ESC."""
    model, wrap = wrapped
    inner = "model.language_model.layers"
    esc = es.attach(model)
    randomize(esc)
    ids = next(prompts())
    want = logits(model, ids)
    policy = wrap()
    assert torch.equal(logits(policy, ids), want)  # LoRA B starts at zero
    assert es.attached(policy) is esc
    for path in (None, f"base_model.model.{inner}"):
        with pytest.raises(es.Refused, match="already has an ESC attached"):
            es.attach(policy, layers=path)
    assert torch.equal(logits(policy, ids), want)
    es.attached(policy).remove()

    esc = es.attach(policy, layers=f"base_model.model.{inner}")
    assert es.attached(model) is esc
    with pytest.raises(es.Refused, match="already has an ESC attached"):
        es.attach(model)


def test_the_wrapper_refuses_a_call_without_token_ids(wrapped):
    """The embedding stored for the last prompt has the right shape, so such a call could take it unnoticed."""
    model, wrap = wrapped
    randomize(es.attach(model))
    policy = wrap()
    first, second = prompts()
    want = logits(policy, second)
    logits(policy, first)
    with pytest.raises(es.Refused, match="inputs_embeds"), torch.no_grad():
        policy(inputs_embeds=model.get_input_embeddings().weight[second])
    assert torch.equal(logits(policy, second), want)


def test_an_esc_taken_off_through_the_wrapper_is_gone_and_a_new_one_starts_at_zero(wrapped):
    model, wrap = wrapped
    ids = next(prompts())
    base = logits(model, ids)

    def hooks():
        return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())

    before = hooks()
    esc = es.attach(model)
    randomize(esc)
    policy = wrap()
    assert not torch.equal(logits(policy, ids), base)
    es.attached(policy).remove()
    esc.remove()  # a second time, by the caller that still holds it
    assert es.attached(policy) is None and hooks() == before
    assert torch.equal(logits(policy, ids), base)

    again = es.attach(policy, layers="base_model.model.model.language_model.layers")
    assert again is not esc and again.is_zero()
    assert torch.equal(logits(policy, ids), base)


def test_the_base_model_behind_a_trained_wrapper_needs_both_switched_off(wrapped):
    model, wrap = wrapped
    ids = next(prompts())
    base = logits(model, ids)
    esc = es.attach(model)
    randomize(esc)
    with_esc = logits(model, ids)
    policy = wrap()
    with torch.no_grad():
        for name, p in policy.named_parameters():
            if "lora_B" in name:
                p.fill_(0.01)
    trained = logits(policy, ids)
    with policy.disable_adapter():
        assert torch.equal(logits(policy, ids), with_esc)  # the LoRA only
        with esc.disabled():
            assert torch.equal(logits(policy, ids), base)
    assert not torch.equal(trained, with_esc) and torch.equal(logits(policy, ids), trained)


def test_a_reference_policy_stays_put_while_a_nested_policy_trains(wrapped):
    """Everything at once: LoRA and ESC on a tiny Qwen4, routed within a budget, one step of the
    multi-effort GRPO loss. The reference is a deep copy, and its log-probs are the old ones."""
    model, wrap = wrapped
    esc = es.attach(model)
    randomize(esc, size=0.05)
    policy = wrap()
    pools = [[0, 2, 3]] * len(nm.moe_blocks(policy))
    efforts, group = len(qwen.EFFORTS), PRESET["group_size"]
    generator = torch.Generator().manual_seed(7)
    ids = torch.randint(5, 500, (efforts * group, 8), generator=generator)
    mask = torch.zeros(efforts, group, 7, dtype=torch.bool)
    mask[..., 3:] = True  # four prompt tokens, four generated
    passed = torch.arange(efforts * group).view(efforts, group) % 2 == 0
    tools = torch.ones(efforts, group, dtype=torch.long)

    def log_probs(net):
        got = net(input_ids=ids).logits[:, :-1].float().log_softmax(-1)
        return got.gather(-1, ids[:, 1:, None]).view(efforts, group, 7)

    with nm.restrict_routing(policy, pools):
        reference = copy.deepcopy(policy)
        with torch.no_grad():
            old = log_probs(reference)
            assert torch.equal(log_probs(policy), old)
        lora, lr = [p for p in policy.parameters() if p.requires_grad], 1e-4
        params = lora + list(esc.parameters())
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0)
        loss = qwen.grpo_loss(PRESET, "capability", log_probs(policy), old, mask, passed, tools)
        loss.backward()
        assert esc.alpha.grad.abs().sum() > 0 and any(p.grad.abs().sum() > 0 for p in lora)
        slope = sum(float(p.grad.abs().sum()) for p in params)
        optimizer.step()
        with torch.no_grad():
            new, frozen = log_probs(policy), log_probs(reference)
            after = qwen.grpo_loss(PRESET, "capability", new, old, mask, passed, tools)
    assert torch.equal(frozen, old)
    # Adam's first step is lr in every coordinate, so the loss has to fall by lr times the gradient's sum.
    # A shortcut, a LoRA or a router that is wired to the wrong model would miss that.
    assert (after - loss).item() == pytest.approx(-lr * slope, rel=0.05)
    gain = ((new - old) * mask).sum(-1)
    assert gain[passed].mean() > 0 > gain[~passed].mean()


# ---- a Nested-MoE budget on a deep copy ------------------------------------------------------

def test_a_copy_made_inside_a_budget_routes_by_its_own_router():
    model, (ids, _) = build_qwen4(), prompts()
    full = logits(model, ids)
    pools = [[0, 2, 3]] * len(nm.moe_blocks(model))
    with nm.restrict_routing(model, pools):
        want = logits(model, ids)
        twin = copy.deepcopy(model)
        with torch.no_grad():
            for block in nm.moe_blocks(model):
                block.gate.weight.mul_(-1)
        assert not torch.equal(logits(model, ids), want)
        assert torch.equal(logits(twin, ids), want)
    with torch.no_grad():
        for block in nm.moe_blocks(model):
            block.gate.weight.mul_(-1)
    # Leaving the context frees the original. The copy is a model of that budget for good, and says so.
    assert torch.equal(logits(model, ids), full) and torch.equal(logits(twin, ids), want)
    with pytest.raises(ValueError, match="already restricted"), nm.restrict_routing(twin, pools):
        pass
    twin(input_ids=ids).logits.square().mean().backward()
    assert all(block.gate.weight.grad is not None for block in nm.moe_blocks(twin))
    assert all(p.grad is None for p in model.parameters())


# ---- the Gen-8.1 LoRA on a deep copy ---------------------------------------------------------

def test_a_copy_keeps_the_gen81_lora_it_was_made_with():
    model = LoopedLM()
    ids = ids_for(model)
    adapter = gt.attach_lora(model, rank=4, alpha=8.0, target_modules=r"layers\.\d+\.(mix|ffn)$", seed=6)
    with torch.no_grad():
        for wrap in adapter.wraps.values():
            wrap.b.fill_(0.2)
    want = logits(model, ids)
    twin = copy.deepcopy(model)
    with torch.no_grad():
        for wrap in adapter.wraps.values():
            wrap.b.fill_(0.9)
    calls = {name: wrap.calls for name, wrap in adapter.wraps.items()}
    assert torch.equal(logits(twin, ids), want)
    assert {name: wrap.calls for name, wrap in adapter.wraps.items()} == calls  # the Fisher pass counts these
    assert not torch.equal(logits(model, ids), want)
