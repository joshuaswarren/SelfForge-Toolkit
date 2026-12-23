"""Tests for scripts/esc_skip.py: zero-init Embedding Skip Connections (WB #330).

Two models carry the tests. ``LoopedLM`` is a small decoder written here in
GLM-5.4's ``glm_loop`` shape (prelude, a loop region that runs once per cycle
with the same weights, coda), with any number of residual streams; its
forward is simple enough that ``reference_logits`` can restate the paper's
equations independently of the hooks. The other is a real tiny Qwen4
(``Qwen4MoeConfig``: four gated residual streams, linear- and
indexed-attention layers), built from its config with no pretrained weights.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import esc_skip as es  # noqa: E402

torch = pytest.importorskip("torch")

# GLM-5.4's published loop regions (zai-org/GLM-5.4 config.json, text_config).
GLM_5_4 = {"model_type": "glm_loop_text", "hidden_size": 6144, "num_hidden_layers": 78,
           "loop_prelude_layers": 26, "loop_layers": 28, "loop_coda_layers": 24,
           "loop_cycles": 2}


# ---- fixtures -------------------------------------------------------------------------------

class Config:
    def __init__(self, **values):
        self.__dict__.update(values)

    def to_dict(self):
        return dict(self.__dict__)


def _rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


class Block(torch.nn.Module):
    """A causal layer: a running mean over earlier positions stands in for
    attention, then a feed-forward; both write to the residual stream."""

    def __init__(self, width: int):
        super().__init__()
        self.mix = torch.nn.Linear(width, width)
        self.ffn = torch.nn.Linear(width, width)

    def forward(self, hidden_states):
        steps = torch.arange(1, hidden_states.shape[1] + 1, device=hidden_states.device,
                             dtype=hidden_states.dtype).view(1, -1, 1)
        h = hidden_states + torch.tanh(self.mix(_rms(hidden_states.cumsum(1) / steps)))
        return h + torch.tanh(self.ffn(_rms(h)))


class LoopedLM(torch.nn.Module):
    """A glm_loop-shaped decoder: ``prelude`` layers, ``loop`` layers run
    ``cycles`` times with the same weights, ``coda`` layers. ``streams``
    residual streams sit side by side in the last dimension, as in Qwen4."""

    def __init__(self, *, vocab=40, hidden=12, streams=1, prelude=2, loop=2, coda=1, cycles=2,
                 seed=3, keyword_call=False):
        super().__init__()
        torch.manual_seed(seed)
        self.config = Config(model_type="glm_loop", vocab_size=vocab, hidden_size=hidden,
                             hc_count=streams, num_hidden_layers=prelude + loop + coda,
                             loop_prelude_layers=prelude, loop_layers=loop,
                             loop_coda_layers=coda, loop_cycles=cycles)
        self.embed_tokens = torch.nn.Embedding(vocab, hidden)
        self.layers = torch.nn.ModuleList(
            Block(streams * hidden) for _ in range(prelude + loop + coda))
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)
        self.keyword_call = keyword_call

    def get_input_embeddings(self):
        return self.embed_tokens

    def schedule(self) -> list[int]:
        c = self.config
        start = c.loop_prelude_layers
        looped = list(range(start, start + c.loop_layers)) * c.loop_cycles
        return list(range(start)) + looped + list(range(start + c.loop_layers,
                                                        c.num_hidden_layers))

    def readout(self, h):
        c = self.config
        return self.lm_head(h.unflatten(-1, (c.hc_count, c.hidden_size)).mean(-2))

    def forward(self, input_ids=None, inputs_embeds=None, **_kw):
        h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        h = h.repeat(1, 1, self.config.hc_count)
        for index in self.schedule():
            layer = self.layers[index]
            h = layer(hidden_states=h) if self.keyword_call else layer(h)
        return SimpleNamespace(logits=self.readout(h))


def reference_logits(model: LoopedLM, ids, alpha, gain_delta, scale_delta, eps=es.EPS):
    """The paper's equations written out, with no hooks involved:
    ``h_i(0) = (1 + scale_i) u``, then before every run of layer ``l >= 1``
    ``h_i <- h_i + alpha[l-1, i] * (1 + gain) * RMSNorm(stopgrad(u))``."""
    streams = model.config.hc_count
    u = model.embed_tokens(ids)
    frozen = u.detach()
    e = frozen * torch.rsqrt(frozen.square().mean(-1, keepdim=True) + eps) * (1 + gain_delta)
    h = torch.cat([u * (1 + scale_delta[i]) for i in range(streams)], dim=-1)
    for index in model.schedule():
        if index > 0:
            h = h + torch.cat([alpha[index - 1, i] * e for i in range(streams)], dim=-1)
        h = model.layers[index].forward(h)  # .forward: no hook runs
    return model.readout(h)


def ids_for(model, batch=2, length=7, seed=11):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, model.config.vocab_size, (batch, length), generator=generator)


def randomize(esc, seed=5, size=0.3):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in esc.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator,
                                        dtype=torch.float64).to(parameter.dtype) * size)


def nll(logits, ids):
    wide = logits.to(torch.promote_types(logits.dtype, torch.float32))  # bf16 -> FP32, FP64 stays
    return torch.nn.functional.cross_entropy(
        wide[:, :-1].reshape(-1, wide.shape[-1]), ids[:, 1:].reshape(-1))


def loss_fn(model, example):
    ids = example["ids"]
    return nll(model(input_ids=ids).logits, ids), ids[:, 1:].numel()


def build_qwen4():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen4MoeConfig"):
        pytest.skip("this transformers has no Qwen4")
    text = transformers.Qwen4MoeTextConfig(
        hidden_size=128, intermediate_size=256, moe_intermediate_size=64,
        shared_expert_intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, num_experts=4, num_experts_per_tok=2,
        vocab_size=512, max_position_embeddings=256, linear_num_key_heads=2,
        linear_num_value_heads=2, linear_key_head_dim=32, linear_value_head_dim=32,
    )
    vision = transformers.Qwen4MoeVisionConfig(depth=1, hidden_size=64, out_hidden_size=128)
    torch.manual_seed(0)
    return transformers.AutoModelForImageTextToText.from_config(
        transformers.Qwen4MoeConfig(text_config=text, vision_config=vision)).eval()


@pytest.fixture(scope="module")
def qwen4_shared():
    return build_qwen4()


@pytest.fixture
def qwen4(qwen4_shared):
    """The shared tiny Qwen4, handed back with no hooks and in eval mode."""
    yield qwen4_shared
    attached = es._ATTACHED.get(qwen4_shared)
    if attached is not None:
        attached.remove()
    qwen4_shared.eval()


# ---- the plan -------------------------------------------------------------------------------

def test_plan_for_glm_5_4_counts_modules_not_unrolled_steps():
    summary = es.plan_from_config({"model_type": "glm_loop", "text_config": GLM_5_4}).summary()
    assert summary["modules"] == 78 and summary["steps"] == 26 + 2 * 28 + 24 == 106
    assert summary["looped_modules"] == 28
    assert summary["shortcut_scalars"] == 77      # one per module after the first
    assert summary["shortcut_additions_per_token"] == 105  # every run of a layer but the first
    assert summary["parameters"] == 77 + 1 + 6144


def test_plan_for_qwen4_has_one_scalar_per_layer_and_stream():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen4MoeTextConfig"):
        pytest.skip("this transformers has no Qwen4")
    text = transformers.Qwen4MoeTextConfig().to_dict()  # the library's default trunk
    summary = es.plan_from_config({"text_config": text}).summary()
    layers, streams = text["num_hidden_layers"], text["hc_count"]
    assert streams > 1 and summary["streams"] == streams
    assert summary["shortcut_scalars"] == (layers - 1) * streams
    assert summary["embedding_scale_scalars"] == streams
    assert summary["steps"] == layers and summary["looped_modules"] == 0
    assert summary["parameters"] == layers * streams + text["hidden_size"]


def test_plan_reads_dory_loop_keys_and_flat_configs():
    plan = es.plan_from_config({"hidden_size": 8, "num_hidden_layers": 6, "n_input_layers": 1,
                                "n_recurrent_layers": 3, "n_output_layers": 2,
                                "n_recurrent_loops": 4})
    assert plan.invocations == (1, 4, 4, 4, 1, 1) and plan.streams == 1


@pytest.mark.parametrize("change,needle", [
    ({"loop_cycles": None}, "but not"),                 # half a loop config
    ({"loop_coda_layers": 23}, "do not add up"),
    ({"loop_cycles": 0}, "loop_cycles"),
    ({"loop_cycles": True}, "loop_cycles"),             # a bool is not a count
    ({"loop_layers": 2.0}, "loop_layers"),
    ({"num_hidden_layers": 1, "loop_prelude_layers": None, "loop_layers": None,
      "loop_coda_layers": None, "loop_cycles": None}, "num_hidden_layers"),
    ({"hidden_size": None}, "hidden_size"),
    ({"hc_count": 0}, "hc_count"),
])
def test_plan_refuses_configs_it_cannot_read(change, needle):
    with pytest.raises(es.Refused, match=needle):
        es.plan_from_config({**GLM_5_4, **change})


def test_plan_refuses_an_embedding_scale_inside_the_loop():
    config = {"hidden_size": 8, "num_hidden_layers": 3, "loop_prelude_layers": 0,
              "loop_layers": 2, "loop_coda_layers": 1, "loop_cycles": 3}
    with pytest.raises(es.Refused, match="first layer is inside the loop"):
        es.plan_from_config(config)
    plan = es.plan_from_config(config, embedding_scale=False)
    assert plan.summary()["embedding_scale_scalars"] == 0
    assert plan.summary()["shortcut_additions_per_token"] == 3 + 1


# ---- zero-init is the base model ------------------------------------------------------------

@pytest.mark.parametrize("streams", [1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("keyword_call", [False, True])
def test_zero_init_is_the_base_model_on_a_looped_decoder(streams, dtype, keyword_call):
    model = LoopedLM(streams=streams, keyword_call=keyword_call).to(dtype)
    ids = ids_for(model)
    with torch.no_grad():
        base = model(input_ids=ids).logits
    keys = list(model.state_dict())
    esc = es.attach(model)
    assert esc.is_zero() and all(not p.any() for p in esc.parameters())
    assert sum(p.numel() for p in esc.parameters()) == esc.plan.summary()["parameters"]
    assert list(model.state_dict()) == keys            # nothing was added to the model
    with torch.no_grad():
        frozen = model(input_ids=ids).logits
    tracked = model(input_ids=ids).logits              # the gradient path must agree too
    assert torch.equal(frozen, base) and torch.equal(tracked.detach(), base)
    assert tracked.dtype == dtype
    with torch.no_grad(), esc.disabled():
        assert torch.equal(model(input_ids=ids).logits, base)
    esc.remove()
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, base)
    assert model not in es._ATTACHED


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_zero_init_is_the_base_model_on_qwen4(qwen4, dtype):
    model = copy.deepcopy(qwen4).to(dtype)
    ids = torch.randint(0, 512, (2, 9), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        base = model(input_ids=ids).logits
    esc = es.attach(model)
    assert esc.layers_path == "model.language_model.layers"
    assert (esc.plan.modules, esc.plan.streams, esc.plan.hidden) == (4, 4, 128)
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, base)
    assert torch.equal(model(input_ids=ids).logits.detach(), base)
    model.train()                                       # no dropout in this config
    with torch.no_grad():
        train_base = model(input_ids=ids).logits
        with esc.disabled():
            assert torch.equal(model(input_ids=ids).logits, train_base)


def test_zero_init_decodes_the_same_tokens_through_the_cache_on_qwen4(qwen4):
    prompt = torch.randint(0, 512, (1, 6), generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        base = qwen4.generate(input_ids=prompt, max_new_tokens=5, do_sample=False)
    esc = es.attach(qwen4)
    with torch.no_grad():
        assert torch.equal(qwen4.generate(input_ids=prompt, max_new_tokens=5, do_sample=False),
                           base)
        # A trained shortcut must give the cached decode the logits of a full forward.
        randomize(esc, size=0.2)
        decoded = qwen4.generate(input_ids=prompt, max_new_tokens=5, do_sample=False,
                                 output_logits=True, return_dict_in_generate=True)
        full = qwen4(input_ids=decoded.sequences).logits
    stepwise = torch.stack(decoded.logits, dim=1)
    assert torch.allclose(stepwise, full[:, prompt.shape[1] - 1:-1], atol=1e-4)


def test_is_zero_looks_at_every_parameter():
    esc = es.attach(LoopedLM(streams=2))
    for parameter in esc.parameters():
        assert esc.is_zero()
        with torch.no_grad():
            parameter.view(-1)[-1] = 1e-30
        assert not esc.is_zero()
        with torch.no_grad():
            parameter.zero_()


def test_a_padding_row_of_zeros_stays_finite():
    model = LoopedLM()
    with torch.no_grad():
        model.embed_tokens.weight[0].zero_()
    ids = torch.tensor([[0, 0, 5, 0]])
    esc = es.attach(model)
    randomize(esc)
    logits = model(input_ids=ids).logits
    grads = torch.autograd.grad(nll(logits, ids), list(esc.parameters()))
    assert torch.isfinite(logits).all() and all(torch.isfinite(g).all() for g in grads)


# ---- the equations --------------------------------------------------------------------------

@pytest.mark.parametrize("streams", [1, 3])
def test_hooks_match_the_paper_equations_and_their_gradients(streams):
    model = LoopedLM(streams=streams).double()
    ids = ids_for(model)
    esc = es.attach(model).double()
    randomize(esc)
    hooked = model(input_ids=ids).logits
    with esc.disabled():
        written = reference_logits(model, ids, esc.alpha, esc.gain_delta, esc.scale_delta)
    assert torch.allclose(hooked, written, rtol=0, atol=1e-12)
    assert not torch.allclose(hooked, _base(model, esc, ids), atol=1e-3)  # it did something
    watched = list(esc.parameters()) + list(model.parameters())
    got = torch.autograd.grad(nll(hooked, ids), watched)
    want = torch.autograd.grad(nll(written, ids), watched)
    for g, w in zip(got, want):
        assert torch.allclose(g, w, rtol=0, atol=1e-11)


def test_a_layer_called_by_keyword_gets_the_same_shortcut():
    ids = ids_for(LoopedLM())
    logits = []
    for keyword_call in (False, True):
        model = LoopedLM(streams=2, keyword_call=keyword_call).double()
        esc = es.attach(model).double()
        randomize(esc)
        with torch.no_grad():
            logits.append(model(input_ids=ids).logits)
            assert not torch.allclose(logits[-1], _base(model, esc, ids), atol=1e-3)
    assert torch.equal(logits[0], logits[1])


def _base(model, esc, ids):
    with torch.no_grad(), esc.disabled():
        return model(input_ids=ids).logits


def test_gradients_match_central_differences():
    model = LoopedLM(streams=2).double()
    ids = ids_for(model)
    esc = es.attach(model).double()
    randomize(esc, size=0.2)

    def loss():
        return nll(model(input_ids=ids).logits, ids)

    grads = dict(zip((n for n, _ in esc.named_parameters()),
                     torch.autograd.grad(loss(), list(esc.parameters()))))
    step = 1e-6
    for name, parameter in esc.named_parameters():
        flat = parameter.detach().view(-1)
        for position in range(0, flat.numel(), max(flat.numel() // 5, 1)):
            original = float(flat[position])
            with torch.no_grad():
                flat[position] = original + step
                up = float(loss())
                flat[position] = original - step
                down = float(loss())
                flat[position] = original
            assert grads[name].view(-1)[position].item() == pytest.approx(
                (up - down) / (2 * step), rel=1e-5, abs=1e-8), (name, position)


def test_at_zero_init_alpha_has_gradient_and_the_norm_gain_has_exactly_none():
    """The zero-init edge: ``gain_delta`` only ever multiplies ``alpha``, so
    its gradient is exactly zero until a shortcut opens. ``alpha`` and the
    embedding scale must not share that fate, or nothing would ever move."""
    model = LoopedLM(streams=2)
    ids = ids_for(model)
    esc = es.attach(model)
    alpha, gain, scale = torch.autograd.grad(nll(model(input_ids=ids).logits, ids),
                                             [esc.alpha, esc.gain_delta, esc.scale_delta])
    assert torch.equal(gain, torch.zeros_like(gain))
    assert alpha.ne(0).all() and scale.ne(0).all()
    with torch.no_grad():
        esc.alpha[2, 1] = 0.1                           # one shortcut opens
    gain = torch.autograd.grad(nll(model(input_ids=ids).logits, ids), esc.gain_delta)[0]
    assert gain.ne(0).any()


def test_a_looped_layer_adds_its_shortcut_once_per_cycle():
    model = LoopedLM(streams=1, prelude=1, loop=1, coda=1, cycles=3).double()
    ids = ids_for(model)
    esc = es.attach(model).double()
    assert esc.plan.invocations == (1, 3, 1)
    probe: dict = {}
    with esc.probing(probe):
        model(input_ids=ids)
    assert {index: slot["calls"] for index, slot in probe.items()} == {0: 1, 1: 3, 2: 1}
    # One scalar serves all three cycles: its gradient is the sum of the three
    # per-cycle gradients, which the unrolled reference gives separately.
    looped = torch.autograd.grad(nll(model(input_ids=ids).logits, ids), esc.alpha)[0][0, 0]
    u = model.embed_tokens(ids)
    e = u * torch.rsqrt(u.square().mean(-1, keepdim=True) + es.EPS)
    per_cycle = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    with esc.disabled():
        h = model.layers[0].forward(u)
        for cycle in range(3):
            h = model.layers[1].forward(h + per_cycle[cycle] * e)
        h = model.layers[2].forward(h)
    separate = torch.autograd.grad(nll(model.readout(h), ids), per_cycle)[0]
    assert separate.ne(0).all()
    assert looped.item() == pytest.approx(separate.sum().item(), rel=1e-10)


def test_the_shortcut_reads_the_embedding_with_a_stop_gradient():
    model = LoopedLM().double()
    ids = ids_for(model)
    esc = es.attach(model, embedding_scale=False).double()
    assert esc.scale_delta is None and len(list(esc.parameters())) == 2
    with torch.no_grad():
        esc.alpha.fill_(0.4)
    # Cut the stream path: with layer inputs detached from the embedding, the
    # only route left from the loss to the table would be through the shortcut.
    handle = model.layers[0].register_forward_pre_hook(lambda _m, args: (args[0].detach(),))
    try:
        loss = nll(model(input_ids=ids).logits, ids)
        grad = torch.autograd.grad(loss, model.embed_tokens.weight, allow_unused=True)[0]
    finally:
        handle.remove()
    assert grad is None


def test_gradient_checkpointing_gives_the_same_gradients_on_qwen4(qwen4):
    ids = torch.randint(0, 512, (2, 8), generator=torch.Generator().manual_seed(6))
    esc = es.attach(qwen4)
    randomize(esc, size=0.2)
    qwen4.train()

    def grads():
        loss = nll(qwen4(input_ids=ids).logits, ids)
        return loss.detach(), torch.autograd.grad(loss, list(esc.parameters()))

    plain_loss, plain = grads()
    qwen4.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        assert any(getattr(m, "gradient_checkpointing", False)
                   for m in qwen4.model.language_model.layers)
        checkpointed_loss, checkpointed = grads()
    finally:
        qwen4.gradient_checkpointing_disable()
    assert torch.equal(plain_loss, checkpointed_loss)
    for a, b in zip(plain, checkpointed):
        assert a.ne(0).any() and torch.allclose(a, b, rtol=1e-5, atol=1e-7)


# ---- what attach refuses --------------------------------------------------------------------

def test_inputs_embeds_is_refused_and_the_model_still_works(qwen4):
    ids = torch.randint(0, 512, (1, 5), generator=torch.Generator().manual_seed(8))
    with torch.no_grad():
        base = qwen4(input_ids=ids).logits
        embeds = qwen4.get_input_embeddings()(ids)
        esc = es.attach(qwen4)
        qwen4(input_ids=ids)                             # leaves a captured embedding behind
        with pytest.raises(es.Refused, match="inputs_embeds"):
            qwen4(inputs_embeds=embeds)                  # which must not be reused here
        assert torch.equal(qwen4(input_ids=ids).logits, base)
        with esc.disabled():
            assert torch.equal(qwen4(inputs_embeds=embeds).logits, base)


def test_a_wrong_stream_count_is_refused_at_the_first_forward(qwen4):
    es.attach(qwen4, streams=2)
    with pytest.raises(es.Refused, match=r"2 stream\(s\) of width 128"), torch.no_grad():
        qwen4(input_ids=torch.zeros(1, 3, dtype=torch.long))


def test_attach_refuses_what_it_cannot_hook():
    model = LoopedLM()
    with pytest.raises(es.Refused, match="not a layer list"):
        es.attach(model, layers="lm_head")
    with pytest.raises(es.Refused, match="not a layer list"):
        es.attach(model, layers="no.such.path")
    with pytest.raises(es.Refused, match="pass embedding="):
        es.attach(model, embedding="layers")
    with pytest.raises(es.Refused, match="eps"):
        es.attach(model, eps=0.0)
    with pytest.raises(es.Refused, match="streams"):
        es.attach(model, streams=0)
    assert model not in es._ATTACHED and not model.layers[1]._forward_pre_hooks

    es.attach(model)
    with pytest.raises(es.Refused, match="already has an ESC"):
        es.attach(model)

    bare = torch.nn.Sequential(torch.nn.Embedding(4, 4), torch.nn.Linear(4, 4))
    with pytest.raises(es.Refused, match="no layer list"):
        es.attach(bare)

    tied = LoopedLM()
    tied.layers = torch.nn.ModuleList([tied.layers[0], tied.layers[1], tied.layers[1]])
    with pytest.raises(es.Refused, match="same module twice"):
        es.attach(tied)

    single = LoopedLM(prelude=1, loop=0, coda=0)
    with pytest.raises(es.Refused, match="modules"):
        es.attach(single)

    inside = LoopedLM(prelude=0, loop=2, coda=1)
    with pytest.raises(es.Refused, match="first layer is inside the loop"):
        es.attach(inside)
    assert es.attach(inside, embedding_scale=False).plan.invocations == (2, 2, 1)


def test_only_the_first_embedding_lookup_of_a_forward_is_the_token_embedding():
    """Qwen4's per-layer embedding tables may share the lookup module; a later
    call inside a layer must not replace the stored token embedding."""
    model = LoopedLM().double()
    ids = ids_for(model)
    esc = es.attach(model).double()
    randomize(esc)
    def second_lookup(_module, _args, _output):
        model.embed_tokens(torch.flip(ids, dims=(1,)))

    with torch.no_grad():
        expected = model(input_ids=ids).logits
        handle = model.layers[1].register_forward_hook(second_lookup)
        try:
            assert torch.equal(model(input_ids=ids).logits, expected)
        finally:
            handle.remove()


class Nested(torch.nn.Module):
    """A decoder inside an outer model, the way transformers nests ``model.model``."""

    def __init__(self, **kwargs):
        super().__init__()
        self.model = LoopedLM(**kwargs)
        self.config = self.model.config

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def forward(self, input_ids=None, **kwargs):
        return self.model(input_ids=input_ids, **kwargs)


@pytest.mark.parametrize("coda", [1, 0])
def test_a_call_below_the_attached_module_reads_its_own_embedding(coda):
    """``outer.model(ids)`` never fires the reset hook on ``outer``. With the
    same prompt shape it used to add the previous prompt's embedding."""
    outer = Nested(coda=coda).double()
    ids = ids_for(outer.model)
    other = torch.flip(ids, dims=(1,))
    assert not torch.equal(ids, other)
    esc = es.attach(outer).double()
    randomize(esc)
    with torch.no_grad():
        expected = {name: outer(input_ids=tokens).logits for name, tokens in (("ids", ids), ("other", other))}
        assert not torch.allclose(expected["ids"], expected["other"])
        outer(input_ids=ids)
        assert torch.equal(outer.model(input_ids=other).logits, expected["other"])
        assert torch.equal(outer.model(input_ids=ids).logits, expected["ids"])
        assert torch.equal(outer(input_ids=other).logits, expected["other"])
        with esc.disabled():
            bare = outer.model(input_ids=ids).logits
        assert torch.equal(outer.model(input_ids=other).logits, expected["other"])
    esc.remove()
    with torch.no_grad():
        assert torch.equal(outer.model(input_ids=ids).logits, bare)


def test_a_lookup_between_the_cycles_of_a_looped_last_layer_is_still_not_the_token_embedding():
    """The forward is over when the last layer has run once per cycle, not when it first runs."""
    model = LoopedLM(coda=0).double()
    ids = ids_for(model)
    esc = es.attach(model).double()
    assert esc.plan.invocations[-1] == 2
    randomize(esc)
    def second_lookup(_module, _args, _output):
        model.embed_tokens(torch.flip(ids, dims=(1,)))

    with torch.no_grad():
        expected = model(input_ids=ids).logits
        handle = model.layers[-1].register_forward_hook(second_lookup)
        try:
            assert torch.equal(model(input_ids=ids).logits, expected)
        finally:
            handle.remove()


def test_diagnose_claims_no_identity_it_did_not_check():
    model = LoopedLM()
    esc = es.attach(model)
    receipt = es.diagnose(model, esc, examples_for(model), loss_fn, identity_examples=0)
    assert receipt["zero_init"] is True and receipt["identity"] is None
    assert es.diagnose(model, esc, examples_for(model), loss_fn, identity_examples=1)["identity"] == {
        "examples": 1, "equal": True}


# ---- save and load --------------------------------------------------------------------------

def test_save_and_load_round_trip(tmp_path):
    model = LoopedLM(streams=2)
    ids = ids_for(model)
    esc = es.attach(model)
    randomize(esc)
    with torch.no_grad():
        trained = model(input_ids=ids).logits
    out = esc.save(tmp_path / "esc")
    assert sorted(p.name for p in out.iterdir()) == ["esc_config.json", "esc_model.safetensors"]
    assert json.loads((out / "esc_config.json").read_text())["schema"] == es.SCHEMA

    fresh = LoopedLM(streams=2)
    loaded = es.load(fresh, out)
    for (name, a), (_, b) in zip(esc.named_parameters(), loaded.named_parameters()):
        assert torch.equal(a, b), name
    with torch.no_grad():
        assert torch.equal(fresh(input_ids=ids).logits, trained)


def _saved(tmp_path, **model_kw):
    esc = es.attach(LoopedLM(**model_kw))
    randomize(esc)
    return esc.save(tmp_path / "esc")


def _assert_untouched(model):
    assert model not in es._ATTACHED
    assert all(not layer._forward_pre_hooks for layer in model.layers)
    assert not model.embed_tokens._forward_hooks and not model._forward_pre_hooks


def test_load_refuses_another_model_shape_and_leaves_no_hooks(tmp_path):
    out = _saved(tmp_path)
    for other in (LoopedLM(coda=2), LoopedLM(hidden=16)):
        with pytest.raises(es.Refused, match="saved for 5 layers of width 12"):
            es.load(other, out)
        _assert_untouched(other)


def test_load_refuses_damaged_files_and_leaves_no_hooks(tmp_path):
    from safetensors.torch import load_file, save_file

    out = _saved(tmp_path)
    config = json.loads((out / "esc_config.json").read_text())
    weights = out / "esc_model.safetensors"
    tensors = load_file(str(weights))

    def refused(match):
        model = LoopedLM()
        with pytest.raises(es.Refused, match=match):
            es.load(model, out)
        _assert_untouched(model)

    (out / "esc_config.json").write_text(json.dumps({**config, "schema": "selfforge-esc/0"}))
    refused("not a selfforge-esc/1 record")
    (out / "esc_config.json").write_text("{")
    refused("cannot read esc_config.json")
    (out / "esc_config.json").write_text(json.dumps(config))

    save_file({**tensors, "esc.alpha": torch.full_like(tensors["esc.alpha"], math.nan)},
              str(weights))
    refused("non-finite")
    save_file({k: v for k, v in tensors.items() if k != "esc.scale_delta"}, str(weights))
    refused("do not match")
    save_file({**tensors, "esc.alpha": tensors["esc.alpha"][:2]}, str(weights))
    refused("esc.alpha has shape")
    weights.write_bytes(b"not safetensors")
    refused("cannot read esc_model.safetensors")
    weights.unlink()
    refused("cannot read esc_model.safetensors")

    with pytest.raises(es.Refused, match="cannot read esc_config.json"):
        es.load(LoopedLM(), tmp_path / "missing")


def test_save_refuses_non_finite_values_and_writes_nothing(tmp_path):
    esc = es.attach(LoopedLM())
    with torch.no_grad():
        esc.alpha[0, 0] = math.inf
    with pytest.raises(es.Refused, match="esc.alpha is not finite"):
        esc.save(tmp_path / "esc")
    assert not (tmp_path / "esc").exists()


# ---- the diagnostic -------------------------------------------------------------------------

def examples_for(model, count=3):
    return [{"ids": ids_for(model, batch=1, length=5 + i, seed=20 + i)} for i in range(count)]


def test_diagnose_reports_the_token_weighted_gradient_and_writes_no_grad():
    model = LoopedLM(streams=2).double()
    esc = es.attach(model).double()
    examples = examples_for(model)
    receipt = es.diagnose(model, esc, examples, loss_fn)

    assert receipt["schema"] == es.DIAGNOSTIC_SCHEMA and receipt["zero_init"] is True
    assert receipt["identity"] == {"examples": 2, "equal": True}
    assert receipt["examples"] == 3 and receipt["tokens"] == 4 + 5 + 6
    assert receipt["plan"] == esc.plan.summary()
    assert all(p.grad is None for p in list(esc.parameters()) + list(model.parameters()))
    assert esc.is_zero()

    total = torch.zeros_like(esc.alpha)
    scale = torch.zeros_like(esc.scale_delta)
    loss_sum = 0.0
    for example in examples:
        loss, count = loss_fn(model, example)
        a, s = torch.autograd.grad(loss, [esc.alpha, esc.scale_delta])
        total += a * count
        scale += s * count
        loss_sum += float(loss.detach()) * count
    assert receipt["loss"] == pytest.approx(loss_sum / 15)
    assert receipt["embedding_scale_grad"] == pytest.approx((scale / 15).tolist())
    assert receipt["norm_gain_grad_max_abs"] == 0.0     # exactly: see the zero-init edge test
    assert [row["layer"] for row in receipt["layers"]] == [1, 2, 3, 4]
    for row in receipt["layers"]:
        assert row["grad"] == pytest.approx((total[row["layer"] - 1] / 15).tolist())
        assert row["sensitivity"] == pytest.approx(
            [g * r for g, r in zip(row["grad"], row["stream_rms"])])
        assert all(r > 0 for r in row["stream_rms"]) and all(-1 <= c <= 1 for c in row["cosine"])
        assert row["calls_per_example"] == (2 if row["layer"] in (2, 3) else 1)
    strength = {row["layer"]: max(abs(s) for s in row["sensitivity"]) for row in receipt["layers"]}
    assert receipt["ranking"] == sorted(strength, key=lambda layer: -strength[layer])
    json.dumps(receipt)                                  # a receipt must serialize as it is


def test_diagnose_gradient_predicts_the_loss_change_of_a_small_shortcut():
    model = LoopedLM().double()
    esc = es.attach(model).double()
    examples = examples_for(model, count=2)
    receipt = es.diagnose(model, esc, examples, loss_fn)

    def mean_loss():
        with torch.no_grad():
            pairs = [loss_fn(model, example) for example in examples]
        return sum(float(loss) * count for loss, count in pairs) / sum(c for _, c in pairs)

    base = mean_loss()
    assert base == pytest.approx(receipt["loss"])
    for row in receipt["layers"]:
        step = -1e-4 * math.copysign(1.0, row["grad"][0])    # downhill
        with torch.no_grad():
            esc.alpha[row["layer"] - 1, 0] = step
        change = mean_loss() - base
        with torch.no_grad():
            esc.alpha.zero_()
        assert change < 0
        assert change == pytest.approx(step * row["grad"][0], rel=1e-2)


def test_diagnose_stream_statistics_are_the_streams_own():
    model = LoopedLM(streams=2, prelude=2, loop=0, coda=0).double()
    esc = es.attach(model).double()
    example = {"ids": ids_for(model, batch=1)}
    row = es.diagnose(model, esc, [example], loss_fn)["layers"][0]
    with torch.no_grad(), esc.disabled():
        u = model.embed_tokens(example["ids"])
        h = model.layers[0].forward(u.repeat(1, 1, 2)).unflatten(-1, (2, 12))
    assert row["stream_rms"] == pytest.approx(h.square().mean((0, 1, 3)).sqrt().tolist())
    cosine = torch.nn.functional.cosine_similarity(h, u.unsqueeze(-2), dim=-1).mean((0, 1))
    assert row["cosine"] == pytest.approx(cosine.tolist())


def test_diagnose_of_a_trained_esc_skips_the_identity_claim():
    model = LoopedLM()
    esc = es.attach(model)
    randomize(esc)
    receipt = es.diagnose(model, esc, examples_for(model), loss_fn)
    assert receipt["zero_init"] is False and receipt["identity"] is None
    assert receipt["norm_gain_grad_max_abs"] > 0


def test_diagnose_refuses_a_forward_that_is_not_the_base_model():
    class Noisy(LoopedLM):
        def forward(self, input_ids=None, **kw):
            out = super().forward(input_ids=input_ids, **kw)
            return SimpleNamespace(logits=out.logits + torch.randn_like(out.logits))

    model = Noisy()
    esc = es.attach(model)
    with pytest.raises(es.Refused, match="differs from the base model"):
        es.diagnose(model, esc, examples_for(model), loss_fn)


def test_diagnose_refuses_inputs_it_cannot_measure():
    model = LoopedLM()
    esc = es.attach(model)
    with pytest.raises(es.Refused, match="no examples"):
        es.diagnose(model, esc, [], loss_fn)
    with pytest.raises(es.Refused, match="over 0 tokens"):
        es.diagnose(model, esc, examples_for(model), lambda m, ex: (loss_fn(m, ex)[0], 0))
    with pytest.raises(es.Refused, match="loss nan"):
        es.diagnose(model, esc, examples_for(model),
                    lambda m, ex: (loss_fn(m, ex)[0] * math.nan, 4), identity_examples=0)
    esc.alpha.requires_grad_(False)
    with pytest.raises(es.Refused, match="alpha does not require gradients"):
        es.diagnose(model, esc, examples_for(model), loss_fn)


def test_diagnose_names_a_layer_list_the_model_does_not_run():
    model = LoopedLM()
    model.spare = torch.nn.ModuleList(Block(12) for _ in range(5))
    esc = es.attach(model, layers="spare")
    with pytest.raises(es.Refused, match="layer 1 never ran"):
        es.diagnose(model, esc, examples_for(model), loss_fn)


# ---- command line ---------------------------------------------------------------------------

def test_cli_plan_prints_the_plan_and_refuses_with_44(tmp_path, capsys):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model_type": "glm_loop", "text_config": GLM_5_4}))
    assert es.main(["plan", "--config", str(config)]) == 0
    assert json.loads(capsys.readouterr().out)["steps"] == 106

    assert es.main(["plan", "--config", str(config), "--no-embedding-scale"]) == 0
    assert json.loads(capsys.readouterr().out)["embedding_scale_scalars"] == 0

    for text, needle in (("[]", "not a JSON object"), ("{", "not JSON"),
                         (json.dumps({"hidden_size": 8}), "num_hidden_layers")):
        config.write_text(text)
        assert es.main(["plan", "--config", str(config)]) == es.REFUSE
        assert needle in json.loads(capsys.readouterr().out)["refused"]
    assert es.main(["plan", "--config", str(tmp_path / "absent.json")]) == es.REFUSE
    assert "refused" in json.loads(capsys.readouterr().out)


CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def write_tokenizer(path: Path, vocab_size: int = 64) -> None:
    """A real fast tokenizer, built locally: no downloads, no network."""
    tokenizers = pytest.importorskip("tokenizers")
    vocab = {f"tok{i}": i for i in range(vocab_size - 1)}
    vocab["<eos>"] = vocab_size - 1
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token="tok0"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    path.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<eos>",
        "chat_template": CHAT_TEMPLATE,
    }))


def test_cli_diagnose_on_a_saved_qwen4_checkpoint(qwen4, tmp_path, capsys):
    checkpoint = tmp_path / "qwen4"
    qwen4.save_pretrained(str(checkpoint))
    write_tokenizer(checkpoint)
    corpus = tmp_path / "rows.jsonl"
    rows = [{"messages": [{"role": "user", "content": f"tok{i} tok{i + 1}"},
                          {"role": "assistant", "content": f"tok{i + 2} tok{i + 3} tok{i + 4}"}]}
            for i in range(1, 4)] + [{"text": "tok9 tok8 tok7 tok6"}]
    corpus.write_text("\n".join(map(json.dumps, rows)) + "\n")

    assert es.main(["plan", "--config", str(checkpoint / "config.json")]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert (plan["modules"], plan["streams"], plan["shortcut_scalars"]) == (4, 4, 12)

    out = tmp_path / "receipts" / "esc.json"
    assert es.main(["diagnose", "--model", str(checkpoint), "--corpus", str(corpus),
                    "--out", str(out), "--device", "cpu", "--dtype", "float32",
                    "--max-examples", "3", "--seq-len", "32"]) == 0
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    receipt = json.loads(out.read_text())
    assert printed["written"] == str(out) and printed["ranking"] == receipt["ranking"]
    assert receipt["examples"] == 3 and receipt["zero_init"] and receipt["identity"]["equal"]
    assert receipt["plan"] == plan and receipt["model"] == str(checkpoint)
    assert sorted(receipt["ranking"]) == [1, 2, 3]
    assert all(len(row["grad"]) == 4 and any(row["grad"]) for row in receipt["layers"])
    assert receipt["norm_gain_grad_max_abs"] == 0.0
    assert not list(out.parent.glob("*.tmp"))

    assert es.main(["diagnose", "--model", str(checkpoint), "--corpus", str(corpus),
                    "--out", str(out), "--device", "cpu", "--dtype", "float32",
                    "--streams", "3"]) == es.REFUSE
    assert "3 stream(s)" in json.loads(capsys.readouterr().out.strip().splitlines()[-1])["refused"]
    assert es.main(["diagnose", "--model", str(checkpoint), "--corpus", str(corpus),
                    "--out", str(out), "--max-examples", "0"]) == es.REFUSE
    assert es.main(["diagnose", "--model", str(checkpoint), "--out", str(out),
                    "--corpus", str(tmp_path / "absent.jsonl")]) == es.REFUSE


# ---- published configs and the layer kinds they use -----------------------------------------

# The fields ESC reads, copied from each repository's config.json at the revision named.
# There is no official Qwen4-27B: the two 27B entries are community models.
PUBLISHED = {
    # Qwen/Qwen4-35B-A3B @ c93e56b8: 10 full-attention and 30 linear-attention layers, PLE at layer 2.
    "qwen4-35b-a3b": ({"model_type": "qwen4_moe", "text_config": {
        "num_hidden_layers": 40, "hidden_size": 2048, "hc_count": 4, "ple_layer_ids": [2]}},
        {"modules": 40, "streams": 4, "steps": 40, "shortcut_scalars": 156,
         "embedding_scale_scalars": 4, "parameters": 2208}),
    # ManniX-ITA/Qwen4-27B-A3B-Coder @ 512b51a9: the 35B trunk with experts pruned to 192.
    "qwen4-27b-a3b": ({"model_type": "qwen4_moe", "text_config": {
        "num_hidden_layers": 40, "hidden_size": 2048, "hc_count": 4, "num_experts": 192}},
        {"modules": 40, "streams": 4, "steps": 40, "shortcut_scalars": 156,
         "embedding_scale_scalars": 4, "parameters": 2208}),
    # gxunda/Qwen4-27B-Upcycle-PLE @ 18511726: a dense model with a flat config.
    "qwen4-27b-dense": ({"model_type": "dense_qwen4_exp", "num_hidden_layers": 64,
                         "hidden_size": 5120, "hc_count": 4, "ple_layer_ids": [13, 25, 37, 53]},
                        {"modules": 64, "streams": 4, "steps": 64, "shortcut_scalars": 252,
                         "embedding_scale_scalars": 4, "parameters": 5376}),
    # zai-org/GLM-5.4 @ e123c583.
    "glm-5.4": ({"model_type": "glm_loop", "text_config": GLM_5_4},
                {"modules": 78, "streams": 1, "steps": 106, "shortcut_scalars": 77,
                 "embedding_scale_scalars": 1, "parameters": 6222,
                 "shortcut_additions_per_token": 105, "looped_modules": 28}),
}


@pytest.mark.parametrize("name", sorted(PUBLISHED))
def test_plan_for_each_published_config(name):
    config, expected = PUBLISHED[name]
    summary = es.plan_from_config(config).summary()
    assert {key: summary[key] for key in expected} == expected
    assert summary["parameters"] == (summary["shortcut_scalars"]
                                     + summary["embedding_scale_scalars"] + summary["norm_gain"])


QWEN4_COMMON = dict(
    hidden_size=128, intermediate_size=256, num_hidden_layers=4, num_attention_heads=4,
    num_key_value_heads=2, vocab_size=512, max_position_embeddings=256, linear_num_key_heads=2,
    linear_num_value_heads=2, linear_key_head_dim=32, linear_value_head_dim=32)


def build_qwen4_release_shape():
    """A tiny Qwen4 MoE with the layer kinds the 35B-A3B release uses and the
    default test model lacks: full-attention layers and a PLE layer, which
    adds hashed n-gram embeddings to the streams inside layer 2."""
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen4MoeConfig"):
        pytest.skip("this transformers has no Qwen4")
    text = transformers.Qwen4MoeTextConfig(
        moe_intermediate_size=64, shared_expert_intermediate_size=128, num_experts=4,
        num_experts_per_tok=2, ple_layer_ids=[2], eos_token_id=511,
        layer_types=["full_attention", "linear_attention", "linear_attention", "full_attention"],
        **QWEN4_COMMON)
    vision = transformers.Qwen4MoeVisionConfig(depth=1, hidden_size=64, out_hidden_size=128)
    torch.manual_seed(0)
    model = transformers.AutoModelForImageTextToText.from_config(
        transformers.Qwen4MoeConfig(text_config=text, vision_config=vision)).eval()
    assert model.model.language_model.layers[1].ple is not None
    return model


def build_qwen4_dense():
    """A tiny dense Qwen4 (``Qwen4ForCausalLM``): no experts, layers at ``model.layers``."""
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen4ForCausalLM"):
        pytest.skip("this transformers has no dense Qwen4")
    torch.manual_seed(0)
    return transformers.Qwen4ForCausalLM(transformers.Qwen4TextConfig(**QWEN4_COMMON)).eval()


@pytest.mark.parametrize("build,layers_path", [
    (build_qwen4_release_shape, "model.language_model.layers"),
    (build_qwen4_dense, "model.layers"),
], ids=["moe-ple-full-attention", "dense"])
def test_identity_gradients_and_cached_decode_on_other_qwen4_shapes(build, layers_path):
    model = build()
    ids = torch.randint(0, 500, (2, 9), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        base = model(input_ids=ids).logits
    esc = es.attach(model)
    assert esc.layers_path == layers_path and esc.plan.streams == 4

    # Zero-init is the base model, with and without gradients.
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, base)
    logits = model(input_ids=ids).logits
    assert torch.equal(logits.detach(), base)

    # Every shortcut scalar and every embedding scale has gradient at zero; the gain has none.
    alpha, gain, scale = torch.autograd.grad(nll(logits, ids), list(esc.parameters()))
    assert alpha.ne(0).all() and scale.ne(0).all()
    assert torch.equal(gain, torch.zeros_like(gain))

    # The gradient is right, not only present: a small step down it and one up it change the
    # loss by the predicted amount (the difference of the two cancels the curvature).
    step = 1e-3 / float(alpha.abs().max())
    with torch.no_grad():
        esc.alpha.copy_(-step * alpha)
        down = float(nll(model(input_ids=ids).logits, ids))
        esc.alpha.copy_(step * alpha)
        up = float(nll(model(input_ids=ids).logits, ids))
    assert down < up
    assert (down - up) / 2 == pytest.approx(-step * float(alpha.square().sum()), rel=0.05)

    # A trained shortcut gives the cached decode the logits of a full forward.
    randomize(esc, size=0.2)
    with torch.no_grad():
        decoded = model.generate(input_ids=ids[:1], max_new_tokens=4, do_sample=False,
                                 output_logits=True, return_dict_in_generate=True)
        full = model(input_ids=decoded.sequences).logits
    assert torch.allclose(torch.stack(decoded.logits, dim=1), full[:, ids.shape[1] - 1:-1],
                          atol=1e-4)


def test_batched_rows_do_not_see_each_others_embeddings():
    """The stored embedding is per row and position: a row's logits must not
    depend on what else is in the batch."""
    model = LoopedLM(streams=2).double()
    esc = es.attach(model).double()
    randomize(esc)
    ids = ids_for(model, batch=3)
    with torch.no_grad():
        together = model(input_ids=ids).logits
        alone = torch.cat([model(input_ids=ids[i:i + 1]).logits for i in range(3)])
    assert torch.allclose(together, alone, rtol=0, atol=1e-12)


def test_a_shortcut_does_not_leak_later_tokens_into_earlier_positions():
    model = LoopedLM(streams=2).double()
    esc = es.attach(model).double()
    randomize(esc)
    ids = ids_for(model, batch=1, length=8)
    changed = ids.clone()
    changed[0, 5:] = (changed[0, 5:] + 1) % model.config.vocab_size
    with torch.no_grad():
        a, b = model(input_ids=ids).logits, model(input_ids=changed).logits
    assert torch.equal(a[:, :5], b[:, :5]) and not torch.equal(a[:, 5:], b[:, 5:])


def test_a_forward_that_fails_midway_does_not_poison_the_next_one():
    model = LoopedLM()
    esc = es.attach(model)
    randomize(esc)
    ids = ids_for(model)
    with torch.no_grad():
        expected = model(input_ids=ids).logits

    def fail(_module, _args):
        raise RuntimeError("out of memory, say")

    handle = model.layers[2].register_forward_pre_hook(fail)
    with pytest.raises(RuntimeError, match="out of memory"), torch.no_grad():
        model(input_ids=torch.flip(ids, dims=(1,))[:, :3])
    handle.remove()
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, expected)
