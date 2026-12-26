"""ESC (WB #330) and Nested-MoE (WB #333) on a Qwen4 with n-gram tables, as a checkpoint holds and places them.

Qwen4's PLE layers add hashed n-gram embeddings to the streams inside a layer. In transformers the
table is one ``nn.Embedding`` in memory and ``split_ngram_parts`` shards in a checkpoint, and it is the
one weight a device map may leave unplaced. On the 35B release it is tens of GiB, so it is the first
weight to stay on disk. accelerate then leaves a ``meta`` placeholder, which has a shape and no values,
and reads the weight for each forward.

The other ESC tests build their Qwen4 from a config, with one PLE layer and every weight in memory. These
go through the sharded checkpoint, move the PLE layers, and put the n-gram table, the token embedding and
a router on disk.
"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen4MoeForCausalLM"):
    pytest.skip("this transformers has no Qwen4", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import esc_skip as es  # noqa: E402
import nested_moe as nm  # noqa: E402
import qwen4_rl_stability as rl  # noqa: E402

SHARDS = 4
KINDS = ("linear_attention", "full_attention", "linear_attention", "full_attention")
TOKENS = "model.embed_tokens"
NGRAMS = "model.layers.0.ple.ple_embedding.ngram_embedding"
ROUTER = "model.layers.0.mlp.gate"


def tiny(ple=(1, 3), kinds=KINDS, ple_embed_dim=64):
    """A real Qwen4 MoE, small enough for a CPU. ``ple`` counts layers from 1, and the n-gram context is
    two tokens. Each n-gram head is ``ple_embed_dim / 4`` wide."""
    torch.manual_seed(0)
    return transformers.Qwen4MoeForCausalLM(transformers.Qwen4MoeTextConfig(
        hidden_size=64, intermediate_size=128, moe_intermediate_size=32, shared_expert_intermediate_size=64,
        num_hidden_layers=len(kinds), num_attention_heads=2, num_key_value_heads=1, head_dim=32, num_experts=4,
        num_experts_per_tok=2, vocab_size=128, max_position_embeddings=128, linear_num_key_heads=2,
        linear_num_value_heads=2, linear_key_head_dim=32, linear_value_head_dim=32, layer_types=list(kinds),
        pad_token_id=0, eos_token_id=127, ple_layer_ids=list(ple), ple_embed_dim=ple_embed_dim, ngram_size=3,
        heads_per_ngram=2, ngram_vocab_size_base=50, make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=SHARDS)).eval()


def prompt(batch=2, length=9, seed=1):
    return torch.randint(1, 120, (batch, length), generator=torch.Generator().manual_seed(seed))


def logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits


def nll(model, ids):
    out = model(input_ids=ids).logits
    return torch.nn.functional.cross_entropy(out[:, :-1].flatten(0, 1), ids[:, 1:].flatten())


def randomize(esc, size=0.2):
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for parameter in esc.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * size)


def device_map(model, *on_disk):
    """Every weight on the CPU but the named modules, which go to disk. A module above one of them is
    listed by its children and its own tensors, as accelerate's own maps are."""
    mapping = {}

    def walk(name, module):
        if name in on_disk:
            mapping[name] = "disk"
        elif not name or any(target.startswith(name + ".") for target in on_disk):
            for child, below in module.named_children():
                walk(f"{name}.{child}" if name else child, below)
            for tensor, _ in [*module.named_parameters(recurse=False), *module.named_buffers(recurse=False)]:
                mapping[f"{name}.{tensor}" if name else tensor] = "cpu"
        else:
            mapping[name] = "cpu"

    walk("", model)
    return mapping


def reloaded(model, folder, *on_disk):
    """``model`` saved to ``folder`` and loaded again, with the named modules left on disk."""
    pytest.importorskip("accelerate")
    model.save_pretrained(folder / "model")
    again = transformers.Qwen4MoeForCausalLM.from_pretrained(
        folder / "model", device_map=device_map(model, *on_disk), offload_folder=str(folder / "offload")).eval()
    for name in on_disk:
        assert again.get_submodule(name).weight.device.type == "meta"
    return again


# ---- the sharded checkpoint ----------------------------------------------------------------

def test_a_checkpoint_saved_under_a_trained_esc_holds_the_base_model_in_shards(tmp_path):
    from safetensors import safe_open

    model, ids = tiny(), prompt()
    base = logits(model, ids)
    esc = es.attach(model)
    randomize(esc)
    trained = logits(model, ids)
    assert not torch.equal(trained, base)
    model.save_pretrained(tmp_path / "model")
    esc.save(tmp_path / "esc")

    names = []
    for file in sorted((tmp_path / "model").glob("*.safetensors")):
        with safe_open(str(file), "pt") as handle:
            names += list(handle.keys())
    tables = [name for name in names if "ngram_embedding" in name]
    assert len(tables) == 2 * SHARDS and all(".shard_" in name for name in tables)  # two PLE layers
    assert not [name for name in names if "esc" in name or "alpha" in name or "_delta" in name]

    again = transformers.Qwen4MoeForCausalLM.from_pretrained(tmp_path / "model").eval()
    assert es.attached(again) is None
    assert torch.equal(logits(again, ids), base)
    loaded = es.load(again, tmp_path / "esc")
    assert torch.equal(logits(again, ids), trained)
    with loaded.disabled():
        assert torch.equal(logits(again, ids), base)


# ---- where the PLE layers are --------------------------------------------------------------

LINEAR_FIRST = ("linear_attention", "linear_attention", "linear_attention", "full_attention")


@pytest.mark.parametrize("ple", [(1,), (3,), (1, 2, 3), ()], ids=["first", "last-linear", "every-linear", "none"])
def test_zero_init_is_the_base_model_wherever_the_ple_layers_are(ple):
    """A PLE layer on the first layer reads the token ids next to the stream the embedding scale has
    multiplied; one on any other layer adds to a stream that already holds the shortcut."""
    model, ids = tiny(ple, LINEAR_FIRST), prompt()
    assert [i for i, layer in enumerate(model.model.layers) if layer.ple is not None] == [i - 1 for i in ple]
    base = logits(model, ids)
    esc = es.attach(model)
    assert esc.plan == es.plan_from_config(model.config.to_dict())
    assert torch.equal(logits(model, ids), base)
    alpha, gain, scale = torch.autograd.grad(nll(model, ids), list(esc.parameters()))
    assert alpha.ne(0).all() and scale.ne(0).all()
    assert torch.equal(gain, torch.zeros_like(gain))


@pytest.mark.parametrize("batch, length", [(1, 1), (3, 2), (2, 9)], ids=["one-token", "context-long", "longer"])
def test_cached_decode_gives_a_full_forward_for_prompts_inside_the_ngram_context(batch, length):
    """The n-gram context is two tokens, which a PLE layer keeps in the cache next to the key-values. A
    prompt no longer than that pads it with EOS, and every decode step hands ESC one new token."""
    model = tiny()
    randomize(es.attach(model))
    ids = prompt(batch, length)
    with torch.no_grad():
        decoded = model.generate(input_ids=ids, max_new_tokens=5, do_sample=False, output_logits=True,
                                 return_dict_in_generate=True, pad_token_id=0, eos_token_id=None)
        full = model(input_ids=decoded.sequences).logits
    assert decoded.sequences.shape == (batch, length + 5)
    assert torch.allclose(torch.stack(decoded.logits, dim=1), full[:, length - 1:-1], atol=1e-5)


def test_gradient_checkpointing_replays_the_shortcut_through_ple_layers():
    model, ids = tiny(), prompt()
    esc = es.attach(model)
    randomize(esc)
    plain = torch.autograd.grad(nll(model, ids), list(esc.parameters()))
    model.gradient_checkpointing_enable()
    model.train()
    assert model.model.gradient_checkpointing
    replayed = torch.autograd.grad(nll(model, ids), list(esc.parameters()))
    for want, got in zip(plain, replayed, strict=True):
        assert want.ne(0).any() and torch.allclose(got, want, rtol=1e-5, atol=1e-7)


def test_an_esc_step_leaves_the_frozen_ngram_table_alone():
    """Full-parameter RL freezes the routers and the n-gram tables (WB #317). ESC goes to the same
    optimizer and is no parameter of the model, so the guard neither freezes nor reports it."""
    model, ids = tiny(), prompt()
    guard = rl.FreezeGuard(model)
    esc = es.attach(model)
    table = model.get_submodule(NGRAMS).weight
    before = table.detach().clone()
    optimizer = torch.optim.AdamW([*guard.trainable(), *esc.parameters()], lr=1e-2, weight_decay=0.1)
    for _ in range(2):
        optimizer.zero_grad()
        nll(model, ids).backward()
        optimizer.step()
    guard.verify(optimizer)
    assert not esc.is_zero() and all(p.requires_grad for p in esc.parameters())
    assert torch.equal(table, before) and table.grad is None
    assert not {id(p) for p in esc.parameters()} & {id(p) for p in model.parameters()}


# ---- a table that is not in memory ---------------------------------------------------------

def test_esc_on_a_model_whose_ngram_table_is_on_disk(tmp_path):
    model, ids = tiny(), prompt()
    base = logits(model, ids)
    esc = es.attach(model)
    randomize(esc)
    trained = logits(model, ids)
    esc.save(tmp_path / "esc")
    esc.remove()

    again = reloaded(model, tmp_path, NGRAMS)
    assert torch.equal(logits(again, ids), base)
    zero = es.attach(again)
    assert torch.equal(logits(again, ids), base)
    zero.remove()
    es.load(again, tmp_path / "esc")
    assert torch.equal(logits(again, ids), trained)


def test_esc_on_a_model_whose_token_embedding_is_on_disk(tmp_path):
    """ESC lives where the token embedding does. On disk that is a placeholder: parameters moved there
    had no values, so the first forward failed inside the first layer's hook, and so did ``is_zero``,
    ``save`` and ``load``."""
    model, ids = tiny(), prompt()
    base = logits(model, ids)
    esc = es.attach(model)
    randomize(esc)
    trained = logits(model, ids)
    esc.save(tmp_path / "esc")
    esc.remove()

    again = reloaded(model, tmp_path, TOKENS)
    assert torch.equal(logits(again, ids), base)
    zero = es.attach(again)
    assert {p.device.type for p in zero.parameters()} == {"cpu"}
    assert zero.is_zero()
    assert torch.equal(logits(again, ids), base)

    # It trains: the gradient is the one the same model gives with the table in memory.
    twin = es.attach(model)
    want = torch.autograd.grad(nll(model, ids), list(twin.parameters()))
    got = torch.autograd.grad(nll(again, ids), list(zero.parameters()))
    twin.remove()
    for a, b in zip(want, got, strict=True):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-7)
    zero.remove()

    loaded = es.load(again, tmp_path / "esc")
    assert torch.equal(logits(again, ids), trained)
    loaded.save(tmp_path / "again")
    assert (tmp_path / "again" / "esc_model.safetensors").read_bytes() == (
        tmp_path / "esc" / "esc_model.safetensors").read_bytes()


@pytest.mark.parametrize("ple_embed_dim", [64, 256], ids=["narrower", "as-wide-as-the-stream"])
def test_the_ngram_table_named_as_the_embedding_is_refused_by_what_is_wrong(ple_embed_dim):
    """``embedding=`` takes any table. The n-gram table is first read inside a layer, so the first layer
    finds no embedding; with heads as wide as the stream, no shape check would stand in the way after
    it. The refusal used to name ``inputs_embeds`` alone, for a call that passed ``input_ids``."""
    model, ids = tiny(ple_embed_dim=ple_embed_dim), prompt()
    base = logits(model, ids)
    assert model.get_submodule(NGRAMS).weight.shape[1] == ple_embed_dim // 4
    esc = es.attach(model, embedding=NGRAMS)
    with pytest.raises(es.Refused, match=rf"layer 0 ran before .* embedding= must name .*'{NGRAMS}'"):
        logits(model, ids)
    esc.remove()
    assert torch.equal(logits(model, ids), base)
    # Nothing is said about embedding= to a caller who did not pass it.
    es.attach(model)
    with pytest.raises(es.Refused, match="not inputs_embeds$"):
        model(inputs_embeds=model.get_input_embeddings()(ids))


# ---- Nested-MoE on the same model ----------------------------------------------------------

def some_pools(model):
    return [[0, 2, 3] for _ in nm.moe_blocks(model)]


def routed(model, ids, pools):
    """The logits within ``pools`` and the experts each router picked."""
    picked = []
    handles = [block.gate.register_forward_hook(lambda _gate, _args, out: picked.append(out[2]))
               for block in nm.moe_blocks(model)]
    try:
        with nm.restrict_routing(model, pools):
            return logits(model, ids), picked
    finally:
        for handle in handles:
            handle.remove()


def test_pools_route_a_model_with_ple_layers_under_a_zero_esc():
    model, ids = tiny(), prompt()
    full = logits(model, ids)
    want, picked = routed(model, ids, some_pools(model))
    assert not torch.equal(want, full)
    assert all(set(layer.flatten().tolist()) <= {0, 2, 3} for layer in picked)
    es.attach(model)
    got, _ = routed(model, ids, some_pools(model))
    assert torch.equal(got, want)
    assert torch.equal(logits(model, ids), full)


def test_pools_route_a_router_that_is_on_disk(tmp_path):
    """accelerate puts its own ``forward`` on a module it keeps on disk, which reads the weight and then
    calls the module's. A pool cut before that read was cut from the placeholder, and the read then
    refused to put four rows where three were."""
    model, ids = tiny(), prompt()
    pools = some_pools(model)
    full = logits(model, ids)
    want, _ = routed(model, ids, pools)

    again = reloaded(model, tmp_path, ROUTER)
    gate = again.get_submodule(ROUTER)
    wrapped = gate.forward
    got, picked = routed(again, ids, pools)
    assert torch.equal(got, want)
    assert all(set(layer.flatten().tolist()) <= {0, 2, 3} for layer in picked)

    # Leaving the context frees the router, with accelerate's forward still in front of it.
    assert gate.forward is wrapped and gate.weight.device.type == "meta" and gate.num_experts == 4
    assert torch.equal(logits(again, ids), full)
    with nm.restrict_routing(again, pools), pytest.raises(ValueError, match="already restricted"):
        with nm.restrict_routing(again, pools):
            pass
    assert torch.equal(logits(again, ids), full)


def calibration(seed):
    """A batch for ``order_model``: three prompts whose answer starts at the fourth token and ends twice."""
    ids = prompt(3, 12, seed)
    ids[:, [6, -1]] = 127
    response = torch.zeros_like(ids, dtype=torch.bool)
    response[:, 3:] = True
    return {"input_ids": ids}, nm.calibration_masks(ids, response, [127], stride=1)


def test_routers_on_disk_give_the_order_that_routers_in_memory_give(tmp_path):
    """``collect_stats`` runs the model within a pool and measures each layer with the full router. Under
    accelerate the pool sits behind the ``forward`` it would call for that, so the full router has to be
    asked for by name: with the pool's router the statistics, and the order, come out different."""
    model, data = tiny(), [calibration(1), calibration(2)]
    routers = [name for name, _ in model.named_modules() if name.endswith("mlp.gate")]
    want = nm.order_model(model, data, (4, 3, 2))
    assert len(routers) == len(want.order) == 4 and len(set(want.order)) > 1

    again = reloaded(model, tmp_path, *routers)
    pools = want.pools(3)
    for mine, theirs in zip(nm.collect_stats(again, data, pools), nm.collect_stats(model, data, pools), strict=True):
        torch.testing.assert_close(mine.all, theirs.all)
    got = nm.order_model(again, data, (4, 3, 2))
    assert (got.budgets, got.order) == (want.budgets, want.order)
    assert all(gate.weight.device.type == "meta" and not hasattr(gate._old_forward, "nested_pool")
               for gate in map(again.get_submodule, routers))
