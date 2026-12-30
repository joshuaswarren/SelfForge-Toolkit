"""Edge cases of the Embedding Skip Connections module that an audit reproduced (WB #330).

Each test here failed before its fix: a call below the attached module after
a forward that never finished used the previous prompt's embedding, a
hand-edited saved config was read by ``bool()`` or raised a traceback, and a
config could name a layer count that became a tuple of that length.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import esc_skip as es  # noqa: E402

torch = pytest.importorskip("torch")
from test_esc_skip import LoopedLM, Nested, ids_for, randomize  # noqa: E402


# ---- a forward that did not finish, then a call below the attached module --------------------

def _stop_at(model, index):
    def fail(_module, _args):
        raise RuntimeError("out of memory, say")

    return model.layers[index].register_forward_pre_hook(fail)


@pytest.mark.parametrize("fail_at", [1, 3, 4])
@pytest.mark.parametrize("failed_entry", ["below", "top"])
def test_a_call_below_after_an_unfinished_forward_reads_its_own_embedding(fail_at, failed_entry):
    """``outer.model(ids)`` fires no reset. After a forward that died between two layers, the last
    layer had not finished, so the next token lookup looked like a later lookup of the same forward
    and the shortcuts added the dead forward's embedding. Same shape, so nothing was refused."""
    outer = Nested().double()
    ids = ids_for(outer.model)
    other = torch.flip(ids, dims=(1,))
    esc = es.attach(outer).double()
    randomize(esc)
    with torch.no_grad():
        expected = outer(input_ids=ids).logits
        assert not torch.allclose(expected, outer(input_ids=other).logits)
        handle = _stop_at(outer.model, fail_at)
        with pytest.raises(RuntimeError, match="out of memory"):
            (outer.model if failed_entry == "below" else outer)(input_ids=other)
        handle.remove()
        assert torch.equal(outer.model(input_ids=ids).logits, expected)
        assert torch.equal(outer.model(input_ids=other).logits, outer(input_ids=other).logits)


def test_an_unfinished_forward_in_the_loop_is_not_mistaken_for_the_next_cycle():
    """With the first layer inside the loop it runs once per cycle. Its second run in one forward
    is not a new forward, and its third run after a failure is."""
    outer = Nested(prelude=0, loop=2, coda=1).double()
    ids = ids_for(outer.model)
    other = torch.flip(ids, dims=(1,))
    esc = es.attach(outer, embedding_scale=False).double()
    assert esc.plan.invocations == (2, 2, 1)
    randomize(esc)
    with torch.no_grad():
        expected = outer(input_ids=ids).logits
        handle = _stop_at(outer.model, 2)  # dies after both cycles, before the coda
        with pytest.raises(RuntimeError, match="out of memory"):
            outer.model(input_ids=other)
        handle.remove()
        assert torch.equal(outer.model(input_ids=ids).logits, expected)


def test_a_later_lookup_of_the_failed_forward_is_not_taken_for_the_next_prompt():
    """A lookup inside a layer of the forward that failed is over when the next layer starts. It
    must not be what the next forward's first layer picks up."""
    outer = Nested().double()
    ids = ids_for(outer.model)
    other = torch.flip(ids, dims=(1,))
    esc = es.attach(outer).double()
    randomize(esc)

    def second_lookup(_module, _args, _output):
        outer.model.embed_tokens(torch.flip(other, dims=(0,)))

    with torch.no_grad():
        expected = outer(input_ids=ids).logits
        inner = outer.model.layers[1].register_forward_hook(second_lookup)
        handle = _stop_at(outer.model, 3)
        with pytest.raises(RuntimeError, match="out of memory"):
            outer.model(input_ids=other)
        handle.remove()
        inner.remove()
        assert torch.equal(outer.model(input_ids=ids).logits, expected)


def test_two_lookups_before_the_first_layer_after_a_failure_are_refused_not_guessed():
    """The module cannot tell which one is the token embedding, so it says so. ``reset()`` clears it."""
    outer = Nested().double()
    ids = ids_for(outer.model)
    other = torch.flip(ids, dims=(1,))
    esc = es.attach(outer).double()
    randomize(esc)
    with torch.no_grad():
        expected = outer(input_ids=ids).logits
        handle = _stop_at(outer.model, 2)
        with pytest.raises(RuntimeError, match="out of memory"):
            outer.model(input_ids=other)
        handle.remove()
        outer.model.embed_tokens(other)  # a lookup that belongs to no forward
        with pytest.raises(es.Refused, match="cannot be told apart"):
            outer.model(input_ids=ids)
        # The refusal forgot the stale embedding, and so does reset().
        assert torch.equal(outer.model(input_ids=ids).logits, expected)
        handle = _stop_at(outer.model, 2)
        with pytest.raises(RuntimeError, match="out of memory"):
            outer.model(input_ids=other)
        handle.remove()
        outer.model.embed_tokens(other)
        esc.reset()
        assert torch.equal(outer.model(input_ids=ids).logits, expected)


def test_a_backward_through_checkpointed_layers_does_not_look_like_a_new_forward():
    """Gradient checkpointing runs the layers again during backward, the first layer included.
    That happens after the last layer finished, so the stored embedding stays."""
    from torch.utils.checkpoint import checkpoint

    class Checkpointed(LoopedLM):
        def forward(self, input_ids=None, **_kw):
            h = self.embed_tokens(input_ids).repeat(1, 1, self.config.hc_count)
            for index in self.schedule():
                h = checkpoint(self.layers[index], h, use_reentrant=False)
            return SimpleNamespace(logits=self.readout(h))

    def grads(model_class):
        model = model_class().double()
        esc = es.attach(model).double()
        randomize(esc)
        ids = ids_for(model)
        # Two steps: the second forward follows a backward that ran every layer again.
        for _ in range(2):
            loss = model(input_ids=ids).logits.square().mean()
            found = torch.autograd.grad(loss, list(esc.parameters()))
        return found

    for plain, replayed in zip(grads(LoopedLM), grads(Checkpointed)):
        assert torch.allclose(plain, replayed, rtol=0, atol=1e-12)


def test_a_lookup_after_the_last_layer_leaves_the_checkpointed_gradients_alone():
    """A multi-token prediction head looks up the shifted tokens when the layers are done. The layers that
    checkpointing then ran again took that lookup for the token embedding, and the gradients were wrong."""
    from torch.utils.checkpoint import checkpoint

    class WithHead(LoopedLM):
        replay = False

        def forward(self, input_ids=None, **_kw):
            h = self.embed_tokens(input_ids).repeat(1, 1, self.config.hc_count)
            for index in self.schedule():
                layer = self.layers[index]
                h = checkpoint(layer, h, use_reentrant=False) if self.replay else layer(h)
            logits = self.readout(h)
            self.embed_tokens(torch.roll(input_ids, -1, 1))
            return SimpleNamespace(logits=logits)

    model = WithHead().double()
    esc = es.attach(model).double()
    randomize(esc)
    ids = ids_for(model)
    grads = []
    for model.replay in (False, True):
        loss = model(input_ids=ids).logits.logsumexp(-1).mean()
        grads.append(torch.autograd.grad(loss, list(esc.parameters())))
    for plain, replayed in zip(*grads):
        assert torch.allclose(plain, replayed, rtol=0, atol=1e-12)


def test_a_small_embedding_scale_reaches_a_bfloat16_stream():
    """1.003 is 1 in bfloat16. The scale is applied before the rounding, so the stream still moves by 0.3%."""
    model = LoopedLM(vocab=400, hidden=256, streams=2).to(torch.bfloat16)
    seen = []
    esc = es.attach(model)
    model.layers[0].register_forward_pre_hook(lambda _module, args: seen.append(args[0].double()))
    ids = torch.arange(400).unsqueeze(0)
    with torch.no_grad():
        model(input_ids=ids)
        esc.scale_delta.copy_(torch.tensor([0.003, -0.003]))
        model(input_ids=ids)
    base, scaled = (h.unflatten(-1, (2, 256)) for h in seen)
    moved = (scaled * base).sum((0, 1, 3)) / base.square().sum((0, 1, 3)) - 1
    assert moved.tolist() == pytest.approx([0.003, -0.003], rel=0.2)


# ---- the handle ----------------------------------------------------------------------------

def test_attached_returns_the_esc_of_a_model_whose_handle_was_dropped():
    model = LoopedLM()
    assert es.attached(model) is None
    es.attach(model)  # the caller keeps nothing
    with pytest.raises(es.Refused, match=r"attached\(model\) returns it"):
        es.attach(model)
    es.attached(model).remove()
    assert es.attached(model) is None and not model.embed_tokens._forward_hooks
    es.attach(model).remove()


# ---- save and load -------------------------------------------------------------------------

def _saved(tmp_path, **change):
    esc = es.attach(LoopedLM())
    randomize(esc)
    out = esc.save(str(tmp_path / "esc"))  # a str path, as argparse hands one over
    esc.remove()
    config = json.loads((out / "esc_config.json").read_text())
    (out / "esc_config.json").write_text(json.dumps({**config, **change}))
    return out


def test_save_and_load_take_a_str_path(tmp_path):
    out = _saved(tmp_path)
    model = LoopedLM()
    es.load(model, str(out)).remove()


@pytest.mark.parametrize("change", [
    {"embedding_scale": "false"},  # bool("false") is True: the scale would be attached and trained
    {"embedding_scale": 0},
    {"embedding_scale": None},
    {"eps": "1e-6"},
    {"eps": None},
    {"eps": True},                 # was read as eps 1.0
    {"layers": 5},
    {"layers": ["layers"]},
    {"layers": None},
    {"embedding": 3},
    {"streams": "1"},
    {"streams": True},
    {"streams": None},
], ids=lambda change: "{}={!r}".format(*next(iter(change.items()))))
def test_load_refuses_a_saved_field_of_the_wrong_type(tmp_path, change):
    out = _saved(tmp_path, **change)
    model = LoopedLM()
    key = next(iter(change))
    with pytest.raises(es.Refused, match=f"{key} is "):
        es.load(model, out)
    assert es.attached(model) is None
    assert all(not layer._forward_pre_hooks for layer in model.layers)
    assert not model.embed_tokens._forward_hooks and not model._forward_pre_hooks


@pytest.mark.parametrize("change", [
    lambda t: torch.full_like(t, 1e300, dtype=torch.float64),  # finite in the file, inf in the model
    lambda t: torch.ones_like(t, dtype=torch.int64),
    lambda t: torch.ones_like(t, dtype=torch.bool),
    lambda t: torch.ones_like(t, dtype=torch.complex64),       # the imaginary part was dropped
], ids=["past-float32", "int", "bool", "complex"])
def test_load_refuses_a_tensor_the_parameter_cannot_hold(tmp_path, change):
    from safetensors.torch import load_file, save_file

    out = _saved(tmp_path)
    file = str(out / "esc_model.safetensors")
    tensors = load_file(file)
    save_file({**tensors, "esc.alpha": change(tensors["esc.alpha"])}, file)
    model = LoopedLM()
    with pytest.raises(es.Refused, match="esc.alpha"):
        es.load(model, out)
    assert es.attached(model) is None and not model.embed_tokens._forward_hooks


@pytest.mark.parametrize("eps", [1e-60, 1e-40, 1e39, 0, -1e-6, float("nan"), float("inf"), True, "1e-6", None])
def test_an_eps_that_float32_cannot_hold_is_refused(eps):
    """Below float32's range eps is 0, and the norm of a zero embedding (a padding row) is 0 * inf: a
    zero-init ESC then gave NaN logits. Above it eps is inf and every shortcut is 0 for good."""
    model = LoopedLM()
    with pytest.raises(es.Refused, match="eps must be"):
        es.attach(model, eps=eps)
    assert es.attached(model) is None and not model.embed_tokens._forward_hooks


def test_the_smallest_eps_keeps_the_identity_on_a_zero_embedding():
    model = LoopedLM()
    ids = ids_for(model)
    with torch.no_grad():
        model.embed_tokens.weight[ids[0, 0]] = 0
        bare = model(input_ids=ids).logits
        es.attach(model, eps=torch.finfo(torch.float32).tiny)
        assert torch.isfinite(bare).all() and torch.equal(model(input_ids=ids).logits, bare)


def test_load_keeps_the_saved_eps_and_paths(tmp_path):
    # Saved with this eps, not edited into the config afterwards: load() refuses two files that disagree on it.
    esc = es.attach(LoopedLM(), eps=1e-3, embedding="embed_tokens")
    out = esc.save(tmp_path / "esc")
    esc.remove()
    loaded = es.load(LoopedLM(), out)
    assert loaded.eps == 1e-3 and loaded.embedding_path == "embed_tokens" and loaded.layers_path == "layers"


# ---- the plan ------------------------------------------------------------------------------

BASE = {"num_hidden_layers": 6, "hidden_size": 8}
LOOP = {"loop_prelude_layers": 2, "loop_layers": 3, "loop_coda_layers": 1, "loop_cycles": 2}
DORY = {"n_input_layers": 2, "n_recurrent_layers": 3, "n_output_layers": 1, "n_recurrent_loops": 2}


@pytest.mark.parametrize("change", [
    {"num_hidden_layers": 10 ** 30}, {"num_hidden_layers": es.MAX_COUNT + 1}, {"hidden_size": 10 ** 12},
    {"hc_count": 10 ** 9}, {**LOOP, "loop_cycles": 10 ** 18},
], ids=lambda change: next(reversed(change)))
def test_plan_refuses_a_count_no_model_has(change, tmp_path, capsys):
    """``(1,) * num_hidden_layers`` was built before anything looked at the number."""
    with pytest.raises(es.Refused, match=f"from [012] to {es.MAX_COUNT}"):
        es.plan_from_config({**BASE, **change})
    config = tmp_path / "config.json"
    config.write_text(json.dumps({**BASE, **change}))
    assert es.main(["plan", "--config", str(config)]) == es.REFUSE
    assert "refused" in json.loads(capsys.readouterr().out)


def test_plan_refuses_two_namings_that_describe_different_loops():
    same = es.plan_from_config({**BASE, **LOOP, **DORY})
    assert same.invocations == (1, 1, 2, 2, 2, 1) == es.plan_from_config({**BASE, **LOOP}).invocations
    with pytest.raises(es.Refused, match="two different loops"):
        es.plan_from_config({**BASE, **LOOP, **DORY, "n_recurrent_loops": 3})
    with pytest.raises(es.Refused, match="two different loops"):
        es.plan_from_config({**BASE, **LOOP, **DORY, "n_input_layers": 1, "n_recurrent_layers": 4})


@pytest.mark.parametrize("nested", [False, True])
def test_plan_refuses_a_glm_loop_config_that_names_no_loop(nested):
    """It was planned as 6 layers that run once each. ``loop_quant`` refuses the same config."""
    def config(**loop):
        text = {**BASE, "model_type": "glm_loop_text", **loop}
        return {"model_type": "glm_loop", "text_config": text} if nested else text

    with pytest.raises(es.Refused, match="must name its loop"):
        es.plan_from_config(config())
    assert es.plan_from_config(config(**LOOP)).invocations == (1, 1, 2, 2, 2, 1)


# ---- the command line ----------------------------------------------------------------------

def test_diagnose_sums_in_float64_on_the_cpu_only():
    """Metal has no float64. This stands in for the device: it refuses a float64 tensor made from anything
    that did not come out of ``.cpu()``."""
    from torch.overrides import TorchFunctionMode

    from test_esc_skip import examples_for, loss_fn

    class NoFloat64(TorchFunctionMode):
        def __init__(self):
            super().__init__()
            self.on_cpu = []

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if (func is torch.Tensor.double or func is torch.zeros_like and kwargs.get("dtype") is torch.float64) and not any(
                    args[0] is t for t in self.on_cpu):
                raise TypeError("Cannot convert a MPS Tensor to float64 dtype")
            out = func(*args, **kwargs)
            if func is torch.Tensor.cpu:
                self.on_cpu.append(out)
            return out

    model = LoopedLM(streams=2)
    esc = es.attach(model)
    want = es.diagnose(model, esc, examples_for(model), loss_fn)
    with NoFloat64():
        assert es.diagnose(model, esc, examples_for(model), loss_fn) == want


@pytest.mark.parametrize("dtype", ["float23", "int64", "nn"])
def test_diagnose_refuses_a_dtype_before_it_reads_a_model(dtype, tmp_path, capsys):
    pytest.importorskip("gen81_train")
    corpus = tmp_path / "rows.jsonl"
    corpus.write_text('{"text": "x"}\n')
    assert es.main(["diagnose", "--model", str(tmp_path / "none"), "--corpus", str(corpus),
                    "--out", str(tmp_path / "r.json"), "--device", "cpu", "--dtype", dtype]) == es.REFUSE
    assert "--dtype" in json.loads(capsys.readouterr().out)["refused"]


def test_diagnose_passes_the_embedding_path_to_attach(tmp_path, monkeypatch):
    """``attach`` takes ``embedding=``, and a model whose ``get_input_embeddings()`` is not the
    token table needs it. The command had no way to give it."""
    gen81 = pytest.importorskip("gen81_train")
    model = LoopedLM()
    ids = ids_for(model)
    seen, real = {}, es.attach

    def attach(model, **kwargs):
        seen.update(kwargs)
        return real(model, **kwargs)

    monkeypatch.setattr(es, "attach", attach)
    monkeypatch.setattr(gen81, "read_jsonl", lambda _path: [{"text": "x"}])
    monkeypatch.setattr(gen81, "load_model", lambda *_a, **_kw: model)
    monkeypatch.setattr(gen81, "_tokenizer", lambda _source: None)
    monkeypatch.setattr(gen81, "encode_rows", lambda *_a: [{"ids": ids}])
    monkeypatch.setattr(gen81, "_example_tensors", lambda example, _device: example)
    monkeypatch.setattr(gen81, "_device_of", lambda _model: torch.device("cpu"))

    def loss(model, example):
        logits = model(input_ids=example["ids"]).logits
        return logits.square().mean(), example["ids"].numel()

    monkeypatch.setattr(gen81, "make_loss_fns", lambda _device: (loss, None))
    out = tmp_path / "receipt.json"
    code = es.main(["diagnose", "--model", str(tmp_path), "--corpus", str(tmp_path / "rows.jsonl"),
                    "--out", str(out), "--embedding", "embed_tokens", "--layers", "layers"])
    assert code == 0 and seen["embedding"] == "embed_tokens" and seen["layers"] == "layers"
    assert json.loads(out.read_text())["plan"]["modules"] == 5
    es.attached(model).remove()
