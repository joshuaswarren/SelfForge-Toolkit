"""Embedding lookups that belong to no layer, and the call below the attached model that follows them (WB #330).

A call that enters below the attached model fires no reset, so the first layer has to take the lookup before
it for the new prompt's token embedding. After a forward that finished, the module kept only the first lookup
it saw. That was the wrong one whenever something else had looked up an embedding since the layers ran: a
multi-token prediction head, or a caller reading the table. The next call below then added the previous
prompt's embedding to every layer, at the same shape, and said nothing. Each test here failed before the fix.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import esc_skip as es  # noqa: E402

torch = pytest.importorskip("torch")
from test_esc_skip import LoopedLM, Nested, build_qwen4, ids_for, randomize  # noqa: E402


class HeadOutside(Nested):
    """The attached model looks up the shifted tokens after its decoder, as a multi-token prediction head does."""

    fail_after_the_head = False

    def forward(self, input_ids=None, **kwargs):
        out = self.model(input_ids=input_ids, **kwargs)
        self.model.embed_tokens(torch.roll(input_ids, -1, 1))
        if self.fail_after_the_head:
            raise RuntimeError("the loss could not be computed, say")
        return out


class HeadInside(LoopedLM):
    """The same head inside the decoder, so a call below the attached model runs it too."""

    def forward(self, input_ids=None, **kwargs):
        out = super().forward(input_ids=input_ids, **kwargs)
        self.embed_tokens(torch.roll(input_ids, -1, 1))
        return out


class NestedHead(Nested):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.model = HeadInside()
        self.config = self.model.config


def _attached(outer):
    outer = outer.double()
    ids = ids_for(outer.model)
    other = torch.flip(ids, dims=(1,))
    esc = es.attach(outer).double()
    randomize(esc)
    with torch.no_grad():
        expected = outer(input_ids=ids).logits
        assert not torch.allclose(expected, outer(input_ids=other).logits)
    return outer, esc, ids, other, expected


def test_a_lookup_after_the_layers_is_not_the_token_embedding_of_the_next_call_below():
    """The head's lookup was the first one after the layers, so it was kept and the new prompt's was dropped."""
    outer, _esc, ids, other, expected = _attached(HeadOutside())
    with torch.no_grad():
        outer(input_ids=other)
        assert torch.equal(outer.model(input_ids=ids).logits, expected)
        assert torch.equal(outer.model(input_ids=other).logits, outer(input_ids=other).logits)


def test_a_forward_that_fails_after_its_head_leaves_no_lookup_behind():
    outer, _esc, ids, other, expected = _attached(HeadOutside())
    with torch.no_grad():
        outer.fail_after_the_head = True
        with pytest.raises(RuntimeError, match="could not be computed"):
            outer(input_ids=other)
        outer.fail_after_the_head = False
        assert torch.equal(outer.model(input_ids=ids).logits, expected)


def test_a_copy_of_the_model_drops_its_own_late_lookups():
    outer, _esc, ids, other, expected = _attached(HeadOutside())
    twin = copy.deepcopy(outer)
    with torch.no_grad():
        twin(input_ids=other)
        outer(input_ids=ids)
        assert torch.equal(twin.model(input_ids=ids).logits, expected)
    es.attached(twin).remove()
    assert not twin._forward_hooks and not twin._forward_pre_hooks and outer._forward_hooks


@pytest.mark.parametrize("stray", ["before the call", "inside the call"])
def test_a_call_below_after_a_lookup_that_is_no_token_embedding_is_refused_not_guessed(stray):
    """After a forward that finished, as after one that failed: two lookups reach the first layer, and the module
    cannot tell which is the prompt's. It used to take the first. That is the caller's own read of the table when
    it comes before the call, and the previous prompt went into the shortcuts."""
    outer, esc, ids, other, expected = _attached(Nested())

    def read_the_table(_module, _args):
        outer.model.embed_tokens(other)

    with torch.no_grad():
        outer(input_ids=other)
        if stray == "before the call":
            outer.model.embed_tokens(other)
            handle = None
        else:  # a second table read between the token lookup and the first layer
            handle = outer.model.layers[0].register_forward_pre_hook(read_the_table, prepend=True)
        with pytest.raises(es.Refused, match="cannot be told apart"):
            outer.model(input_ids=ids)
        if handle is not None:
            handle.remove()
        # The refusal forgot the stored embedding, so the next call starts clean. So does reset().
        assert torch.equal(outer.model(input_ids=ids).logits, expected)
        outer.model.embed_tokens(other)
        esc.reset()
        assert torch.equal(outer.model(input_ids=ids).logits, expected)
        # The model that was attached resets itself, whatever was looked up since.
        outer.model.embed_tokens(other)
        assert torch.equal(outer(input_ids=ids).logits, expected)


def test_a_head_below_the_attached_model_is_refused_on_the_next_call_below():
    """Nothing says where a forward ends when it is entered below the attached model. The head's lookup and the
    next prompt's both wait for the first layer, and the head's used to win."""
    outer, esc, ids, other, expected = _attached(NestedHead())
    with torch.no_grad():
        assert torch.equal(outer(input_ids=ids).logits, expected)  # through the attached model: its own prompt
        assert torch.equal(outer.model(input_ids=ids).logits, expected)  # the first call below: one lookup
        with pytest.raises(es.Refused, match="cannot be told apart"):
            outer.model(input_ids=other)
        outer.model(input_ids=other)
        esc.reset()
        assert torch.equal(outer.model(input_ids=ids).logits, expected)


def test_layers_checkpointed_as_one_segment_replay_the_token_embedding():
    """A backward through one checkpoint of the whole stack runs the first layer first. The head's lookup was
    still waiting, so the replayed layers got the shifted tokens and the gradients were wrong."""
    from torch.utils.checkpoint import checkpoint

    class OneSegment(LoopedLM):
        replay = False

        def stack(self, h):
            for index in self.schedule():
                h = self.layers[index](h)
            return h

        def forward(self, input_ids=None, **_kw):
            h = self.embed_tokens(input_ids).repeat(1, 1, self.config.hc_count)
            h = checkpoint(self.stack, h, use_reentrant=False) if self.replay else self.stack(h)
            logits = self.readout(h)
            self.embed_tokens(torch.roll(input_ids, -1, 1))
            return SimpleNamespace(logits=logits)

    model = OneSegment().double()
    esc = es.attach(model).double()
    randomize(esc)
    ids = ids_for(model)
    grads = []
    for model.replay in (False, True):
        loss = model(input_ids=ids).logits.logsumexp(-1).mean()
        grads.append(torch.autograd.grad(loss, list(esc.parameters())))
    for plain, replayed in zip(*grads):
        assert torch.allclose(plain, replayed, rtol=0, atol=1e-12)


def test_the_real_qwen4_reads_its_table_once_so_a_call_below_is_still_served():
    """The refusal above is for two lookups. Qwen4 in transformers makes one, with or without a call above it."""
    model = build_qwen4()
    ids = torch.randint(0, 512, (2, 9), generator=torch.Generator().manual_seed(3))
    other = torch.flip(ids, dims=(1,))
    randomize(es.attach(model))
    with torch.no_grad():
        expected = model(input_ids=ids).logits
        model(input_ids=other)
        for _ in range(2):  # after a call above, and after a call below
            assert torch.equal(model.lm_head(model.model(input_ids=ids).last_hidden_state), expected)
            assert not torch.equal(model.lm_head(model.model(input_ids=other).last_hidden_state), expected)


def test_remove_takes_the_hooks_off_the_attached_model_too():
    outer = Nested()
    esc = es.attach(outer)
    assert outer._forward_hooks and outer._forward_pre_hooks
    esc.remove()
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in outer.modules())
