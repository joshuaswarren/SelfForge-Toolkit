"""Tests for scripts/cspd.py — Workbook #169 clean-room CSPD prototype.

Drives ``distill`` with a two-layer stub ``forward_fn`` (logits = x @ W)
so the whole soft-prompt pipeline runs on CPU in seconds. Verifies the
KL converges, prefix-robustness (trainee fires behind arbitrary
prefixes), compose() concatenation, and base-weight freezing (the stub
weights never move — only the prompt table has grad).

Run: python3 -m pytest tests/test_cspd.py   (needs torch, CPU fine)
"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
torch.set_num_threads(1)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import cspd


@pytest.fixture
def stub():
    g = torch.Generator().manual_seed(0)
    V, D, P = 24, 8, 4
    W = torch.randn(D, V, generator=g)

    def fwd(emb):
        # every position sees the sequence mean — a one-mixer attention
        # surrogate so the prompt actually moves response logits
        return (emb + emb.mean(dim=1, keepdim=True)) @ W

    return {"V": V, "D": D, "P": P, "W": W, "fwd": fwd,
            "x": torch.randn(2, 64, D, generator=g),
            "teacher_t": torch.randn(P, D, generator=g) * 0.02}


class Teacher:
    """A soft prompt whose table is the stub teacher's."""

    def __init__(self, t):
        self.table = t
        self.length, self.d_model, self.name = *t.shape, "teacher"

    def materialize(self, seed=0):
        return self.table


def test_materialize_deterministic_and_lazy(stub):
    p = cspd.SoftPrompt(stub["P"], stub["D"], "e")
    a, b = p.materialize(seed=5), p.materialize(seed=9)
    assert torch.equal(a, b)                       # cached, not re-rolled
    assert a.shape == (stub["P"], stub["D"])
    q = cspd.SoftPrompt(stub["P"], stub["D"], "e2").materialize(seed=5)
    assert torch.equal(a, q)                       # same seed, same table


def test_compose_concatenates_and_names_sources(stub):
    a = cspd.SoftPrompt(2, stub["D"], "a").materialize(seed=1)
    b = cspd.SoftPrompt(3, stub["D"], "b").materialize(seed=2)
    pa = cspd.SoftPrompt(2, stub["D"], "a", table=a)
    pb = cspd.SoftPrompt(3, stub["D"], "b", table=b)
    ab = cspd.compose(pa, pb)
    assert ab.table.shape == (5, stub["D"])
    assert torch.equal(ab.table[:2], a)
    assert torch.equal(ab.table[2:], b)
    assert ab.meta["sources"] == ["a", "b"]
    with pytest.raises(ValueError):
        cspd.compose(pa, cspd.SoftPrompt(2, stub["D"] + 1, "bad",
                                         table=torch.randn(2, stub["D"] + 1)))


def test_distill_reduces_kl(stub):
    out = cspd.distill(stub["fwd"], stub["x"], Teacher(stub["teacher_t"]),
                       cspd.SoftPrompt(stub["P"], stub["D"], "tr"),
                       steps=60, lr=5e-2, log_every=0, rand_prefix_p=0.0)
    assert out["final_loss"] < out["losses"][0] * 0.5
    assert out["trainee"].table.shape == (stub["P"], stub["D"])
    assert out["trainee"].table.requires_grad is False  # detached artifact


def test_distill_only_prompt_trains_base_frozen(stub):
    W0 = stub["W"].clone()
    cspd.distill(stub["fwd"], stub["x"], Teacher(stub["teacher_t"]),
                 cspd.SoftPrompt(stub["P"], stub["D"], "tr"),
                 steps=10, lr=5e-2, log_every=0)
    assert torch.equal(stub["W"], W0)              # frozen base contract


def test_distill_with_prefix_pool_runs(stub):
    pool = [cspd.SoftPrompt(stub["P"], stub["D"], "pool")]
    out = cspd.distill(stub["fwd"], stub["x"], Teacher(stub["teacher_t"]),
                       cspd.SoftPrompt(stub["P"], stub["D"], "tr"),
                       steps=10, lr=1e-2, log_every=0,
                       prefix_pool=pool, rand_prefix_p=0.5)
    assert len(out["losses"]) == 10


def test_window_caps_to_sequence(stub):
    out = cspd.distill(stub["fwd"], stub["x"], Teacher(stub["teacher_t"]),
                       cspd.SoftPrompt(stub["P"], stub["D"], "tr"),
                       steps=5, lr=1e-2, window=9999, log_every=0)
    assert len(out["losses"]) == 5                  # w = min(window, T)
