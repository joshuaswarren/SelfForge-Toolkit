"""Tests for scripts/depth_distill.py (Dory2.0 depth distillation, WB #322)."""
import copy
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import depth_distill as dd
import lt2
import mopd
from full_vocab_opd import OPDConfig

V, K = 11, 4
OK = mopd.TeacherAudit("self@4", 1.0, 1.0, 8.0, 1.0)


@pytest.fixture(autouse=True)
def one_thread():
    """Tiny ops on many threads take minutes on a busy host."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def hidden(model):
    return lambda ids, loops: model.forward_hidden(ids, n_loops=loops)


@pytest.fixture
def setup():
    torch.manual_seed(0)
    model = lt2.LoopedTransformerHybrid(V, d_model=16, n_heads=2, n_loops=K, max_len=16)
    ids = torch.randint(0, V, (3, 8))
    labels = ids.clone()
    labels[:, :3] = -100  # the prompt
    return model, ids, labels, dd.FrozenTop(model, hidden(model), K, ids)


def loss_of(setup, loops, **kw):
    model, ids, labels, frozen = setup
    return dd.depth_distill_loss(model, frozen, ids, labels, loops, audit=OK, **kw)


def logp(model, ids, loops):
    return torch.log_softmax(model.head(model.forward_hidden(ids, n_loops=loops)).float(), -1)


def step(model, scale=0.3):
    with torch.no_grad():
        for p in model.parameters():
            p.add_(scale * torch.randn_like(p))


# ------------------------------------------------------------------- schedule

def test_teacher_schedules():
    assert dd.teacher_of(1, 4, "top") == (4, True)
    assert [dd.teacher_of(k, 4, "ladder") for k in (1, 2, 3)] == [(2, False), (3, False), (4, True)]
    for bad in (0, 4, 5):
        with pytest.raises(ValueError, match="student loops"):
            dd.teacher_of(bad, 4, "top")
    with pytest.raises(ValueError, match="schedule"):
        dd.teacher_of(1, 4, "sideways")


def test_lt2_loop_override_matches_a_model_built_with_that_count(setup):
    model, ids, *_ = setup
    other = lt2.LoopedTransformerHybrid(V, d_model=16, n_heads=2, n_loops=2, max_len=16)
    other.load_state_dict(model.state_dict())
    assert torch.equal(model.head(model.forward_hidden(ids, n_loops=2)), other(ids))
    assert torch.equal(model(ids), model.head(model.forward_hidden(ids)))
    with pytest.raises(ValueError, match="n_loops"):
        model.forward_hidden(ids, n_loops=0)


# ------------------------------------------------------------- frozen teacher

def test_frozen_top_ignores_training_and_restores_live_weights(setup):
    model, ids, _, frozen = setup
    before = model.forward_hidden(ids, n_loops=K).detach()
    step(model)
    live = copy.deepcopy(model.state_dict())
    assert torch.equal(frozen.hidden(ids), before)
    assert all(torch.equal(v, live[k]) for k, v in model.state_dict().items())
    frozen.verify()


def test_live_weights_come_back_when_the_teacher_pass_fails(setup):
    model, _, _, frozen = setup
    step(model)
    live = copy.deepcopy(model.state_dict())
    with pytest.raises(IndexError):
        frozen.hidden(torch.full((1, 4), V + 5))
    assert all(torch.equal(v, live[k]) for k, v in model.state_dict().items())


def test_only_trainable_weights_are_copied_and_a_base_edit_is_caught():
    torch.manual_seed(1)
    model = lt2.LoopedTransformerHybrid(V, d_model=16, n_heads=2, n_loops=K, max_len=16)
    model.requires_grad_(False)
    model.looped.block.mlp[0].weight.requires_grad_(True)
    ids = torch.randint(0, V, (2, 6))
    frozen = dd.FrozenTop(model, hidden(model), K, ids)
    assert frozen.extra_elements == model.looped.block.mlp[0].weight.numel()
    with torch.no_grad():
        model.embed.weight.add_(0.5)  # shared with the teacher, so it drifts
    with pytest.raises(mopd.TeacherDriftError):
        frozen.verify()


def test_frozen_top_needs_something_to_train():
    model = lt2.LoopedTransformerHybrid(V, d_model=16, n_heads=2).requires_grad_(False)
    with pytest.raises(ValueError, match="no trainable"):
        dd.FrozenTop(model, hidden(model), K, torch.zeros(1, 4, dtype=torch.long))


def test_teacher_runs_without_dropout_and_training_mode_is_restored():
    torch.manual_seed(2)
    model = lt2.LoopedTransformerHybrid(V, d_model=16, n_heads=2, n_loops=K, max_len=16)
    model.looped.block.mlp.append(torch.nn.Dropout(0.5))
    model.train()
    model.norm.eval()
    ids = torch.randint(0, V, (2, 6))
    frozen = dd.FrozenTop(model, hidden(model), K, ids)  # raises if the probe is random
    assert torch.equal(frozen.hidden(ids), frozen.hidden(ids))
    assert model.training and model.looped.training and not model.norm.training


# ----------------------------------------------------------------------- loss

@pytest.mark.parametrize("schedule", ["top", "ladder"])
def test_sampled_loss_is_the_published_formula(setup, schedule):
    model, ids, labels, frozen = setup
    start = copy.deepcopy(model)
    step(model, 0.05)
    loss, stats = loss_of(setup, 1, schedule=schedule, clip=1e9)
    teacher_model, teacher_loops = (start, 4) if schedule == "top" else (model, 2)
    target = ids[:, 1:].unsqueeze(-1)
    student = logp(model, ids, 1)[:, :-1].gather(-1, target).squeeze(-1)
    teacher = logp(teacher_model, ids, teacher_loops)[:, :-1].gather(-1, target).squeeze(-1)
    mask = labels[:, 1:] != -100
    delta = (teacher - student).detach()
    assert loss.item() == pytest.approx(-(delta * student)[mask].mean().item(), abs=1e-5)
    assert stats["teacher_loops"] == teacher_loops
    assert stats["teacher_frozen"] is (schedule == "top")
    assert stats["mean_advantage"] == pytest.approx(delta[mask].mean().item(), abs=1e-5)


def test_sampled_gradient_is_the_reverse_kl_gradient_in_expectation():
    """Enumerate every next token: sum_y p(y) * grad(loss_y) == grad KL(p_k || p_K)."""
    torch.manual_seed(3)
    model = lt2.LoopedTransformerHybrid(V, d_model=16, n_heads=2, n_loops=K, max_len=16).double()
    prompt = torch.randint(0, V, (1, 4))
    frozen = dd.FrozenTop(model, hidden(model), K, prompt)
    step(model, 0.05)
    ids = torch.cat([prompt.expand(V, -1), torch.arange(V).unsqueeze(1)], 1)
    probs = logp(model, prompt, 1)[0, -1].exp().detach()
    total = [torch.zeros_like(p) for p in model.parameters()]
    for y in range(V):
        labels = torch.full((1, 5), -100)
        labels[0, -1] = y
        loss, _ = dd.depth_distill_loss(model, frozen, ids[y:y + 1], labels, 1, audit=OK, clip=1e9)
        grads = torch.autograd.grad(loss, list(model.parameters()), allow_unused=True)
        total = [t + probs[y] * g if g is not None else t for t, g in zip(total, grads)]
    labels = torch.full((1, 5), -100)
    labels[0, -1] = 0
    exact, _ = dd.depth_distill_loss(model, frozen, ids[:1], labels, 1, audit=OK,
                                     divergence="reverse_kl")
    grads = torch.autograd.grad(exact, list(model.parameters()), allow_unused=True)
    for got, want in zip(total, grads):
        assert torch.allclose(got, want if want is not None else torch.zeros_like(got), atol=1e-5)


def test_full_vocab_loss_uses_the_frozen_head(setup):
    model, ids, labels, _ = setup
    start = copy.deepcopy(model)
    with torch.no_grad():
        model.head.weight.add_(torch.randn_like(model.head.weight))
    loss, _ = loss_of(setup, 2, divergence="reverse_kl")
    p, q = logp(model, ids, 2)[:, :-1], logp(start, ids, K)[:, :-1]
    kl = (p.exp() * (p - q)).sum(-1)[labels[:, 1:] != -100].mean()
    assert loss.item() == pytest.approx(kl.item(), abs=1e-5)


@pytest.mark.parametrize("divergence", ["sampled", "reverse_kl"])
def test_prompt_tokens_do_not_train(setup, divergence):
    model, ids, labels, _ = setup
    base, _ = loss_of(setup, 1, divergence=divergence)
    model_, ids_, _, frozen = setup
    more = ids.clone()
    more[:, :2] = -100
    other, _ = dd.depth_distill_loss(model_, frozen, ids_, more, 1, audit=OK, divergence=divergence)
    assert base.item() != other.item()
    with pytest.raises(ValueError, match="no completion tokens"):
        dd.depth_distill_loss(model_, frozen, ids_, torch.full_like(ids, -100), 1, audit=OK)


def test_flagged_self_teacher_is_refused(setup):
    model, ids, labels, frozen = setup
    bad = mopd.TeacherAudit("self@4", 1.0, 0.0, 8.0, 1.0, flagged=True)
    for divergence in ("sampled", "reverse_kl"):
        with pytest.raises(ValueError, match="reward-hacked"):
            dd.depth_distill_loss(model, frozen, ids, labels, 1, audit=bad, divergence=divergence)


def test_opd_config_divergence_must_agree(setup):
    with pytest.raises(ValueError, match="divergence"):
        loss_of(setup, 1, divergence="nope")


# ----------------------------------------------------------------- end to end

def mean_kl(model, top, ids, loops):
    p, q = logp(model, ids, loops), logp(top, ids, K)
    return (p.exp() * (p - q)).sum(-1).mean().item()


@pytest.mark.parametrize("schedule, divergence", [
    ("top", "sampled"), ("ladder", "sampled"), ("top", "reverse_kl")])
def test_shallow_loops_move_towards_the_deep_model(schedule, divergence):
    torch.manual_seed(4)
    model = lt2.LoopedTransformerHybrid(V, d_model=16, n_heads=2, n_loops=K, max_len=12)
    start = copy.deepcopy(model)
    held_out = torch.randint(0, V, (16, 10))
    before = [mean_kl(model, start, held_out, k) for k in (1, 2, 3)]
    frozen = dd.FrozenTop(model, hidden(model), K, held_out[:2])
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    rng = torch.Generator().manual_seed(5)
    for i in range(150):
        loops = 1 + i % (K - 1)
        prompt = torch.randint(0, V, (16, 2), generator=rng)
        ids, labels = dd.sample(model, hidden(model), prompt, loops, 8, generator=rng)
        loss, _ = dd.depth_distill_loss(model, frozen, ids, labels, loops, audit=OK,
                                        schedule=schedule, divergence=divergence)
        opt.zero_grad()
        loss.backward()
        opt.step()
    frozen.verify()
    after = [mean_kl(model, start, held_out, k) for k in (1, 2, 3)]
    assert after[0] < 0.7 * before[0]
    assert sum(after) < sum(before)


def test_sample_stops_at_eos_and_masks_prompt_and_padding():
    torch.manual_seed(6)
    model = lt2.LoopedTransformerHybrid(V, d_model=16, n_heads=2, n_loops=K, max_len=40)
    prompt = torch.randint(1, V, (8, 3))
    ids, labels = dd.sample(model, hidden(model), prompt, 1, 30, eos_id=0,
                            generator=torch.Generator().manual_seed(7))
    assert torch.equal(ids[:, :3], prompt) and (labels[:, :3] == -100).all()
    for row, lab in zip(ids[:, 3:], labels[:, 3:]):
        stop = (row == 0).nonzero()
        if len(stop):
            first = int(stop[0])
            assert lab[first] == 0  # the stop token itself is trained
            assert (lab[first + 1:] == -100).all()
        kept = lab != -100
        assert torch.equal(lab[kept], row[kept])


def test_blockwise_config_is_passed_through(setup):
    wide, _ = loss_of(setup, 1, divergence="reverse_kl")
    small, _ = loss_of(setup, 1, divergence="reverse_kl",
                       config=OPDConfig(token_chunk_size=2, vocab_tile_size=3))
    assert small.item() == pytest.approx(wide.item(), abs=1e-5)
