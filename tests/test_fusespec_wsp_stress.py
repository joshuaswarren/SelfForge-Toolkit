"""Stress tests for the FuseSpec components (WB #328) and the WSP depth strata (WB #326).

Every expected value is known before the code runs: a closed-form loss minimum,
a deterministic token chain, or the hand-built retriever of bench_wsp_gates.
The equation-level tests are in test_fusespec_components.py and test_wsp_edit.py.
"""
from __future__ import annotations

import copy
import dataclasses
import math
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import bench_wsp_gates as bench
import fusespec_components as fs
import wsp_edit as wsp

LAYOUTS = [
    {"positions_per_block": 7, "anchor_slots": 0},  # LiteTree rows
    {"positions_per_block": 8, "anchor_slots": 1},  # DFlash2 rows
]


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


# --- convergence of the TV + CE loss -----------------------------------------


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(("w_tv", "w_ce"), [(2.7, 0.3), (0.3, 2.7)])
def test_loss_converges_to_its_exact_minimum(layout, w_tv, w_ce):
    """Moving mass onto the target costs ``w_tv`` and earns ``w_ce / q_t``, so the
    best draft is the teacher itself, with the target raised to ``w_ce / w_tv``.
    The bigram terms have the same optimum over the candidates, except that their
    CE is averaged over fewer tokens, which raises the target further."""
    torch.manual_seed(5)
    seq, vocab, top_k = 2 * layout["positions_per_block"], 6, 4
    teachers = [2 * torch.randn(1, seq, vocab) for _ in range(2)]
    targets = [torch.randint(0, vocab, (1, seq)) for _ in range(2)]
    masks = [torch.ones(1, seq), (torch.arange(seq) % 3 > 0).float()[None]]
    candidates = [torch.rand(1, seq, vocab).topk(top_k).indices for _ in range(2)]
    drafts = [torch.zeros(1, seq, vocab, requires_grad=True) for _ in range(2)]
    scores = [torch.zeros(1, seq, top_k, requires_grad=True) for _ in range(2)]

    draft_rows, bigram_rows = [], []  # (position weight, teacher probability of the target)
    for teacher, target, mask, ids in zip(teachers, targets, masks, candidates):
        for i in range(seq):
            j = i % layout["positions_per_block"] - layout["anchor_slots"]
            if j < 0 or not mask[0, i]:
                continue
            weight, t = math.exp(-j / 7), target[0, i]
            draft_rows.append((weight, teacher[0, i].softmax(-1)[t].item()))
            if t in ids[0, i]:
                among = teacher[0, i, ids[0, i]].softmax(-1)
                bigram_rows.append((weight, among[ids[0, i] == t].item()))
    valid, hits = len(draft_rows), len(bigram_rows)
    minimum = 0.0
    for rows, count in ((draft_rows, valid), (bigram_rows, hits)):
        raised = min(w_ce / count / (w_tv / valid), 1.0)
        for weight, p in rows:
            q = max(p, raised)
            minimum += weight * (w_tv / valid * (q - p) - w_ce / count * math.log(q))
    assert 0 < hits < valid
    assert min(draft_rows, key=lambda r: r[1])[1] < 1 / 9 < max(draft_rows, key=lambda r: r[1])[1]

    optimizer = torch.optim.Adam([*drafts, *scores], lr=0.1)
    schedule = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.996)
    losses = []
    for _ in range(1500):
        optimizer.zero_grad()
        loss, _ = fs.two_round_loss(
            [fs.DraftRound(*parts) for parts in
             zip(drafts, teachers, targets, masks, candidates, scores)],
            **layout, w_tv=w_tv, w_ce=w_ce)
        loss.backward()
        optimizer.step()
        schedule.step()
        losses.append(loss.item())
    assert min(losses) >= minimum - 1e-5
    assert losses[-1] <= minimum + 0.01 * (losses[0] - minimum)


VOCAB = 12


class ToyDrafter(nn.Module):
    """Drafts a whole block from the query embeddings and the token before it."""

    def __init__(self, slots: int, hidden: int = 32):
        super().__init__()
        self.embed = nn.Parameter(torch.randn(VOCAB, hidden), requires_grad=False)
        self.slot = nn.Parameter(torch.randn(slots, hidden))
        self.body = nn.Sequential(nn.Linear(hidden, 96), nn.SiLU(), nn.Linear(96, hidden))
        self.head = fs.BigramCorrectionHead(hidden, top_k=4)

    def forward(self, queries, prev_token):
        hidden = self.body(queries + self.slot + self.embed[prev_token][:, None])
        logits = hidden @ self.embed.T
        return logits, *self.head.propose(hidden, logits, prev_token, self.embed, self.embed)


def _chain(start: torch.Tensor, length: int) -> torch.Tensor:
    """The verifier's trajectory: always 5 tokens further round a 12-token ring."""
    return (start[:, None] + 5 * torch.arange(1, length + 1)) % VOCAB


def _draft_rounds(model, start, layout, rounds):
    """Draft, accept, carry, draft again. Returns the DraftRounds and the shifts."""
    slots = layout["positions_per_block"] - layout["anchor_slots"]
    prev, mask_embed = start, torch.zeros(model.embed.shape[1])
    queries = mask_embed.expand(len(start), slots, -1)

    def pad(x):
        return torch.cat([x.new_zeros(len(x), layout["anchor_slots"], *x.shape[2:]), x], 1)

    out, shifts = [], []
    for _ in range(rounds):
        logits, tokens, ids, scores = model(queries, prev)
        target = _chain(prev, slots + 1)  # one more: the bonus token
        supervised = torch.ones(len(start), slots)
        out.append(fs.DraftRound(
            pad(logits), pad(8.0 * nn.functional.one_hot(target[:, :slots], VOCAB).float()),
            pad(target[:, :slots]), torch.cat([torch.zeros(len(start), layout["anchor_slots"]),
                                               supervised], 1), pad(ids), pad(scores)))
        shift = fs.next_round_shift(tokens, target[:, :slots], supervised)
        shifts.append(shift)
        prev = target.gather(1, shift[:, None] - 1).squeeze(1)
        queries = fs.draft_tail_carry(logits, shift, model.embed, mask_embed)
    return out, torch.stack(shifts)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_two_round_training_learns_to_accept_whole_blocks(layout):
    torch.manual_seed(6)
    slots = layout["positions_per_block"] - layout["anchor_slots"]
    model, every_start = ToyDrafter(slots), torch.arange(VOCAB)
    before = _draft_rounds(model, every_start, layout, 2)[1].float().mean()
    assert before < 2.5  # an untrained drafter gets about one token through
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    # Stop at the first success. At a constant rate Adam briefly loses it again now and
    # then, at a step that depends on the CPU's rounding, so a fixed last step is flaky.
    for step in range(500):
        optimizer.zero_grad()
        fs.two_round_loss(_draft_rounds(model, every_start, layout, 2)[0], **layout)[0].backward()
        optimizer.step()
        if step % 10 == 9:
            # five chained rounds: the carry feeds the drafter its own tail each time
            _, shifts = _draft_rounds(model, every_start, layout, 5)
            if (shifts == slots + 1).all():
                return
    pytest.fail(f"whole blocks were never accepted in 500 steps; last shifts {shifts.tolist()}")


def test_the_bigram_head_alone_learns_what_the_draft_cannot_know():
    """The draft sees the same state in every slot. Only the previous token tells
    the next one, so every accepted token comes from the head."""
    torch.manual_seed(7)
    slots, hidden = 5, 16
    layout = {"positions_per_block": slots, "anchor_slots": 0}
    start, embed = torch.arange(VOCAB), torch.randn(VOCAB, hidden)
    target = _chain(start, slots)
    state = torch.randn(hidden).expand(VOCAB, slots, hidden)
    logits = 0.1 * (state @ embed.T)
    head = fs.BigramCorrectionHead(hidden)
    ones = torch.ones(VOCAB, slots)

    def step():
        tokens, ids, scores = head.propose(state, logits, start, embed, embed)
        teacher = 8.0 * nn.functional.one_hot(target, VOCAB).float()
        r = fs.DraftRound(logits, teacher, target, ones, ids, scores)
        return *fs.two_round_loss([r, r], **layout), fs.next_round_shift(tokens, target, ones)

    _, first, shift = step()
    assert shift.float().mean() < 2.0
    optimizer = torch.optim.Adam(head.parameters(), lr=3e-3)
    for _ in range(500):  # to the first success, as above
        optimizer.zero_grad()
        loss, last, shift = step()
        assert (last["draft_tv"], last["draft_ce"]) == (first["draft_tv"], first["draft_ce"])
        if (shift == slots + 1).all() and all(
                last[term] < 0.05 * first[term] for term in ("bigram_tv", "bigram_ce")):
            return
        loss.backward()
        optimizer.step()
    pytest.fail(f"the head never learned the chain in 500 steps: {last}, shifts {shift.tolist()}")


# --- slots and candidates the loss must not read -----------------------------


def _round(seed: int, layout, vocab: int = 20, top_k: int = 6) -> fs.DraftRound:
    generator = torch.Generator().manual_seed(seed)
    seq = 2 * layout["positions_per_block"]
    logits = torch.randn(1, seq, vocab, generator=generator)
    mask = torch.ones(1, seq)
    mask[0, 3::5] = 0
    return fs.DraftRound(
        logits, torch.randn(1, seq, vocab, generator=generator),
        torch.randint(0, vocab, (1, seq), generator=generator), mask,
        logits.topk(top_k).indices, torch.randn(1, seq, top_k, generator=generator))


def _loss_and_grads(rounds, layout):
    rounds = [dataclasses.replace(r, draft_logits=r.draft_logits.clone().requires_grad_(),
                                  bigram_scores=r.bigram_scores.clone().requires_grad_())
              for r in rounds]
    loss, stats = fs.two_round_loss(rounds, **layout)
    loss.backward()
    return loss.detach(), stats, [g for r in rounds
                                  for g in (r.draft_logits.grad, r.bigram_scores.grad)]


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("junk", [math.nan, math.inf, -math.inf])
def test_unsupervised_slots_may_hold_anything(layout, junk):
    clean = [_round(1, layout), _round(2, layout)]
    dirty = copy.deepcopy(clean)
    for r in dirty:
        r.loss_mask[0, :layout["anchor_slots"]] = 1  # an anchor is no draft, whatever the mask says
        position = fs.block_position_weights(r.loss_mask.shape[1], **layout)
        ignored = (r.loss_mask == 0) | (position == 0)
        assert ignored.any()
        r.draft_logits[ignored] = r.target_logits[ignored] = r.bigram_scores[ignored] = junk
        r.target_ids[ignored] = -100
    want, want_stats, want_grads = _loss_and_grads(clean, layout)
    got, got_stats, got_grads = _loss_and_grads(dirty, layout)
    assert torch.equal(got, want) and got_stats == want_stats
    assert all(torch.equal(g, w) for g, w in zip(got_grads, want_grads))


def test_a_banned_candidate_costs_nothing_unless_it_is_the_target():
    layout = LAYOUTS[0]
    rounds = [_round(3, layout), _round(4, layout)]
    r = rounds[0]
    r.target_ids[0, 0] = r.candidate_ids[0, 0, 0]
    r.bigram_scores[0, 0, -1] = -math.inf
    loss, stats, grads = _loss_and_grads(rounds, layout)
    assert loss.isfinite() and all(g.isfinite().all() for g in grads)
    allowed = copy.deepcopy(rounds)
    allowed[0].bigram_scores[0, 0, -1] = -100.0  # as good as banned, and finite
    want = fs.two_round_loss(allowed, **layout)
    assert loss.item() == pytest.approx(want[0].item(), rel=1e-6)
    assert stats == pytest.approx(want[1], rel=1e-6)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_loss_does_not_depend_on_round_order_or_row_shape(layout):
    rounds = [_round(5, layout), _round(6, layout)]
    rounds[1].loss_mask[0, 4:] = 0  # unequal rounds
    want = fs.two_round_loss(rounds, **layout)[0]
    size = layout["positions_per_block"]
    split = [fs.DraftRound(*(getattr(r, f.name).reshape(2, size, *getattr(r, f.name).shape[2:])
                             for f in dataclasses.fields(r))) for r in rounds]
    assert torch.allclose(fs.two_round_loss(rounds[::-1], **layout)[0], want)
    assert torch.allclose(fs.two_round_loss(split, **layout)[0], want)


def test_a_batch_without_supervision_gives_zero_loss_and_zero_gradient():
    layout = LAYOUTS[1]
    rounds = [_round(7, layout), _round(8, layout)]
    for r in rounds:
        r.loss_mask.zero_()
    loss, stats, grads = _loss_and_grads(rounds, layout)
    assert loss == 0 and set(stats.values()) == {0.0}
    assert all(not g.any() for g in grads)


# --- draft-tail carry --------------------------------------------------------


@pytest.mark.parametrize("slots", [1, 2, 7])
def test_carry_fills_exactly_the_overlap_at_every_shift(slots):
    vocab, mask_embed = 9, torch.full((9,), -1.0)
    old = torch.randint(0, vocab, (1, slots), generator=torch.Generator().manual_seed(9))
    logits = 60.0 * nn.functional.one_hot(old, vocab).float()
    for shift in range(1, slots + 4):
        got = fs.draft_tail_carry(logits, torch.tensor([shift]), torch.eye(vocab), mask_embed)[0]
        kept = max(slots - shift, 0)
        assert torch.equal(got[:kept].argmax(-1), old[0, slots - kept:])
        assert torch.allclose(got[:kept].amax(-1), torch.ones(kept))
        assert torch.equal(got[kept:], mask_embed.expand(slots - kept, -1))


def test_chained_carries_add_up():
    """Carrying by a, then b, then c moves a token like one carry by a + b + c."""
    generator = torch.Generator().manual_seed(10)
    blocks, slots, vocab = 32, 12, 40
    first = torch.randint(0, vocab, (blocks, slots), generator=generator)
    logits = 60.0 * nn.functional.one_hot(first, vocab).float()
    total = torch.zeros(blocks, dtype=torch.long)
    for _ in range(4):
        shift = torch.randint(1, 4, (blocks,), generator=generator)  # different in each block
        total += shift
        queries = fs.draft_tail_carry(logits, shift, torch.eye(vocab), torch.zeros(vocab))
        logits = 60.0 * queries
        checked = 0
        for block in range(blocks):
            left = max(slots - int(total[block]), 0)
            assert torch.equal(queries[block, :left].argmax(-1), first[block, slots - left:])
            checked += left
    assert checked > 0 and total.max() > total.min()


def test_accepted_slots_never_reach_the_next_block():
    logits = torch.randn(2, 6, 10, generator=torch.Generator().manual_seed(11))
    shift, table, mask_embed = torch.tensor([2, 4]), torch.eye(10), torch.zeros(10)
    want = fs.draft_tail_carry(logits, shift, table, mask_embed)
    logits[0, :2] = logits[1, :4] = math.nan
    assert torch.equal(fs.draft_tail_carry(logits, shift, table, mask_embed), want)


@pytest.mark.parametrize("top_k", [1, 64])
def test_the_mask_token_is_never_carried(top_k):
    logits = torch.zeros(1, 3, 8)
    logits[..., 5], logits[..., 2] = 90.0, 45.0  # 5 is the mask token, 2 the runner-up
    before = logits.clone()
    got = fs.draft_tail_carry(logits, torch.tensor([1]), torch.eye(8), torch.zeros(8),
                              mask_token_id=5, top_k=top_k)
    assert torch.equal(got[0, :2].argmax(-1), torch.tensor([2, 2])) and not got[..., 5].any()
    assert torch.equal(logits, before)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_carry_survives_half_precision_and_extreme_logits(dtype):
    logits = (3e4 * torch.randn(2, 5, 50, generator=torch.Generator().manual_seed(12))
              ).clamp(-6e4, 6e4).to(dtype)
    table = torch.randn(50, 8, generator=torch.Generator().manual_seed(13)).to(dtype)
    got = fs.draft_tail_carry(logits, torch.tensor([1, 3]), table, torch.zeros(8, dtype=dtype))
    assert got.dtype == dtype and got.isfinite().all()
    # the logits are so far apart that the mixture is the top token's embedding
    assert torch.allclose(got[0, 0].float(), table[logits[0, 1].argmax()].float(), atol=1e-2)


# --- depth strata of the Closed 5k+ slice ------------------------------------


@pytest.mark.parametrize("ctx", [512, 5003, 6144])
def test_strata_tile_the_allowed_depths_at_any_length(ctx):
    lo, hi = ctx // 64, ctx // 8
    edges = [lo + k * (hi - lo) // 4 for k in range(5)]
    for seed in range(3):
        for i, task in enumerate(wsp.build_closed_slice(18, min_context=ctx, seed=seed)):
            k, pos, tokens = task["stratum"], task["contract_position"], task["tokens"]
            assert k == i % 4 and edges[k] <= pos < edges[k + 1]
            assert tokens[pos + 1] == task["answer"] and tokens.count(task["answer"]) == 1
            assert [j for j, t in enumerate(tokens) if t == wsp.CLOSED_SLICE_MARKER] == [pos, ctx - 1]


def _score(*strata: tuple[int, int]) -> dict:
    """A closed-slice score from (tasks, solved) per stratum."""
    n, solved = (sum(column) for column in zip(*strata))
    return {"n": n, "solved": solved, "solve_rate": solved / n, "slice_digest": "same slice",
            "strata": [{"n": a, "solved": b} for a, b in strata],
            "hits": [i < b for a, b in strata for i in range(a)]}


@pytest.mark.parametrize("lost", range(4))
def test_one_lost_task_fails_its_stratum_whatever_the_others_gain(lost):
    base = [(5, 1)] * 4
    edit = [(5, 0) if k == lost else (5, 5) for k in range(4)]
    gate = wsp.closed_slice_gate(_score(*base), _score(*edit))
    assert gate["edit"] > 3 * gate["base"]
    assert gate["regressed_strata"] == [lost] and gate["pass"] is False


@pytest.mark.parametrize("n_tasks", [4, 5, 7])
def test_uneven_strata_are_judged_on_their_own_size(n_tasks):
    tasks = wsp.build_closed_slice(n_tasks, min_context=512, seed=14)
    answers = {id(t["tokens"]): t["answer"] for t in tasks}
    full = wsp.score_closed_slice(lambda tokens: answers[id(tokens)], tasks)
    sizes = [(n_tasks + 3 - k) // 4 for k in range(4)]
    assert [s["n"] for s in full["strata"]] == sizes and sum(sizes) == n_tasks
    gate = wsp.closed_slice_gate(full, full)
    assert gate["pass"] is True and [s["edit"] for s in gate["strata"]] == [1.0] * 4


@pytest.mark.parametrize("edit", [[(8, 4)] * 4, [(4, 4)] * 3 + [(5, 5)], [(2, 2)] * 4])
def test_both_arms_must_answer_the_same_number_of_tasks(edit):
    with pytest.raises(wsp.Refused, match="different task counts"):
        wsp.closed_slice_gate(_score(*[(4, 4)] * 4), _score(*edit))


# --- a FuseSpec draft on a verifier that a WSP edit changes -------------------


def _verifier_logits(model, tasks) -> torch.Tensor:
    with torch.no_grad():
        return torch.stack([model(torch.tensor([t["tokens"]]))[0, -1] for t in tasks])


def _distill(teacher: torch.Tensor) -> torch.Tensor:
    """Fit one free draft slot per task to the verifier with the two-round loss."""
    draft = torch.zeros_like(teacher, requires_grad=True)
    target, ones = teacher.argmax(-1)[:, None], torch.ones(len(teacher), 1)
    optimizer = torch.optim.Adam([draft], lr=0.3)
    for _ in range(60):
        optimizer.zero_grad()
        r = fs.DraftRound(draft[:, None], teacher[:, None], target, ones)
        fs.two_round_loss([r, r], positions_per_block=1)[0].backward()
        optimizer.step()
    return draft.detach().argmax(-1)


def test_a_verifier_edit_makes_the_old_draft_stale_exactly_where_it_changed():
    """The planted verifier cannot say even answers and the closing edit repairs it.
    A draft trained before the edit then misses every even answer and no other."""
    tasks = wsp.build_closed_slice(8, min_context=512, seed=15)
    even = [task["answer"] % 2 == 0 for task in tasks]
    assert any(even) and not all(even)
    base = bench.planted_model()
    edited = copy.deepcopy(base)
    wsp.apply_lora_patch(edited, bench.closing_edit(base)[1])
    before, after = _verifier_logits(base, tasks), _verifier_logits(edited, tasks)
    old_draft, new_draft = _distill(before), _distill(after)

    def accepted(draft, verifier):
        ones = torch.ones(len(tasks), 1)
        return (fs.next_round_shift(draft[:, None], verifier.argmax(-1)[:, None], ones) - 1).tolist()

    def score(answers):
        said = {id(t["tokens"]): int(a) for t, a in zip(tasks, answers)}
        return wsp.score_closed_slice(lambda tokens: said[id(tokens)], tasks)

    assert accepted(old_draft, before) == accepted(new_draft, after) == [1] * 8
    assert accepted(old_draft, after) == [int(not e) for e in even]

    repaired = score(after.argmax(-1))
    assert repaired["solve_rate"] == 1.0
    assert wsp.closed_slice_gate(repaired, score(new_draft))["pass"] is True
    stale = wsp.closed_slice_gate(repaired, score(old_draft))
    assert stale["pass"] is False
    assert stale["regressed_strata"] == sorted({t["stratum"] for t, e in zip(tasks, even) if e})
