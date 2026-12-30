"""Unit tests for scripts/fusespec_components.py (Workbook #328).

The equation tests compare against plain loops written from arXiv:2612.37709.
"""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import fusespec_components as fs


# --- Eq. 16: soft draft-tail carry -------------------------------------------


def test_draft_tail_carry_matches_eq16():
    torch.manual_seed(0)
    slots, vocab, hidden, mask_token = 7, 100, 5, 3
    logits = torch.randn(3, slots, vocab)
    logits[..., mask_token] = 9.0  # most likely token everywhere, but never a candidate
    table, mask_embed = torch.randn(vocab, hidden), torch.randn(hidden)
    shift = torch.tensor([1, 4, slots + 1])

    got = fs.draft_tail_carry(logits, shift, table, mask_embed, mask_token_id=mask_token)

    for block in range(3):
        for slot in range(slots):
            old = slot + int(shift[block])
            want = mask_embed
            if old < slots:
                q = logits[block, old].softmax(-1)
                order = [t for t in q.argsort(descending=True).tolist() if t != mask_token][:64]
                want = sum(q[t] * table[t] for t in order) / sum(q[t] for t in order)
            assert torch.allclose(got[block, slot], want, atol=1e-5), (block, slot)


def test_draft_tail_carry_stops_gradients():
    logits = torch.randn(1, 7, 80, requires_grad=True)
    table = torch.randn(80, 4, requires_grad=True)
    got = fs.draft_tail_carry(logits, torch.tensor([2]), table, torch.zeros(4))
    assert not got.requires_grad


def test_next_round_shift_counts_the_accepted_prefix_and_bonus():
    target = torch.tensor([[1, 2, 3, 4]] * 4)
    draft = torch.tensor([[9, 2, 3, 4], [1, 2, 9, 4], [1, 2, 3, 4], [1, 2, 3, 4]])
    mask = torch.ones(4, 4)
    mask[3, 1] = 0
    assert fs.next_round_shift(draft, target, mask).tolist() == [1, 3, 5, 2]


# --- Eq. 10: bigram correction head ------------------------------------------


@pytest.mark.parametrize(
    ("hidden", "paper_millions"), [(2816, 2.43), (4096, 3.41), (5120, 4.20)]
)
def test_head_size_matches_the_paper(hidden, paper_millions):
    count = sum(p.numel() for p in fs.BigramCorrectionHead(hidden).parameters())
    assert count == fs.bigram_head_params(hidden)
    assert round(count / 1e6, 2) == paper_millions


def _trained_head(hidden, top_k=6):
    head = fs.BigramCorrectionHead(hidden, top_k=top_k)
    for p in head.parameters():
        torch.nn.init.normal_(p, std=0.3)
    return head


def test_untrained_head_keeps_the_draft_logits():
    head = fs.BigramCorrectionHead(8)
    logits = torch.randn(2, 6)
    got = head(torch.randn(2, 8), torch.randn(2, 8), logits, torch.randn(2, 6, 8))
    assert torch.equal(got, logits)


def test_propose_matches_eq10_left_to_right():
    torch.manual_seed(1)
    blocks, slots, vocab, hidden = 2, 4, 30, 8
    head = _trained_head(hidden)
    h, logits = torch.randn(blocks, slots, hidden), torch.randn(blocks, slots, vocab)
    embed, out = torch.randn(vocab, hidden), torch.randn(vocab, hidden)
    first = torch.tensor([5, 11])

    tokens, ids, scores = head.propose(h, logits, first, embed, out)

    w_h, w_e, w_o = head.proj_hidden.weight, head.proj_prev.weight, head.proj_out.weight
    up, down = head.mlp[0], head.mlp[2]
    for b in range(blocks):
        prev = int(first[b])
        for i in range(slots):
            assert sorted(ids[b, i].tolist()) == sorted(logits[b, i].topk(6).indices.tolist())
            x = up.weight @ (w_h @ h[b, i] + w_e @ embed[prev]) + up.bias
            query = down.weight @ (x * torch.sigmoid(x)) + down.bias  # SiLU
            want = torch.stack(
                [head.logit_scale * logits[b, i, t] + out[t] @ w_o.T @ query for t in ids[b, i]]
            )
            assert torch.allclose(scores[b, i], want, atol=1e-4)
            prev = int(ids[b, i, want.argmax()])
            assert int(tokens[b, i]) == prev


# --- Eq. 12-13: two-round objective ------------------------------------------


def _round(blocks, layout, vocab=20, top_k=6):
    seq = blocks * layout["positions_per_block"]
    mask = (torch.rand(1, seq) > 0.3).float()
    return fs.DraftRound(
        draft_logits=torch.randn(1, seq, vocab, requires_grad=True),
        target_logits=torch.randn(1, seq, vocab),
        target_ids=torch.randint(0, vocab, (1, seq)),
        loss_mask=mask,
        candidate_ids=torch.rand(1, seq, vocab).topk(top_k).indices,
        bigram_scores=torch.randn(1, seq, top_k, requires_grad=True),
    )


LAYOUTS = [
    {"positions_per_block": 7, "anchor_slots": 0},  # LiteTree rows
    {"positions_per_block": 8, "anchor_slots": 1},  # DFlash2 rows
]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_two_round_loss_matches_eq12_and_eq13(layout):
    torch.manual_seed(2)
    rounds = [_round(1, layout), _round(3, layout)]  # unequal: pooling is not averaging
    loss, stats = fs.two_round_loss(rounds, **layout)

    draft, bigram_tv, bigram_ce, valid, hits = 0.0, 0.0, 0.0, 0, 0
    for r in rounds:
        for t in range(r.loss_mask.shape[1]):
            j = t % layout["positions_per_block"] - layout["anchor_slots"]
            if j < 0 or r.loss_mask[0, t] == 0:
                continue
            valid += 1
            w, y = math.exp(-j / 7), int(r.target_ids[0, t])
            p, q = r.target_logits[0, t].softmax(-1), r.draft_logits[0, t].detach().softmax(-1)
            draft += w * (2.7 * 0.5 * float((p - q).abs().sum()) - 0.3 * math.log(q[y]))
            cand = r.candidate_ids[0, t].tolist()
            p_k, r_k = p[cand] / p[cand].sum(), r.bigram_scores[0, t].detach().softmax(-1)
            bigram_tv += w * 0.5 * float((p_k - r_k).abs().sum())
            if y in cand:
                hits += 1
                bigram_ce -= w * math.log(r_k[cand.index(y)])
    want = draft / valid + 2.7 * bigram_tv / valid + 0.3 * bigram_ce / hits
    assert 0 < hits < valid
    assert loss.item() == pytest.approx(want, rel=1e-4)
    assert stats["supervised_slots"] == valid
    assert stats["target_in_top_k"] == pytest.approx(hits / valid)


def test_bigram_loss_trains_only_the_head():
    torch.manual_seed(3)
    layout, vocab, hidden = LAYOUTS[0], 20, 8
    head = _trained_head(hidden)
    embed, out = torch.randn(vocab, hidden), torch.randn(vocab, hidden)
    h = torch.randn(1, 7, hidden, requires_grad=True)

    def draft_grad(with_head):
        h.grad = None
        logits = h @ out.T
        _, ids, scores = head.propose(h, logits, torch.tensor([0]), embed, out)
        extra = {"candidate_ids": ids, "bigram_scores": scores} if with_head else {}
        torch.manual_seed(4)
        target, y = torch.randn(1, 7, vocab), torch.randint(0, vocab, (1, 7))
        rounds = [fs.DraftRound(logits, target, y, torch.ones(1, 7), **extra)] * 2
        fs.two_round_loss(rounds, **layout)[0].backward()
        return h.grad

    assert torch.equal(draft_grad(with_head=True), draft_grad(with_head=False))
    assert all(p.grad.abs().sum() > 0 for p in head.parameters())


def test_two_round_loss_rejects_a_missing_round_or_half_a_head():
    a, b = _round(1, LAYOUTS[0]), _round(1, LAYOUTS[0])
    with pytest.raises(ValueError, match="2 draft rounds"):
        fs.two_round_loss([a], **LAYOUTS[0])
    b.bigram_scores = None
    with pytest.raises(ValueError, match="both rounds or for neither"):
        fs.two_round_loss([a, b], **LAYOUTS[0])


@pytest.mark.parametrize("mask_token_id", [-1, 9, 10])
def test_draft_tail_carry_refuses_a_mask_token_outside_the_vocab(mask_token_id):
    """-1 is what a tokenizer without a mask token reports; it used to hide the last token."""
    args = torch.randn(1, 3, 9), torch.tensor([1]), torch.randn(9, 4), torch.zeros(4)
    with pytest.raises(ValueError, match="mask_token_id"):
        fs.draft_tail_carry(*args, mask_token_id=mask_token_id)


# --- options -----------------------------------------------------------------


def test_defaults_are_the_paper_values():
    d = fs.FuseSpecOptions().to_yaml_dict()
    assert d["loss"]["w_tv"] / d["loss"]["w_ce"] == pytest.approx(9.0)
    assert d["loss"]["decay_tau"] == 7.0 and d["rounds"] == 2
    assert d["draft_tail_carry"]["top_k"] == 64 and d["bigram_head"]["top_k"] == 256
    assert "draft_lora" not in d


@pytest.mark.parametrize("rank", [8, 31, 65, 512])
def test_draft_lora_rank_outside_32_to_64_is_refused(rank):
    with pytest.raises(ValueError, match="draft_lora_rank must be 32-64"):
        fs.FuseSpecOptions(draft_lora_rank=rank).validate()


@pytest.mark.parametrize("change", [
    {"draft_lora_rank": 48.5}, {"draft_lora_rank": True}, {"bigram_top_k": 2.5},
    {"draft_tail_top_k": 64.0}, {"draft_tail_top_k": True}])
def test_a_count_that_is_not_a_whole_number_is_refused(change):
    """A trainer would truncate it or fail on the flag; the card must not carry it."""
    with pytest.raises(ValueError, match="whole number"):
        fs.FuseSpecOptions(**change).cli_argv()


@pytest.mark.parametrize("rank", [32, 64])
def test_draft_lora_is_attention_only(rank):
    options = fs.FuseSpecOptions(draft_lora_rank=rank)
    lora = options.to_yaml_dict()["draft_lora"]
    assert lora["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert (lora["rank"], lora["alpha"]) == (rank, 2 * rank)
    argv = options.cli_argv()
    assert argv[argv.index("--fusespec-draft-lora-rank") + 1] == str(rank)
