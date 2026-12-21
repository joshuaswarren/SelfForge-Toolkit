"""KVQSA routing-head distillation: shapes, causal masking, annealing, mass@k."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
from kvqsa_distill import (
    KVQSAConfig,
    QSARoutingHead,
    block_pool,
    causal_block_mask,
    distill_layer,
    layer_kl_loss,
    lr_at,
    mass_at_topk,
    select_distill_layers,
)


def _cfg(**kw):
    base = dict(d_model=32, n_index_heads=4, index_dim=8, block_size=4)
    base.update(kw)
    return KVQSAConfig(**base)


def test_block_pool_means_full_and_tail():
    k = torch.arange(20, dtype=torch.float32).view(10, 2)
    pooled = block_pool(k, 4)
    assert pooled.shape == (3, 2)  # 2 full blocks + 1 tail
    assert torch.allclose(pooled[0], k[:4].mean(dim=0))
    assert torch.allclose(pooled[2], k[8:].mean(dim=0))


def test_causal_block_mask_owns_incomplete_block_visible():
    mask = causal_block_mask(9, 3, 4)
    # query 0..3 see only block 0; query 4 sees blocks 0,1; query 8 sees all.
    assert mask[0].tolist() == [True, False, False]
    assert mask[3].tolist() == [True, False, False]
    assert mask[4].tolist() == [True, True, False]
    assert mask[8].tolist() == [True, True, True]


def test_head_shapes_and_scores_mask():
    cfg = _cfg()
    head = QSARoutingHead(cfg)
    x = torch.randn(10, cfg.d_model)
    q = head.queries(x)
    k = head.block_keys(x)
    assert q.shape == (10, 4, 8)
    assert k.shape == (3, 8)
    s = head.scores(x)
    assert s.shape == (10, 3)
    assert not torch.isfinite(s[0, 1])  # block 1 invisible to query 0
    assert torch.isfinite(s[8, 2])      # block 2 visible to query 8


def test_leak_anneals_to_zero_over_300_steps():
    cfg = _cfg()
    head = QSARoutingHead(cfg)
    head.set_step(0)
    assert abs(float(head.leak) - 0.05) < 1e-7
    head.set_step(150)
    assert abs(float(head.leak) - 0.025) < 1e-7
    head.set_step(300)
    assert float(head.leak) == 0.0
    head.set_step(3000)
    assert float(head.leak) == 0.0


def test_negative_preactivations_leak_while_annealing():
    """The leak slope must act on negative dot products, not after a ReLU."""
    cfg = _cfg()
    head = QSARoutingHead(cfg)
    head.set_step(0)
    with torch.no_grad():
        head.index_q_proj.weight.fill_(1.0)
        head.index_k_proj.weight.fill_(-1.0)
    x = torch.ones(12, cfg.d_model)
    raw = torch.einsum("thd,bd->thb", head.queries(x), head.block_keys(x))
    assert (raw < 0).all()  # every head's pre-activation is negative
    vis = causal_block_mask(12, raw.shape[2], cfg.block_size)
    expected = torch.nn.functional.leaky_relu(raw, negative_slope=float(head.leak)).sum(dim=1)
    got = head.scores(x)[vis]
    assert (got < 0).all()  # a clamp_min(0) before the leak would zero these
    assert torch.allclose(got, expected[vis])
    # Annealed to ReLU the same inputs clamp to zero.
    head.set_step(cfg.anneal_steps)
    assert torch.count_nonzero(head.scores(x)[vis]) == 0


def test_lr_schedule_warmup_then_cosine():
    cfg = _cfg()
    assert lr_at(0, cfg) == cfg.lr / 150
    assert abs(lr_at(149, cfg) - cfg.lr) < 1e-9
    mid = lr_at(cfg.warmup_steps + (cfg.total_steps - cfg.warmup_steps) // 2, cfg)
    assert abs(mid - cfg.lr * 0.5) < 1e-6
    assert lr_at(cfg.total_steps, cfg) < 1e-9


def test_layer_kl_loss_is_finite_and_backprops():
    torch.manual_seed(0)
    cfg = _cfg()
    head = QSARoutingHead(cfg)
    x = torch.randn(16, cfg.d_model)
    n_blk = 4
    p = torch.rand(16, n_blk)
    p = (p / p.sum(dim=1, keepdim=True)) * causal_block_mask(16, n_blk, 4)
    p = p / p.sum(dim=1, keepdim=True)
    loss = layer_kl_loss(head, x, p)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p_.grad for p_ in head.parameters() if p_.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_mass_at_topk_counts_teacher_mass_in_student_blocks():
    p = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    s = torch.tensor([[3.0, 2.0, 1.0], [1.0, 2.0, 3.0]])  # top-1 = best block
    assert abs(mass_at_topk(p, s, 1) - (0.7 + 0.8) / 2) < 1e-6
    assert abs(mass_at_topk(p, s, 3) - 1.0) < 1e-6


def test_select_distill_layers_keeps_only_global_nope():
    kinds = ["swa", "gdn", "global_nope", "swa", "global_rope", "full_nope", "mamba", "global"]
    assert select_distill_layers(kinds) == [2, 5, 7]


def _teacher_doc(cfg, t=48, seed=0):
    """A doc whose teacher attention is exactly representable by the head family."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(t, cfg.d_model, generator=g)
    wq = torch.randn(cfg.d_model, cfg.n_index_heads * cfg.index_dim, generator=g)
    wk = torch.randn(cfg.d_model, cfg.index_dim, generator=g)
    q = (x @ wq).view(t, cfg.n_index_heads, cfg.index_dim)
    kb = block_pool(x @ wk, cfg.block_size)
    n_blk = kb.shape[0]
    s = torch.einsum("thd,bd->thb", q, kb).clamp_min(0).sum(dim=1)
    s = s.masked_fill(~causal_block_mask(t, n_blk, cfg.block_size), float("-inf"))
    p = torch.softmax(s / cfg.tau, dim=1)
    p = torch.nan_to_num(p)  # rows with no teacher mass -> uniform 0s
    return x, p


def test_distill_layer_recovers_teacher_mass():
    torch.manual_seed(0)
    cfg = _cfg(total_steps=400, warmup_steps=30, anneal_steps=100)
    docs = [_teacher_doc(cfg, seed=i) for i in range(2)]
    head = QSARoutingHead(cfg)
    init_mass = mass_at_topk(docs[0][1], head.scores(docs[0][0]), 4)
    rep = distill_layer(7, head, docs, cfg=cfg)
    assert rep.layer == 7
    assert rep.mass_topk > init_mass
    assert rep.mass_topk > 0.9
    assert rep.loss_trace[-1] < rep.loss_trace[0]


def test_distill_respects_topk_index_bounds():
    cfg = _cfg()
    head = QSARoutingHead(cfg)
    x = torch.randn(10, cfg.d_model)
    idx = head.topk_blocks(x, 4)
    assert idx.shape == (10, 3)  # min(4, n_blk=3)
    assert (idx >= 0).all() and (idx < 3).all()
