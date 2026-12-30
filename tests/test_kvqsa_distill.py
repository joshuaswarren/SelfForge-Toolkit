"""KVQSA routing-head distillation: shapes, causal masking, annealing, mass@k."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
from kvqsa_distill import (
    KVBridge,
    KVBridgeConfig,
    KVBridgeDoc,
    KVQSAConfig,
    LayerKVBridge,
    QSARoutingHead,
    block_pool,
    causal_block_mask,
    distill_kv_bridge,
    distill_kv_bridges,
    distill_layer,
    forward_kl_loss,
    kv_bridge_loss,
    layer_kl_loss,
    lr_at,
    mass_at_topk,
    normalized_mse,
    row_cosine_mean,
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


@pytest.mark.parametrize("step", [0, 300])
def test_causal_tiles_match_dense_scores_and_gradients(step):
    cfg = _cfg(block_size=7)
    g = torch.Generator().manual_seed(29)
    head = QSARoutingHead(cfg).double()
    head.set_step(step)
    # Neither the tile boundary nor the final query is block-aligned.
    x = torch.randn(1073, cfg.d_model, generator=g, dtype=torch.float64, requires_grad=True)
    q, k = head.queries(x), head.block_keys(x)
    dots = torch.einsum("thd,bd->thb", q, k)
    visible = causal_block_mask(len(x), len(k), cfg.block_size)
    expected = torch.nn.functional.leaky_relu(dots, negative_slope=float(head.leak)).sum(dim=1)
    expected = expected.masked_fill(~visible, float("-inf"))
    actual = head.scores(x)

    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(head.topk_blocks(x, 4), expected.topk(4, dim=1).indices)
    upstream = torch.randn(actual.shape, generator=g, dtype=x.dtype)
    params = (x, *head.parameters())
    dense_grads = torch.autograd.grad(expected, params, grad_outputs=upstream)
    tiled_grads = torch.autograd.grad(actual, params, grad_outputs=upstream)
    for tiled, dense in zip(tiled_grads, dense_grads, strict=True):
        torch.testing.assert_close(tiled, dense, rtol=1e-11, atol=1e-11)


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


# --- KV bridge (Halo winner transfer #5) --------------------------------


def _bridge_cfg(**kw):
    base = dict(d_in=16, d_out=8, rank=4)
    base.update(kw)
    return KVBridgeConfig(**base)


def _bridge_docs(cfg, n_docs, t_len, vocab, seed=0):
    """Synthetic task: draft K/V are low-rank linear maps of verifier K/V."""
    g = torch.Generator().manual_seed(seed)
    r = min(cfg.rank, 3)
    w_k = torch.randn(cfg.d_in, r, generator=g) @ torch.randn(r, cfg.d_out, generator=g) / math.sqrt(cfg.d_in)
    w_v = torch.randn(cfg.d_in, r, generator=g) @ torch.randn(r, cfg.d_out, generator=g) / math.sqrt(cfg.d_in)
    w_out = torch.randn(cfg.d_out, vocab, generator=g) / math.sqrt(vocab)
    docs, held = [], []
    for i in range(n_docs * 2):
        k_ver = torch.randn(t_len, cfg.d_in, generator=g)
        v_ver = torch.randn(t_len, cfg.d_in, generator=g)
        k_draft = k_ver @ w_k
        v_draft = v_ver @ w_v
        doc = KVBridgeDoc(
            k_ver=k_ver,
            v_ver=v_ver,
            k_draft=k_draft,
            v_draft=v_draft,
            p_target=torch.softmax(k_draft @ w_out, dim=-1),
            draft_input=k_ver,
        )
        (docs if i < n_docs else held).append(doc)

    def fwd(k_hat, v_hat, doc):
        return k_hat @ w_out  # frozen draft readout

    return docs, held, fwd, w_out


def test_kv_bridge_shapes_and_rank_cap():
    cfg = _bridge_cfg()
    b = KVBridge(cfg)
    x = torch.randn(10, cfg.d_in)
    assert b(x).shape == (10, cfg.d_out)
    assert b.effective_matrix().shape == (cfg.d_out, cfg.d_in)
    assert b.effective_rank() <= cfg.rank


def test_layer_kv_bridge_splits_k_and_v():
    cfg = _bridge_cfg()
    lb = LayerKVBridge(cfg)
    k_hat, v_hat = lb(torch.randn(9, cfg.d_in), torch.randn(9, cfg.d_in))
    assert k_hat.shape == v_hat.shape == (9, cfg.d_out)
    assert lb.k.down.weight.data_ptr() != lb.v.down.weight.data_ptr()


def test_normalized_mse_is_scale_free_not_sign_free():
    t = torch.randn(7, 8)
    assert normalized_mse(5 * t, t) < 1e-10
    assert normalized_mse(-t, t) > 0.4
    assert normalized_mse(t, t) == 0


def test_row_cosine_mean():
    t = torch.randn(6, 4)
    assert row_cosine_mean(3 * t, t) == pytest.approx(1.0)
    assert row_cosine_mean(-t, t) == pytest.approx(-1.0)


def test_forward_kl_zero_at_teacher_logits():
    z = torch.randn(9, 5)
    p = torch.softmax(z, dim=-1)
    assert float(forward_kl_loss(p, z)) < 1e-5


def test_forward_kl_mask_restricts_rows():
    z = torch.randn(4, 6)
    p = torch.softmax(torch.randn(4, 6), dim=-1)
    log_q = torch.log_softmax(z, dim=-1)
    rows = (p * (torch.log(p.clamp_min(1e-12)) - log_q)).sum(dim=-1)
    masked = forward_kl_loss(p, z, mask=torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert torch.isclose(masked, rows[:2].mean())
    assert torch.isclose(forward_kl_loss(p, z), rows.mean())


def test_kv_bridge_loss_combines_terms():
    cfg = _bridge_cfg()
    docs, _, fwd, _ = _bridge_docs(cfg, 1, 8, 6)
    doc = docs[0]
    bridge = LayerKVBridge(cfg)
    k_hat, v_hat = bridge(doc.k_ver, doc.v_ver)
    total, stats = kv_bridge_loss(k_hat, v_hat, doc, fwd(k_hat, v_hat, doc), cfg)
    assert stats["loss"] == pytest.approx(stats["kl"] + stats["kv_mse"])
    assert torch.isclose(total, torch.tensor(stats["loss"]))
    assert stats["kl"] >= 0 and stats["kv_mse"] >= 0


def test_distill_kv_bridge_recovers_map_and_frees_trunk():
    torch.manual_seed(0)
    cfg = _bridge_cfg(total_steps=2000, warmup_steps=50, lr=8e-3)
    docs, held, _, w_out = _bridge_docs(cfg, 4, 16, 10)
    w_out = w_out.clone().requires_grad_()  # frozen trunk stand-in

    def fwd(k_hat, v_hat, doc):
        return k_hat @ w_out

    w_out_snapshot = w_out.detach().clone()
    bridge = LayerKVBridge(cfg)
    rep = distill_kv_bridge(2, 36, bridge, docs, draft_forward=fwd, held_out=held, cfg=cfg)
    assert rep.draft_layer == 2 and rep.tap_layer == 36
    assert rep.cos_k > 0.95 and rep.cos_v > 0.95
    assert rep.passed
    assert rep.loss_trace[-1] < rep.loss_trace[0]
    assert torch.equal(w_out_snapshot, w_out.detach())  # trunk never stepped


def test_distill_kv_bridges_bank_state_dicts():
    cfg = _bridge_cfg(total_steps=60, warmup_steps=5)
    docs, _, fwd, _ = _bridge_docs(cfg, 1, 8, 6)
    captures = {(0, 4): docs, (1, 20): docs}
    heads, reports = distill_kv_bridges(
        [(0, 4), (1, 20)], captures, cfg,
        draft_forwards={(0, 4): fwd, (1, 20): fwd},
    )
    assert set(heads) == {(0, 4), (1, 20)}
    assert len(reports) == 2
    assert "k.down.weight" in heads[(0, 4)]
    assert heads[(0, 4)]["k.down.weight"].shape == (4, 16)


def test_distill_kv_bridges_single_forward_for_all_pairs():
    cfg = _bridge_cfg(total_steps=30, warmup_steps=5)
    docs, _, fwd, _ = _bridge_docs(cfg, 1, 8, 6)
    heads, reports = distill_kv_bridges(
        [(0, 4)], {(0, 4): docs}, cfg, draft_forwards=fwd
    )
    assert len(reports) == 1 and reports[0].tap_layer == 4
    assert (0, 4) in heads
