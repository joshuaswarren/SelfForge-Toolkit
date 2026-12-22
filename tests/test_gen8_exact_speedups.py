"""Synthetic CPU parity tests for scripts/gen8_exact_speedups.py.

Items 1–3 claim bitwise equality with the unoptimized path; item 4's
FP8 optimizer state is a bounded approximation and is tested as one —
the role predicate and the safetensors shadow are tested exact.
"""
import gc
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gen8_exact_speedups as g


def _mlp_inputs(seed=0, b=2, t=16, d_model=32, d_ff=64, vocab=128):
    torch.manual_seed(seed)
    hidden = torch.randn(b, t, d_model, dtype=torch.float32)
    lm_w = torch.randn(vocab, d_model, dtype=torch.float32)
    labels = torch.randint(0, vocab, (b, t))
    labels[:, ::3] = -100
    return hidden, lm_w, labels


# --- 1. scored-position-only lm_head slicing -------------------------------


def test_sliced_loss_bitwise_equal():
    hidden, lm_w, labels = _mlp_inputs()
    full = g.full_lm_head_loss(hidden, lm_w, labels)
    sliced = g.scored_lm_head_loss(hidden, lm_w, labels)
    assert torch.equal(full, sliced)


def test_sliced_loss_grads_bitwise_equal():
    hidden, lm_w, labels = _mlp_inputs()
    h_full = hidden.clone().requires_grad_()
    h_sliced = hidden.clone().requires_grad_()
    w_full = lm_w.clone().requires_grad_()
    w_sliced = lm_w.clone().requires_grad_()
    g.full_lm_head_loss(h_full, w_full, labels).backward()
    g.scored_lm_head_loss(h_sliced, w_sliced, labels).backward()
    # hidden grads: scored rows identical, unscored rows exactly zero
    flat_fg = h_full.grad.reshape(-1, hidden.size(-1))
    flat_sg = h_sliced.grad.reshape(-1, hidden.size(-1))
    assert torch.equal(flat_fg, flat_sg)  # both zero on unscored rows
    assert torch.equal(w_full.grad, w_sliced.grad)


def test_sliced_loss_all_ignored_positions():
    hidden, lm_w, labels = _mlp_inputs()
    labels.fill_(-100)
    out = g.scored_lm_head_loss(hidden, lm_w, labels)
    assert out.item() == 0.0


def test_sliced_loss_with_bias():
    hidden, lm_w, labels = _mlp_inputs()
    bias = torch.randn(lm_w.size(0))
    full = g.full_lm_head_loss(hidden, lm_w, labels, bias=bias)
    sliced = g.scored_lm_head_loss(hidden, lm_w, labels, bias=bias)
    assert torch.equal(full, sliced)


# --- 2. MLP-down-first selective projection caching ------------------------


def test_checkpointed_swiglu_bitwise_parity():
    torch.manual_seed(1)
    eager = g.CheckpointedSwiGLU(32, 64)
    ckpt = g.CheckpointedSwiGLU(32, 64)
    ckpt.load_state_dict(eager.state_dict())
    x_e = torch.randn(4, 32, requires_grad=True)
    x_c = x_e.detach().clone().requires_grad_()
    y_e = eager.eager(x_e)
    y_c = ckpt(x_c)
    assert torch.equal(y_e, y_c)
    y_e.sum().backward()
    y_c.sum().backward()
    assert torch.equal(x_e.grad, x_c.grad)
    for pe, pc in zip(eager.parameters(), ckpt.parameters()):
        assert torch.equal(pe.grad, pc.grad)


def test_checkpoint_planner_down_first_and_budget():
    cands = [
        g.CheckpointCandidate("gate_out", 1024, 0.5),
        g.CheckpointCandidate("up_out", 1024, 0.5),
        g.CheckpointCandidate("down_out", 4096, 0.6),  # best ratio anyway
        g.CheckpointCandidate("attn_scores", 2048, 10.0),
    ]
    plan = g.plan_projection_cache(cands, recompute_budget_s=1.2)
    assert plan[0].name == "down_out"  # down evaluated/wins first
    assert sum(c.recompute_s for c in plan) <= 1.2
    assert {c.name for c in plan} == {"down_out", "gate_out"}


def test_checkpoint_planner_respects_budget_exactly():
    cands = [g.CheckpointCandidate(f"t{i}", 100, 1.0) for i in range(5)]
    plan = g.plan_projection_cache(cands, recompute_budget_s=2.5)
    assert len(plan) == 2
    assert sum(c.recompute_s for c in plan) <= 2.5


# --- 3. deferred clip + warmup freeze + small-tensor batching --------------


def test_deferred_clip_adamw_bitwise_vs_stock():
    torch.manual_seed(2)
    shapes = [(8, 8), (8,), (4, 4, 4)]
    stock = [torch.randn(*s) for s in shapes]
    deferred = [p.clone() for p in stock]
    grads = [torch.randn(*s) for s in shapes]
    opt = torch.optim.AdamW(stock, lr=0.01, weight_decay=0.01)
    mine = g.DeferredClipAdamW(deferred, lr=0.01, weight_decay=0.01, max_norm=1.0)
    for _step in range(5):
        for p, gr in zip(stock, grads):
            p.grad = gr.clone()
        torch.nn.utils.clip_grad_norm_(stock, max_norm=1.0)
        opt.step()
        for p, gr in zip(deferred, grads):
            p.grad = gr.clone()
        mine.step()
        for a, b in zip(deferred, stock):
            assert torch.equal(a, b), "step diverged"


def test_deferred_clip_records_scale():
    torch.manual_seed(3)
    p = [torch.randn(4, 4)]
    p[0].grad = torch.ones(4, 4) * 100  # forces clip
    opt = g.DeferredClipAdamW(p, max_norm=1.0)
    total = opt.step()
    assert opt.last_scale is not None and opt.last_scale < 1.0
    assert torch.equal(total, g.total_grad_norm([p[0].grad]))


def test_small_tensor_batching_partitions():
    numels = [100_000, 300_000, 150_000, 50_000, 262_144, 10]
    groups = g.plan_small_tensor_batches(numels)
    flat = sorted(i for grp in groups for i in grp)
    assert flat == [0, 2, 3, 5]  # 300k and 262144 excluded
    for grp in groups:
        assert sum(numels[i] for i in grp) <= 262_144


def test_freeze_after_warmup_once(monkeypatch):
    calls = []
    monkeypatch.setattr(gc, "freeze", lambda: calls.append(1))
    g._reset_freeze_state()
    assert g.freeze_after_warmup(0) is False  # warmup step 0
    assert g.freeze_after_warmup(1) is True   # after warmup step 1
    assert g.freeze_after_warmup(2) is False  # exactly once
    assert len(calls) == 1
    g._reset_freeze_state()


# --- 4. role-aware FP8 AdamW + safetensors shadow ---------------------------


@pytest.mark.parametrize(
    "name,shape,expected",
    [
        ("blocks.0.attn.wq.weight", (64, 32), True),
        ("blocks.3.mlp.down_proj.weight", (32, 64), True),
        ("blocks.0.input_layernorm.weight", (32,), False),       # 1D norm
        ("blocks.0.attn.q_proj.bias", (64,), False),             # 1D bias
        ("model.embed_tokens.weight", (1000, 32), False),        # embedding
        ("lm_head.weight", (1000, 32), False),                   # tied head
        ("blocks.0.mlp.router.weight", (8, 32), False),          # MoE router
        ("blocks.0.attn.wq.lora_a.weight", (16, 32), False),     # LoRA
    ],
)
def test_fp8_role_predicate(name, shape, expected):
    assert g.fp8_adamw_role(name, torch.empty(*shape, dtype=torch.bfloat16)) is expected


def test_fp8_momentum_bounds_and_size():
    torch.manual_seed(4)
    t = torch.randn(64, 32) * 3.0
    cell = g.FP8Momentum()
    cell.write(t)
    back = cell.read()
    rel = (back - t).abs() / t.abs().clamp_min(1e-6)
    assert rel.max().item() <= 0.07  # e4m3 mantissa bound (1/16)
    assert cell.storage_bytes == t.numel() + 4  # half of BF16 state


def test_safetensors_shadow_bitwise(tmp_path):
    torch.manual_seed(5)
    tensors = {"w1": torch.randn(8, 8).to(torch.bfloat16), "w2": torch.randn(4, 4, 4).to(torch.bfloat16)}
    shadow = g.SafetensorsShadow(tmp_path / "shadow.safetensors")
    shadow.write(tensors)
    assert sorted(shadow.names()) == ["w1", "w2"]
    for name, t in tensors.items():
        assert torch.equal(shadow.tensor(name), t)
    shadow.close()


def test_master_roundtrip_all_bit_patterns():
    bits = torch.arange(65536, dtype=torch.int32) * 65536 + 12345
    x = bits.view(torch.float32)
    master = g.RemainderMaster(x)
    assert torch.equal(master.restore().view(torch.int32), bits)
    assert master.high.dtype == torch.bfloat16
    assert master.low.dtype == torch.int16


def test_fp8_wrapper_requires_opt_in():
    with pytest.raises(ValueError, match="approximate"):
        g.FP8SqrtVAdamW([("mlp.weight", torch.nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16)))])


def test_fp8_wrapper_roles_and_steps():
    p = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))
    norm = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    opt = g.FP8SqrtVAdamW([("mlp.weight", p), ("norm.weight", norm)], allow_approximate=True, lr=0.01)
    for _ in range(5):
        p.grad = torch.full_like(p, 0.1)
        norm.grad = torch.full_like(norm, 0.1)
        opt.step()
    assert torch.isfinite(p).all() and (p < 1).all()
    assert isinstance(opt.state[p]["sqrt_v"], g.FP8Momentum)
    assert opt.state[norm]["exp_avg_sq"].dtype == torch.bfloat16
    assert not g.fp8_adamw_role("mlp.weight", torch.ones(4, 4))


def test_probe_and_down_tie_priority():
    x = torch.ones(4, 8)
    c = g.probe_checkpoint("down", x, lambda: x.square())
    assert c.bytes_saved == 128 and c.recompute_s > 0
    assert g.plan_projection_cache([
        g.CheckpointCandidate("up", 10, 1),
        g.CheckpointCandidate("down", 10, 1),
    ], 1)[0].name == "down"


def test_batch_plan_preserves_per_tensor_updates():
    torch.manual_seed(90)
    initial = [torch.randn(n) for n in (3, 8, 12, 5)]
    reference = [p.clone() for p in initial]
    batched = [p.clone() for p in initial]
    grads = [torch.randn_like(p) for p in initial]
    for p, q, grad in zip(reference, batched, grads):
        p.grad = grad.clone()
        q.grad = grad.clone()
    torch.optim.AdamW(reference, foreach=False).step()
    groups = g.plan_small_tensor_batches([p.numel() for p in batched], threshold=16)
    for group in groups:
        torch.optim.AdamW([batched[i] for i in group], foreach=False).step()
    assert all(torch.equal(p, q) for p, q in zip(reference, batched))


def test_fp8_quantization_absolute_tolerance():
    x = torch.cat((torch.linspace(-100, 100, 1001), torch.tensor([0., 1e-10, 1e-5])))
    cell = g.FP8Momentum()
    cell.write(x)
    scale = x.abs().max() / 448
    assert ((cell.read() - x).abs() <= x.abs() / 16 + scale / 1024 + 1e-5).all()


def test_excluded_norm_matches_stock():
    p = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    q = torch.nn.Parameter(p.detach().clone())
    opt = g.FP8SqrtVAdamW([("norm.weight", p)], allow_approximate=True, lr=0.01)
    stock = torch.optim.AdamW([q], lr=0.01, foreach=False)
    for _ in range(5):
        p.grad = torch.randn_like(p)
        q.grad = p.grad.clone()
        opt.step()
        stock.step()
        assert torch.equal(p, q)
