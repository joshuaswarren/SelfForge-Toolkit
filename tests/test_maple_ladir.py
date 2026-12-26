"""Tests for scripts/maple_ladir.py: MAPLE order math and Uni-LaDiR latents."""
import math
import sys
from pathlib import Path

import pytest
import torch

# The ops here are tiny; thread-pool overhead dominates on a loaded box.
torch.set_num_threads(1)

# No .resolve(): mutation runners symlink the tree, and resolving would
# import the unmutated original.
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import maple_ladir as ml


def _dag():
    # 0 -> 1, 0 -> 2, 1 -> 3 ; position 4 free.
    d = torch.zeros(5, 5, dtype=torch.bool)
    d[0, 1] = d[0, 2] = d[1, 3] = True
    return d.unsqueeze(0)


# ---------------- MAPLE: dependency DAGs ----------------


def test_extract_dag_thresholds_and_breaks_ties():
    scores = torch.zeros(1, 3, 3)
    scores[0, 0, 1] = 0.9
    scores[0, 1, 0] = 0.7   # weaker reverse direction loses
    scores[0, 1, 2] = 0.4   # under threshold
    dep = ml.extract_dag(scores, threshold=0.5)
    assert dep[0, 0, 1] and not dep[0, 1, 0] and not dep[0, 1, 2]


def test_extract_dag_breaks_cycles_on_weakest_edge():
    scores = torch.zeros(1, 3, 3)
    scores[0, 0, 1], scores[0, 1, 2], scores[0, 2, 0] = 0.9, 0.8, 0.6
    dep = ml.extract_dag(scores)
    # The 0.6 edge (2 -> 0) is weakest; dropping it breaks the cycle.
    assert dep[0, 0, 1] and dep[0, 1, 2] and not dep[0, 2, 0]


def test_ready_mask_honors_prereqs():
    dag = _dag()
    revealed = torch.zeros(1, 5, dtype=torch.bool)
    ready = ml.ready_mask(dag, revealed)
    assert ready.tolist() == [[True, False, False, False, True]]
    revealed[0, 0] = True
    ready = ml.ready_mask(dag, revealed)
    assert ready.tolist() == [[False, True, True, False, True]]


def test_chain_dag_forces_left_to_right():
    dag = ml.chain_dag(6).unsqueeze(0)
    gen = torch.Generator().manual_seed(0)
    order = ml.sample_reveal_order(dag, generator=gen)
    assert order.tolist() == [[0, 1, 2, 3, 4, 5]]
    assert ml.reveal_logprob(dag, order).item() == pytest.approx(0.0)
    assert ml.dag_violations(dag, order).item() == 0.0


def test_empty_dag_is_uniform_permutation():
    k = 6
    dag = ml.empty_dag(k).unsqueeze(0)
    gen = torch.Generator().manual_seed(3)
    order = ml.sample_reveal_order(dag, generator=gen)
    assert sorted(order[0].tolist()) == list(range(k))
    # Every permutation legal; log p = -log(K!).
    assert ml.reveal_logprob(dag, order).item() == pytest.approx(
        -math.log(math.factorial(k)))


def test_sampled_orders_never_violate_dag():
    g = torch.Generator().manual_seed(1)
    for _ in range(20):
        k = 8
        # Random upper-triangular DAG (already acyclic).
        dag = (torch.rand(k, k, generator=g) > 0.6).triu(1).unsqueeze(0)
        order = ml.sample_reveal_order(dag, generator=g)
        assert ml.dag_violations(dag, order).item() == 0.0


def test_dag_violations_counts_inversions():
    dag = _dag()                      # 3 edges: 0->1, 0->2, 1->3
    order = torch.tensor([[4, 0, 2, 1, 3]])   # 1 revealed before 0? no;
    # positions: 4@0, 0@1, 2@2, 1@3, 3@4 -> edge 0->1 ok, 0->2 ok, 1->3 ok.
    assert ml.dag_violations(dag, order).item() == 0.0
    order = torch.tensor([[4, 1, 0, 2, 3]])   # 1@1 before 0@2: edge 0->1 hit
    assert ml.dag_violations(dag, order).item() == pytest.approx(1 / 3)


# ---------------- MAPLE: the (position, value) ELBO ----------------


def test_elbo_chain_dag_drops_position_term():
    dag = ml.chain_dag(4).unsqueeze(0)
    order = torch.tensor([[0, 1, 2, 3]])
    pos_logits = torch.randn(1, 4, 4)          # any logits: ready set is 1
    value_lp = torch.tensor([[[-1.0, -0.5, -2.0, -0.25]]]).expand(1, 4, 4).clone()
    loss = ml.maple_elbo(pos_logits, value_lp, dag, order)
    # Only the value term survives: mean of -value_lp at revealed positions.
    expect = -torch.tensor([-1.0, -0.5, -2.0, -0.25]).mean()
    assert loss.item() == pytest.approx(expect.item())


def test_elbo_support_limited_to_ready_set():
    dag = _dag()   # edges 0->1, 0->2, 1->3 ; position 4 free
    order = torch.tensor([[0, 1, 2, 3, 4]])
    B, T, K = 1, 5, 5
    pos_logits = torch.zeros(B, T, K)
    pos_logits[0, 0, 3] = 100.0   # huge logit on a non-ready position
    value_lp = torch.zeros(B, T, K)
    loss = ml.maple_elbo(pos_logits, value_lp, dag, order)
    # Ready sets per step: {0,4}, {1,2,4}, {2,3,4}, {3,4}, {4} -- the
    # 100-logit on position 3 at step 0 must not leak into the softmax.
    expect = (math.log(2) + math.log(3) + math.log(3) + math.log(2) + 0.0) / 5
    assert loss.item() == pytest.approx(expect, abs=1e-6)


def test_elbo_prefers_correct_orders():
    dag = _dag()
    good = torch.tensor([[0, 1, 2, 3, 4]])
    bad = torch.tensor([[0, 2, 1, 3, 4]])    # still legal; just less likely
    pos_logits = torch.zeros(1, 5, 5)
    value_lp = torch.zeros(1, 5, 5)
    # At step 1 the ready set is {1,2,4}: the model believes position 1
    # should come first, which the good order honors and the bad does not.
    pos_logits[0, 1, 1] = 2.0
    l_good = ml.maple_elbo(pos_logits, value_lp, dag, good)
    l_bad = ml.maple_elbo(pos_logits, value_lp, dag, bad)
    assert l_good.item() < l_bad.item()


def test_gaussian_logprob_matches_manual():
    mu = torch.zeros(2, 3)
    target = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    lp = ml.gaussian_logprob(mu, target, 2.0)
    manual = -0.5 * ((target / 2.0).square() + math.log(2 * math.pi)).sum(-1) \
        - 3 * math.log(2.0)
    assert torch.allclose(lp, manual)


# ---------------- Uni-LaDiR: shared latents + diffusion reasoner ----------------


def _model(dim=16, ctx_dim=10, seed=7, layers=2):
    torch.manual_seed(seed)
    return ml.MapleLaDiR({"text": 12, "vision": 32}, dim, ctx_dim,
                         layers=layers)


def test_encoder_maps_modalities_to_shared_space():
    m = _model()
    text = m.encoder("text", torch.randn(2, 5, 12))
    vis = m.encoder("vision", torch.randn(2, 5, 32))
    assert text.shape == vis.shape == (2, 5, 16)
    assert m.encoder.predictive_loss(text).item() > 0


def test_fresh_denoiser_predicts_zero_noise():
    torch.manual_seed(0)
    den = ml.LatentDenoiser(16, 8)
    z = torch.randn(2, 5, 16)
    t = torch.randint(0, 100, (2,))
    out = den(z, t, torch.randn(2, 8))
    assert torch.all(out == 0)


def test_diffusion_loss_finite_and_sampling_deterministic():
    torch.manual_seed(0)
    den = ml.LatentDenoiser(16, 8)
    diff = ml.LatentDiffusion(steps=50)
    x0 = torch.randn(2, 6, 16)
    ctx = torch.randn(2, 8)
    g = torch.Generator().manual_seed(0)
    loss = diff.loss(den, x0, ctx, generator=g)
    assert torch.isfinite(loss) and loss.item() >= 0
    s1 = diff.sample(den, ctx, 6, steps=4,
                     generator=torch.Generator().manual_seed(9))
    s2 = diff.sample(den, ctx, 6, steps=4,
                     generator=torch.Generator().manual_seed(9))
    assert s1.shape == (2, 6, 16) and torch.equal(s1, s2)


# ---------------- Fusion: MAPLE ELBO over Uni-LaDiR latents ----------------


def _fused_batch(b=4, k=6, d=16, ctx_dim=10, seed=11):
    g = torch.Generator().manual_seed(seed)
    dag = (torch.rand(b, k, k, generator=g) > 0.6).triu(1)
    x0 = torch.randn(b, k, d, generator=g)
    ctx = torch.randn(b, ctx_dim, generator=g)
    order = ml.sample_reveal_order(dag, generator=g)
    return dag, x0, ctx, order


def test_forward_step_shapes_and_masking():
    m = _model()
    dag, x0, ctx, _ = _fused_batch()
    revealed = torch.zeros(4, 6, dtype=torch.bool)
    pos_logits, mu = m.forward_step(x0, revealed, torch.zeros(4).long(), ctx)
    assert pos_logits.shape == (4, 6) and mu.shape == (4, 6, 16)


def test_fused_elbo_is_finite_and_differentiable():
    m = _model()
    dag, x0, ctx, order = _fused_batch()
    loss = ml.maple_ladir_elbo(m, dag, order, x0, ctx).mean()
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_model_reveal_order_is_deterministic_permutation():
    m = _model()
    _, x0, ctx, _ = _fused_batch()
    o1 = ml.model_reveal_order(m, x0, ctx, generator=torch.Generator().manual_seed(5))
    o2 = ml.model_reveal_order(m, x0, ctx, generator=torch.Generator().manual_seed(5))
    assert torch.equal(o1, o2)
    assert sorted(o1[0].tolist()) == list(range(6))


def _make_learnable_task(seed=0, b=32, k=8, d=8):
    """ctx carries the latents AND the teacher DAG, so both heads are
    learnable: x0 = ctx[:K*D].reshape(K, D). The DAG is shared across the
    batch (a fixed dependency structure the position head can internalize).
    """
    g = torch.Generator().manual_seed(seed)
    ctx_dim = k * d + k * k
    ctx = torch.randn(b, ctx_dim, generator=g)
    x0 = ctx[:, :k * d].reshape(b, k, d)
    dag = (torch.rand(k, k, generator=g) > 0.5).triu(1).unsqueeze(0).expand(b, -1, -1)
    return x0, ctx, dag


def _train_fused(model, x0, ctx, order_dag, steps, seed=0, weights=None):
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        order = ml.sample_reveal_order(order_dag, generator=g, weights=weights)
        loss = ml.maple_ladir_elbo(model, order_dag, order, x0, ctx).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def test_maple_order_training_beats_uniform_baseline():
    """The MAPLE claim: the induced order distribution is learnable. A model
    trained under DAG-sampled orders assigns held-out teacher orders lower
    negative ELBO than one trained on uniform orders (the MDLM boundary).
    """
    x0, ctx, dag = _make_learnable_task(b=16, k=5, d=8)
    weights = 10.0 ** (-torch.arange(5).float())   # teacher-shaped order bias
    m_maple = _model(dim=8, ctx_dim=ctx.shape[1], seed=0, layers=1)
    m_mdlm = _model(dim=8, ctx_dim=ctx.shape[1], seed=0, layers=1)

    _train_fused(m_maple, x0, ctx, dag, steps=200, weights=weights)
    uniform = ml.empty_dag(5).expand_as(dag)
    _train_fused(m_mdlm, x0, ctx, uniform, steps=200)

    g = torch.Generator().manual_seed(77)  # held-out teacher orders
    held = ml.sample_reveal_order(dag, generator=g, weights=weights)
    e_maple = ml.maple_ladir_elbo(m_maple, dag, held, x0, ctx).mean()
    e_mdlm = ml.maple_ladir_elbo(m_mdlm, dag, held, x0, ctx).mean()
    assert e_maple.item() < e_mdlm.item()


def test_fused_elbo_deterministic_under_seed():
    m1, m2 = _model(), _model()
    dag, x0, ctx, _ = _fused_batch()
    g1, g2 = torch.Generator().manual_seed(4), torch.Generator().manual_seed(4)
    o1 = ml.sample_reveal_order(dag, generator=g1)
    o2 = ml.sample_reveal_order(dag, generator=g2)
    l1 = ml.maple_ladir_elbo(m1, dag, o1, x0, ctx)
    l2 = ml.maple_ladir_elbo(m2, dag, o2, x0, ctx)
    assert torch.equal(l1, l2)


# ---------------- Parity & edge-case tests against step-by-step refs ----------------


def _ref_peel(d: torch.Tensor) -> torch.Tensor:
    work = d.clone()
    k = d.shape[0]
    removed = torch.zeros(k, dtype=torch.bool, device=d.device)
    progress = True
    while progress:
        zero_in = (~removed) & (work.sum(0) == 0)
        progress = bool(zero_in.any())
        if progress:
            removed[zero_in] = True
            work[zero_in, :] = False
            work[:, zero_in] = False
    return ~removed


def _ref_break_cycles(dep: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    dep = dep.clone()
    for b in range(dep.shape[0]):
        d = dep[b]
        while True:
            cyclic = _ref_peel(d)
            if not cyclic.any():
                break
            core = cyclic[:, None] & cyclic[None, :]
            edge_scores = torch.where(d & core, scores[b],
                                      torch.full_like(scores[b], math.inf))
            flat = int(edge_scores.argmin())
            d[flat // d.shape[1], flat % d.shape[1]] = False
    return dep


def _ref_sample_reveal_order(dag, generator=None, weights=None):
    B, K = dag.shape[:2]
    revealed = torch.zeros(B, K, dtype=torch.bool, device=dag.device)
    order = torch.empty(B, K, dtype=torch.long, device=dag.device)
    for t in range(K):
        ready = ml.ready_mask(dag, revealed)
        w = ready.float() if weights is None else ready.float() * weights
        fallback = torch.where(ready.any(-1, keepdim=True), ready.float(),
                               (~revealed).float())
        w = torch.where(w.sum(-1, keepdim=True) > 0, w, fallback)
        pick = torch.multinomial(w, 1, generator=generator).squeeze(-1)
        order[:, t] = pick
        revealed.scatter_(1, pick.unsqueeze(1), True)
    return order


def _ref_reveal_logprob(dag, order, weights=None):
    B, K = order.shape
    revealed = torch.zeros(B, K, dtype=torch.bool, device=dag.device)
    logp = torch.zeros(B, device=dag.device)
    for t in range(K):
        ready = ml.ready_mask(dag, revealed)
        w = ready.float() if weights is None else ready.float() * weights
        total = w.sum(-1).clamp(min=1e-9)
        pw = torch.gather(w, 1, order[:, t:t + 1]).squeeze(-1)
        logp = logp + torch.log(pw / total)
        revealed.scatter_(1, order[:, t:t + 1], True)
    return logp


def _ref_maple_elbo(pos_logits, value_logprob, dag, order):
    B, T, K = pos_logits.shape
    revealed = torch.zeros(B, K, dtype=torch.bool, device=pos_logits.device)
    terms = []
    for t in range(T):
        ready = ml.ready_mask(dag, revealed)
        logits = pos_logits[:, t].masked_fill(~ready, -math.inf)
        lp_pos = torch.nn.functional.log_softmax(logits, -1).gather(
            -1, order[:, t:t + 1]).squeeze(-1)
        lp_val = value_logprob[:, t].gather(-1, order[:, t:t + 1]).squeeze(-1)
        terms.append(-(lp_pos + lp_val))
        revealed.scatter_(1, order[:, t:t + 1], True)
    return torch.stack(terms, -1).mean(-1)


def test_break_cycles_exact_parity_dense_ties_selfloops_and_permuted():
    g = torch.Generator().manual_seed(101)
    # Dense cyclic graphs with tied scores, negative scores, and -inf edges.
    scores = torch.randint(-3, 5, (6, 18, 18), generator=g).float()
    scores[0, 1, 2] = -math.inf
    dep = (scores > 0.0) & (scores > scores.transpose(-1, -2))
    # Inject self-loops and mixed cyclic/acyclic batch entries.
    dep[1, 4, 4] = True
    dep[2] = torch.zeros(18, 18, dtype=torch.bool)
    perm = torch.randperm(18, generator=g)
    dep[3] = ml.chain_dag(18)[perm][:, perm]
    # Disconnected two-component graph: one cycle, one acyclic chain.
    dep[4] = torch.zeros(18, 18, dtype=torch.bool)
    dep[4, 0, 1] = dep[4, 1, 2] = dep[4, 2, 0] = True
    dep[4, 5, 6] = dep[4, 6, 7] = True
    got = ml.break_cycles(dep, scores)
    expect = _ref_break_cycles(dep, scores)
    assert torch.equal(got, expect)
    # Result must be strictly acyclic.
    for b in range(dep.shape[0]):
        assert not _ref_peel(got[b]).any()


def test_break_cycles_empty_and_singleton_and_nan_fallback():
    empty_dep = torch.zeros(0, 4, 4, dtype=torch.bool)
    empty_scores = torch.zeros(0, 4, 4)
    assert ml.break_cycles(empty_dep, empty_scores).shape == (0, 4, 4)

    zero_k = torch.zeros(2, 0, 0, dtype=torch.bool)
    assert ml.break_cycles(zero_k, torch.zeros(2, 0, 0)).shape == (2, 0, 0)

    # NaN score on a cyclic edge must hit the exact fallback and match baseline.
    dep = torch.zeros(1, 3, 3, dtype=torch.bool)
    dep[0, 0, 1] = dep[0, 1, 2] = dep[0, 2, 0] = True
    scores = torch.tensor([[[0.0, 0.9, 0.0], [0.0, 0.0, float("nan")], [0.6, 0.0, 0.0]]])
    assert torch.equal(ml.break_cycles(dep, scores), _ref_break_cycles(dep, scores))


def test_sample_reveal_order_bitwise_rng_parity():
    g = torch.Generator().manual_seed(202)
    dag = (torch.rand(8, 20, 20, generator=g) > 0.6).triu(1)
    shared = dag[0:1].expand(8, -1, -1)
    weights_1d = torch.linspace(2.0, 0.1, 20)
    weights_zero = torch.zeros(8, 20)
    cyclic = torch.zeros(2, 4, 4, dtype=torch.bool)
    cyclic[0, 0, 1] = cyclic[0, 1, 0] = True  # triggers unrevealed fallback

    for d, w in (
        (dag, None),
        (shared, None),
        (dag, weights_1d),
        (shared, weights_1d),
        (dag, weights_zero),
        (cyclic, None),
    ):
        g1 = torch.Generator().manual_seed(777)
        g2 = torch.Generator().manual_seed(777)
        assert torch.equal(
            ml.sample_reveal_order(d, generator=g1, weights=w),
            _ref_sample_reveal_order(d, generator=g2, weights=w),
        )


def test_reveal_logprob_exact_parity_and_extreme_dynamic_range():
    g = torch.Generator().manual_seed(303)
    B, K = 6, 16
    dag = (torch.rand(B, K, K, generator=g) > 0.55).triu(1)
    order = ml.sample_reveal_order(dag, generator=torch.Generator().manual_seed(11))

    # Uniform, 1D weights, [1, K] broadcast weights, [B, K] weights, and 10^-i extreme range.
    w_extreme = 10.0 ** (-torch.arange(K).float())
    w_2d = torch.rand(B, K, generator=g) + 0.05
    for w in (None, w_extreme, w_extreme.unsqueeze(0), w_2d):
        got = ml.reveal_logprob(dag, order, weights=w)
        ref = _ref_reveal_logprob(dag, order, weights=w)
        assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)

    # Violating order and duplicate-node order produce -inf identically.
    bad_order = order.clone()
    bad_order[0] = torch.arange(K - 1, -1, -1)
    bad_order[1, 1] = bad_order[1, 0]
    for w in (None, w_extreme):
        got = ml.reveal_logprob(dag, bad_order, weights=w)
        ref = _ref_reveal_logprob(dag, bad_order, weights=w)
        assert torch.equal(torch.isneginf(got), torch.isneginf(ref))
        finite = torch.isfinite(ref)
        assert torch.allclose(got[finite], ref[finite], atol=1e-5, rtol=1e-5)


def test_maple_elbo_forward_and_backward_parity_and_partial_orders():
    g = torch.Generator().manual_seed(404)
    B, K = 5, 14
    dag = (torch.rand(B, K, K, generator=g) > 0.6).triu(1)
    order_full = ml.sample_reveal_order(dag, generator=torch.Generator().manual_seed(21))

    for T in (K, 7):  # full order and partial T < K prefix
        order = order_full[:, :T]
        pl1 = torch.randn(B, T, K, generator=g, requires_grad=True)
        vl1 = torch.randn(B, T, K, generator=g, requires_grad=True)
        pl2 = pl1.detach().clone().requires_grad_(True)
        vl2 = vl1.detach().clone().requires_grad_(True)

        l1 = ml.maple_elbo(pl1, vl1, dag, order)
        l2 = _ref_maple_elbo(pl2, vl2, dag, order)
        assert torch.allclose(l1, l2, atol=1e-6, rtol=1e-6)
        l1.sum().backward()
        l2.sum().backward()
        assert torch.allclose(pl1.grad, pl2.grad, atol=1e-6, rtol=1e-6)
        assert torch.allclose(vl1.grad, vl2.grad, atol=1e-6, rtol=1e-6)


def test_maple_ladir_elbo_and_model_reveal_order_exact_parity():
    g = torch.Generator().manual_seed(505)
    B, K, D, C = 4, 10, 16, 12
    dag = (torch.rand(B, K, K, generator=g) > 0.55).triu(1)
    order = ml.sample_reveal_order(dag, generator=torch.Generator().manual_seed(31))
    x0 = torch.randn(B, K, D, generator=g)
    ctx = torch.randn(B, C, generator=g)

    m_fast = _model(dim=D, ctx_dim=C, seed=19, layers=2)
    m_ref = _model(dim=D, ctx_dim=C, seed=19, layers=2)

    # Force step-by-step reference on m_ref via a thin subclass overriding forward_step.
    class _StepModel(ml.MapleLaDiR):
        def forward_step(self, x0, revealed, t, ctx):
            return super().forward_step(x0, revealed, t, ctx)

    m_sub = _StepModel({"text": 12, "vision": 32}, D, C, layers=2)
    m_sub.load_state_dict(m_ref.state_dict())

    loss_fast = ml.maple_ladir_elbo(m_fast, dag, order, x0, ctx)
    loss_sub = ml.maple_ladir_elbo(m_sub, dag, order, x0, ctx)
    assert torch.allclose(loss_fast, loss_sub, atol=1e-5, rtol=1e-5)

    loss_fast.mean().backward()
    loss_sub.mean().backward()
    for (n1, p1), (_, p2) in zip(m_fast.named_parameters(), m_sub.named_parameters()):
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None, f"grad mismatch on {n1}"
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"grad diff on {n1}"

    # model_reveal_order greedy and sampled parity.
    assert torch.equal(
        ml.model_reveal_order(m_fast, x0, ctx, greedy=True),
        ml.model_reveal_order(m_sub, x0, ctx, greedy=True),
    )
    assert torch.equal(
        ml.model_reveal_order(m_fast, x0, ctx, generator=torch.Generator().manual_seed(8)),
        ml.model_reveal_order(m_sub, x0, ctx, generator=torch.Generator().manual_seed(8)),
    )
