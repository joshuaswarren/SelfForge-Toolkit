"""Constant Polyak-Nesterov KM (M2) outer-optimizer wrapper (Workbook #234)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import m2_km  # noqa: E402  # pyright: ignore[reportMissingImports]


def _quad_model(seed=0, n=8):
    g = torch.Generator().manual_seed(seed)
    return torch.nn.ParameterDict({"w": torch.nn.Parameter(torch.randn(n, generator=g))})


def _params(model):
    return list(model.values())


def _loss(model):
    return 0.5 * (model["w"] ** 2).sum()


def _step_once(opt, model):
    for p in _params(model):
        p.grad = torch.autograd.grad(_loss(model), p, retain_graph=True)[0]
    opt.step()
    for p in _params(model):
        p.grad = None


class _CountingInner:
    """SGD-like inner that records step calls and args; x -= lr * grad."""

    def __init__(self, params, lr=0.1):
        self.params = params
        self.lr = lr
        self.calls = 0
        self.seen_args = []

    def step(self, *args, **kwargs):
        self.calls += 1
        self.seen_args.append(args)
        with torch.no_grad():
            for p in self.params:
                if p.grad is not None:
                    p.sub_(self.lr * p.grad)


def test_identity_params_recover_inner_trajectory():
    """(lam, omega, nu) = (1, 0, 0) makes M2KM the identity on the inner step."""
    a = _quad_model()
    b = _quad_model()
    inner_a = torch.optim.AdamW(_params(a), lr=0.05)
    inner_b = torch.optim.AdamW(_params(b), lr=0.05)
    m2 = m2_km.M2KM(list(b.items()), inner_b, lam=1.0, omega=0.0, nu=0.0)
    for _ in range(10):
        _step_once(inner_a, a)
        _step_once(m2, b)
        for (na, pa), (nb, pb) in zip(a.items(), b.items()):
            assert na == nb
            # x - (x - p_inner) is not bitwise p_inner; the identity is exact
            # up to one fp rounding of the delta round-trip.
            assert torch.allclose(pa.detach(), pb.detach(), atol=1e-7)


def test_first_step_uses_m_minus1_eq_delta0():
    """Hand-computed step: inner shifts x by c, delta_0 = c, m_{-1} = delta_0."""
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    inner = _CountingInner([p], lr=0.5)
    p.grad = torch.ones(2)  # inner moves p by -0.5 -> delta = +0.5
    lam, omega, nu = 0.25, 0.5, 1.0
    opt = m2_km.M2KM([("w", p)], inner, lam=lam, omega=omega, nu=nu)
    opt.step()
    delta = torch.full((2,), 0.5)
    m_prev = delta.clone()          # m_{-1} = Delta_0
    m_new = m_prev * omega + delta * lam
    upd = m_new + (m_new - m_prev) * nu
    expected = torch.tensor([1.0, -2.0]) - upd
    assert torch.allclose(p.detach(), expected, atol=1e-7)


def test_second_step_momentum_recursion():
    """Two steps of the recursion with a constant-shift inner."""
    p = torch.nn.Parameter(torch.tensor([0.0]))
    inner = _CountingInner([p], lr=1.0)  # p -= grad; grad=0.25 -> delta=0.25
    lam, omega, nu = 0.5, 0.5, 2.0
    opt = m2_km.M2KM([("w", p)], inner, lam=lam, omega=omega, nu=nu)
    p.grad = torch.full((1,), 0.25)
    opt.step()
    x0 = torch.tensor([0.0])
    d = torch.full((1,), 0.25)
    m_im1 = d.clone()                    # m_{-1} = Delta_0
    m0 = m_im1 * omega + d * lam
    x1 = x0 - (m0 + (m0 - m_im1) * nu)    # inner move feeds only Delta_t
    assert torch.allclose(p.detach(), x1, atol=1e-7)
    p.grad = torch.full((1,), 0.25)
    opt.step()
    m1 = m0 * omega + d * lam
    x2 = x1 - (m1 + (m1 - m0) * nu)
    assert torch.allclose(p.detach(), x2, atol=1e-7)


def test_high_lr_stability_on_quadratic():
    """M2-wrapped AdamW at an LR that makes bare AdamW oscillate still converges."""
    p_m2 = _quad_model(seed=1, n=16)
    p_ref = _quad_model(seed=1, n=16)
    inner_m2 = torch.optim.AdamW(_params(p_m2), lr=0.5, betas=(0.9, 0.95))
    inner_ref = torch.optim.AdamW(_params(p_ref), lr=0.5, betas=(0.9, 0.95))
    opt = m2_km.M2KM(list(p_m2.items()), inner_m2,
                     lam=0.00475, omega=0.995, nu=104.5)
    losses_m2, losses_ref = [], []
    for _ in range(300):
        _step_once(opt, p_m2)
        _step_once(inner_ref, p_ref)
        losses_m2.append(float(_loss(p_m2)))
        losses_ref.append(float(_loss(p_ref)))
    assert all(torch.isfinite(torch.tensor(losses_m2)))
    assert losses_m2[-1] < losses_ref[-1]
    assert losses_m2[-1] < losses_m2[0]


def test_inner_steps_runs_inner_n_times():
    p = torch.nn.Parameter(torch.tensor([1.0]))
    inner = _CountingInner([p], lr=0.1)
    opt = m2_km.M2KM([("w", p)], inner, inner_steps=4,
                     lam=1.0, omega=0.0, nu=0.0)
    p.grad = torch.ones(1)
    opt.step()
    assert inner.calls == 4
    # identity params: delta accumulates 4 inner substeps -> p = x - 0.4
    assert torch.allclose(p.detach(), torch.tensor([0.6]), atol=1e-7)


def test_step_forwards_args_to_inner():
    """Token-driven inners (RCMuon-style) get active_tokens forwarded each substep."""
    p = torch.nn.Parameter(torch.randn(2, 2))
    inner = _CountingInner([p], lr=0.01)
    opt = m2_km.M2KM([("w", p)], inner, inner_steps=2)
    opt.step({"w": 8192})
    assert inner.seen_args == [({"w": 8192},), ({"w": 8192},)]


def test_momentum_dtype_halves_state_bytes():
    p = torch.nn.Parameter(torch.randn(64, 64))
    inner = torch.optim.SGD([p], lr=0.01)
    opt32 = m2_km.M2KM([("w", p)], inner)
    p.grad = torch.randn(64, 64)
    opt32.step()
    bytes32 = sum(v.numel() * v.element_size()
                  for v in opt32._st[id(p)].values())
    p2 = torch.nn.Parameter(torch.randn(64, 64))
    inner2 = torch.optim.SGD([p2], lr=0.01)
    optbf = m2_km.M2KM([("w", p2)], inner2, momentum_dtype=torch.bfloat16)
    p2.grad = torch.randn(64, 64)
    optbf.step()
    bytesbf = sum(v.numel() * v.element_size()
                  for v in optbf._st[id(p2)].values())
    # x snapshot stays fp32; two momentum buffers drop fp32 -> bf16 (+2 scales).
    assert bytes32 == p.numel() * 12
    assert bytesbf == p2.numel() * 8 + 8
    assert bytesbf < bytes32


def test_low_precision_momentum_stays_close_to_fp32():
    torch.manual_seed(2)
    p32 = _quad_model(seed=2, n=32)
    pbf = _quad_model(seed=2, n=32)
    i32 = torch.optim.AdamW(_params(p32), lr=0.05)
    ibf = torch.optim.AdamW(_params(pbf), lr=0.05)
    o32 = m2_km.M2KM(list(p32.items()), i32, lam=0.01, omega=0.99, nu=10.0)
    obf = m2_km.M2KM(list(pbf.items()), ibf, lam=0.01, omega=0.99, nu=10.0,
                     momentum_dtype=torch.float16)
    for _ in range(20):
        _step_once(o32, p32)
        _step_once(obf, pbf)
    assert torch.allclose(p32["w"].detach(), pbf["w"].detach(),
                          rtol=1e-2, atol=1e-3)


def test_param_filter_wraps_only_matching_params():
    torch.manual_seed(3)
    base = torch.nn.Parameter(torch.randn(4, 4))
    lora_a = torch.nn.Parameter(torch.randn(4, 2))
    lora_b = torch.nn.Parameter(torch.randn(2, 4))
    named = [("base.weight", base), ("lora.lora_A", lora_a),
             ("lora.lora_B", lora_b)]
    inner = torch.optim.SGD([base, lora_a, lora_b], lr=0.1)
    opt = m2_km.M2KM(named, inner,
                     param_filter=lambda n, p: "lora" in n,
                     lam=0.3, omega=0.5, nu=2.0)
    assert {n for n, _ in opt._params} == {"lora.lora_A", "lora.lora_B"}
    base_before = base.detach().clone()
    lora_a_before = lora_a.detach().clone()
    lora_b_before = lora_b.detach().clone()
    for p in (base, lora_a, lora_b):
        p.grad = torch.ones_like(p)
    opt.step()
    # base is not wrapped: it keeps exactly the inner SGD move (-0.1).
    assert torch.allclose(base.detach(), base_before - 0.1, atol=1e-7)
    # lora params are wrapped: the M2 rewrite is not the bare inner move.
    # With lam=0.3, omega=0.5, nu=2.0 the step-0 update is x_t - 0.04.
    assert torch.allclose(lora_a.detach(), lora_a_before - 0.04, atol=1e-6)
    assert torch.allclose(lora_b.detach(), lora_b_before - 0.04, atol=1e-6)


def test_state_dict_roundtrip():
    """M2 buffers round-trip; with a stateless inner the trajectories match."""
    grads = [torch.tensor([0.2, -0.1]), torch.tensor([-0.3, 0.4]),
             torch.tensor([0.1, 0.1]), torch.tensor([0.05, -0.05]),
             torch.tensor([0.2, 0.2])]

    def make(p):
        inner = _CountingInner([p], lr=0.3)
        return m2_km.M2KM([("w", p)], inner, lam=0.4, omega=0.6, nu=1.5)

    q_d = torch.nn.Parameter(torch.tensor([0.7, -0.2]))
    q_e = torch.nn.Parameter(torch.tensor([0.7, -0.2]))
    r_d, r_e = make(q_d), make(q_e)
    for g in grads[:3]:
        q_d.grad, q_e.grad = g.clone(), g.clone()
        r_d.step()
        r_e.step()
        q_d.grad = q_e.grad = None
    r_e.load_state_dict(r_d.state_dict())
    for g in grads[3:]:
        q_d.grad, q_e.grad = g.clone(), g.clone()
        r_d.step()
        r_e.step()
        q_d.grad = q_e.grad = None
    assert torch.allclose(q_d.detach(), q_e.detach(), atol=1e-7)


def test_zero_grad_delegates():
    p = torch.nn.Parameter(torch.tensor([1.0]))
    inner = torch.optim.SGD([p], lr=0.1)
    opt = m2_km.M2KM([("w", p)], inner)
    p.grad = torch.ones(1)
    opt.zero_grad()
    assert p.grad is None


def test_rejects_bad_params():
    p = torch.nn.Parameter(torch.tensor([1.0]))
    inner = torch.optim.SGD([p], lr=0.1)
    with pytest.raises(ValueError):
        m2_km.M2KM([("w", p)], inner, lam=1.5)
    with pytest.raises(ValueError):
        m2_km.M2KM([("w", p)], inner, nu=-1.0)
    with pytest.raises(ValueError):
        m2_km.M2KM([("w", p)], inner, inner_steps=0)
    with pytest.raises(ValueError):
        m2_km.M2KM([("w", p)], inner, momentum_dtype=torch.float32)
    frozen = torch.nn.Parameter(torch.tensor([1.0]), requires_grad=False)
    with pytest.raises(ValueError):
        m2_km.M2KM([("w", frozen)], inner)


def test_wraps_rc_muon_inner():
    """RCMuon-style token-driven inner: M2KM.step(active_tokens) forwards."""
    import rc_muon  # noqa: E402  # pyright: ignore[reportMissingImports]
    torch.manual_seed(5)
    w = torch.nn.Parameter(torch.randn(4, 4))
    b = torch.nn.Parameter(torch.randn(4))
    named = [("layer.weight", w), ("layer.bias", b)]
    inner = rc_muon.RCMuon(named, m_ref=1024.0, lr=0.01)
    opt = m2_km.M2KM(named, inner, lam=0.01, omega=0.99, nu=10.0)
    w.grad = torch.randn_like(w)
    b.grad = torch.randn_like(b)
    w_before = w.detach().clone()
    opt.step(512)
    assert not torch.equal(w.detach(), w_before)
