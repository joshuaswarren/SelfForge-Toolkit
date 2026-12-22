"""WaveMuon wave-damped spectral-orthogonal optimizer (Workbook #286, Joshua #16327)."""
import io
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import wave_muon as wm  # noqa: E402  # pyright: ignore[reportMissingImports]


def _linear_setup(d_in=16, d_out=8, n=64, seed=7):
    torch.manual_seed(seed)
    X = torch.randn(n, d_in)
    W_true = torch.randn(d_in, d_out)
    Y = X @ W_true
    w = torch.nn.Parameter(torch.zeros(d_in, d_out))
    return X, Y, W_true, w


def test_ns5_flattens_spectrum():
    """The polar step presses the spectrum toward 1 (5 quintic iters overshoot
    slightly: sigma_max ~1.13, sigma_min ~0.68 on well-conditioned input)."""
    torch.manual_seed(0)
    o = wm.ns5(torch.randn(32, 16))
    svals = torch.linalg.svdvals(o)
    assert svals.max().item() == pytest.approx(1.13, abs=0.05)
    assert svals.min().item() == pytest.approx(0.68, abs=0.15)
    # tall input takes the transpose path and still orthonormalizes
    o_tall = wm.ns5(torch.randn(16, 32))
    assert o_tall.shape == (16, 32)
    assert torch.linalg.svdvals(o_tall).max().item() == pytest.approx(1.13, abs=0.05)


def test_ns5_zero_and_tiny_inputs_are_finite():
    assert wm.ns5(torch.zeros(8, 4)).abs().max().item() == 0.0
    assert torch.isfinite(wm.ns5(torch.full((8, 4), 1e-30))).all()
    assert torch.isfinite(wm.ns5(torch.full((8, 4), 1e30))).all()


def test_damp_is_a_contraction():
    """||u|| <= ||O|| for every carrier direction and damping ratio."""
    torch.manual_seed(1)
    opt = wm.WaveMuon([], lr=0.02)
    for zeta in (0.0, 0.3, 0.5, 0.9, 1.0):
        opt.zeta = zeta
        for _ in range(20):
            o = torch.randn(12, 6)
            c = torch.randn(12, 6) * 0.3
            u = opt._damp(o, c)
            assert u.norm() <= o.norm() + 1e-5


def test_first_step_has_no_damping():
    """An empty carrier cannot damp: step one is the raw Muon step."""
    opt = wm.WaveMuon([], zeta=0.9)
    o = torch.randn(8, 4)
    assert torch.equal(opt._damp(o, torch.zeros(8, 4)), o)


def test_zeta_zero_is_plain_muon():
    """zeta=0 returns O untouched for any carrier."""
    opt = wm.WaveMuon([], zeta=0.0)
    torch.manual_seed(2)
    o, c = torch.randn(8, 4), torch.randn(8, 4)
    assert torch.equal(opt._damp(o, c), o)


def _run_alternating(opt, w, g, steps):
    norms = []
    for i in range(steps):
        w.grad = g if i % 2 == 0 else -g
        before = w.detach().clone()
        opt.step()
        norms.append((w.detach() - before).norm().item())
    return norms


def test_alternating_gradients_are_wave_damped():
    """A step-to-step sign flip is a carrier reversal: the step shrinks ~1-zeta."""
    torch.manual_seed(3)
    g = torch.randn(16, 8)
    w_d = torch.nn.Parameter(torch.randn(16, 8))
    w_u = torch.nn.Parameter(w_d.detach().clone())
    damped = wm.WaveMuon([("w", w_d)], lr=0.02, wd=0.0, zeta=0.9)
    undamped = wm.WaveMuon([("w", w_u)], lr=0.02, wd=0.0, zeta=0.0)
    nd = _run_alternating(damped, w_d, g, 20)
    nu = _run_alternating(undamped, w_u, g, 20)
    md = sum(nd[-10:]) / 10
    mu = sum(nu[-10:]) / 10
    assert md < 0.3 * mu, f"damped step {md:.5f} not << undamped {mu:.5f}"
    # Steady-state bound is (1 - zeta) = 0.1 plus carrier-transient slack.
    assert md == pytest.approx(0.1 * mu, rel=0.35)


def test_coherent_gradients_take_the_full_muon_step():
    """A persistent direction keeps ~all of the undamped step magnitude."""
    torch.manual_seed(4)
    g = torch.randn(16, 8)
    w_d = torch.nn.Parameter(torch.randn(16, 8))
    w_u = torch.nn.Parameter(w_d.detach().clone())
    damped = wm.WaveMuon([("w", w_d)], lr=0.02, wd=0.0, zeta=0.9)
    undamped = wm.WaveMuon([("w", w_u)], lr=0.02, wd=0.0, zeta=0.0)
    nd, nu = [], []
    for _ in range(20):
        for w, opt, acc in ((w_d, damped, nd), (w_u, undamped, nu)):
            w.grad = g.clone()
            before = w.detach().clone()
            opt.step()
            acc.append((w.detach() - before).norm().item())
    md, mu = sum(nd[-10:]) / 10, sum(nu[-10:]) / 10
    # The orthogonal residual is damped but the carrier-aligned bulk is not.
    assert md > 0.8 * mu, f"damped step {md:.5f} lost too much vs {mu:.5f}"
    assert md <= mu + 1e-6


def test_param_step_norm_is_bounded():
    """Gradient-step stability: |dp| <= lr * alpha_asp * ||O||_F every step."""
    torch.manual_seed(5)
    w = torch.nn.Parameter(torch.randn(24, 8))   # alpha_asp = sqrt(3)
    opt = wm.WaveMuon([("w", w)], lr=0.02, wd=0.0, zeta=0.7)
    # ||u||_F <= ||O||_F <= sigma_max(NS5) * sqrt(min(m, n)) < 1.2 * sqrt(8)
    bound = 0.02 * (24 / 8) ** 0.5 * 1.2 * (8 ** 0.5)
    for _ in range(30):
        w.grad = torch.randn(24, 8)
        before = w.detach().clone()
        opt.step()
        step = (w.detach() - before).norm().item()
        assert step <= bound * 1.05, f"step {step:.5f} exceeds bound {bound:.5f}"


def test_zero_nans_under_degenerate_gradients():
    """Zero, huge, and noisy gradients all leave finite params and state."""
    for fill in (0.0, 1e30, -1e30):
        torch.manual_seed(6)
        w = torch.nn.Parameter(torch.randn(16, 8))
        opt = wm.WaveMuon([("w", w)], lr=0.02)
        for _ in range(10):
            w.grad = torch.full((16, 8), fill)
            opt.step()
        assert torch.isfinite(w).all(), f"param went non-finite on grad={fill}"
        for st in opt.state.values():
            assert all(torch.isfinite(v).all() for k, v in st.items()
                       if torch.is_tensor(v))


def test_zero_grad_applies_only_weight_decay():
    torch.manual_seed(7)
    w = torch.nn.Parameter(torch.randn(8, 4))
    init = w.detach().clone()
    opt = wm.WaveMuon([("w", w)], lr=0.02, wd=0.1)
    for _ in range(4):
        w.grad = torch.zeros(8, 4)
        opt.step()
    alpha = (8 / 4) ** 0.5
    torch.testing.assert_close(w.detach(), init * (1 - 0.02 * alpha * 0.1) ** 4)


def test_checkpoint_roundtrip_bitwise():
    """state_dict through torch.save resumes with identical continued steps."""
    torch.manual_seed(8)
    w = torch.nn.Parameter(torch.randn(16, 8))
    opt = wm.WaveMuon([("w", w)], lr=0.02, zeta=0.6)
    grads = [torch.randn(16, 8) for _ in range(18)]
    for g in grads[:12]:
        w.grad = g
        opt.step()

    buf = io.BytesIO()
    torch.save(opt.state_dict(), buf)
    buf.seek(0)
    sd = torch.load(buf, weights_only=False)

    w2 = torch.nn.Parameter(w.detach().clone())
    opt2 = wm.WaveMuon([("w", w2)], lr=0.02, zeta=0.6)
    opt2.load_state_dict(sd)

    for g in grads[12:]:
        w.grad = g
        w2.grad = g.clone()
        opt.step()
        opt2.step()
    assert torch.equal(w.detach(), w2.detach())
    assert torch.equal(opt.state[id(w)]["m"], opt2.state[id(w2)]["m"])
    assert torch.equal(opt.state[id(w)]["c"], opt2.state[id(w2)]["c"])


def test_load_state_dict_rejects_foreign_checkpoint():
    w = torch.nn.Parameter(torch.randn(8, 4))
    opt = wm.WaveMuon([("w", w)])
    with pytest.raises(ValueError, match="not a WaveMuon state dict"):
        opt.load_state_dict({"matrix": {"w": {"m": torch.zeros(8, 4),
                                              "c": torch.zeros(8, 4)}}})
    # An AdamW checkpoint is foreign too.
    adamw_sd = torch.optim.AdamW([w]).state_dict()
    with pytest.raises(ValueError, match="not a WaveMuon state dict"):
        opt.load_state_dict(adamw_sd)
    base = {"_format": wm._STATE_FORMAT}
    with pytest.raises(ValueError, match="unknown matrix parameter"):
        opt.load_state_dict({**base, "matrix":
                             {"not_w": {"m": torch.zeros(8, 4),
                                        "c": torch.zeros(8, 4)}}})
    with pytest.raises(ValueError, match="shape"):
        opt.load_state_dict({**base, "matrix":
                             {"w": {"m": torch.zeros(4, 4),
                                    "c": torch.zeros(4, 4)}}})


def test_load_state_dict_rejects_incomplete_entries():
    """A matrix entry needs both m and c; a companion entry needs m, v, t."""
    w = torch.nn.Parameter(torch.randn(8, 4))
    b = torch.nn.Parameter(torch.randn(4))
    opt = wm.WaveMuon([("w", w), ("b", b)])
    base = {"_format": wm._STATE_FORMAT}
    with pytest.raises(ValueError, match="exactly"):
        opt.load_state_dict({**base, "matrix": {"w": {"m": torch.zeros(8, 4)}}})
    with pytest.raises(ValueError, match="exactly"):
        opt.load_state_dict({**base, "matrix": {"w": {
            "m": torch.zeros(8, 4), "c": torch.zeros(8, 4), "x": 1}}})
    with pytest.raises(ValueError, match="exactly"):
        opt.load_state_dict({**base, "companion": {"b": {
            "m": torch.zeros(4), "v": torch.zeros(4)}}})
    # Empty groups and lazy parameters are legitimate.
    opt.load_state_dict({**base, "matrix": {}, "companion": {}})
    assert opt.state == {}


def test_load_is_atomic_and_restores_snapshot():
    """A rejected load mutates nothing; an accepted one drops post-save state."""
    torch.manual_seed(14)
    a = torch.nn.Parameter(torch.randn(4, 4))
    b = torch.nn.Parameter(torch.randn(4, 4))
    opt = wm.WaveMuon([("a", a), ("b", b)], lr=0.02, wd=0.0)
    a.grad = torch.randn(4, 4)
    opt.step()                       # only A stepped
    sd = opt.state_dict()
    # B steps after the snapshot, gaining live momentum.
    b.grad = torch.eye(4)
    opt.step()
    b_init = b.detach().clone()
    opt.load_state_dict(sd)          # restore: B's post-snapshot state is gone
    b.grad = torch.zeros(4, 4)
    opt.step()
    assert torch.equal(b.detach(), b_init), "restored snapshot kept stale momentum"
    # Rejected load leaves live state untouched.
    keys_before = set(opt.state)
    m_before = opt.state[id(a)]["m"].clone()
    with pytest.raises(ValueError):
        opt.load_state_dict({"_format": wm._STATE_FORMAT,
                             "matrix": {"a": {"m": torch.zeros(2, 2),
                                              "c": torch.zeros(2, 2)}}})
    assert set(opt.state) == keys_before
    assert torch.equal(opt.state[id(a)]["m"], m_before)


def test_tiny_underflowed_carrier_keeps_contraction():
    """wBG repro: carrier ~4e-23 underflows fp32; the split must still contract."""
    def run(zeta):
        w = torch.nn.Parameter(torch.zeros(2, 2))
        opt = wm.WaveMuon([("w", w)], lr=0.02, wd=0.0, zeta=zeta)
        w.grad = torch.diag(torch.tensor([9e-31, 0.0]))
        opt.step()
        before = w.detach().clone()
        w.grad = torch.diag(torch.tensor([1.0, 0.0]))
        opt.step()
        return (w.detach() - before).norm().item() / 0.02
    damped = run(0.5)
    undamped = run(0.0)
    assert damped <= undamped * 1.01, f"{damped:.6f} > {undamped:.6f}"


def test_fp16_companion_rows_stay_finite():
    """wBG repro: fp16 embed rows with zero grads hit 0/0 under fp16 moments."""
    emb = torch.nn.Embedding(4, 3, dtype=torch.float16)
    torch.manual_seed(15)
    with torch.no_grad():
        emb.weight.copy_(torch.randn(4, 3).half())
    opt = wm.WaveMuon([("model.embed_tokens.weight", emb.weight)],
                      lr=0.02, companion_wd=0.01)
    init = emb.weight.detach().clone()
    emb(torch.tensor([0])).sum().backward()
    opt.step()
    assert torch.isfinite(emb.weight).all()
    decay = 1.0 - 0.02 * 0.01
    for i in (1, 2, 3):              # untouched rows: decay only, no NaN
        torch.testing.assert_close(emb.weight[i], init[i] * decay,
                                   atol=1e-3, rtol=1e-3)


def test_determinism_bitwise():
    """Same seeds and grads give bitwise-identical trajectories."""
    def run():
        torch.manual_seed(9)
        w = torch.nn.Parameter(torch.randn(16, 8))
        opt = wm.WaveMuon([("w", w)], lr=0.02, zeta=0.7)
        for _ in range(15):
            w.grad = torch.randn(16, 8)
            opt.step()
        return w.detach()
    assert torch.equal(run(), run())


def test_partition_lora_full_and_embed():
    """2D non-embed weights take polar steps; 1D/embed/lm_head take AdamW."""
    torch.manual_seed(10)
    model = torch.nn.Sequential(
        torch.nn.Linear(16, 8), torch.nn.ReLU(), torch.nn.Linear(8, 4))
    embed = torch.nn.Parameter(torch.randn(32, 16))
    named = [(f"model.{n}", p) for n, p in model.named_parameters()]
    named += [("embed_tokens.weight", embed)]
    opt = wm.WaveMuon(named, lr=0.02)
    m_names = {n for n, _ in opt.matrices}
    c_names = {n for n, _ in opt.companion}
    assert m_names == {"model.0.weight", "model.2.weight"}
    assert "embed_tokens.weight" in c_names
    assert c_names == {"model.0.bias", "model.2.bias", "embed_tokens.weight"}


def test_grad_none_skips_param_entirely():
    torch.manual_seed(11)
    w = torch.nn.Parameter(torch.randn(8, 4))
    init = w.detach().clone()
    b = torch.nn.Parameter(torch.randn(4))
    opt = wm.WaveMuon([("w", w), ("b", b)], lr=0.02, wd=0.1)
    b.grad = torch.randn(4)
    opt.step()  # w.grad is None
    assert torch.equal(w.detach(), init)
    assert id(w) not in opt.state


def test_rejects_bad_hyperparams_and_ndim():
    with pytest.raises(ValueError):
        wm.WaveMuon([], zeta=1.5)
    with pytest.raises(ValueError):
        wm.WaveMuon([], rho=1.0)
    conv = torch.nn.Parameter(torch.randn(4, 4, 3, 3))
    with pytest.raises(ValueError, match="ndim <= 2"):
        wm.WaveMuon([("conv", conv)])


def test_converges_on_full_param_quadratic():
    """Full-param mode: a least-squares fit descends deterministically."""
    X, Y, W_star, w = _linear_setup()
    opt = wm.WaveMuon([("w", w)], lr=0.02, wd=0.0, zeta=0.5)
    loss0 = (X @ w - Y).pow(2).mean().item()
    for _ in range(400):
        (X @ w - Y).pow(2).mean().backward()
        opt.step()
        opt.zero_grad()
    final = (X @ w - Y).pow(2).mean().item()
    assert final < loss0 * 0.05, f"quadratic not converged: {loss0} -> {final}"
    torch.testing.assert_close(w.detach(), W_star, atol=0.1, rtol=0.1)


def test_converges_on_lora_factorization():
    """LoRA mode: low-rank B @ A fits a linear map; both factors take polar steps."""
    torch.manual_seed(12)
    d_in, r, d_out, n = 16, 4, 8, 64
    X = torch.randn(n, d_in)
    W_true = torch.randn(d_in, d_out)
    Y = X @ W_true
    b = torch.nn.Parameter(torch.zeros(d_in, r))
    a = torch.nn.Parameter(torch.randn(r, d_out) * 0.01)
    opt = wm.WaveMuon([("lora_b", b), ("lora_a", a)], lr=0.02, wd=0.0, zeta=0.5)
    loss0 = ((X @ b) @ a - Y).pow(2).mean().item()
    for _ in range(400):
        ((X @ b) @ a - Y).pow(2).mean().backward()
        opt.step()
        opt.zero_grad()
    final = ((X @ b) @ a - Y).pow(2).mean().item()
    assert final < loss0 * 0.3, f"LoRA factorization not converged: {loss0} -> {final}"
    rel_err = ((b @ a - W_true).norm() / W_true.norm()).item()
    assert rel_err < 0.6, f"B@A stayed far from the target map: {rel_err:.3f}"


def test_companion_adamw_converges_1d():
    """The step-clocked companion converges a 1D bias on a mean target."""
    torch.manual_seed(13)
    target = torch.randn(8)
    b = torch.nn.Parameter(torch.zeros(8))
    opt = wm.WaveMuon([("bias", b)], companion_lr=0.05, companion_wd=0.0)
    for _ in range(300):
        b.grad = 2 * (b.detach() - target) / 8
        opt.step()
        opt.zero_grad()
    torch.testing.assert_close(b.detach(), target, atol=0.05, rtol=0.05)
