"""Kahan error-compensated pure-BF16 AdamW (Workbook #320, PostTrainBench v1.3)."""
import io
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import kahan_bf16_adamw as kb  # noqa: E402  # pyright: ignore[reportMissingImports]


def _param(*shape, seed=0, scale=0.1):
    torch.manual_seed(seed)
    return torch.nn.Parameter((torch.randn(*shape) * scale).to(torch.bfloat16))


def _grad_step(opt, grads):
    """Apply fixed gradients (list aligned with opt params) and step once."""
    params = [p for g in opt.param_groups for p in g["params"]]
    for p, g in zip(params, grads):
        p.grad = g.to(torch.bfloat16).clone()
    opt.step()


class TestContract:
    def test_rejects_non_bf16_params(self):
        with pytest.raises(ValueError, match="BF16"):
            kb.KahanBF16AdamW([torch.nn.Parameter(torch.randn(4, 4))])

    def test_rejects_bad_hyps(self):
        p = _param(4, 4)
        with pytest.raises(ValueError):
            kb.KahanBF16AdamW([p], lr=0)
        with pytest.raises(ValueError):
            kb.KahanBF16AdamW([p], betas=(1.5, 0.999))
        with pytest.raises(ValueError):
            kb.KahanBF16AdamW([p], eps=0)
        with pytest.raises(ValueError):
            kb.KahanBF16AdamW([p], weight_decay=-0.1)

    def test_persistent_state_is_pure_bf16(self):
        p = _param(8, 8)
        opt = kb.KahanBF16AdamW([p])
        _grad_step(opt, [torch.randn(8, 8)])
        state = opt.state[p]
        assert state["exp_avg"].dtype == torch.bfloat16
        assert state["exp_avg_sq"].dtype == torch.bfloat16
        assert state["compensation"].dtype == torch.bfloat16
        # 3 buffers x 2 bytes/elem = 6 bytes per parameter; zero FP32 anywhere.
        assert opt.fp32_state_bytes() == 0
        assert opt.persistent_state_bytes() == 8 * 8 * 3 * 2

    def test_step_counter_and_math(self):
        p = _param(4, 4)
        opt = kb.KahanBF16AdamW([p])
        g = torch.full((4, 4), 0.1)
        for i in range(3):
            _grad_step(opt, [g])
        assert opt.state[p]["step"] == 3
        assert torch.isfinite(p).all()


class TestKahanCompensation:
    def test_subresolution_updates_accumulate(self):
        """Below the BF16 spacing at |w|=1 (ULP 2^-7 ~ 0.0078), a plain store
        freezes the weight; the Kahan term accumulates the same steps until
        they cross the rounding boundary and the weight moves."""
        w = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))
        opt = kb.KahanBF16AdamW([w], lr=1e-5, weight_decay=0)
        naive = torch.ones(4, 4, dtype=torch.bfloat16)
        g = torch.full((4, 4), 1.0)  # constant grad -> ~lr-sized update each step
        for _ in range(600):
            _grad_step(opt, [g])
            naive = (naive.float() + torch.full((4, 4), 1e-5)).to(torch.bfloat16)
        # Naive bf16 add of 1e-5 at |w|=1 rounds to zero every step: frozen.
        assert (naive.float() - 1.0).abs().max().item() == 0.0
        # Kahan: 600 x 1e-5 = 6e-3 > half-ULP, so the stored weight must have
        # crossed at least one representable boundary.
        moved = (w.float() - 1.0).abs().max().item()
        assert moved >= 0.0078
        # And the effective weight (w - compensation, Kahan convention)
        # tracks the true descended sum within the compensation's own
        # resolution.
        eff = w.float() - opt.state[w]["compensation"].float()
        assert (eff - (1.0 - 600 * 1e-5)).abs().max().item() < 2e-4

    def test_compensation_carries_remainder(self):
        p = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
        opt = kb.KahanBF16AdamW([p], lr=1e-5)
        _grad_step(opt, [torch.ones(2)])
        comp = opt.state[p]["compensation"]
        # First step's ~2e-6 update is under the BF16 grid at 1.0 -> p is
        # unchanged and the compensation holds the dropped magnitude.
        assert (p.float() - 1.0).abs().max().item() == 0.0
        assert comp.abs().max().item() > 0

    def test_kahan_beats_naive_bf16_store(self):
        """Same updates into (a) a Kahan param and (b) a plain bf16 add: the
        compensated trajectory lands closer to the FP32-accumulated truth."""
        torch.manual_seed(3)
        updates = [torch.randn(8) * 5e-4 for _ in range(50)]
        truth = torch.ones(8) - sum(updates)  # _kahan_apply subtracts `update`
        kahan_p = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
        comp = torch.zeros(8, dtype=torch.bfloat16)
        with torch.no_grad():
            for u in updates:
                kb.KahanBF16AdamW._kahan_apply(kahan_p, comp, u)
        naive = torch.ones(8, dtype=torch.bfloat16)
        for u in updates:
            naive = (naive.float() - u).to(torch.bfloat16)
        k_err = (kahan_p.float() - comp.float() - truth).abs().max().item()
        n_err = (naive.float() - truth).abs().max().item()
        assert k_err < n_err


class TestDriftGates:
    def test_run_drift_check_within_1pct(self):
        """The 10-step optimizer drift gate vs FP32 AdamW."""
        report = kb.run_drift_check(steps=10, rel_tol=0.01)
        assert report["within_tol"], report
        assert report["kahan_max_rel_drift"] <= 0.01

    def test_fwd_bwd_autograd_drift_under_1pct(self):
        """BF16 model + KahanBF16AdamW vs FP32 model + AdamW: identical data,
        forward loss and backward grad-norm deviation stay under 1% per step."""
        torch.manual_seed(11)
        X = torch.randn(32, 8)
        Wt = torch.randn(8, 4)
        Y = X @ Wt

        def model(dtype):
            torch.manual_seed(5)
            m = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4))
            return m.to(dtype)

        m_ref = model(torch.float32)
        m_bf = model(torch.bfloat16)
        o_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-3)
        o_bf = kb.KahanBF16AdamW(m_bf.parameters(), lr=1e-3)
        for _ in range(10):
            for m, o in ((m_ref, o_ref), (m_bf, o_bf)):
                o.zero_grad()
                x_in = X if m is m_ref else X.to(torch.bfloat16)
                loss = ((m(x_in).float() - Y) ** 2).mean()
                loss.backward()
                o.step()
                if m is m_bf:
                    bf_loss, bf_gn = loss.item(), torch.nn.utils.clip_grad_norm_(m.parameters(), 1e9).item()
                else:
                    ref_loss, ref_gn = loss.item(), torch.nn.utils.clip_grad_norm_(m.parameters(), 1e9).item()
            assert abs(bf_loss - ref_loss) / max(ref_loss, 1e-9) < 0.01
            assert abs(bf_gn - ref_gn) / max(ref_gn, 1e-9) < 0.01


class TestStateDict:
    def test_roundtrip_keeps_bf16_and_continues(self):
        p = _param(6, 6)
        opt = kb.KahanBF16AdamW([p], lr=1e-2, weight_decay=0.05)
        g = torch.randn(6, 6)
        for _ in range(3):
            _grad_step(opt, [g])
        snap = opt.state_dict()
        buf = io.BytesIO()
        torch.save(snap, buf)
        buf.seek(0)

        p2 = _param(6, 6)
        p2.data.copy_(p.data)
        opt2 = kb.KahanBF16AdamW([p2], lr=1e-2, weight_decay=0.05)
        opt2.load_state_dict(torch.load(buf, weights_only=True))
        st = opt2.state[p2]
        assert st["exp_avg"].dtype == torch.bfloat16
        assert st["compensation"].dtype == torch.bfloat16
        assert st["step"] == 3
        # Resume equals uninterrupted run: one more step each, params match.
        _grad_step(opt, [g])
        _grad_step(opt2, [g])
        assert torch.equal(p.data, p2.data)
        assert torch.equal(
            opt.state[p]["compensation"], opt2.state[p2]["compensation"]
        )


class TestTraining:
    def test_recovers_linear_map(self):
        """End-to-end: pure-BF16 linear fit under Kahan AdamW still converges."""
        torch.manual_seed(7)
        X = torch.randn(64, 16)
        W_true = torch.randn(16, 8)
        Y = X @ W_true
        w = torch.nn.Parameter(torch.zeros(16, 8, dtype=torch.bfloat16))
        opt = kb.KahanBF16AdamW([w], lr=0.05)
        for _ in range(300):
            opt.zero_grad()
            loss = ((X @ w.float() - Y) ** 2).mean()
            loss.backward()
            opt.step()
        assert loss.item() < 0.05
