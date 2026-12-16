"""Unit tests for scripts/eval_dpg_ab.py (real PyTorch TinyCodeLM A/B)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_dpg_ab as ab


def _sample_rows():
    rows = []
    for tid in ("opt-001", "opt-002", "opt-003", "opt-004"):
        rows.extend([
            {"_file": "g1", "task_id": tid, "family": "gemv", "outcome": "win",
             "speedup": 4.2, "reason": "ok",
             "source": f"def forward(x, w):\n    return (x * w).sum(-1)  # {tid} fast\n"},
            {"_file": "g1", "task_id": tid, "family": "gemv", "outcome": "win",
             "speedup": 2.1, "reason": "ok",
             "source": f"def forward(x, w):\n    return (x * w).sum(dim=-1)  # {tid}\n"},
            {"_file": "g1", "task_id": tid, "family": "gemv", "outcome": "fail",
             "speedup": None, "reason": "RuntimeError: shape mismatch",
             "source": f"def forward(x, w):\n    return x + w.t() + 999  # {tid} bad\n"},
            {"_file": "g1", "task_id": tid, "family": "gemv", "outcome": "fail",
             "speedup": None, "reason": "banned call: torch.matmul",
             "source": f"def forward(x, w):\n    return torch.matmul(x, w)  # {tid}\n"},
        ])
    return rows


def test_split_by_task_is_strictly_disjoint():
    rows = _sample_rows()
    tr, ev = ab.split_by_task(rows, eval_frac=0.25)
    tr_ids = {r["task_id"] for r in tr}
    ev_ids = {r["task_id"] for r in ev}
    assert tr_ids and ev_ids
    assert tr_ids.isdisjoint(ev_ids)


def test_run_ab_experiment_runs_all_three_arms_deterministically():
    rows = _sample_rows()
    tr, ev = ab.split_by_task(rows, eval_frac=0.25)
    r1 = ab.run_ab_experiment(tr, ev, seeds=[0, 1], sft_epochs=2, rl_epochs=2,
                              max_len=64)
    r2 = ab.run_ab_experiment(tr, ev, seeds=[0, 1], sft_epochs=2, rl_epochs=2,
                              max_len=64)
    assert set(r1["arms"]) == {"standard_pg", "standard_pg_half", "delight_pg"}
    for arm in r1["arms"]:
        assert r1["arms"][arm]["fixed_grad_snr"]["mean"] == pytest.approx(
            r2["arms"][arm]["fixed_grad_snr"]["mean"], rel=1e-6)
        assert r1["arms"][arm]["grad_snr"]["mean"] == pytest.approx(
            r2["arms"][arm]["grad_snr"]["mean"], rel=1e-6)
        assert r1["arms"][arm]["win_at_1"]["mean"] == pytest.approx(
            r2["arms"][arm]["win_at_1"]["mean"], rel=1e-6)
    # Scale invariance: standard_pg and standard_pg_half share identical fixed-theta0 SNR
    assert r1["arms"]["standard_pg"]["fixed_grad_snr"]["mean"] == pytest.approx(
        r1["arms"]["standard_pg_half"]["fixed_grad_snr"]["mean"], rel=1e-5)
    gate = r1["arms"]["delight_pg"]["gate"]
    assert gate["w_pos_mean"] > gate["w_neg_mean"]
    assert gate["pos_grad_mass_share"] > gate["neg_grad_mass_share"]
