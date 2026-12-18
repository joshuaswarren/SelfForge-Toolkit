"""Tests for scripts/moe_topk_ablate.py (train-k=3 / infer-k=4 ablation helper)."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import moe_topk_ablate as ta


class _Router(nn.Module):
    def __init__(self, k=3, n=32):
        super().__init__()
        self.top_k, self.num_experts = k, n


class _HfStyle(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.num_experts_per_tok = k


def _model(k=3):
    m = nn.Sequential(_Router(k), nn.Linear(2, 2), _HfStyle(k))
    return m


def test_override_sets_every_top_k_field_and_restores_on_exit():
    m = _model(3)
    with ta.override_top_k(m, 4) as n_changed:
        assert n_changed == 2
        assert m[0].top_k == 4 and m[2].num_experts_per_tok == 4
    assert m[0].top_k == 3 and m[2].num_experts_per_tok == 3


def test_override_restores_after_an_exception():
    m = _model(3)
    with pytest.raises(RuntimeError, match="boom"):
        with ta.override_top_k(m, 4):
            raise RuntimeError("boom")
    assert m[0].top_k == 3 and m[2].num_experts_per_tok == 3


def test_override_fails_closed_when_nothing_to_override():
    with pytest.raises(ValueError, match="no top_k"):
        with ta.override_top_k(nn.Linear(2, 2), 4):
            pass


def test_override_rejects_bad_k():
    with pytest.raises(ValueError, match=">= 1"):
        with ta.override_top_k(_model(), 0):
            pass
    with pytest.raises(ValueError, match="num_experts"):
        with ta.override_top_k(_model(), 33):  # router exposes 32 experts
            pass


DOMAINS = ("science", "code", "news")


def _eval_factory(table):
    calls = []

    def eval_fn(k):
        calls.append(k)
        return dict(zip(DOMAINS, table[k]))

    return eval_fn, calls


def test_ablation_recommends_the_bump_only_when_it_wins_every_domain():
    eval_fn, calls = _eval_factory({3: (0.75, 0.70, 0.80), 4: (0.74, 0.69, 0.79)})
    res = ta.topk_ablation(eval_fn, trained_k=3, candidate_ks=(4,))
    assert calls == [3, 4]
    assert res.recommended_k == 4
    assert res.rows[4]["relative_routed_flops"] == pytest.approx(4 / 3)
    assert res.rows[4]["report"]["ok"] is True


def test_ablation_keeps_the_trained_k_when_one_domain_gets_worse():
    eval_fn, _ = _eval_factory({3: (0.75, 0.70, 0.80), 4: (0.74, 0.71, 0.79)})
    res = ta.topk_ablation(eval_fn, trained_k=3, candidate_ks=(4,))
    assert res.recommended_k == 3
    assert ("trained_k", "code") in res.rows[4]["report"]["failing"]


def test_ablation_with_several_candidates_picks_the_lowest_macro_bpb_among_passes():
    table = {3: (0.75, 0.70, 0.80), 4: (0.74, 0.69, 0.79), 5: (0.73, 0.68, 0.78),
             6: (0.72, 0.71, 0.77)}
    eval_fn, _ = _eval_factory(table)
    res = ta.topk_ablation(eval_fn, trained_k=3, candidate_ks=(4, 5, 6))
    assert res.recommended_k == 5  # 6 loses on code, so 5 is the best clean pass


def test_ablation_nan_candidate_is_never_recommended():
    eval_fn, _ = _eval_factory({3: (0.75, 0.70, 0.80), 4: (float("nan"), 0.69, 0.79)})
    assert ta.topk_ablation(eval_fn, trained_k=3, candidate_ks=(4,)).recommended_k == 3


def test_ablation_rejects_candidate_equal_to_trained_or_empty():
    eval_fn, _ = _eval_factory({3: (0.75, 0.70, 0.80)})
    with pytest.raises(ValueError, match="candidate"):
        ta.topk_ablation(eval_fn, trained_k=3, candidate_ks=())
    with pytest.raises(ValueError, match="candidate"):
        ta.topk_ablation(eval_fn, trained_k=3, candidate_ks=(3,))


def test_ablate_model_wires_the_override_into_the_eval():
    m = _model(3)
    seen = []

    def eval_model(model):
        seen.append(model[0].top_k)
        return {"d": 1.0 / model[0].top_k}  # more experts -> lower BPB

    res = ta.ablate_model_top_k(m, eval_model, trained_k=3, candidate_ks=(4,))
    assert seen == [3, 4] and res.recommended_k == 4
    assert m[0].top_k == 3  # restored
