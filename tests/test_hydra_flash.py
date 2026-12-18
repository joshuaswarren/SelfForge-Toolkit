"""Unit tests for scripts/hydra_flash.py (Hydra 1 Flash training modules)."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import hydra_flash as hf
from rl_fixes import score_centering_loss


# ----- MoE routing replay -----

def test_moe_tape_roundtrip_json():
    ev = hf.record_moe_routing(0, 3, (1, 4), top_k=2)
    tape = hf.MoERoutingTape((ev,))
    back = hf.MoERoutingTape.from_json(tape.to_json())
    assert hf.routing_replay_matches(tape, back)


def test_replay_mask_only_selected_experts():
    mask = hf.replay_expert_mask(8, [2, 5])
    assert mask.sum() == 2
    logits = torch.randn(8)
    masked = hf.apply_moe_routing_replay(logits, [2, 5])
    assert torch.isinf(masked[~mask]).all()
    assert not torch.isinf(masked[mask]).any()


def test_routing_replay_detects_mismatch():
    a = hf.MoERoutingTape((hf.record_moe_routing(0, 0, (1, 2), top_k=2),))
    b = hf.MoERoutingTape((hf.record_moe_routing(0, 0, (1, 3), top_k=2),))
    assert not hf.routing_replay_matches(a, b)


# ----- Score centering k=32 -----

def test_hydra_score_centering_requires_k32():
    with pytest.raises(ValueError, match="32"):
        hf.hydra_topk_score_centering_loss(
            torch.randn(2, 10),
            torch.randn(2, 16),
            torch.randint(0, 10, (2, 16)),
            torch.randint(0, 10, (2,)),
            torch.ones(2),
        )


def test_hydra_score_centering_matches_rl_fixes_k32():
    g = torch.Generator().manual_seed(0)
    B, V, K = 4, 64, hf.HYDRA_SCORE_TOP_K
    train_logp = F.log_softmax(torch.randn(B, V, generator=g), -1)
    topk = torch.randperm(V, generator=g)[:K].expand(B, K)
    samp_logp = F.log_softmax(torch.randn(B, K, generator=g), -1)
    sampled = torch.randint(0, V, (B,), generator=g)
    adv = torch.randn(B, generator=g)
    l1 = hf.hydra_topk_score_centering_loss(train_logp, samp_logp, topk, sampled, adv)
    l2 = score_centering_loss(train_logp, samp_logp, topk, sampled, adv)
    assert torch.allclose(l1, l2)


# ----- Turn credit + anti-cheat -----

def test_turn_redistribute_matches_team_rl():
    import team_rl as tr

    marks = [0, 1, 0, 2]
    assert torch.equal(
        hf.turn_level_credit_redistribute(1.0, marks, strength=0.5),
        tr.redistribute_marked(1.0, marks, strength=0.5),
    )


def test_anticheat_verifier_passes_honest_marks():
    marks = [0, 1, 1, 0]
    rep = hf.balanced_anticheat_verifier(
        marks,
        repetition=[False, False, True, False],
        tool_error=[False, True, False, False],
        language_drift=[False, False, False, False],
    )
    assert rep["ok"] is True
    assert len(rep["turn_advantages"]) == 4


def test_anticheat_verifier_flags_unmarked_cheat():
    rep = hf.balanced_anticheat_verifier(
        [0, 0, 0],
        tool_error=[False, True, False],
    )
    assert rep["ok"] is False
    assert any("tool_error" in x for x in rep["issues"])


# ----- Critical path latency -----

def test_critical_path_is_longest_chain():
    dur = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 1.0}
    edges = [("a", "b"), ("b", "c"), ("a", "d")]
    assert hf.critical_path_seconds(dur, edges, sink="c") == pytest.approx(6.0)


def test_critical_path_rejects_cycle():
    dur = {"a": 1.0, "b": 1.0}
    with pytest.raises(ValueError, match="cycle"):
        hf.critical_path_seconds(dur, [("a", "b"), ("b", "a")])


def test_critical_path_shaping_is_group_relative():
    r = torch.tensor([1.0, 1.0])
    lat = torch.tensor([10.0, 30.0])
    shaped = hf.critical_path_latency_shaping(r, lat, effort="low", weight=0.02)
    assert shaped[0] > shaped[1]  # higher critical-path latency pays more penalty
    assert torch.isclose((r - shaped).mean(), torch.tensor(0.02))
