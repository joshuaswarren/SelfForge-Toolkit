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


def test_apply_moe_routing_replay_preserves_bf16():
    logits = torch.randn(8, dtype=torch.bfloat16)
    masked = hf.apply_moe_routing_replay(logits, [1, 3])
    assert masked.dtype == torch.bfloat16


def test_moe_from_dict_rejects_duplicate_position_key():
    payload = {
        "schema": hf.SCHEMA_MOE,
        "events": [
            {"layer": 0, "token_index": 1, "expert_ids": [1, 2]},
            {"layer": 0, "token_index": 1, "expert_ids": [3, 4]},
        ],
    }
    with pytest.raises(ValueError, match="duplicate routing key"):
        hf.MoERoutingTape.from_dict(payload)


def test_moe_from_dict_rejects_negative_and_duplicate_experts():
    base = {"schema": hf.SCHEMA_MOE, "events": [{"layer": 0, "token_index": 0, "expert_ids": [1]}]}
    bad_neg = {**base, "events": [{"layer": 0, "token_index": 0, "expert_ids": [-1, 1]}]}
    with pytest.raises(ValueError, match="non-negative"):
        hf.MoERoutingTape.from_dict(bad_neg)
    bad_dup = {**base, "events": [{"layer": 0, "token_index": 0, "expert_ids": [1, 1]}]}
    with pytest.raises(ValueError, match="duplicate expert"):
        hf.MoERoutingTape.from_dict(bad_dup)


def test_moe_lookup_uses_index_not_scan():
    events = tuple(
        hf.record_moe_routing(layer=i, token_index=0, expert_ids=(i % 4, (i + 1) % 4), top_k=2)
        for i in range(32)
    )
    tape = hf.MoERoutingTape(events)
    assert tape.lookup(31, 0) is tape._by_position[(31, 0)]
    assert tape.lookup(99, 99) is None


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
    assert rep["cheat_signal_ok"] is True
    assert rep["redistribution_consistency_ok"] is True
    assert rep["balanced_definition"] == hf.BALANCED_REDISTRIBUTION_DOC
    assert len(rep["turn_advantages"]) == 4


def test_anticheat_verifier_flags_unmarked_cheat():
    rep = hf.balanced_anticheat_verifier(
        [0, 0, 0],
        tool_error=[False, True, False],
    )
    assert rep["ok"] is False
    assert rep["cheat_signal_ok"] is False
    assert any("tool_error" in x for x in rep["issues"])


def test_anticheat_verifier_rejects_empty_marks():
    rep = hf.balanced_anticheat_verifier([], rollout_advantage=1.0, strength=0.5)
    assert rep["ok"] is False
    assert rep["input_ok"] is False


def test_anticheat_verifier_rejects_non_finite_rollout_advantage():
    rep = hf.balanced_anticheat_verifier([0], rollout_advantage=float("nan"), strength=0.5)
    assert rep["ok"] is False
    assert any("rollout_advantage" in x for x in rep["issues"])


def test_anticheat_verifier_rejects_invalid_strength():
    rep = hf.balanced_anticheat_verifier([0], rollout_advantage=1.0, strength=float("nan"))
    assert rep["ok"] is False
    assert any("strength" in x for x in rep["issues"])


def test_anticheat_verifier_rejects_negative_marks():
    rep = hf.balanced_anticheat_verifier([-1, 0], rollout_advantage=1.0, strength=0.5)
    assert rep["ok"] is False
    assert any("non-negative" in x for x in rep["issues"])


def test_anticheat_verifier_flags_non_finite_turn_advantages(monkeypatch):
    monkeypatch.setattr(
        hf,
        "turn_level_credit_redistribute",
        lambda *_a, **_k: torch.tensor([float("inf"), 1.0]),
    )
    rep = hf.balanced_anticheat_verifier([0, 0], rollout_advantage=1.0, strength=0.5)
    assert rep["ok"] is False
    assert any("non-finite turn advantage" in x for x in rep["issues"])


def test_redistribution_consistency_flags_non_conserved_credit():
    adv = torch.tensor([1.0, 1.0, 2.0])
    issues = hf.redistribution_consistency_issues(adv, rollout_advantage=1.0, turn_marks=[0, 0, 0])
    assert any("not conserved" in x for x in issues)


def test_redistribution_consistency_flags_unbalanced_marked_credit():
    adv = torch.tensor([2.0, 0.5, 0.5])
    issues = hf.redistribution_consistency_issues(adv, rollout_advantage=1.0, turn_marks=[1, 0, 0])
    assert any("unbalanced" in x for x in issues)


# ----- Critical path latency -----

def test_critical_path_is_longest_chain():
    dur = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 1.0}
    edges = [("a", "b"), ("b", "c"), ("a", "d")]
    assert hf.critical_path_seconds(dur, edges, sink="c") == pytest.approx(6.0)


def test_critical_path_rejects_cycle():
    dur = {"a": 1.0, "b": 1.0}
    with pytest.raises(ValueError, match="cycle"):
        hf.critical_path_seconds(dur, [("a", "b"), ("b", "a")])


def test_critical_path_seconds_rejects_nan_duration():
    with pytest.raises(ValueError, match="invalid duration"):
        hf.critical_path_seconds({"a": float("nan")}, [])


def test_critical_path_seconds_rejects_negative_duration():
    with pytest.raises(ValueError, match="invalid duration"):
        hf.critical_path_seconds({"a": -1.0}, [])


def test_critical_path_shaping_is_group_relative():
    r = torch.tensor([1.0, 1.0])
    lat = torch.tensor([10.0, 30.0])
    shaped = hf.critical_path_latency_shaping(r, lat, effort="low", weight=0.02)
    assert shaped[0] > shaped[1]  # higher critical-path latency pays more penalty
    assert torch.isclose((r - shaped).mean(), torch.tensor(0.02))


def test_critical_path_shaping_empty_rewards_is_noop():
    r = torch.tensor([])
    lat = torch.tensor([])
    shaped = hf.critical_path_latency_shaping(r, lat)
    assert shaped.numel() == 0


def test_guarded_shaped_rewards_rejects_nan():
    with pytest.raises(ValueError, match="finite"):
        hf._guarded_shaped_rewards(torch.tensor([float("nan")]), [(0.02, torch.tensor([1.0]))])