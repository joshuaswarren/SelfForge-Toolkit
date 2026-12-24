"""Tests for the MemoraX writer pipeline scripts (WB #355).

Dispatch gates: the SFT builder enforces the 5-field contract and
abstention, quality GRPO rejects same-family judging and zeroes invalid
contracts, efficiency GRPO pays the short valid write, DPO mines
directional pairs, the spec head artifact is ~130 MB and deterministic,
and the retention floor fails below floor / on missing suites.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import cross_judge_quality_grpo as qgrpo
import directional_dpo as dpo
import efficiency_grpo as egrpo
import memorax_writer_sft as sft
import retention_floor as floor
import spec_head_export as spec

TURN = "User: I prefer dark mode in every editor. Assistant: Noted."


def _mem(**kw):
    m = {
        "category": "preference",
        "content": "User prefers dark mode",
        "entityRef": "",
        "confidence": 0.9,
        "quote": "I prefer dark mode in every editor",
    }
    m.update(kw)
    return m


# ---------------------------------------------------------------------------
# SFT pair builder
# ---------------------------------------------------------------------------

def test_sft_accepts_grounded_write_and_abstention():
    pairs, stats = sft.build_pairs([
        {"id": "a", "current_turn": TURN, "memories": [_mem()]},
        {"id": "b", "current_turn": "User: lol", "memories": []},
    ])
    assert stats["accepted"] == 2 and stats["abstentions"] == 1
    assert pairs[1]["completion"] == sft.ABSTENTION


def test_sft_rejects_ungrounded_and_noncontract_writes():
    bad_quotes = sft.build_pairs([
        {"current_turn": TURN, "memories": [_mem(quote="fabricated")]}
    ])
    extra_fields = sft.build_pairs([
        {"current_turn": TURN, "memories": [_mem(tags=["x"])]}
    ])
    assert bad_quotes[1]["rejected"] == 1 and extra_fields[1]["rejected"] == 1


def test_sft_rejects_prior_turn_quote():
    prior = "I like dark mode (from last week)"
    pairs, stats = sft.build_pairs([
        {
            "current_turn": TURN,
            "prior_turns": [prior],
            "memories": [_mem(quote=prior)],
        }
    ])
    assert stats["rejected"] == 1


# ---------------------------------------------------------------------------
# Quality GRPO
# ---------------------------------------------------------------------------

def test_quality_grpo_zeroes_invalid_contract_and_rewards_valid():
    rows = [
        {"contract_valid": True, "abstained": False, "judge_score": 0.9,
         "judge_family": "glm", "writer_family": "qwen"},
        {"contract_valid": False, "abstained": False, "judge_score": 0.9,
         "judge_family": "glm", "writer_family": "qwen"},
    ]
    shaped = qgrpo.shape_groups([rows])
    advs = [r["advantage"] for r in shaped[0]]
    assert advs[0] > 0 > advs[1]


def test_quality_grpo_rejects_same_family_judge():
    import pytest

    with pytest.raises(ValueError):
        qgrpo.admit_rollout(
            {"contract_valid": True, "abstained": False,
             "judge_score": 0.5, "judge_family": "qwen", "writer_family": "qwen"},
            0,
        )


def test_quality_grpo_abstention_direction_vs_gold():
    assert qgrpo.quality_reward(
        {"abstained": True, "gold_abstain": True, "contract_valid": True, "judge_score": 0.0}
    ) > qgrpo.quality_reward(
        {"abstained": True, "gold_abstain": False, "contract_valid": True, "judge_score": 0.0}
    )


# ---------------------------------------------------------------------------
# Efficiency GRPO
# ---------------------------------------------------------------------------

def test_efficiency_grpo_pays_shorter_valid_write():
    rows = [
        {"contract_valid": True, "abstained": False, "judge_score": 0.9, "n_tokens": 20},
        {"contract_valid": True, "abstained": False, "judge_score": 0.9, "n_tokens": 80},
    ]
    rewards = egrpo.efficiency_rewards(rows)
    assert rewards[0] > rewards[1]


def test_efficiency_grpo_correct_abstention_beats_wrong():
    assert egrpo.efficiency_rewards([
        {"contract_valid": True, "abstained": True, "gold_abstain": True, "n_tokens": 10}
    ])[0] == egrpo.ABSTAIN_REWARD
    assert egrpo.efficiency_rewards([
        {"contract_valid": True, "abstained": True, "gold_abstain": False, "n_tokens": 10}
    ])[0] == 0.0


# ---------------------------------------------------------------------------
# Directional DPO
# ---------------------------------------------------------------------------

def test_dpo_abstention_direction():
    pairs, stats = dpo.build_pairs([
        {
            "id": "x",
            "direction": "abstention",
            "rollouts": [
                {"text": "abstain", "abstained": True, "gold_abstain": True},
                {"text": "write", "abstained": False, "gold_abstain": True,
                 "contract_valid": True},
            ],
        }
    ])
    assert stats["emitted"] == 1
    assert pairs[0]["chosen"] == "abstain"


def test_dpo_brevity_requires_quality_tie():
    cases = [
        {
            "id": "x",
            "direction": "brevity",
            "rollouts": [
                {"text": "s", "contract_valid": True, "judge_score": 0.9, "n_tokens": 10},
                {"text": "l", "contract_valid": True, "judge_score": 0.4, "n_tokens": 90},
            ],
        }
    ]
    _, stats = dpo.build_pairs(cases)
    assert stats["skipped"] == 1  # quality gap too wide — no brevity pair


# ---------------------------------------------------------------------------
# Spec head + retention floor
# ---------------------------------------------------------------------------

def test_spec_head_default_dims_hit_130mb_and_manifest():
    b = spec.artifact_bytes(spec.DEFAULT_HIDDEN, spec.DEFAULT_RANK, spec.DEFAULT_VOCAB)
    assert b == 128_540_672
    assert 120_000_000 < b < 140_000_000  # "~130 MB"
    m = spec.manifest(spec.DEFAULT_HIDDEN, spec.DEFAULT_RANK,
                      spec.DEFAULT_VOCAB, spec.DEFAULT_SEED, "sha")
    assert m["dtype"] == "bf16" and m["arch"] == "lowrank-head"


def test_spec_head_artifact_deterministic(tmp_path):
    p1, p2 = tmp_path / "a.bin", tmp_path / "b.bin"
    s1 = spec.write_artifact(str(p1), 8, 4, 16, seed=7)
    s2 = spec.write_artifact(str(p2), 8, 4, 16, seed=7)
    assert s1 == s2
    assert p1.stat().st_size == spec.artifact_bytes(8, 4, 16)


def test_retention_floor_pass_and_fail():
    rows = [
        {"suite": "gpqa-d", "checkpoint": "c1", "score": 0.32},
        {"suite": "lcb", "checkpoint": "c1", "score": 0.11},
    ]
    floors = {"gpqa-d": 0.30, "lcb": 0.10}
    assert floor.evaluate_floors(floor.collect_scores(rows, "c1"), floors)["pass"] is True
    floors_high = {"gpqa-d": 0.35, "lcb": 0.10}
    assert floor.evaluate_floors(floor.collect_scores(rows, "c1"), floors_high)["pass"] is False


def test_retention_floor_missing_suite_fails():
    rows = [{"suite": "gpqa-d", "checkpoint": "c1", "score": 0.9}]
    rep = floor.evaluate_floors(
        floor.collect_scores(rows, "c1"), {"gpqa-d": 0.30, "lcb": 0.10}
    )
    assert rep["pass"] is False
