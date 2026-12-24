"""Tests for the MemoraX writer pipeline scripts (WB #355).

Dispatch gates: the SFT builder enforces the 5-field contract and
abstention, quality GRPO rejects same-family judging and zeroes invalid
contracts, efficiency GRPO pays the short valid write, DPO mines
directional pairs, the spec head artifact is ~130 MB and deterministic,
and the retention floor fails below floor / on missing suites.
"""
import json
import sys
from pathlib import Path

import pytest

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


def test_sft_rejects_malformed_segments_with_reasons():
    pairs, stats = sft.build_pairs([
        "not-an-object",
        {"id": "bad_prior", "current_turn": TURN, "prior_turns": ["ok", 7],
         "memories": []},
        {"id": "too_many", "current_turn": TURN, "memories": [_mem()] * 5},
        {"id": "bad_mem", "current_turn": TURN, "memories": ["x"]},
    ])
    assert stats["rejected"] == 4 and stats["accepted"] == 0
    reasons = stats["reject_reasons"]
    assert "too_many" in reasons and "maxWrites" in reasons["too_many"][0]
    assert "bad_prior" in reasons and "bad_mem" in reasons


def test_sft_all_rejected_batch_exits_nonzero(tmp_path):
    inp = tmp_path / "segs.jsonl"
    out = tmp_path / "pairs.jsonl"
    inp.write_text(json.dumps({"current_turn": "x", "memories": ["bad"]}) + "\n")
    assert sft.main(["--in", str(inp), "--out", str(out)]) == 1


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


def test_quality_grpo_invalid_contract_abstention_scores_zero():
    r = qgrpo.quality_reward(
        {"abstained": True, "gold_abstain": True, "contract_valid": False,
         "judge_score": 0.0}
    )
    assert r == 0.0  # contract checked before abstention shaping


def test_quality_grpo_write_on_gold_abstain_is_punished():
    write = qgrpo.quality_reward(
        {"abstained": False, "gold_abstain": True, "contract_valid": True,
         "judge_score": 0.9}
    )
    abstain = qgrpo.quality_reward(
        {"abstained": True, "gold_abstain": True, "contract_valid": True,
         "judge_score": 0.0}
    )
    assert write == qgrpo.ABSTAIN_WRONG
    assert write < abstain


def test_quality_grpo_admission_requires_family_columns_and_score_range():
    import pytest

    fam = {"judge_family": "glm", "writer_family": "qwen"}
    with pytest.raises(ValueError):  # no family columns at all
        qgrpo.admit_rollout(
            {"contract_valid": True, "abstained": False, "judge_score": 0.5}, 0)
    with pytest.raises(ValueError):  # writer_family alone missing
        qgrpo.admit_rollout(
            {"contract_valid": True, "abstained": False, "judge_score": 0.5,
             "judge_family": "glm"}, 0)
    with pytest.raises(ValueError):  # score out of range
        qgrpo.admit_rollout(
            {"contract_valid": True, "abstained": False, "judge_score": 1.5,
             **fam}, 0)
    with pytest.raises(ValueError):  # valid write with no judge score
        qgrpo.admit_rollout(
            {"contract_valid": True, "abstained": False, **fam}, 0)
    with pytest.raises(ValueError):  # same family, different case
        qgrpo.admit_rollout(
            {"contract_valid": True, "abstained": False, "judge_score": 0.5,
             "judge_family": "Qwen", "writer_family": "qwen"}, 0)


def test_quality_grpo_abstention_capped_by_mean_judged_write():
    import pytest

    fam = {"judge_family": "glm", "writer_family": "qwen"}
    shaped = qgrpo.shape_groups([[
        {"contract_valid": True, "abstained": False, "judge_score": 0.25, **fam},
        {"contract_valid": True, "abstained": True, **fam},
    ]])
    assert shaped[0][1]["reward"] == pytest.approx(0.25)  # capped, not 0.3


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


def test_efficiency_grpo_length_never_flips_a_real_quality_gap():
    fam = {"judge_family": "glm", "writer_family": "qwen"}
    rewards = egrpo.efficiency_rewards([
        {"contract_valid": True, "abstained": False, "judge_score": 0.95,
         "n_tokens": 40, **fam},
        {"contract_valid": True, "abstained": False, "judge_score": 0.50,
         "n_tokens": 20, **fam},
    ])
    assert rewards[0] > rewards[1]  # better-but-longer must still win


def test_efficiency_grpo_invalid_abstention_and_write_on_gold_abstain_zero():
    fam = {"judge_family": "glm", "writer_family": "qwen"}
    assert egrpo.efficiency_rewards([
        {"contract_valid": False, "abstained": True, "gold_abstain": True,
         "n_tokens": 5, **fam}
    ]) == [0.0]
    assert egrpo.efficiency_rewards([
        {"contract_valid": True, "abstained": False, "gold_abstain": True,
         "judge_score": 0.9, "n_tokens": 5, **fam}
    ]) == [0.0]


def test_efficiency_grpo_admission_requires_cross_family():
    import pytest

    row = {"contract_valid": True, "abstained": False, "judge_score": 0.5,
           "n_tokens": 10}
    with pytest.raises(ValueError):  # no family columns
        egrpo.admit_rollout(row, 0)
    with pytest.raises(ValueError):  # same family
        egrpo.admit_rollout(
            {**row, "judge_family": "glm", "writer_family": "glm"}, 0)


# ---------------------------------------------------------------------------
# Directional DPO
# ---------------------------------------------------------------------------

def test_dpo_abstention_direction():
    pairs, stats = dpo.build_pairs([
        {
            "id": "x",
            "direction": "abstention",
            "rollouts": [
                {"text": "abstain", "abstained": True, "gold_abstain": True,
                 "contract_valid": False, "quote_grounded": False, "n_tokens": 5},
                {"text": "write", "abstained": False, "gold_abstain": True,
                 "contract_valid": True, "quote_grounded": True,
                 "judge_score": 0.7, "n_tokens": 40},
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
                {"text": "s", "contract_valid": True, "quote_grounded": True,
                 "abstained": False, "judge_score": 0.9, "n_tokens": 10},
                {"text": "l", "contract_valid": True, "quote_grounded": True,
                 "abstained": False, "judge_score": 0.4, "n_tokens": 90},
            ],
        }
    ]
    _, stats = dpo.build_pairs(cases)
    assert stats["skipped"] == 1  # quality gap too wide — no brevity pair


def test_dpo_admission_refuses_coerced_fields():
    import pytest

    row = {"text": "w", "contract_valid": "false", "quote_grounded": True,
           "abstained": False, "judge_score": 0.5, "n_tokens": 10}
    with pytest.raises(ValueError):
        dpo.build_pairs([{"id": "x", "direction": "grounding", "rollouts": [row]}])
    with pytest.raises(ValueError):  # n_tokens must be a real number
        dpo.build_pairs([{"id": "x", "direction": "brevity", "rollouts": [
            {**row, "contract_valid": True, "n_tokens": "120"}]}])
    with pytest.raises(ValueError):  # judge_score out of range
        dpo.build_pairs([{"id": "x", "direction": "brevity", "rollouts": [
            {**row, "contract_valid": True, "judge_score": 1.5}]}])


def test_dpo_abstention_is_never_grounding_chosen():
    _, stats = dpo.build_pairs([{
        "id": "x",
        "direction": "grounding",
        "rollouts": [
            {"text": "abs", "abstained": True, "contract_valid": True,
             "quote_grounded": True, "gold_abstain": True, "n_tokens": 5},
            {"text": "bad", "abstained": False, "contract_valid": True,
             "quote_grounded": False, "judge_score": 0.2, "n_tokens": 30},
        ],
    }])
    assert stats["emitted"] == 0 and stats["skipped"] == 1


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


# ---------------------------------------------------------------------------
# Edge cases: a zero-token valid write must not disable the length factor
# ---------------------------------------------------------------------------

def test_efficiency_zero_token_shortest_still_decays_longer_writes():
    """A valid write with n_tokens 0 is admitted; the length factor must still
    pay the 0-token write ~full credit and decay every longer sibling.
    `if shortest` used to conflate 'no valid write' (None) with
    'shortest is 0' and gave every row the same rel of 0.0."""
    fam = {"judge_family": "glm", "writer_family": "qwen"}
    shaped = egrpo.shape_groups([[
        {"contract_valid": True, "abstained": False, "n_tokens": 0,
         "judge_score": 1.0, **fam},
        {"contract_valid": True, "abstained": False, "n_tokens": 50,
         "judge_score": 1.0, **fam},
    ]])
    rewards = [cell["reward"] for cell in shaped[0]]
    assert rewards[0] == 1.0, rewards
    assert rewards[1] == pytest.approx(1.0 - egrpo.QUALITY_TIE), rewards


def test_efficiency_all_abstain_group_has_no_length_factor():
    fam = {"judge_family": "glm", "writer_family": "qwen"}
    shaped = egrpo.shape_groups([[
        {"contract_valid": True, "abstained": True, "n_tokens": 3,
         "judge_score": 0.5, **fam},
    ]])
    assert [cell["reward"] for cell in shaped[0]] == [egrpo.ABSTAIN_NEUTRAL]


def test_retention_floor_unflagged_suite_fails():
    rows = [
        {"suite": "gpqa-d", "checkpoint": "c1", "score": 0.9},
        {"suite": "lcb", "checkpoint": "c1", "score": 0.9},
    ]
    rep = floor.evaluate_floors(
        floor.collect_scores(rows, "c1"), {"gpqa-d": 0.30}
    )
    assert rep["pass"] is False  # lcb has rows but no floor


def test_retention_floor_score_out_of_range_rejected():
    import pytest

    with pytest.raises(ValueError):
        floor.collect_scores(
            [{"suite": "gpqa-d", "checkpoint": "c1", "score": 12.0}], "c1")


def test_retention_floor_picks_newest_stage_not_last_row():
    import pytest

    rows = [
        {"suite": "gpqa-d", "checkpoint": "egrpo", "score": 0.29},
        {"suite": "lcb", "checkpoint": "egrpo", "score": 0.11},
        {"suite": "gpqa-d", "checkpoint": "sft", "score": 0.40},
        {"suite": "lcb", "checkpoint": "sft", "score": 0.30},
    ]
    rep = floor.evaluate_floors(
        floor.collect_scores(rows, None), {"gpqa-d": 0.30, "lcb": 0.10})
    assert rep["suites"]["gpqa-d"]["mean"] == pytest.approx(0.29)
    assert rep["pass"] is False


def test_writer_yaml_constants_match_script_constants():
    import yaml

    cfg = yaml.safe_load(
        (Path(__file__).parent.parent / "configs" / "memorax-writer.yaml")
        .read_text(encoding="utf-8")
    )
    stages = {s["name"]: s for s in cfg["stages"]}
    q = stages["quality_grpo"]["rewards"]
    assert q["contract_invalid"] == 0.0
    assert q["abstain_correct"] == qgrpo.ABSTAIN_CORRECT
    assert q["abstain_wrong"] == qgrpo.ABSTAIN_WRONG
    assert q["abstain_unlabeled"] == qgrpo.ABSTAIN_UNLABELED
    e = stages["efficiency_grpo"]["rewards"]
    assert e["length_coef"] == egrpo.LENGTH_COEF
    assert e["abstain_correct"] == egrpo.ABSTAIN_REWARD
    assert e["abstain_unlabeled"] == egrpo.ABSTAIN_NEUTRAL
    assert (
        stages["directional_dpo"]["quality_tie_band"]
        == dpo.QUALITY_TIE
        == egrpo.QUALITY_TIE
    )
    assert cfg["retention_floor"]["floors"] == {"gpqa-d": 0.30, "lcb": 0.10}
