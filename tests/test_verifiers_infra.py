"""Tests for scripts/verifiers_infra.py — Workbook #166.

Agentic judge (rubric prompt, tolerant verdict parsing, pluggable judge_fn),
defective-task/zero-signal pruning, and FLOP-balanced Karmarkar-Karp packing.

Run: python3 -m pytest tests/test_verifiers_infra.py   (stdlib only)
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import verifiers_infra as v


CRITERIA = [v.Criterion("correct", "answer matches reference", 2.0),
            v.Criterion("tools", "tool calls well-formed", 1.0)]


# ----------------------------------------------------------------- judge
def test_rubric_prompt_has_criteria_trajectory_and_contract():
    p = v.build_rubric_prompt(
        CRITERIA,
        {"prompt": "2+2?",
         "messages": [{"role": "assistant", "content": "thinking...",
                       "tool_calls": [{"function": {"name": "calc",
                                                   "arguments": "2+2"}}]},
                      {"role": "tool", "name": "calc", "content": "4"},
                      {"role": "assistant", "content": "4"}]},
        answer="4")
    assert "correct (weight 2)" in p
    assert "[assistant/tool_call] calc(2+2)" in p
    assert "[tool_result calc] 4" in p
    assert "Final answer: 4" in p
    assert '"scores"' in p  # reply contract stated


def test_parse_verdict_embedded_json_and_weighted_aggregate():
    vd = v.parse_verdict(
        'Here you go: {"scores": {"correct": 1.0, "tools": 0.5}, '
        '"rationale": "mostly good"} trailing', CRITERIA)
    assert vd.ok
    assert vd.scores == {"correct": 1.0, "tools": 0.5}
    # (1.0*2 + 0.5*1) / (2+1)
    assert vd.aggregate == pytest.approx(0.8333, abs=1e-3)


def test_parse_verdict_dict_input_and_clipping():
    vd = v.parse_verdict({"scores": {"correct": 7.5, "tools": -3}},
                         CRITERIA)
    assert vd.scores == {"correct": 1.0, "tools": 0.0}


def test_parse_verdict_missing_criterion_scores_zero():
    vd = v.parse_verdict('{"scores": {"correct": 1.0}}', CRITERIA)
    assert vd.scores["tools"] == 0.0


def test_parse_verdict_unparseable_is_error_not_crash():
    vd = v.parse_verdict("I cannot grade this", CRITERIA)
    assert not vd.ok
    assert vd.aggregate == 0.0


def test_parse_verdict_nan_scores_zero_not_poisoned():
    # json.loads accepts a NaN literal and min/max clipping cannot see it:
    # max(nan, 0) is nan, so a NaN score used to flow into scores and the
    # weighted aggregate with ok=True. It scores like a missing criterion.
    vd = v.parse_verdict('{"scores": {"correct": NaN, "tools": 0.5}}', CRITERIA)
    assert vd.ok
    assert vd.scores == {"correct": 0.0, "tools": 0.5}
    assert vd.aggregate == pytest.approx(0.5 / 3, abs=1e-6)
    vd = v.parse_verdict({"scores": {"correct": float("nan")}}, CRITERIA)
    assert vd.scores["correct"] == 0.0 and vd.aggregate == 0.0
    # Infinity is as unmeasurable as NaN — clipping it to 1.0 used to hand a
    # malformed judge reply full marks on the criterion
    vd = v.parse_verdict({"scores": {"correct": float("inf")}}, CRITERIA)
    assert vd.scores == {"correct": 0.0, "tools": 0.0}
    # an integer past the float range overflows float() itself
    vd = v.parse_verdict({"scores": {"correct": 10**400}}, CRITERIA)
    assert vd.scores == {"correct": 0.0, "tools": 0.0}


def test_judge_fn_exception_becomes_error_verdict():
    j = v.AgenticJudge(lambda p: 1 / 0, CRITERIA)
    vd = j.score({"prompt": "x", "messages": []})
    assert not vd.ok
    assert "judge_fn raised" in vd.error


def test_judge_requires_criteria():
    with pytest.raises(ValueError):
        v.AgenticJudge(lambda p: {}, [])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"),
                                 -0.5, "2", True, None])
def test_criterion_refuses_a_non_finite_or_negative_weight(bad):
    # A NaN weight makes den NaN - truthy - so num/den returns an
    # ok=True verdict whose aggregate is NaN; a negative weight lets the
    # aggregate leave [0, 1] (weights 2/-1 give up to 2*s1 - s2), and
    # uniform-negative weights silently reproduce the all-positive mean.
    with pytest.raises(ValueError, match="weight"):
        v.Criterion("c", "d", weight=bad)


def test_criterion_accepts_zero_and_int_weights():
    assert v.Criterion("c", "d", weight=0).weight == 0
    assert v.Criterion("c", "d", weight=2).weight == 2


def test_parse_verdict_all_zero_weights_scores_zero():
    criteria = [v.Criterion("a", "x", weight=0.0),
                v.Criterion("b", "y", weight=0.0)]
    vd = v.parse_verdict({"scores": {"a": 1.0, "b": 1.0}}, criteria)
    assert vd.ok and vd.aggregate == 0.0


def test_judge_max_turns_truncates_trajectory():
    seen = {}

    def fn(prompt):
        seen["prompt"] = prompt
        return {"scores": {"correct": 1, "tools": 1}}

    j = v.AgenticJudge(fn, CRITERIA, max_turns=1)
    msgs = [{"role": "assistant", "content": "turn0"},
            {"role": "assistant", "content": "turn1"},
            {"role": "assistant", "content": "turn2"}]
    vd = j.score({"prompt": "x", "messages": msgs})
    assert vd.ok
    assert "turn0" in seen["prompt"]
    assert "turn1" not in seen["prompt"]


# ----------------------------------------------------------------- pruning
def test_prune_defective_tasks_drops_bad_and_dupes():
    tasks = [{"prompt": "real task"},
             {"prompt": "   "},
             {"prompt": "real task"},          # duplicate
             {"prompt": 17},
             {"no_prompt": True},
             "not-a-dict"]
    kept, pruned = v.prune_defective_tasks(tasks)
    assert kept == [{"prompt": "real task"}]
    reasons = [r for _t, r in pruned]
    assert "duplicate prompt in batch" in reasons
    assert "empty or missing prompt" in reasons
    assert len(pruned) == 5


def test_prune_zero_signal_groups():
    groups = [
        {"rewards": [0.0, 1.0, 0.0]},                       # signal
        {"rewards": [1.0, 1.0]},                            # all-solved
        {"rewards": [0.0, 0.0]},                            # all-failed
        {"rewards": [0.5, 0.5], "judge_error": "timeout"},  # untrusted
        {"rewards": [0.0, 1.0], "completions": ["", "  "]}, # empty rollout
        {"rewards": []},                                    # nothing
    ]
    kept, pruned = v.prune_zero_signal_groups(groups)
    assert kept == [{"rewards": [0.0, 1.0, 0.0]}]
    reasons = [r for _g, r in pruned]
    assert any("zero reward variance" in r for r in reasons)
    assert any("judge error" in r for r in reasons)
    assert any("completions empty" in r for r in reasons)
    assert len(pruned) == 5


def test_prune_zero_signal_groups_refuses_non_finite_and_bad_rewards():
    # nan != nan, so set() never collapses an all-NaN group to one value and
    # comparisons never trip on a mixed one - non-finite rewards sailed
    # through to poison GRPO advantages; a malformed row crashed float().
    groups = [
        {"rewards": [float("nan"), float("nan")]},
        {"rewards": [float("nan"), 1.0]},
        {"rewards": [float("inf"), 1.0]},
        {"rewards": ["high", 1.0]},
        {"rewards": [10**400, 1.0]},  # int past float range overflows float()
        {"rewards": "12"},  # a string iterated as chars used to read [1.0, 2.0]
        {"rewards": [0.0, 1.0, 2.0]},
    ]
    kept, pruned = v.prune_zero_signal_groups(groups)
    assert kept == [{"rewards": [0.0, 1.0, 2.0]}]
    reasons = [r for _g, r in pruned]
    assert reasons.count("non-finite reward — untrustworthy") == 3
    assert reasons.count("rewards are not all numeric") == 2
    assert "rewards is not a list" in reasons


# ----------------------------------------------------------------- kk_pack
def test_kk_pack_places_every_item_once():
    items = [{"flops": f} for f in (10, 8, 6, 4, 3, 2, 1)]
    batches = v.kk_pack(items, 3)
    assert len(batches) == 3
    assert sorted(i for b in batches for i in b) == list(range(7))


def test_kk_pack_balances_two_way():
    # classic KK example: {10,8,6,4,3,2} -> (10+3)+(8+4+2? ) near 16/17
    items = [{"flops": f} for f in (10, 8, 6, 4, 3, 2)]
    rep = v.pack_report(items, 2)
    assert rep["ideal"] == pytest.approx(16.5)
    assert rep["max_load"] <= 17.0          # optimal makespan is 17


def test_kk_pack_beats_naive_round_robin():
    # adversarial: descending sizes; round-robin gives 4,3 | KK balances 4|3+2+1
    items = [{"flops": f} for f in (4, 3, 2, 1)]
    rr = [sum(f for i, f in enumerate((4, 3, 2, 1)) if i % 2 == j)
          for j in range(2)]
    rep = v.pack_report(items, 2)
    assert rep["max_load"] <= max(rr)


def test_kk_pack_weight_field_override():
    items = [{"cost": c} for c in (5, 4, 3, 2)]
    rep = v.pack_report(items, 2, weight="cost")
    assert rep["ideal"] == pytest.approx(7.0)
    assert rep["max_load"] <= 7.0


def test_kk_pack_tokens_default_weight():
    items = [{"tokens": 100, "flops_per_token": 6},
             {"tokens": 50, "flops_per_token": 6}]
    rep = v.pack_report(items, 2)
    assert rep["max_load"] == pytest.approx(600)


def test_kk_pack_k_exceeds_items_and_empty():
    assert v.kk_pack([{"flops": 5}], 3) == [[0], [], []]
    assert v.kk_pack([], 2) == [[], []]
    with pytest.raises(ValueError):
        v.kk_pack([{"flops": 1}], 0)


def test_pack_report_stats():
    rep = v.pack_report([{"flops": 9}, {"flops": 8}, {"flops": 7}], 2)
    assert rep["n"] == 3 and rep["k"] == 2
    assert rep["max_load"] + rep["min_load"] == 24
    assert rep["max_load"] == pytest.approx(15)   # 9+? -> 9|8+7 or better: 15 vs 9
