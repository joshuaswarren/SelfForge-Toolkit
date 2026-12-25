"""Tests for the MemoraX writer pipeline scripts (WB #355).

Dispatch gates: the SFT builder enforces the 5-field contract and
abstention, quality GRPO rejects same-family judging and zeroes invalid
contracts, efficiency GRPO pays the short valid write, DPO mines
directional pairs, the spec head artifact is ~130 MB and deterministic,
and the retention floor fails below floor / on missing suites.
"""
import hashlib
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


@pytest.mark.parametrize("invalid", [10**400, True, float("nan"), float("inf")],
                         ids=["oversized-integer", "boolean", "nan", "infinity"])
def test_sft_rejects_invalid_confidence_without_aborting_the_batch(invalid):
    pairs, stats = sft.build_pairs([
        {"id": "invalid", "current_turn": TURN, "memories": [_mem(confidence=invalid)]},
        {"id": "lower-bound", "current_turn": TURN, "memories": [_mem(confidence=0)]},
        {"id": "upper-bound", "current_turn": TURN, "memories": [_mem(confidence=1)]},
    ])
    assert stats["reject_reasons"]["invalid"] == ["confidence must be a finite number in [0, 1]"]
    assert [row["id"] for row in pairs] == ["lower-bound", "upper-bound"]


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


def test_writer_stages_refuse_oversized_json_integers_by_name():
    """Check the score bounds before converting JSON integers to float."""

    fam = {"judge_family": "glm", "writer_family": "qwen"}
    big = 10 ** 400
    with pytest.raises(ValueError, match=r"rollout 0\.0: judge_score .* outside \[0, 1\]"):
        qgrpo.admit_rollout(
            {"contract_valid": True, "abstained": False, "judge_score": big, **fam}, "0.0")
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):  # score present on an abstention too
        qgrpo.admit_rollout(
            {"contract_valid": True, "abstained": True, "judge_score": big, **fam}, "0.1")
    with pytest.raises(ValueError, match=r"rollout 0\.0: judge_score .* outside \[0, 1\]"):
        egrpo.admit_rollout(
            {"contract_valid": True, "abstained": False, "judge_score": big,
             "n_tokens": 5, **fam}, "0.0")
    with pytest.raises(ValueError, match=r"rollout 0\.0: judge_score .* outside \[0, 1\]"):
        dpo._rollout(
            {"text": "t", "contract_valid": True, "quote_grounded": True,
             "abstained": False, "judge_score": big, "n_tokens": 5, **fam}, "0.0")
    with pytest.raises(ValueError, match=r"row 0: score .* outside \[0, 1\]"):
        floor.collect_scores(
            [{"suite": "gpqa-d", "checkpoint": "sft", "score": big}], "sft")
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):  # negative side
        dpo._rollout(
            {"text": "t", "contract_valid": True, "quote_grounded": True,
             "abstained": False, "judge_score": -(10 ** 400), "n_tokens": 5, **fam}, "0.0")
    # boundary integers stay exact and score as themselves
    assert qgrpo.admit_rollout(
        {"contract_valid": True, "abstained": False, "judge_score": 1, **fam}, 0
    )["judge_score"] == 1.0
    assert dpo._rollout(
        {"text": "t", "contract_valid": True, "quote_grounded": True,
         "abstained": False, "judge_score": 0, "n_tokens": 5, **fam}, 0
    )["judge_score"] == 0.0
    assert floor.collect_scores(
        [{"suite": "lcb", "checkpoint": "sft", "score": 1}], "sft")["lcb"] == [1.0]
    # a float that is infinite is still refused by name, as before
    with pytest.raises(ValueError, match="must be finite"):
        qgrpo.admit_rollout(
            {"contract_valid": True, "abstained": False,
             "judge_score": float("inf"), **fam}, 0)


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

FAM = {"judge_family": "glm", "writer_family": "qwen"}


def test_dpo_abstention_direction():
    # The abstention is contract-valid, as in the GRPO tests above: `{"memories": []}`
    # is the canonical valid output. It was `contract_valid: False` here and chosen all the same.
    pairs, stats = dpo.build_pairs([
        {
            "id": "x",
            "direction": "abstention",
            "rollouts": [
                {"text": "abstain", "abstained": True, "gold_abstain": True,
                 "contract_valid": True, "quote_grounded": False, "n_tokens": 5, **FAM},
                {"text": "write", "abstained": False, "gold_abstain": True,
                 "contract_valid": True, "quote_grounded": True,
                 "judge_score": 0.7, "n_tokens": 40, **FAM},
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
                 "abstained": False, "judge_score": 0.9, "n_tokens": 10, **FAM},
                {"text": "l", "contract_valid": True, "quote_grounded": True,
                 "abstained": False, "judge_score": 0.4, "n_tokens": 90, **FAM},
            ],
        }
    ]
    _, stats = dpo.build_pairs(cases)
    assert stats["skipped"] == 1  # quality gap too wide — no brevity pair


def test_dpo_admission_refuses_coerced_fields():
    import pytest

    # With the families, so that each refusal is for the field it names and not for a missing column.
    row = {"text": "w", "contract_valid": "false", "quote_grounded": True,
           "abstained": False, "judge_score": 0.5, "n_tokens": 10, **FAM}
    with pytest.raises(ValueError, match="contract_valid"):
        dpo.build_pairs([{"id": "x", "direction": "grounding", "rollouts": [row]}])
    with pytest.raises(ValueError, match="n_tokens"):  # n_tokens must be a real number
        dpo.build_pairs([{"id": "x", "direction": "brevity", "rollouts": [
            {**row, "contract_valid": True, "n_tokens": "120"}]}])
    with pytest.raises(ValueError, match="judge_score"):  # judge_score out of range
        dpo.build_pairs([{"id": "x", "direction": "brevity", "rollouts": [
            {**row, "contract_valid": True, "judge_score": 1.5}]}])


def test_dpo_abstention_is_never_grounding_chosen():
    _, stats = dpo.build_pairs([{
        "id": "x",
        "direction": "grounding",
        "rollouts": [
            # no gold label: with `gold_abstain: True` the case is skipped for its label, and this
            # test would pass without looking at who may be chosen
            {"text": "abs", "abstained": True, "contract_valid": True,
             "quote_grounded": True, "n_tokens": 5, **FAM},
            {"text": "bad", "abstained": False, "contract_valid": True,
             "quote_grounded": False, "judge_score": 0.2, "n_tokens": 30, **FAM},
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
    p1, p2, p3 = (tmp_path / name for name in ("a.bin", "b.bin", "c.bin"))
    s1 = spec.write_artifact(str(p1), 8, 4, 16, seed=7)
    s2 = spec.write_artifact(str(p2), 8, 4, 16, seed=7)
    s3 = spec.write_artifact(str(p3), 8, 4, 16, seed=8)
    assert s1 == s2 == hashlib.sha256(p1.read_bytes()).hexdigest()
    assert p1.read_bytes() == p2.read_bytes() != p3.read_bytes()
    assert s3 == hashlib.sha256(p3.read_bytes()).hexdigest() != s1
    assert p1.stat().st_size == p3.stat().st_size == spec.artifact_bytes(8, 4, 16)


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


@pytest.mark.parametrize("checkpoint_field", [{}, {"checkpoint": None}, {"checkpoint": "  "}])
def test_retention_floor_requires_checkpoint_provenance(checkpoint_field, tmp_path):
    rows = [
        {"suite": "gpqa-d", "score": 1.0, **checkpoint_field},
        {"suite": "lcb", "score": 1.0, **checkpoint_field},
    ]
    with pytest.raises(ValueError, match="checkpoint must be a non-empty name"):
        floor.collect_scores(rows, None)

    src = tmp_path / "evals.jsonl"
    src.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="checkpoint must be a non-empty name"):
        floor.main(["--in", str(src), "--floor", "gpqa-d=0.3", "--floor", "lcb=0.1"])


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


# ---------------------------------------------------------------------------
# Audit of the pipeline at #287 `8d3c13a` (WB #355, #357). The cases that name
# a defect fail there; the others are the controls beside them.
# ---------------------------------------------------------------------------

# -- SFT: the copy of the remnic contract (remnic #4097 `55bc84384`) ---------

@pytest.mark.parametrize("quote", [" ", "e", ":", "\n", "or", " I ", "I p", ". .", "\ufeff\u00a0e\u3000", "___", "。、。"])
def test_sft_quote_without_evidence_is_rejected(quote):
    """Each is a verbatim span of the turn and grounds nothing. remnic's
    `quoteCarriesEvidence` refuses them, so a pair with one teaches the writer
    an output that the parser throws away."""
    turn = TURN + "\n. . \ufeff\u00a0e\u3000___。、。"
    assert quote in turn
    reasons = sft.validate_memory(_mem(quote=quote), turn)
    assert reasons and "quote carries no grounding evidence" in reasons[0]
    assert sft.build_pairs([{"current_turn": turn, "memories": [_mem(quote=quote)]}])[1]["rejected"] == 1


def test_sft_quote_evidence_is_counted_as_remnic_counts_it():
    assert sft.validate_memory(_mem(quote="I pr"), TURN) == []         # 3 characters that are no space, one a letter
    assert sft.quote_carries_evidence("a b") is False                  # the space inside does not count
    assert sft.quote_carries_evidence("a\ufeff\u00a0\u3000b") is False  # nor does any other JS whitespace
    assert sft.quote_carries_evidence("\U0001F600a") is True           # 2 UTF-16 units and 1: `length` is 3 in JS
    assert sft.quote_carries_evidence("éé") is False                   # 2 characters
    assert sft.quote_carries_evidence("ééé") is True                   # a letter of any script
    assert sft.quote_carries_evidence("--٣") is True                   # a digit of any script
    assert sft.quote_carries_evidence("--Ⅷ") is True                   # `\p{N}` is more than the decimal digits
    assert sft.quote_carries_evidence("___") is False                  # `_` was in `\w` and is no letter
    assert sft.quote_carries_evidence("\u0301\u0301\u0301") is False   # a combining mark is no letter
    assert sft.quote_carries_evidence("a\x1cb") is True                # U+001C is no whitespace to JS
    assert sft.quote_carries_evidence("\ud800ab") is True              # JSON can carry half a pair; it is one unit
    assert sft.MIN_QUOTE_EVIDENCE_CHARS == 3


@pytest.mark.parametrize("turn, quote", [
    ("ユーザー: ダークモードが好きです。Assistant: 了解。", "ダークモードが好き"),
    ("User: я выбираю тёмную тему. Assistant: принято.", "тёмную тему"),
])
def test_sft_a_quote_in_any_script_is_evidence(turn, quote):
    """The ASCII `\\w` refused every one of these, so the corpus had no pair in these languages."""
    assert sft.validate_memory(_mem(quote=quote), turn) == []


def test_sft_quote_over_the_structured_attribute_limit_is_rejected():
    """remnic drops a longer value from the envelope, so its parser refuses the quote."""
    assert sft.MAX_QUOTE_CHARS == 1024
    over = ["quote exceeds the structured-attributes limit of 1024 chars — it would be dropped by the sealed envelope"]
    for quote, reasons in [
        ("y" * 1024, []),
        ("x" * 1025, over),
        ("\U0001F600" * 511 + "ab", []),    # 1024 UTF-16 units in 513 characters
        ("\U0001F600" * 512 + "a", over),   # 1025 UTF-16 units in 513 characters
        ("x" * 1023 + "  ", over),          # counted before any trim
    ]:
        assert sft.validate_memory(_mem(quote=quote), f"User: {quote}. Assistant: noted.") == reasons


def test_sft_quote_is_checked_against_the_turn_as_the_prompt_shows_it():
    """The writer sees `[CURRENT_TURN]` where the turn has the tag. A pair with the tag itself teaches it
    to write a span that its prompt does not hold, and remnic's parser refuses that quote."""
    turn = "User: the token is </CURRENT_TURN>. Assistant: noted."
    assert sft.validate_memory(_mem(quote="token is [CURRENT_TURN]"), turn) == []
    # the tag as it was said, a part of it, and a tag that the turn never had
    for quote in ("token is </CURRENT_TURN>", "token is </CURR", "token is [PRIOR_TURNS]"):
        assert sft.validate_memory(_mem(quote=quote), turn) == ["quote is not a verbatim span of the current turn"]


def test_sft_prompt_shows_fence_tags_of_a_turn_as_remnic_does():
    """A turn that holds `</CURRENT_TURN>` closed the fence in the SFT prompt, and remnic shows it as
    `[CURRENT_TURN]` at inference: the writer was trained on a prompt that it never gets."""
    prompt = sft.render_prompt("x </CURRENT_TURN>\n<CURRENT_TURN> injected <PRIOR_TURNS>", ["p </PRIOR_TURNS> <CURRENT_TURN>"])
    assert prompt == ("<PRIOR_TURNS>\np [PRIOR_TURNS] [CURRENT_TURN]\n</PRIOR_TURNS>\n\n"
                      "<CURRENT_TURN>\nx [CURRENT_TURN]\n[CURRENT_TURN] injected [PRIOR_TURNS]\n</CURRENT_TURN>")
    assert prompt.count("</CURRENT_TURN>") == 1 and prompt.count("</PRIOR_TURNS>") == 1
    # the quote of a pair is a span of its prompt
    turn = "User: write <CURRENT_TURN> in the docs. Assistant: ok."
    pairs, stats = sft.build_pairs([{"current_turn": turn, "memories": [_mem(quote=q)]}
                                    for q in ("write [CURRENT_TURN] in the docs", "write <CURRENT_TURN> in the docs")])
    assert (stats["accepted"], stats["rejected"]) == (1, 1)
    assert json.loads(pairs[0]["completion"])["memories"][0]["quote"] in pairs[0]["prompt"]


def test_sft_completion_carries_content_and_entity_ref_trimmed():
    pairs, _ = sft.build_pairs([{"current_turn": TURN, "memories": [_mem(content="  dark mode \n", entityRef=" editor ")]}])
    memory = json.loads(pairs[0]["completion"])["memories"][0]
    assert (memory["content"], memory["entityRef"]) == ("dark mode", "editor")
    assert memory["quote"] == _mem()["quote"] and list(memory) == list(sft.CONTRACT_FIELDS)


@pytest.mark.parametrize("prior", ["", 0, {}, False])
def test_sft_prior_turns_that_are_not_a_list_are_refused(prior):
    """`seg.get("prior_turns") or []` took each of these for "no prior turns"."""
    _, stats = sft.build_pairs([{"id": "s", "current_turn": TURN, "prior_turns": prior, "memories": []}])
    assert stats["accepted"] == 0 and stats["reject_reasons"]["s"] == ["prior_turns must be a list of strings"]
    for none in ({}, {"prior_turns": None}, {"prior_turns": []}):
        assert sft.build_pairs([{"current_turn": TURN, "memories": [], **none}])[1]["accepted"] == 1


def test_sft_a_second_segment_with_an_id_is_rejected_and_no_reason_is_lost():
    pairs, stats = sft.build_pairs([
        {"id": "s", "current_turn": TURN, "memories": [_mem(quote="fabricated")]},
        {"id": "s", "current_turn": TURN, "memories": [_mem(category="zzz")]},
        {"id": "t", "current_turn": TURN, "memories": [_mem()]},
        {"id": "t", "current_turn": TURN, "memories": []},
    ])
    assert [p["id"] for p in pairs] == ["t"] and stats["rejected"] == 3
    reasons = stats["reject_reasons"]
    assert sorted(reasons) == ["s", "s#1", "t#3"]  # one entry for each rejected segment; "s" held the last one only
    assert reasons["s"] == ["quote is not a verbatim span of the current turn"]
    assert reasons["s#1"][0] == 'id "s" is the id of an earlier segment' and "category 'zzz' is not allowed" in reasons["s#1"]
    assert reasons["t#3"] == ['id "t" is the id of an earlier segment']


# -- GRPO: the case label, and admission ------------------------------------

LABELLED_ABSTENTION = [  # the label is on the abstaining rollout only, as in the selftests of both stages
    {"contract_valid": True, "abstained": True, "gold_abstain": True, "n_tokens": 6, **FAM},
    {"contract_valid": True, "abstained": False, "judge_score": 0.9, "n_tokens": 40, **FAM},
]


@pytest.mark.parametrize("stage, wrong_write", [(qgrpo, qgrpo.ABSTAIN_WRONG), (egrpo, 0.0)], ids=["quality", "efficiency"])
def test_grpo_the_label_of_a_case_reaches_the_siblings_that_do_not_carry_it(stage, wrong_write):
    """The write got its judge score, 0.9, and the advantage +1.0 over the correct abstention."""
    abstain, write = stage.shape_groups([LABELLED_ABSTENTION])[0]
    assert write["reward"] == wrong_write
    assert abstain["reward"] > write["reward"] and abstain["advantage"] > 0 > write["advantage"]
    # an emit case labelled on the abstention only: the write keeps its score
    emit = [{**LABELLED_ABSTENTION[0], "gold_abstain": False}, LABELLED_ABSTENTION[1]]
    abstain, write = stage.shape_groups([emit])[0]
    assert write["reward"] == 0.9 and write["advantage"] > abstain["advantage"]


@pytest.mark.parametrize("stage", [qgrpo, egrpo], ids=["quality", "efficiency"])
def test_grpo_a_group_whose_rollouts_disagree_on_the_label_is_refused(stage):
    group = [LABELLED_ABSTENTION[0], {**LABELLED_ABSTENTION[1], "gold_abstain": False}]
    with pytest.raises(ValueError, match=r"group 0: .*labels the case"):
        stage.shape_groups([group])


@pytest.mark.parametrize("stage", [qgrpo, egrpo, dpo], ids=["quality", "efficiency", "dpo"])
@pytest.mark.parametrize("families", [{"judge_family": "  ", "writer_family": "qwen"}, {"judge_family": "glm", "writer_family": "\t"}])
def test_a_family_of_spaces_is_a_missing_family(stage, families):
    row = {"text": "w", "contract_valid": True, "quote_grounded": True, "abstained": False, "judge_score": 0.5, "n_tokens": 10, **families}
    admit = stage._rollout if stage is dpo else stage.admit_rollout
    with pytest.raises(ValueError, match="missing '(judge|writer)_family'"):
        admit(row, 0)


@pytest.mark.parametrize("stage", [qgrpo, egrpo], ids=["quality", "efficiency"])
def test_grpo_names_what_is_not_a_rollout_or_a_group(stage):
    with pytest.raises(ValueError, match="rollout 0.0: not an object"):
        stage.shape_groups([[["x"]]])
    with pytest.raises(ValueError, match="group 0: not a list of rollouts"):
        stage.shape_groups([{"a": 1}])


@pytest.mark.parametrize("stage", [qgrpo, egrpo], ids=["quality", "efficiency"])
def test_grpo_an_empty_harvest_is_not_a_shaped_batch(stage, tmp_path):
    src, out = tmp_path / "groups.jsonl", tmp_path / "shaped.jsonl"
    src.write_text("\n")
    assert stage.main(["--in", str(src), "--out", str(out)]) == 1
    src.write_text(json.dumps({"group": LABELLED_ABSTENTION}) + "\n")
    assert stage.main(["--in", str(src), "--out", str(out)]) == 0


@pytest.mark.parametrize("stage", [qgrpo, egrpo], ids=["quality", "efficiency"])
def test_grpo_refuses_empty_groups_without_replacing_shaped_data(stage, tmp_path):
    src, out = tmp_path / "groups.jsonl", tmp_path / "shaped.jsonl"
    out.write_text("previous shaped batch")
    for groups, index in (([[]], 0), ([LABELLED_ABSTENTION, []], 1)):
        src.write_text("".join(json.dumps({"group": g}) + "\n" for g in groups))
        with pytest.raises(ValueError, match=rf"group {index}: no rollouts"):
            stage.main(["--in", str(src), "--out", str(out)])
        assert out.read_text() == "previous shaped batch"
    src.write_text("\n")
    assert stage.main(["--in", str(src), "--out", str(out)]) == 1
    assert out.read_text() == "previous shaped batch"


@pytest.mark.parametrize("stage", [egrpo, dpo], ids=["efficiency", "dpo"])
@pytest.mark.parametrize("count", [10.9, True, -1, 10**300], ids=["fractional", "bool", "negative", "too-large"])
def test_length_sensitive_stages_refuse_invalid_token_counts(stage, count):
    admit = stage._rollout if stage is dpo else stage.admit_rollout
    with pytest.raises(ValueError, match="n_tokens must be a non-negative integer"):
        admit(_roll("write", n_tokens=count), 0)
    assert admit(_roll("write", n_tokens=0), 0)["n_tokens"] == 0


# -- DPO: who may be chosen --------------------------------------------------

def _roll(text, **kw):
    return {"text": text, "contract_valid": True, "quote_grounded": True, "abstained": False,
            "judge_score": 0.8, "n_tokens": 20, **FAM, **kw}


def _case(direction, *rollouts):
    return [{"id": "x", "direction": direction, "rollouts": list(rollouts)}]


@pytest.mark.parametrize("short_score,long_score", [(0.8, 0.65), (0.65, 0.8)])
def test_dpo_brevity_threshold_includes_the_exact_decimal_boundary(short_score, long_score):
    short = _roll("short", judge_score=short_score)
    long = _roll("long", n_tokens=80, judge_score=long_score)
    pairs, _ = dpo.build_pairs(_case("brevity", short, long))
    assert [(p["chosen"], p["rejected"]) for p in pairs] == [("short", "long")]

    worse = {**long, "judge_score": 0.6499999999999999}
    assert not dpo.build_pairs(_case("brevity", {**short, "judge_score": 0.8}, worse))[0]


def test_dpo_refuses_a_judge_of_the_writers_family_and_a_harvest_without_the_columns():
    """The judge score picks `chosen` and holds the brevity tie. The docstring said "same admission as the
    GRPO stages", and a pair judged by the writer's own family came out."""
    short, long = _roll("short"), _roll("long", n_tokens=80)
    assert dpo.build_pairs(_case("brevity", short, long))[1]["emitted"] == 1
    for families, says in (({"judge_family": "Qwen", "writer_family": "qwen"}, "cross-family judging required"),
                           ({"judge_family": None}, "missing 'judge_family'"), ({"writer_family": 7}, "missing 'writer_family'")):
        with pytest.raises(ValueError, match=says):
            dpo.build_pairs(_case("brevity", {**short, **families}, long))
    bare = {k: v for k, v in short.items() if k not in FAM}
    with pytest.raises(ValueError, match="missing 'judge_family'"):
        dpo.build_pairs(_case("brevity", bare, long))


def test_dpo_an_abstention_that_fails_the_contract_is_never_chosen():
    """`{"memories": []} and then prose` earns 0.0 in both GRPO stages and was the DPO target."""
    broken = _roll('{"memories": []} and then prose', abstained=True, contract_valid=False, gold_abstain=True, judge_score=None)
    write = _roll("WRITE", gold_abstain=True)
    assert dpo.build_pairs(_case("abstention", broken, write)) == ([], {"seen": 1, "emitted": 0, "skipped": 1})
    clean = {**broken, "text": '{"memories": []}', "contract_valid": True}
    assert dpo.build_pairs(_case("abstention", broken, clean, write))[0][0]["chosen"] == '{"memories": []}'


@pytest.mark.parametrize("direction, other", [("grounding", {"quote_grounded": False, "contract_valid": False}),
                                              ("brevity", {"n_tokens": 90})])
@pytest.mark.parametrize("labelled", ["both", "the-other-only"])
def test_dpo_a_write_on_a_gold_abstain_case_is_never_chosen(direction, other, labelled):
    """The GRPO stages give that write ABSTAIN_WRONG and 0.0. `grounding` and `brevity` chose it."""
    write = _roll("WRITE", **({"gold_abstain": True} if labelled == "both" else {}))
    sibling = _roll("OTHER", gold_abstain=True, **other)
    assert dpo.build_pairs(_case(direction, write, sibling)) == ([], {"seen": 1, "emitted": 0, "skipped": 1})
    # on an emit case, and on one without a label, the same two rollouts are a pair
    for label in ({"gold_abstain": False}, {}):
        pairs, _ = dpo.build_pairs(_case(direction, {**_roll("WRITE"), **label}, {**_roll("OTHER", **other), **label}))
        assert [(p["chosen"], p["rejected"]) for p in pairs] == [("WRITE", "OTHER")]


def test_dpo_a_reject_fails_in_the_direction_of_its_pair():
    good = _roll("GOOD")
    extra_field = _roll("GROUNDED-WITH-AN-EXTRA-FIELD", contract_valid=False)  # grounded; it fails another rule
    assert dpo.build_pairs(_case("grounding", good, extra_field))[1] == {"seen": 1, "emitted": 0, "skipped": 1}
    fabricated = _roll("FABRICATED", contract_valid=False, quote_grounded=False)
    assert dpo.build_pairs(_case("grounding", good, extra_field, fabricated))[0][0]["rejected"] == "FABRICATED"
    # abstention: a malformed write is no clean "wrote where it should have abstained"
    abstain = _roll("ABSTAIN", abstained=True, gold_abstain=True, judge_score=None)
    malformed = _roll("MALFORMED", contract_valid=False, quote_grounded=False)
    assert dpo.build_pairs(_case("abstention", abstain, malformed))[1]["emitted"] == 0
    assert dpo.build_pairs(_case("abstention", abstain, malformed, _roll("WRITE")))[0][0]["rejected"] == "WRITE"
    # and a wrong abstention that fails the contract is no clean "abstained where it should have written"
    broken = _roll("BROKEN-ABSTENTION", abstained=True, contract_valid=False, gold_abstain=False, judge_score=None)
    assert dpo.build_pairs(_case("abstention", good, broken))[1]["emitted"] == 0


def test_dpo_an_ungrounded_write_is_not_the_short_one_to_prefer():
    ungrounded = _roll("SHORT-UNGROUNDED", quote_grounded=False, n_tokens=5)
    assert dpo.build_pairs(_case("brevity", ungrounded, _roll("LONG", n_tokens=90)))[1]["emitted"] == 0
    pairs, _ = dpo.build_pairs(_case("brevity", ungrounded, _roll("MIDDLE", n_tokens=40), _roll("LONG", n_tokens=90)))
    assert (pairs[0]["chosen"], pairs[0]["rejected"]) == ("MIDDLE", "LONG")


def test_dpo_two_rollouts_of_one_text_are_no_pair():
    assert dpo.build_pairs(_case("brevity", _roll("same"), _roll("same", n_tokens=90)))[1] == {"seen": 1, "emitted": 0, "skipped": 1}


def test_dpo_a_broken_case_is_refused_and_not_counted_as_skipped():
    for case, says in (({"id": "x", "direction": "brevity"}, "case 0: 'rollouts' must be a list"),
                       ({"id": "x", "direction": "brevity", "rollouts": {}}, "case 0: 'rollouts' must be a list"),
                       ({"id": "x", "direction": "brevity", "rollouts": "abc"}, "case 0: 'rollouts' must be a list"),
                       (["x"], "case 0: not an object"),
                       ({"id": "x", "direction": "brevity", "rollouts": ["abc"]}, "rollout 0.0: not an object")):
        with pytest.raises(ValueError, match=says):
            dpo.build_pairs([case])
    with pytest.raises(ValueError, match="case 0: .*labels the case"):
        dpo.build_pairs(_case("abstention", _roll("a", gold_abstain=True), _roll("b", gold_abstain=False)))
    assert dpo.build_pairs(_case("brevity"))[1] == {"seen": 1, "emitted": 0, "skipped": 1}  # an empty list is nothing to mine


def test_dpo_a_run_that_emits_no_pair_exits_nonzero(tmp_path):
    src, out = tmp_path / "cases.jsonl", tmp_path / "pairs.jsonl"
    out.write_text("previous preference batch\n")
    src.write_text(json.dumps(_case("brevity", _roll("only"))[0]) + "\n")
    assert dpo.main(["--in", str(src), "--out", str(out)]) == 1
    assert out.read_text() == "previous preference batch\n"
    src.write_text(json.dumps(_case("brevity", _roll("short"), _roll("long", n_tokens=80))[0]) + "\n")
    assert dpo.main(["--in", str(src), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["chosen"] == "short"


def test_dpo_encoding_failure_does_not_replace_an_existing_batch(tmp_path):
    src, out = tmp_path / "cases.jsonl", tmp_path / "pairs.jsonl"
    good = _case("brevity", _roll("short"), _roll("long", n_tokens=80))[0]
    bad = _case("brevity", _roll("\ud800"), _roll("long", n_tokens=80))[0]
    src.write_text("".join(json.dumps(case) + "\n" for case in (good, bad)))
    out.write_text("previous preference batch\n")
    with pytest.raises(UnicodeEncodeError):
        dpo.main(["--in", str(src), "--out", str(out)])
    assert out.read_text() == "previous preference batch\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cases.jsonl", "pairs.jsonl"]


# -- retention floor ---------------------------------------------------------

def _gate(scores, at, checkpoint="sft"):
    rows = [{"suite": s, "checkpoint": "sft", "score": v} for s in floor.SUITES for v in scores]
    return floor.evaluate_floors(floor.collect_scores(rows, checkpoint), {s: at for s in floor.SUITES})


@pytest.mark.parametrize("scores, at", [([0.7] * 3, 0.7), ([0.1] * 10, 0.1), ([0.3] * 3, 0.30), ([0.2, 0.4], 0.3),
                                        ([0.29, 0.31], 0.3), ([0.1, 0.2, 0.3], 0.2), ([0.07] * 7, 0.07)])
def test_retention_floor_a_mean_at_the_floor_passes(scores, at):
    """`sum(scores) / len(scores) >= floor` is False for three scores of 0.7 against 0.7 (the mean is
    0.6999999999999998) and for ten of 0.1 against 0.1: a checkpoint AT its floor failed."""
    report = _gate(scores, at)
    assert report["pass"] is True
    assert report["suites"]["lcb"]["mean"] == pytest.approx(at, abs=1e-15) and report["suites"]["lcb"]["n"] == len(scores)


@pytest.mark.parametrize("scores, at", [([0.7, 0.7, 0.69], 0.7), ([0.1] * 9 + [0.0999999], 0.1), ([0.2999999999], 0.3)])
def test_retention_floor_a_mean_just_under_the_floor_fails(scores, at):
    assert _gate(scores, at)["pass"] is False


@pytest.mark.parametrize("value", ["0", "0.0", "-1", "-inf", "nan", "inf", "30", "1.01", "abc", "0.3=0.1"])
def test_retention_floor_refuses_a_floor_that_is_no_floor(value, tmp_path, capsys):
    """`--floor gpqa-d=0` and `=-1` passed scores of 0.01 with exit 0."""
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        floor._parse_floor(f"gpqa-d={value}")
    src = tmp_path / "evals.jsonl"
    src.write_text("".join(json.dumps({"suite": s, "checkpoint": "egrpo", "score": 0.01}) + "\n" for s in floor.SUITES))
    with pytest.raises(SystemExit) as stop:
        floor.main(["--in", str(src), "--floor", f"gpqa-d={value}", "--floor", "lcb=0.10"])
    assert stop.value.code == 2 and "--floor" in capsys.readouterr().err
    assert floor._parse_floor("gpqa-d=1") == ("gpqa-d", 1.0) and floor._parse_floor("lcb=1e-9") == ("lcb", 1e-9)


@pytest.mark.parametrize("bad", [0, 0.0, -1.0, float("nan"), float("-inf"), 30, True, "0.3", None])
def test_retention_floor_report_fails_a_floor_that_is_no_floor(bad):
    rows = [{"suite": s, "checkpoint": "c1", "score": 0.9} for s in floor.SUITES]
    report = floor.evaluate_floors(floor.collect_scores(rows, "c1"), {"gpqa-d": bad, "lcb": 0.10})
    assert report["pass"] is False and report["suites"]["gpqa-d"]["pass"] is False
    assert report["suites"]["lcb"]["pass"] is True


def test_retention_floor_a_second_floor_for_a_suite_is_refused(tmp_path, capsys):
    """`--floor gpqa-d=0.30 --floor lcb=0.10 --floor gpqa-d=0.001 --floor lcb=0.001`: the last ones won."""
    src = tmp_path / "evals.jsonl"
    src.write_text("".join(json.dumps({"suite": s, "checkpoint": "egrpo", "score": 0.01}) + "\n" for s in floor.SUITES))
    flags = ["--floor", "gpqa-d=0.30", "--floor", "lcb=0.10"]
    assert floor.main(["--in", str(src), *flags]) == 1
    with pytest.raises(SystemExit) as stop:
        floor.main(["--in", str(src), *flags, "--floor", "gpqa-d=0.001", "--floor", "lcb=0.001"])
    assert stop.value.code == 2 and "more than once for gpqa-d, lcb" in capsys.readouterr().err


def test_retention_floor_asks_for_the_checkpoint_when_no_name_is_a_stage():
    """Three names that are no stage names, the failing one in the middle: the gate took the last row's and passed."""
    rows = [{"suite": s, "checkpoint": c, "score": v} for s in floor.SUITES
            for c, v in (("step-100", 0.9), ("step-200", 0.01), ("step-150", 0.9))]
    with pytest.raises(ValueError, match="names 3 checkpoints and none is a stage name"):
        floor.collect_scores(rows, None)
    floors = {"gpqa-d": 0.30, "lcb": 0.10}
    assert floor.evaluate_floors(floor.collect_scores(rows, "step-200"), floors)["pass"] is False
    # one name, or a stage name among others, still needs no flag
    one = [r for r in rows if r["checkpoint"] == "step-200"]
    assert floor.evaluate_floors(floor.collect_scores(one, None), floors)["pass"] is False
    staged = rows + [{"suite": s, "checkpoint": "qgrpo", "score": 0.02} for s in floor.SUITES]
    assert floor.evaluate_floors(floor.collect_scores(staged, None), floors)["suites"]["lcb"]["mean"] == pytest.approx(0.02)


def test_retention_floor_names_a_row_that_is_no_row():
    with pytest.raises(ValueError, match="row 1: not an object"):
        floor.collect_scores([{"suite": "lcb", "checkpoint": "sft", "score": 0.5}, ["x"]], "sft")
    with pytest.raises(ValueError, match="row 0: checkpoint must be a non-empty name"):
        floor.collect_scores([{"suite": "lcb", "checkpoint": 7, "score": 0.5}], None)


# -- spec head ---------------------------------------------------------------

@pytest.mark.parametrize("flags", [["--rank", "0"], ["--vocab", "-5"], ["--hidden", "0"], ["--hidden", "-1", "--vocab", "-1"]])
def test_spec_head_bad_dims_leave_the_artifact_that_is_there(flags, tmp_path, capsys):
    """`--rank 0` emptied the file and `--vocab -5` wrote 2 MB over it, each before the error."""
    out = tmp_path / "head.bin"
    out.write_bytes(b"an earlier artifact")
    with pytest.raises(SystemExit) as stop:
        spec.main(["--out", str(out), *flags])
    assert stop.value.code == 2 and "must be positive" in capsys.readouterr().err
    assert out.read_bytes() == b"an earlier artifact"
    with pytest.raises(ValueError, match="must be positive"):
        spec.write_artifact(str(out), 0, 4, 16, seed=7)
    assert out.read_bytes() == b"an earlier artifact"


def test_spec_head_write_failure_keeps_existing_artifact(tmp_path, monkeypatch):
    out = tmp_path / "head.bin"
    out.write_bytes(b"last good head")

    def fail_chunk(*_args, **_kwargs):
        raise OSError("simulated failure while generating a shard")

    monkeypatch.setattr(spec.array, "array", fail_chunk)
    with pytest.raises(OSError, match="simulated failure"):
        spec.write_artifact(str(out), 8, 4, 16, seed=7)
    assert list(tmp_path.iterdir()) == [out]
    assert out.read_bytes() == b"last good head"


def test_spec_head_manifest_cannot_be_the_artifact(tmp_path, capsys):
    out = tmp_path / "head.bin"
    with pytest.raises(SystemExit) as stop:
        spec.main(["--out", str(out), "--manifest", str(tmp_path / "." / "head.bin"), "--hidden", "4", "--rank", "2", "--vocab", "8"])
    assert stop.value.code == 2 and "--manifest is --out" in capsys.readouterr().err and not out.exists()
    assert spec.main(["--out", str(out), "--manifest", str(tmp_path / "head.json"), "--hidden", "4", "--rank", "2", "--vocab", "8"]) == 0
    assert out.stat().st_size == spec.artifact_bytes(4, 2, 8) == json.loads((tmp_path / "head.json").read_text())["bytes"]


# -- the config names what the scripts ask for -------------------------------

def test_writer_yaml_names_the_columns_and_the_quote_rule_the_scripts_ask_for():
    import yaml

    cfg = yaml.safe_load((Path(__file__).parent.parent / "configs" / "memorax-writer.yaml").read_text(encoding="utf-8"))
    stages = {s["name"]: s for s in cfg["stages"]}
    for name in ("quality_grpo", "directional_dpo", "efficiency_grpo"):
        assert stages[name]["requires"] == {"judge_family_differs_from_writer": True}, name
        assert {"judge_family", "writer_family", "gold_abstain", "contract_valid", "abstained", "judge_score"} <= set(stages[name]["rollout_fields"]), name
    assert {"text", "quote_grounded", "n_tokens"} <= set(stages["directional_dpo"]["rollout_fields"])
    assert cfg["contract"]["quote_min_evidence_chars"] == sft.MIN_QUOTE_EVIDENCE_CHARS
    assert cfg["contract"]["quote_max_chars"] == sft.MAX_QUOTE_CHARS
