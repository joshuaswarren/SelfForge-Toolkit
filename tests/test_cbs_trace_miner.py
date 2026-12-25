"""Clean-room CBS trace-miner vs maj@16 (#15848, WB #232)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "scripts"))
import cbs_trace_miner as cbs  # noqa: E402


class ScriptedOracle:
    """Deterministic token oracle: a tiny scripted LM.

    ``table[(context, prefix)] -> {tok: logprob}``; missing entries yield a
    uniform{-10.0} floor so scripted paths dominate.
    """

    def __init__(self, table):
        self.table = table
        self.calls = 0

    def next(self, question, prefix, context):
        self.calls += 1
        return dict(self.table.get((context, tuple(prefix)), {"<eos>": -10.0}))


# ---------------------------------------------------------------------------
# normalize + majority vote
# ---------------------------------------------------------------------------

def test_normalize_answer_boxed_and_numeric_and_text():
    assert cbs.normalize_answer(r"so the answer is \boxed{42}") == "42"
    assert cbs.normalize_answer("compute: 2+2 = 4. Final: 4") == "4"
    assert cbs.normalize_answer("The capital is PARIS.") == "the capital is paris."
    assert cbs.normalize_answer("1,000 tokens") == "1000"


def test_majority_vote_picks_mode_deterministically():
    answers = ["42"] * 9 + ["7"] * 7
    win, votes = cbs.majority_vote(answers)
    assert (win, votes) == ("42", 9)
    # tie -> lexicographic, deterministic
    win, votes = cbs.majority_vote(["b", "a", "a", "b"])
    assert (win, votes) == ("a", 2)
    assert cbs.majority_vote([]) == ("", 0)


# ---------------------------------------------------------------------------
# beam decode on a scripted oracle
# ---------------------------------------------------------------------------

def test_beam_decode_follows_the_contrastive_reward():
    # Base distribution prefers "bad"; the c+/c- contrast strongly favors
    # "good" at step 1, so the CBS-reweighted beam takes "good -> eos".
    table = {
        ("base", ()): {"bad": -0.1, "good": -0.5},
        ("base", ("bad",)): {"<eos>": -0.1},
        ("base", ("good",)): {"<eos>": -0.1},
        ("plus", ()): {"bad": -5.0, "good": -0.1},
        ("minus", ()): {"bad": -0.1, "good": -5.0},
        ("plus", ("bad",)): {"<eos>": -5.0},
        ("plus", ("good",)): {"<eos>": -0.1},
        ("minus", ("bad",)): {"<eos>": -0.1},
        ("minus", ("good",)): {"<eos>": -5.0},
    }
    oracle = ScriptedOracle(table)
    res = cbs.cbs_beam_decode(oracle, "q", beam_width=2, max_steps=4, lam=1.0)
    assert res["tokens"] == ["good", "<eos>"]
    assert res["text"] == "good"
    # contrastive reward for "good" = (-0.1 + -0.1) - (-5.0 + -5.0) = 9.8
    assert res["contrastive_reward"] == pytest.approx(9.8)
    # base logprob = lp(good) + lp(eos|good) = -0.5 + -0.1 = -0.6
    assert res["cbs_score"] == pytest.approx(-0.6 + 9.8)


def test_beam_decode_lambda_zero_reduces_to_greedy_base():
    table = {
        ("base", ()): {"bad": -0.1, "good": -0.5},
        ("base", ("bad",)): {"<eos>": -0.1},
        ("base", ("good",)): {"<eos>": -0.1},
        ("plus", ()): {"bad": -5.0, "good": -0.1},
        ("minus", ()): {"bad": -0.1, "good": -5.0},
    }
    res = cbs.cbs_beam_decode(ScriptedOracle(table), "q", lam=0.0)
    assert res["tokens"] == ["bad", "<eos>"]


def test_beam_decode_respects_max_steps():
    class LoopOracle:
        def next(self, question, prefix, context):
            return {"a": -0.1}  # never emits eos -> endless beam

    res = cbs.cbs_beam_decode(LoopOracle(), "q", max_steps=3)
    assert res["steps"] == 3 and res["tokens"] == ["a", "a", "a"]


# ---------------------------------------------------------------------------
# offline mining gate
# ---------------------------------------------------------------------------

def _pool(answers, correct_idx, gold="42"):
    """Candidates; the gold-answer ones carry the high contrastive score."""
    pool = []
    for a in answers:
        plus = -0.1 if a == gold else -4.0
        minus = -4.0 if a == gold else -0.1
        pool.append({"task_id": "t", "answer": a,
                     "seq_logp_base": -1.0,
                     "seq_logp_plus": plus, "seq_logp_minus": minus,
                     "trace": f"trace-{a}"})
    return pool


def test_mine_keeps_only_when_cbs_wins_where_maj_loses():
    # 15 wrong '7's, one '42' with the highest contrastive score -> CBS picks
    # the lone correct candidate; maj@16 votes '7'.
    pool = _pool(["7"] * 15 + ["42"], 15)
    r = cbs.mine_task({"task_id": "t", "gold": "42"}, pool, n=16)
    assert r["kept"] and r["outcome"] == "kept"
    assert r["cbs_answer"] == "42" and r["maj_answer"] == "7"
    assert r["maj_correct"] is False and r["cbs_correct"] is True
    assert r["trace"] == "trace-42"


def test_mine_drops_when_maj_already_solved():
    # majority already correct -> nothing to learn from this trace
    pool = _pool(["42"] * 10 + ["7"] * 6, 0)
    r = cbs.mine_task({"task_id": "t", "gold": "42"}, pool, n=16)
    assert not r["kept"] and r["outcome"] == "dropped_maj_already_solved"


def test_mine_drops_when_cbs_pick_is_wrong():
    # contrastive scores favor '7' here: pool built so wrong answers win
    pool = [{"task_id": "t", "answer": "7",
             "seq_logp_base": -0.1, "seq_logp_plus": -0.1,
             "seq_logp_minus": -4.0} for _ in range(15)]
    pool.append({"task_id": "t", "answer": "42",
                 "seq_logp_base": -0.1, "seq_logp_plus": -4.0,
                 "seq_logp_minus": -0.1})
    r = cbs.mine_task({"task_id": "t", "gold": "42"}, pool, n=16)
    assert not r["kept"] and r["outcome"] == "dropped_cbs_wrong"
    assert r["cbs_answer"] == "7"


def test_mine_budget_mismatch_drops():
    # candidates produced "for free" (cached: calls=0) mean maj spent fewer
    # calls than the CBS re-rank's per-candidate scoring -> not matched budget
    pool = _pool(["7"] * 15 + ["42"], 15)
    for c in pool:
        c["calls"] = 0
    r = cbs.mine_task({"task_id": "t", "gold": "42"}, pool, n=16)
    assert r["outcome"] == "dropped_budget" and not r["kept"]
    assert r["budget"] == {"maj_calls": 0, "cbs_calls": 16, "matched": False}
    # default calls=1 each: 16 scoring calls == 16 generation calls -> matched
    r2 = cbs.mine_task({"task_id": "t", "gold": "42"},
                       _pool(["7"] * 15 + ["42"], 15), n=16)
    assert r2["budget"] == {"maj_calls": 16, "cbs_calls": 16, "matched": True}


def test_mine_n_truncates_pool_to_budget():
    pool = _pool(["7"] * 15 + ["42"], 15)
    r = cbs.mine_task({"task_id": "t", "gold": "42"}, pool, n=8)
    assert r["pool"] == 8 and not r["kept"]  # '42' cut off -> all '7'


def test_mine_requires_gold_or_verify_fn():
    with pytest.raises(ValueError, match="no 'gold'"):
        cbs.mine_task({"task_id": "t"},
                      [{"answer": "x", "seq_logp_plus": 0.0,
                        "seq_logp_minus": 0.0}])
    r = cbs.mine_task({"task_id": "t"},
                      [{"answer": "x", "seq_logp_plus": 0.0,
                        "seq_logp_minus": 0.0}],
                      verify_fn=lambda t, a: True)
    assert r["cbs_correct"] is True


def test_mine_report_aggregates_outcomes():
    tasks = [{"task_id": "win", "gold": "42"},
             {"task_id": "tie", "gold": "42"},
             {"task_id": "miss", "gold": "42"}]
    pools = {
        "win": [{**c, "task_id": "win"} for c in _pool(["7"] * 15 + ["42"], 15)],
        "tie": [{**c, "task_id": "tie"} for c in _pool(["42"] * 10 + ["7"] * 6, 0)],
        "miss": [],
    }
    rep = cbs.mine(tasks, pools, n=16)
    assert rep["schema"] == "cbs-trace-mine/1"
    assert rep["kept"] == 1 and rep["kept_task_ids"] == ["win"]
    assert rep["outcomes"]["kept"] == 1
    assert rep["outcomes"]["dropped_maj_already_solved"] == 1
    assert rep["outcomes"]["dropped_no_candidates"] == 1


def _cand(ans, base=-1.0, plus=0.0, minus=0.0, **extra):
    d = {"answer": ans, "seq_logp_base": base, "seq_logp_plus": plus,
         "seq_logp_minus": minus}
    d.update(extra)
    return d


def test_nonfinite_seq_logp_refused_by_name():
    task = {"task_id": "t-inf", "gold": "42"}
    with pytest.raises(ValueError, match=r"t-inf.*non-finite seq_logp"):
        cbs.mine_task(task, [_cand("42", plus=float("inf"))], verify_fn=lambda t, a: True)


def test_nan_base_logp_refused():
    task = {"task_id": "t-nan", "gold": "42"}
    with pytest.raises(ValueError, match="non-finite seq_logp"):
        cbs.mine_task(task, [_cand("42"), _cand("41", base=float("nan"))],
                      verify_fn=lambda t, a: True)


def test_infinite_calls_overflow_refused_by_name():
    task = {"task_id": "t-calls", "gold": "42"}
    with pytest.raises(ValueError, match=r"t-calls.*calls"):
        cbs.mine_task(task, [_cand("42", calls=float("inf"))],
                      verify_fn=lambda t, a: True)


def test_negative_calls_refused():
    task = {"task_id": "t-neg", "gold": "42"}
    with pytest.raises(ValueError, match="calls"):
        cbs.mine_task(task, [_cand("42", calls=-2)],
                      verify_fn=lambda t, a: True)


def test_finite_pool_still_gates_normally():
    task = {"task_id": "t-ok", "gold": "42"}
    r = cbs.mine_task(task, [_cand("42", calls=8), _cand("41", calls=2),
                             _cand("42", calls=4)],
                      verify_fn=lambda t, a: a == "42")
    assert r["outcome"] == "dropped_maj_already_solved"
    assert r["budget"]["maj_calls"] == 14
    assert r["budget"]["matched"] is True
