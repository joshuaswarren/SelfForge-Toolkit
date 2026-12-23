"""Tests for scripts/path_credit.py: path credit over attempt DAGs.

The forward/backward recurrences are checked against brute-force path
enumeration — the oracle shares no code with the implementation.
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import path_credit as pc  # noqa: E402


def row(nid, group="g", parents=(), outcome=None, score=None):
    r = {"id": nid, "group": group, "parents": list(parents)}
    if outcome is not None:
        r["outcome"] = outcome
    if score is not None:
        r["score"] = score
    return r


def brute_force(nodes):
    """Credit by enumerating every root-to-ok path: the independent oracle."""
    children = {nid: [] for nid in nodes}
    for nid, node in nodes.items():
        for parent in node["parents"]:
            children[parent].append(nid)
    roots = [nid for nid, node in nodes.items() if not node["parents"]]
    paths = []

    def walk(path):
        cur = path[-1]
        if nodes[cur].get("outcome") == "ok":
            paths.append(list(path))
            return
        for child in children[cur]:
            walk(path + [child])

    for root in roots:
        walk([root])
    credit = {nid: 0.0 for nid in nodes}
    for path in paths:
        weight = math.exp(sum(nodes[nid].get("score", 0.0) for nid in path))
        for nid in path:
            credit[nid] += weight
    return credit, paths


def test_single_retry_chain():
    rows = [row("a", outcome="timeout"), row("b", parents=["a"], outcome="ok")]
    tables = pc.compile_path_credit(rows)
    t = tables["g"]
    assert t.weights == {"b": 1.0}
    assert t.negatives == ("a",)


def test_branching_weights_split():
    # root fans out to a success and a judged failure: the unjudged root and
    # the success split the trainable weight; the failure is a negative.
    rows = [row("r"), row("l", parents=["r"], outcome="ok"),
            row("x", parents=["r"], outcome="assert")]
    t = pc.compile_path_credit(rows)["g"]
    assert t.credit == {"r": 1.0, "l": 1.0, "x": 0.0}  # one winning path, through r and l
    assert t.weights == {"r": pytest.approx(0.5), "l": pytest.approx(0.5)}
    assert t.negatives == ("x",)


def test_failure_on_a_winning_path_is_still_a_negative():
    # the timeout attempt sits on the only winning path, but its completion
    # was bad: it must not receive SFT weight, and the retry must not be diluted.
    rows = [row("a", outcome="timeout"), row("b", parents=["a"], outcome="ok")]
    t = pc.compile_path_credit(rows)["g"]
    assert t.credit == {"a": pytest.approx(1.0), "b": pytest.approx(1.0)}  # the path runs through both
    assert t.weights == {"b": 1.0}


def test_matches_bruteforce_random_dags():
    rng = random.Random(20261223)
    for trial in range(40):
        n = rng.randint(2, 9)
        nodes = {}
        for i in range(n):
            older = [j for j in range(i) if nodes[f"n{j}"]["outcome"] != "ok"]
            parents = rng.sample([f"n{j}" for j in older], rng.randint(0, min(2, len(older)))) if older else []
            outcome = "ok" if rng.random() < 0.35 else (rng.choice(["timeout", "assert"]) if rng.random() < 0.5 else None)
            nodes[f"n{i}"] = {"parents": parents, "outcome": outcome,
                              "score": round(rng.uniform(-1.5, 1.5), 3) if rng.random() < 0.3 else 0.0}
        rows = [row(nid, parents=spec["parents"], outcome=spec["outcome"], score=spec["score"])
                for nid, spec in nodes.items()]
        if not any(spec["outcome"] == "ok" for spec in nodes.values()):
            rows.append(row("good", parents=["n0"], outcome="ok"))
            nodes["good"] = {"parents": ["n0"], "outcome": "ok", "score": 0.0}
        try:
            expected, _paths = brute_force(nodes)
        except RecursionError:
            continue
        if not any(expected[nid] > 0 for nid in nodes):
            continue  # no root reaches a success: the module refuses this one
        t = pc.compile_path_credit(rows)["g"]
        for nid in nodes:
            assert t.credit[nid] == pytest.approx(expected[nid], rel=1e-9, abs=1e-12), (trial, nid)


def test_every_path_counted_once_with_shared_prefix():
    # diamond: two paths root -> mid -> ok, plus the direct root -> ok.
    rows = [row("r"), row("m", parents=["r"]), row("d", parents=["r"], outcome="ok"),
            row("e", parents=["m"], outcome="ok")]
    t = pc.compile_path_credit(rows)["g"]
    expected, _ = brute_force({n: {"parents": r.get("parents", []), "outcome": r.get("outcome")}
                               for n, r in (("r", rows[0]), ("m", rows[1]), ("d", rows[2]), ("e", rows[3]))})
    for nid in ("r", "m", "d", "e"):
        assert t.credit[nid] == pytest.approx(expected[nid])


def test_node_scores_weight_paths():
    # one path of weight 3, one of weight 1: the root carries both (4), each
    # success its own. Weights are credit-proportional over the trainable set.
    rows = [row("r"), row("a", parents=["r"], outcome="ok", score=math.log(3.0)),
            row("b", parents=["r"], outcome="ok")]
    t = pc.compile_path_credit(rows)["g"]
    assert t.credit["a"] == pytest.approx(3.0) and t.credit["b"] == pytest.approx(1.0)
    assert t.credit["r"] == pytest.approx(4.0)
    assert t.weights["a"] == pytest.approx(3 / 8)
    assert t.weights["b"] == pytest.approx(1 / 8)
    assert t.weights["r"] == pytest.approx(0.5)


def test_diamond_path_weight_is_two():
    rows = [row("r"), row("m", parents=["r"]), row("a", parents=["m"], outcome="ok"),
            row("b", parents=["m"], outcome="ok")]
    t = pc.compile_path_credit(rows)["g"]
    assert t.path_weight() == pytest.approx(2.0)
    assert t.credit["r"] == pytest.approx(2.0)


def test_deep_chain_stays_exact_in_log_space():
    # exp(flow + to_success) would underflow long before this depth; the
    # normalized weights must still come out sane.
    rows = [row(f"n{i}", parents=[f"n{i - 1}"] if i else [], score=-10.0,
                outcome="ok" if i == 1100 else None) for i in range(1101)]
    t = pc.compile_path_credit(rows)["g"]
    assert sum(t.weights.values()) == pytest.approx(1.0, abs=1e-9)
    # one winning path: every node on it carries the path's full weight, so
    # the 1101 credits are equal — and none of them underflowed to zero.
    assert t.weights["n0"] == pytest.approx(1.0 / 1101, rel=1e-9)
    assert min(t.weights.values()) > 1.0 / 1101 - 1e-12


def test_group_without_ok_refused():
    with pytest.raises(pc.Refused, match="no attempt has outcome"):
        pc.compile_path_credit([row("a", outcome="timeout")])


def test_cycle_refused():
    rows = [row("a", parents=["b"]), row("b", parents=["a"]), row("c", parents=["a"], outcome="ok")]
    with pytest.raises(pc.Refused, match="cycle"):
        pc.compile_path_credit(rows)


def test_unknown_and_cross_group_parents_refused():
    with pytest.raises(pc.Refused, match="unknown parent"):
        pc.compile_path_credit([row("a", parents=["zz"]), row("b", outcome="ok")])
    rows = [row("a", group="g1"), row("a_ok", group="g1", outcome="ok"),
            row("b", group="g2", parents=["a"], outcome="ok")]
    with pytest.raises(pc.Refused, match="crosses groups"):
        pc.compile_path_credit(rows)


def test_duplicate_id_and_self_parent_refused():
    with pytest.raises(pc.Refused, match="appears twice"):
        pc.compile_path_credit([row("a", outcome="ok"), row("a")])
    with pytest.raises(pc.Refused, match="its own parent"):
        pc.compile_path_credit([row("a", parents=["a"], outcome="ok")])


def test_unknown_field_and_bad_score_refused():
    with pytest.raises(pc.Refused, match="unknown fields"):
        pc.compile_path_credit([{"id": "a", "group": "g", "reward": 1.0, "outcome": "ok"}])
    with pytest.raises(pc.Refused, match="finite"):
        pc.compile_path_credit([row("a", score=float("nan"), outcome="ok")])
    with pytest.raises(pc.Refused, match="non-empty string"):
        pc.compile_path_credit([row("", outcome="ok")])


def test_digest_is_order_independent():
    rows = [row("a", outcome="timeout"), row("b", parents=["a"], outcome="ok"),
            row("c", parents=["a"], score=0.5)]
    shuffled = [rows[2], rows[0], rows[1]]
    assert pc.compile_path_credit(rows)["g"].digest == pc.compile_path_credit(shuffled)["g"].digest
    changed = [row("a", outcome="assert"), row("b", parents=["a"], outcome="ok"),
               row("c", parents=["a"], score=0.5)]
    assert pc.compile_path_credit(rows)["g"].digest != pc.compile_path_credit(changed)["g"].digest


def test_negatives_are_failures_and_dead_branches():
    rows = [row("r"), row("bad", parents=["r"], outcome="oom"),
            row("dead", parents=["r"]),  # abandoned: nothing ok beneath it
            row("ok1", parents=["r"], outcome="ok")]
    t = pc.compile_path_credit(rows)["g"]
    assert t.negatives == ("bad", "dead")
    assert set(t.weights) == {"r", "ok1"}


def test_listwise_coefficients_match_cross_entropy():
    torch = pytest.importorskip("torch")
    rows = [row("r"), row("a", parents=["r"], outcome="ok"),
            row("b", parents=["r"], outcome="ok"), row("x", parents=["r"], outcome="assert")]
    t = pc.compile_path_credit(rows)["g"]
    assert sum(t.weights.values()) == pytest.approx(1.0)
    scores = {"r": 0.3, "a": 0.9, "b": -0.2, "x": 1.4}
    tau, contrast = 7.0, 1.3
    coefficients = pc.listwise_coefficients(scores, t, tau, contrast)
    z = {nid: torch.tensor(v, dtype=torch.float64, requires_grad=True)
         for nid, v in scores.items()}
    logits = tau * torch.stack([z["r"], z["a"], z["b"], z["x"]])
    targets = torch.tensor([t.weights.get(nid, 0.0) for nid in ("r", "a", "b", "x")])
    reference = -contrast * (targets * torch.log_softmax(logits.double(), dim=-1)).sum()
    reference.backward()
    ids = ("r", "a", "b", "x")
    for nid in ids:
        expected = coefficients.get(nid, 0.0)
        assert expected == pytest.approx(z[nid].grad.item(), abs=1e-9), nid
    assert sum(coefficients.values()) == pytest.approx(0.0, abs=1e-9)  # targets and softmax both sum to 1


def test_listwise_coefficients_skip_unscored_and_validate_tau():
    rows = [row("a", outcome="ok"), row("b", outcome="assert")]
    t = pc.compile_path_credit(rows)["g"]
    # only `a` scored: it is the whole softmax, so target - soft is exactly 0
    assert pc.listwise_coefficients({"a": 0.5}, t, 10.0) == {}
    scored = {"a": 0.5, "b": 0.2}
    coefficients = pc.listwise_coefficients(scored, t, 10.0)
    import math as _m
    p_a = _m.exp(10 * 0.5) / (_m.exp(10 * 0.5) + _m.exp(10 * 0.2))
    assert coefficients["a"] == pytest.approx(10 * (p_a - 1.0))
    assert coefficients["b"] == pytest.approx(10 * (1 - p_a))
    with pytest.raises(pc.Refused, match="tau"):
        pc.listwise_coefficients({"a": 0.5}, t, 0.0)
    with pytest.raises(pc.Refused, match="finite"):
        pc.listwise_coefficients({"a": float("inf")}, t, 10.0)


def test_attempt_after_a_success_refused():
    # the loop_graph rule: a success terminates its chain, so an attempt that
    # builds on one is a recording bug, not a deeper path.
    rows = [row("a", outcome="ok"), row("b", parents=["a"], outcome="ok")]
    with pytest.raises(pc.Refused, match="builds on success"):
        pc.compile_path_credit(rows)


def test_groups_compile_independently():
    rows = [row("a", group="g1", outcome="ok"), row("b", group="g2", outcome="ok")]
    tables = pc.compile_path_credit(rows)
    assert set(tables) == {"g1", "g2"}
    assert all(t.weights[next(iter(t.weights))] == 1.0 for t in tables.values())


def test_topological_order_is_deterministic():
    rows = [row(f"n{i}", parents=[f"n{i - 1}"] if i else [], outcome="ok" if i == 5 else None)
            for i in range(6)]
    order = pc.compile_path_credit(rows)["g"].order
    assert order == tuple(f"n{i}" for i in range(6))
    assert order.index("n0") < order.index("n1")  # parents always before children
