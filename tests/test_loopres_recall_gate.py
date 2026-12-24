"""Tests for scripts/loopres_recall_gate.py (Multi-Needle NTK-4k gate)."""
import json
import random
import subprocess
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import pytest

torch = pytest.importorskip("torch")

import loopres_recall_gate as lrg

ROOT = Path(__file__).parent.parent


def test_fixture_four_keys_ntk4k():
    fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(1))
    assert fix.ctx_len == lrg.NTK_4K_CTX
    assert len(fix.needles) == 4
    assert len(set(n.position for n in fix.needles)) == 4


@pytest.mark.parametrize("ctx_len, seeds", [(512, (23, 33, 64, 135)), (4096, (28, 41, 371, 718))])
def test_every_value_follows_its_key(ctx_len, seeds):
    """These seeds first draw two keys side by side, where the second key
    would overwrite the first one's value."""
    for seed in seeds:
        fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(seed), ctx_len=ctx_len)
        for n in fix.needles:
            assert fix.tokens[n.position:n.position + 2] == [n.key_id, n.value_id], (seed, n.label)


def test_default_prompt_is_unchanged():
    """Receipts are compared by this hash, so old ones must stay comparable."""
    fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(10815))
    assert lrg.fixture_content_hash(fix, seed=10815) == (
        "169babd96b6aabfdd42af2f64b9ca8c4362e1c30034ef8add91bfc79525e6e60")


def test_shuffled_values_move_only_the_values():
    """The default prompt can be answered as key + 10 without reading it."""
    guessed = []
    for seed in range(24):
        plain, shuffled = (lrg.build_multi_needle_ntk4k_fixture(
            rng=random.Random(seed), ctx_len=512, shuffle_values=on) for on in (False, True))
        guess = {n.label: n.key_id + 10 for n in plain.needles}
        assert lrg.score_needle_hits(plain, guess)["hits"] == 4
        guessed.append(lrg.score_needle_hits(shuffled, guess)["hits"])
        spots = {n.position + 1 for n in plain.needles}
        assert [n.position for n in shuffled.needles] == [n.position for n in plain.needles]
        assert sorted(n.value_id for n in shuffled.needles) == [220, 221, 222, 223]
        assert all(shuffled.tokens[n.position + 1] == n.value_id for n in shuffled.needles)
        assert all(a == b for i, (a, b) in enumerate(zip(plain.tokens, shuffled.tokens))
                   if i not in spots)
    assert guessed == [0] * 24  # one value left in place is a hit for a model that reads nothing


def test_a_redrawn_prompt_is_stable():
    """Seed 23 draws adjacent keys first, so this pins the second draw."""
    fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(23), ctx_len=512)
    assert [n.position for n in fix.needles] == [73, 87, 135, 279]


def test_two_needles_back_to_back_are_kept():
    """Key, value, key, value is a valid prompt. Drawing it again would change
    the hash of prompts that old receipts name."""
    fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(22), ctx_len=512)
    assert [n.position for n in fix.needles] == [125, 151, 153, 307]
    for n in fix.needles:
        assert fix.tokens[n.position:n.position + 2] == [n.key_id, n.value_id]


@pytest.mark.parametrize("ids", [
    {"vocab_hi": 211}, {"vocab_hi": 211, "key_base": 220, "value_base": 210},
    {"value_base": 213}, {"key_base": 223}, {"value_base": 210},
])
def test_overlapping_token_ids_are_refused(ids):
    with pytest.raises(ValueError, match="must not overlap"):
        lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(1), **ids)


@pytest.mark.parametrize(("keys", "values"), [(210, 214), (214, 210), (220, 210)])
def test_token_ranges_that_only_touch_are_allowed(keys, values):
    fix = lrg.build_multi_needle_ntk4k_fixture(
        rng=random.Random(1), vocab_hi=210, key_base=keys, value_base=values)
    for n in fix.needles:
        assert fix.tokens.count(n.key_id) == 2 and fix.tokens.count(n.value_id) == 1


def test_zero_recall_against_zero_recall_is_not_a_pass(tmp_path):
    fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(1))
    none = lrg.score_needle_hits(fix, {}, seed=1)
    one = lrg.score_needle_hits(fix, {"k0": fix.needles[0].value_id}, seed=1)
    assert not lrg.recall_regression_gate(none, none)["ok"]
    assert lrg.recall_regression_gate(one, one)["ok"]
    assert lrg.recall_regression_gate(none, none, min_keys=0)["ok"]
    path = tmp_path / "none.json"
    path.write_text(json.dumps(none))
    check = ["check", "--baseline", str(path), "--candidate", str(path)]
    assert lrg.main(check) == lrg.REFUSE
    assert lrg.main([*check, "--min-keys", "0"]) == 0


def test_perfect_lookup_scores_four_of_four():
    fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(2))
    scores = lrg.eval_fixture_with_lookup(
        fix, lrg.perfect_table_from_fixture(fix), seed=2)
    assert scores["hits"] == 4
    assert scores["hit_rate"] == 1.0


def test_regression_gate_passes_when_equal():
    fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(9))
    base = lrg.eval_fixture_with_lookup(
        fix, lrg.perfect_table_from_fixture(fix), seed=9)
    rec = lrg.recall_regression_gate(base, dict(base))
    assert rec["ok"] is True




def test_regression_gate_passes_identical_partial_hits():
    fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(12))
    lookup = lrg.perfect_table_from_fixture(fix)
    labels = [n.label for n in fix.needles]
    lookup[labels[-1]] = (lookup[labels[-1]] + 1) % 300
    base = lrg.eval_fixture_with_lookup(fix, lookup, seed=12)
    assert base["hits"] == 3
    rec = lrg.recall_regression_gate(base, dict(base))
    assert rec["ok"] is True
    assert rec["regressions"] == []

def test_regression_gate_fails_on_key_regression():
    fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(10))
    base = lrg.eval_fixture_with_lookup(
        fix, lrg.perfect_table_from_fixture(fix), seed=10)
    cand = dict(base)
    cand["hits"] = 4
    cand["hit_rate"] = 1.0
    cand["per_key"] = {**{f"k{i}": True for i in range(3)}, "k3": False}
    rec = lrg.recall_regression_gate(base, cand)
    assert rec["ok"] is False
    assert rec["candidate_hits"] == 3
    assert rec["regressions"]


def test_regression_gate_ignores_stale_hits_fields():
    fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(13))
    base = lrg.eval_fixture_with_lookup(
        fix, lrg.perfect_table_from_fixture(fix), seed=13)
    cand = dict(base)
    cand["hits"] = 0
    cand["hit_rate"] = 0.0
    rec = lrg.recall_regression_gate(base, cand)
    assert rec["ok"] is True
    assert rec["candidate_hits"] == rec["baseline_hits"] == 4


def test_regression_gate_rejects_per_key_set_mismatch():
    fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(14))
    base = lrg.eval_fixture_with_lookup(
        fix, lrg.perfect_table_from_fixture(fix), seed=14)
    cand = dict(base)
    cand["per_key"] = {k: v for k, v in base["per_key"].items() if k != "k3"}
    rec = lrg.recall_regression_gate(base, cand)
    assert rec["ok"] is False
    assert rec["key_sets_match"] is False
    assert rec["regressions"][0]["reason"] == "key_set_mismatch"


@pytest.mark.parametrize("value", ["false", "true", float("nan"), -1, 2, None])
@pytest.mark.parametrize("side", ["baseline", "candidate"])
def test_regression_gate_refuses_a_hit_that_is_not_true_or_false(side, value):
    """A receipt that says "false" in quotes used to count as a recalled key."""
    fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(15), ctx_len=512)
    good = lrg.eval_fixture_with_lookup(fix, lrg.perfect_table_from_fixture(fix), seed=15)
    bad = {**good, "per_key": {**good["per_key"], "k2": value}}
    pair = {"baseline": good, "candidate": good, side: bad}
    rec = lrg.recall_regression_gate(**pair)
    assert rec["ok"] is False and rec[f"{side}_hits"] == 3
    assert {"key": "k2", "reason": "not_true_or_false", "receipt": side} in rec["regressions"]


def test_regression_gate_accepts_zero_and_one():
    fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(16), ctx_len=512)
    good = lrg.eval_fixture_with_lookup(fix, lrg.perfect_table_from_fixture(fix), seed=16)
    ones = {**good, "per_key": dict.fromkeys(good["per_key"], 1)}
    assert lrg.recall_regression_gate(good, ones)["ok"] is True
    zero = {**ones, "per_key": {**ones["per_key"], "k0": 0}}
    assert lrg.recall_regression_gate(good, zero)["regressions"] == [{"key": "k0", "reason": "regressed"}]


def test_cli_demo_json():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "loopres_recall_gate.py"), "demo"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["perfect"]["hits"] == 4

def test_regression_gate_rejects_mismatched_fixtures():
    bfix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(1))
    cfix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(2))
    baseline = lrg.eval_fixture_with_lookup(
        bfix, lrg.perfect_table_from_fixture(bfix), seed=1)
    candidate = lrg.eval_fixture_with_lookup(
        cfix, lrg.perfect_table_from_fixture(cfix), seed=2)
    rec = lrg.recall_regression_gate(baseline, candidate)
    assert rec["ok"] is False
    assert rec["fixture_match"] is False
    assert rec["fixture_mismatch"] is not None


def test_score_payload_includes_fixture_identity():
    fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(3))
    s = lrg.eval_fixture_with_lookup(
        fix, lrg.perfect_table_from_fixture(fix), seed=3)
    assert s["schema"] == lrg.SCHEMA
    assert s["ctx_len"] == lrg.NTK_4K_CTX
    assert s["seed"] == 3
    assert isinstance(s["fixture_hash"], str) and len(s["fixture_hash"]) == 64



def test_probe_lt2_model_passes_seed_for_fixture_identity():
    fix = lrg.build_multi_needle_ntk4k_fixture(rng=random.Random(11))

    class Tiny(torch.nn.Module):
        def forward(self, toks):
            b, seq = toks.shape
            return torch.zeros(b, seq, 300)

    scores = lrg.probe_lt2_model(Tiny(), fix, seed=11)
    assert scores["seed"] == 11
    assert scores["fixture_hash"] == lrg.fixture_content_hash(fix, seed=11)
