"""Tests for scripts/campaign_state.py (Joshua #15831 — campaign controller).

Run: python3 -m pytest tests/test_campaign_state.py
Network-free: everything is a JSONL under tmp_path; the Remnic hook writes
to the campaign's own memory.jsonl.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import campaign_state as cs


def new(root, name="gen9-fp8", gpu="m4-max"):
    return cs.new_campaign(root, name, gpu)


# ---- campaigns ----------------------------------------------------------------


def test_new_campaign_is_idempotent_on_gpu_and_name(tmp_path):
    first = new(tmp_path)
    second = new(tmp_path)
    assert first["id"] == second["id"]
    assert first["resumed"] is False and second["resumed"] is True
    again = cs.new_campaign(tmp_path, "gen9-fp8", gpu="m3-ultra")
    assert again["id"] != first["id"]


def test_require_campaign_fails_closed(tmp_path):
    with pytest.raises(KeyError):
        cs.require_campaign(tmp_path, "nope-0000")


# ---- dead-end corpus ------------------------------------------------------------


def test_deadend_survives_rephrasing_and_scopes(tmp_path):
    c = new(tmp_path)["id"]
    cs.add_deadend(tmp_path, c, "Transpose KV before quant", "bench: -4% tok/s")
    hits = cs.check_deadend(tmp_path, "  transpose   kv BEFORE quant")
    assert [h["campaign"] for h in hits] == [c]
    other = cs.new_campaign(tmp_path, "other", "m4-max")["id"]
    assert cs.check_deadend(tmp_path, "transpose kv before quant", cid=other) == []


def test_deadend_add_is_idempotent(tmp_path):
    c = new(tmp_path)["id"]
    first = cs.add_deadend(tmp_path, c, "x", "reason")
    second = cs.add_deadend(tmp_path, c, "X", "reason")
    assert first["id"] == second["id"] and second["duplicate"] is True
    assert len(cs._jsonl_rows(cs.deadends_path(tmp_path))) == 1


def test_deadend_is_recorded_once_per_campaign(tmp_path):
    first = new(tmp_path)["id"]
    second = cs.new_campaign(tmp_path, "other", "m4-max")["id"]
    for cid in (first, second):
        assert "duplicate" not in cs.add_deadend(tmp_path, cid, "x", "reason")


def test_deadend_check_cli_exit_codes(tmp_path):
    c = new(tmp_path)["id"]
    assert cs.main(["--root", str(tmp_path), "deadend", "add", "--campaign", c,
                    "--hypothesis", "swap GQA order", "--falsified-by", "b"]) == 0
    assert cs.main(["--root", str(tmp_path), "deadend", "check",
                    "--hypothesis", "swap gqa order"]) == 1
    assert cs.main(["--root", str(tmp_path), "deadend", "check",
                    "--hypothesis", "fresh idea"]) == 0


# ---- counters -------------------------------------------------------------------


def test_counters_validate_and_trend(tmp_path):
    c = new(tmp_path)["id"]
    cs.add_counters(tmp_path, c, {"tok_s": 400.0, "gpu_w": 38.0}, phase="p1")
    cs.add_counters(tmp_path, c, {"tok_s": 412.5, "gpu_w": 41.0}, phase="p2")
    trend = cs.counter_trend(tmp_path, c)
    assert trend["tok_s"] == {"n": 2, "first": 400.0, "last": 412.5,
                            "min": 400.0, "max": 412.5}
    assert cs.counter_trend(tmp_path, c, "gpu_w")["gpu_w"]["n"] == 2
    with pytest.raises(ValueError):
        cs.add_counters(tmp_path, c, {})
    with pytest.raises(ValueError):
        cs.add_counters(tmp_path, c, {"tok_s": "fast"})
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            cs.add_counters(tmp_path, c, {"tok_s": bad})
    # an int too big for a double (10**400) overflows math.isfinite's
    # conversion; it must be refused like any other non-finite value
    with pytest.raises(ValueError):
        cs.add_counters(tmp_path, c, {"tok_s": 10**400})


def test_counter_trend_skips_nonfinite_legacy_values(tmp_path):
    c = new(tmp_path)["id"]
    cs.add_counters(tmp_path, c, {"tok_s": 400.0})
    # a row written before the finite guard (or edited by hand) can carry
    # NaN/Infinity, which json.loads accepts; the trend must not fold it in
    with cs.counters_path(tmp_path, c).open("a", encoding="utf-8") as fh:
        fh.write('{"counters": {"tok_s": NaN, "gpu_w": Infinity}}\n')
    trend = cs.counter_trend(tmp_path, c)
    assert trend["tok_s"] == {"n": 1, "first": 400.0, "last": 400.0,
                            "min": 400.0, "max": 400.0}
    assert "gpu_w" not in trend


def test_counter_trend_skips_huge_int_legacy_values(tmp_path):
    c = new(tmp_path)["id"]
    cs.add_counters(tmp_path, c, {"tok_s": 400.0})
    # a legacy or hand-edited row can carry an integer too big for a
    # double; isfinite would raise OverflowError, so the trend skips it
    with cs.counters_path(tmp_path, c).open("a", encoding="utf-8") as fh:
        fh.write('{"counters": {"tok_s": ' + str(10**400) + ', "gpu_w": 9}}\n')
    trend = cs.counter_trend(tmp_path, c)
    assert trend["tok_s"] == {"n": 1, "first": 400.0, "last": 400.0,
                            "min": 400.0, "max": 400.0}
    assert trend["gpu_w"] == {"n": 1, "first": 9, "last": 9,
                             "min": 9, "max": 9}


# ---- ancestry DAG -----------------------------------------------------------------


def test_promote_requires_known_parents_and_unique_names(tmp_path):
    c = new(tmp_path)["id"]
    cs.promote(tmp_path, c, "qmm_v1", ["base"])
    with pytest.raises(ValueError, match="unknown parents"):
        cs.promote(tmp_path, c, "qmm_v3", ["qmm_v2"])
    with pytest.raises(ValueError, match="already promoted"):
        cs.promote(tmp_path, c, "qmm_v1", ["base"])


def test_ancestry_walks_parents_oldest_first(tmp_path):
    c = new(tmp_path)["id"]
    cs.promote(tmp_path, c, "v1", ["base"])
    cs.promote(tmp_path, c, "v2", ["v1"])
    cs.promote(tmp_path, c, "v3", ["v2", "v1"])
    got = cs.ancestry(tmp_path, c, "v3")
    assert got["ancestors"] == ["base", "v1", "v2", "v3"]
    assert got["depth"] == 2
    with pytest.raises(KeyError):
        cs.ancestry(tmp_path, c, "never")


def test_ancestry_depth_is_parent_order_invariant(tmp_path):
    """Batch-61 regression: a diamond DAG's depth must not depend on the
    order parents are listed in."""
    c_a, c_b = new(tmp_path, name="gen9-a")["id"], new(tmp_path / "b", name="gen9-b")["id"]
    for root, cid, v3_parents in (
            (tmp_path, c_a, ["v2", "v1"]),
            (tmp_path / "b", c_b, ["v1", "v2"])):
        cs.promote(root, cid, "v1", ["base"])
        cs.promote(root, cid, "v2", ["v1"])
        cs.promote(root, cid, "v3", v3_parents)
    a = cs.ancestry(tmp_path, c_a, "v3")
    b = cs.ancestry(tmp_path / "b", c_b, "v3")
    assert a["depth"] == b["depth"] == 2
    assert a["ancestors"] == b["ancestors"] == ["base", "v1", "v2", "v3"]


# ---- Winner's-Curse gate -----------------------------------------------------------


def rows(pass_map):
    return [{"eval_id": k, "pass": v} for k, v in pass_map.items()]


def winning_rows():
    # candidate fixes 9 rows the baseline fails; baseline wins none back
    base = rows({f"e{i}": False for i in range(9)})
    cand = rows({f"e{i}": True for i in range(9)})
    return cand, base


def test_gate_promotes_a_real_winner(tmp_path):
    cand, base = winning_rows()
    verdict = cs.gate_verdict("k3", 0.90, 0.90, trials=1,
                            cand_rows=cand, base_rows=base,
                            aa_ratios=[1.01, 0.99, 1.0])
    assert verdict["promoted"] is True and verdict["reasons"] == []


def test_gate_rejects_confirm_drop(tmp_path):
    cand, base = winning_rows()
    verdict = cs.gate_verdict("k3", 0.95, 0.80, trials=1,
                            cand_rows=cand, base_rows=base)
    assert verdict["promoted"] is False
    assert any("confirm" in r for r in verdict["reasons"])


def test_gate_rejects_insignificant_mcnemar(tmp_path):
    base = rows({"e1": False, "e2": True})
    cand = rows({"e1": True, "e2": False})
    verdict = cs.gate_verdict("k3", 0.9, 0.9, trials=3,
                            cand_rows=cand, base_rows=base)
    assert verdict["promoted"] is False
    assert any("mcnemar" in r for r in verdict["reasons"])


def test_gate_rejects_significant_regression(tmp_path):
    """Batch-61 regression: a statistically significant McNemar p with
    b <= c is a *regression*, never a promote."""
    base = rows({f"e{i}": True for i in range(9)})
    cand = rows({f"e{i}": False for i in range(9)})
    verdict = cs.gate_verdict("regressed_k", 0.0, 0.0, trials=1,
                            cand_rows=cand, base_rows=base)
    assert verdict["promoted"] is False
    assert verdict["mcnemar_ok"] is False
    assert any("direction" in r for r in verdict["reasons"])


def test_gate_rejects_effect_under_aa_floor(tmp_path):
    cand, base = winning_rows()
    verdict = cs.gate_verdict("k3", 0.9, 0.9, trials=1,
                            cand_rows=cand, base_rows=base,
                            aa_ratios=[1.5, 0.5])  # huge identical-seed noise
    assert verdict["promoted"] is False
    assert any("noise floor" in r for r in verdict["reasons"])


def test_gate_fails_closed_on_missing_inputs(tmp_path):
    verdict = cs.gate_verdict("k3", None, 0.9, trials=1,
                              cand_rows=None, base_rows=None)
    assert verdict["promoted"] is False
    assert any("dev-score" in r for r in verdict["reasons"])
    assert any("results" in r for r in verdict["reasons"])


def test_gate_verdict_is_appended_once(tmp_path):
    c = new(tmp_path)["id"]
    cand, base = winning_rows()
    verdict = cs.gate_verdict("k3", 0.9, 0.9, trials=1,
                              cand_rows=cand, base_rows=base)
    cs.record_gate(tmp_path, c, verdict)
    rows = cs._jsonl_rows(cs.gates_path(tmp_path, c))
    assert len(rows) == 1 and rows[0]["promoted"] is True


# ---- memory hook + resume ---------------------------------------------------------


def test_events_emit_remnic_shaped_records(tmp_path):
    c = new(tmp_path)["id"]
    cs.add_deadend(tmp_path, c, "idea", "why")
    cs.add_counters(tmp_path, c, {"tok_s": 1.0})
    cs.promote(tmp_path, c, "k1", ["base"], score=1.0)
    records = cs._jsonl_rows(tmp_path / "memory.jsonl")
    assert [r["event"] for r in records] == ["dead_end", "counters", "promotion"]
    assert all(r["kind"] == "campaign_event" and r["subject"] == c
               and r["source"] == "selfforge.campaign" and r["id"] for r in records)


def test_memory_flag_redirects_the_store(tmp_path):
    c = new(tmp_path)["id"]
    shared = tmp_path / "shared-memory.jsonl"
    cs.add_deadend(tmp_path, c, "idea", "why", memory=shared)
    assert cs._jsonl_rows(shared) and not (tmp_path / "memory.jsonl").exists()


def test_resume_briefing_covers_all_surfaces(tmp_path):
    c = new(tmp_path)["id"]
    cs.add_deadend(tmp_path, c, "idea", "why")
    cs.add_counters(tmp_path, c, {"tok_s": 400.0})
    cs.promote(tmp_path, c, "k1", ["base"])
    cs.promote(tmp_path, c, "k2", ["k1"])
    brief = cs.resume(tmp_path, c)
    assert brief["campaign"]["gpu"] == "m4-max"
    assert brief["deadends"]["n"] == 1
    assert brief["counters"]["tok_s"]["last"] == 400.0
    assert brief["kernels"]["heads"] == ["k2"]
    assert brief["gates"]["n"] == 0 and brief["gates"]["last"] is None
    assert brief["memory_records"] == 4  # deadend + counters + two promotions


def test_resume_reads_the_explicit_memory_store(tmp_path):
    """Batch-61 regression: --memory events must surface in resume's count."""
    c = new(tmp_path)["id"]
    shared = tmp_path / "shared-memory.jsonl"
    cs.add_deadend(tmp_path, c, "idea", "why", memory=shared)
    assert cs.resume(tmp_path, c, memory=shared)["memory_records"] == 1
    assert cs.resume(tmp_path, c)["memory_records"] == 0  # default store untouched


def test_cli_resume_honors_memory_flag(tmp_path, capsys):
    shared = tmp_path / "shared.jsonl"
    base = ["--root", str(tmp_path), "--memory", str(shared)]
    assert cs.main(base + ["new", "--gpu", "m4-max", "--name", "gen9"]) == 0
    cid = json.loads(capsys.readouterr().out)["id"]
    assert cs.main(base + ["deadend", "add", "--campaign", cid,
                           "--hypothesis", "fp8 wins", "--falsified-by", "bpb"]) == 0
    capsys.readouterr()
    assert cs.main(base + ["resume", "--campaign", cid]) == 0
    brief = json.loads(capsys.readouterr().out)
    assert brief["memory_records"] == 1  # the deadend record in the shared store
    assert cs._jsonl_rows(shared) and not (tmp_path / "memory.jsonl").exists()


def test_cli_end_to_end(tmp_path, capsys):
    base = ["--root", str(tmp_path)]
    assert cs.main(base + ["new", "--gpu", "m4-max", "--name", "gen9"]) == 0
    cid = json.loads(capsys.readouterr().out)["id"]
    cand, basew = winning_rows()
    cf, bf = tmp_path / "c.jsonl", tmp_path / "b.jsonl"
    cf.write_text("\n".join(json.dumps(r) for r in cand))
    bf.write_text("\n".join(json.dumps(r) for r in basew))
    code = cs.main(base + ["gate", "--campaign", cid, "--candidate", "k3",
                           "--dev-score", "0.9", "--confirm-score", "0.9",
                           "--trials", "1",
                           "--cand-results", str(cf), "--baseline-results", str(bf)])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["promoted"] is True
    assert cs.main(base + ["gate", "--campaign", cid, "--candidate", "k4",
                           "--dev-score", "0.9", "--confirm-score", "0.1",
                           "--trials", "1",
                           "--cand-results", str(cf), "--baseline-results", str(bf)]) == 1
