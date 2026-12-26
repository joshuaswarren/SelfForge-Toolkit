"""Tests for scripts/sixcat_regression_gate.py — sixcat v0.9.0 regression gate (workbook #199).

Run: python3 -m pytest tests/test_sixcat_regression_gate.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import sixcat_regression_gate as g


def flat(passed=15, total=16, rtok=100.0, kld=0.01):
    return {
        "required_tool": {"passed": passed, "total": total},
        "rtok_p50": rtok,
        "mean_kld": kld,
    }


def test_accept_clean_candidate():
    assert g.check_candidate(flat(), flat(rtok=110.0)) == []


def test_reject_required_tool_below_14_of_16():
    v = g.check_candidate(flat(passed=13), flat())
    assert any("required-tool" in x and "13/16" in x for x in v)
    assert g.check_candidate(flat(passed=14), flat()) == []


def test_reject_rtok_p50_drop_over_half():
    assert g.check_candidate(flat(rtok=49.9), flat(rtok=100.0))
    assert (
        g.check_candidate(flat(rtok=50.0), flat(rtok=100.0)) == []
    )  # exactly 50% is not >50%


def test_reject_mean_kld_over_005():
    assert g.check_candidate(flat(kld=0.051), flat())
    assert g.check_candidate(flat(kld=0.05), flat()) == []


def test_missing_metrics_are_violations():
    v = g.check_candidate({}, flat())
    assert len(v) == 3  # required-tool, rtok_p50, mean_kld all missing


def test_sixcat_run_shape_rows_and_category_stats():
    cand = {
        "categories": {"tools": {"rows": [{"ok": True}] * 14 + [{"ok": False}] * 2}},
        "category_stats": {"tools": {"rtok_p50": 61.0}},
        "mean_kld": 0.02,
    }
    assert g.check_candidate(cand, flat(rtok=100.0)) == []
    cand["categories"]["tools"]["rows"][0]["ok"] = False  # 13/16 -> reject
    assert any("required-tool" in x for x in g.check_candidate(cand, flat()))


def test_rtok_p50_falls_back_across_category_stats():
    cand = flat()
    del cand["rtok_p50"]
    cand["category_stats"] = {"code": {"rtok_p50": 90.0}}
    assert g.check_candidate(cand, flat(rtok=100.0)) == []


def test_cli_exit_codes(tmp_path, capsys):
    cand = tmp_path / "cand.json"
    base = tmp_path / "base.json"
    cand.write_text(json.dumps(flat()))
    base.write_text(json.dumps(flat(rtok=110.0)))
    assert g.main(["--candidate", str(cand), "--base", str(base)]) == 0
    cand.write_text(json.dumps(flat(kld=0.2)))
    assert g.main(["--candidate", str(cand), "--base", str(base)]) == 1
    capsys.readouterr()
    assert g.main(["--candidate", str(cand), "--base", str(base), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "reject" and out["violations"]


# ---- workbook #201: anti-confound checks (McNemar, rtok parity, loop_failures) ----


def run(rows_by_cat, stats_by_cat=None, **extra):
    """Nested sixcat run shape that passes the pre-#201 gates by default."""
    out = {
        "categories": {c: {"rows": r} for c, r in rows_by_cat.items()},
        "mean_kld": 0.01,
        "rtok_p50": 100.0,
        "required_tool": {"passed": 15, "total": 16},
    }
    if stats_by_cat:
        out["category_stats"] = stats_by_cat
    out.update(extra)
    return out


def item(i, ok, rtok=None, loop=False, cat="tools"):
    return {"id": f"{cat}-{i}", "cat": cat, "ok": ok, "rtok": rtok, "loop": loop}


def test_mcnemar_exact_values():
    # b=5, c=15: 2 * sum_{i<=5} C(20,i) / 2^20 = 43400/1048576
    assert abs(g.mcnemar_exact_two_sided(5, 15) - 43400 / 1048576) < 1e-12
    assert g.mcnemar_exact_two_sided(0, 0) == 1.0
    assert g.mcnemar_exact_two_sided(3, 0) == 0.25  # 2 * (1/2)^3
    assert g.mcnemar_exact_two_sided(0, 3) == 0.25  # symmetric
    assert g.mcnemar_exact_two_sided(8, 0) == 2 / 256  # significant
    assert g.mcnemar_exact_two_sided(2, 2) == 1.0


def test_mcnemar_flags_only_positive_nonsignificant_delta():
    wins_noise = run({"tools": [item(i, True) for i in range(9)]})
    base_one_miss = run(
        {"tools": [item(i, i != 0) for i in range(9)]}
    )  # cand 9/9 vs base 8/9
    v = g.check_candidate(wins_noise, base_one_miss)
    assert any("not significant" in x for x in v), v
    assert any("McNemar" in x for x in v), v

    # b=9, c=0 over 18 pairs: p = 2/512 < 0.05 -> significant, no flag
    strong = run({"tools": [item(i, True) for i in range(18)]})
    base_half = run({"tools": [item(i, i % 2 == 1) for i in range(18)]})
    assert g.check_candidate(strong, base_half) == []

    # Candidate LOSES the paired delta: never an overclaim flag
    loser = run({"tools": [item(i, i != 0) for i in range(9)]})
    v = g.check_candidate(loser, run({"tools": [item(i, True) for i in range(9)]}))
    assert not any("not significant" in x for x in v), v


def test_mcnemar_needs_paired_ids():
    # Flat shapes carry no rows -> paired check skips silently
    assert g.check_candidate(flat(), flat()) == []


def test_rtok_sum_ratio_warning():
    cand = run({"tools": []}, {"tools": {"rtok_sum": 300, "rtok_p50": 90.0}})
    base = run({"tools": []}, {"tools": {"rtok_sum": 100, "rtok_p50": 100.0}})
    assert g.check_candidate(cand, base) == []  # warning, not a violation
    w = g.warn_candidate(cand, base)
    assert any("rtok_sum" in x and "3.00x" in x for x in w), w

    at_ratio = run({"tools": []}, {"tools": {"rtok_sum": 200, "rtok_p50": 90.0}})
    assert all(
        "rtok_sum" not in x for x in g.warn_candidate(at_ratio, base)
    )  # 2.0x is not > 2.0x

    # rows fallback when stats lack rtok_sum
    cand_rows = run(
        {"tools": [item(i, True, rtok=60) for i in range(5)]}
    )  # rtok_sum 300 from rows
    w = g.warn_candidate(cand_rows, base)
    assert any("rtok_sum" in x for x in w), w


def test_zero_rtok_baseline_warning():
    cand = run({"tools": []}, {"tools": {"rtok_p50": 90.0}})
    dirty_base = run({"tools": [item(0, True, rtok=0), item(1, True, rtok=150)]})
    w = g.warn_candidate(cand, dirty_base)
    assert any("rtok == 0" in x for x in w), w
    # rtok=None (unreported) must not count as zero
    clean_base = run({"tools": [item(0, True, rtok=None), item(1, True, rtok=150)]})
    w2 = g.warn_candidate(cand, clean_base)
    assert all("rtok == 0" not in x for x in w2), w2


def test_loop_failures_delta_hard_fails():
    cand = run({"tools": []}, {"tools": {"loop_failures": 3, "rtok_p50": 90.0}})
    base = run({"tools": []}, {"tools": {"loop_failures": 1, "rtok_p50": 100.0}})
    v = g.check_candidate(cand, base)
    assert any("loop_failures" in x for x in v), v
    assert g.check_candidate(base, base) == []  # equal is fine

    # Row fallback: no stats entry, so loop_failures comes from rows
    # (loop=True on a failed row counts; passed rows never do).
    cand_rows = run(
        {
            "tools": [
                item(0, False, loop=True),
                item(1, False, loop=True),
                item(2, True, loop=True),
            ]
        },
        {},
    )
    base_rows = run({"tools": [item(0, False, loop=True)]}, {})
    assert any("loop_failures" in x for x in g.check_candidate(cand_rows, base_rows))


def test_loop_failures_missing_is_warning_only():
    w = g.warn_candidate(flat(), flat())
    assert any("loop_failures" in x and "skipped" in x for x in w), w
    assert g.check_candidate(flat(), flat()) == []


def test_warnings_never_flip_exit(tmp_path, capsys):
    cand = tmp_path / "cand.json"
    base = tmp_path / "base.json"
    cand.write_text(
        json.dumps(run({"tools": []}, {"tools": {"rtok_sum": 300, "rtok_p50": 90.0}}))
    )
    base.write_text(
        json.dumps(run({"tools": []}, {"tools": {"rtok_sum": 100, "rtok_p50": 100.0}}))
    )
    assert g.main(["--candidate", str(cand), "--base", str(base)]) == 0
    assert "WARN" in capsys.readouterr().out
    capsys.readouterr()
    assert g.main(["--candidate", str(cand), "--base", str(base), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "accept" and out["warnings"]


def test_non_finite_metrics_are_missing_data_not_a_pass():
    # json.load accepts NaN/Infinity literals: a non-finite rtok_p50 or
    # mean_kld used to compare False against every threshold and the gate
    # printed ACCEPT; a non-finite required_tool.passed crashed int(nan)
    for bad in (float("nan"), float("inf"), float("-inf")):
        v = g.check_candidate(flat(rtok=bad), flat(rtok=100.0))
        assert any("rtok_p50" in x for x in v), bad
        v = g.check_candidate(flat(kld=bad), flat())
        assert any("mean_kld" in x for x in v), bad
        v = g.check_candidate(flat(passed=bad), flat())
        assert any("required-tool" in x for x in v), bad
    # and on the base side a non-finite rtok_p50 cannot anchor the drop check
    v = g.check_candidate(flat(), flat(rtok=float("nan")))
    assert any("rtok_p50" in x for x in v)


def test_a_whole_number_past_the_float_range_is_missing_data():
    v = g.check_candidate(flat(rtok=10 ** 400), flat(rtok=100.0))
    assert any("rtok_p50" in x for x in v)
