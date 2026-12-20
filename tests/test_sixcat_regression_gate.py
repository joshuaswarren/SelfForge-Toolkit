"""Tests for scripts/sixcat_regression_gate.py — sixcat v0.9.0 regression gate (workbook #199).

Run: python3 -m pytest tests/test_sixcat_regression_gate.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import sixcat_regression_gate as g


def flat(passed=15, total=16, rtok=100.0, kld=0.01):
    return {"required_tool": {"passed": passed, "total": total}, "rtok_p50": rtok, "mean_kld": kld}


def test_accept_clean_candidate():
    assert g.check_candidate(flat(), flat(rtok=110.0)) == []


def test_reject_required_tool_below_14_of_16():
    v = g.check_candidate(flat(passed=13), flat())
    assert any("required-tool" in x and "13/16" in x for x in v)
    assert g.check_candidate(flat(passed=14), flat()) == []


def test_reject_rtok_p50_drop_over_half():
    assert g.check_candidate(flat(rtok=49.9), flat(rtok=100.0))
    assert g.check_candidate(flat(rtok=50.0), flat(rtok=100.0)) == []  # exactly 50% is not >50%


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
