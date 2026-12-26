"""An explicitly supplied baseline must not downgrade promotion to a floor check."""
import json
from pathlib import Path

import pytest

from scripts import gen8_promotion_gate as gate

CANARY = gate.LEG_CANARY


def _receipt(path: Path, payload) -> Path:
    if path.suffix == ".jsonl":
        path.write_text("".join(json.dumps(row) + "\n" for row in payload), encoding="utf-8")
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _aggregate(tmp_path, name, passed):
    path = _receipt(tmp_path / f"{name}.json", {"canary_pass": passed, "canary_n": 50})
    return path, gate.load_leg(CANARY, path)


def _rows(tmp_path, name, passed, *, prefix="case"):
    path = _receipt(tmp_path / f"{name}.jsonl",
                    [{"id": f"{prefix}-{i:02}", "pass": i < passed} for i in range(50)])
    return path, gate.load_leg(CANARY, path)


@pytest.mark.parametrize(("candidate_rows", "baseline_rows", "missing"), [
    (False, False, "candidate and baseline"),
    (False, True, "candidate"),
    (True, False, "baseline"),
])
def test_explicit_baseline_refuses_aggregate_only_evidence(tmp_path, candidate_rows, baseline_rows, missing):
    _, cand = (_rows if candidate_rows else _aggregate)(tmp_path, "cand", 40)
    _, base = (_rows if baseline_rows else _aggregate)(tmp_path, "base", 50)
    report = gate.build_gate({CANARY: cand}, {CANARY: base}, require=[CANARY])
    leg = report["legs"][CANARY]
    assert not report["promoted"] and not leg["ok"]
    assert leg["coverage_ok"] and leg["floor"]["ok"]
    assert leg["pairing_required"] and leg["paired"] is None
    assert leg["reasons"] == [f"paired: per-item outcomes unavailable for {missing}"]
    assert "unavailable" in gate.render_markdown(report)


def test_no_baseline_keeps_the_aggregate_floor_only_path(tmp_path):
    _, cand = _aggregate(tmp_path, "cand", 40)
    report = gate.build_gate({CANARY: cand}, require=[CANARY])
    leg = report["legs"][CANARY]
    assert report["promoted"] and leg["ok"]
    assert not leg["pairing_required"] and leg["paired"] is None
    assert "unavailable" not in gate.render_markdown(report)


def test_complete_paired_cases_keep_exact_mcnemar_and_reject_different_ids(tmp_path):
    _, winner = _rows(tmp_path, "winner", 50)
    _, loser = _rows(tmp_path, "loser", 40)
    decision = gate.decide_leg(CANARY, winner, loser)
    assert decision["ok"] and decision["pairing_required"]
    assert decision["paired"]["n_paired"] == 50
    assert decision["paired"]["b_cand_only"] == 10
    assert decision["paired"]["mcnemar_p"] == pytest.approx(2 / 2**10)
    decision = gate.decide_leg(CANARY, loser, winner)
    assert not decision["ok"] and decision["paired"]["c_base_only"] == 10
    _, other = _rows(tmp_path, "other", 40, prefix="different-case")
    decision = gate.decide_leg(CANARY, winner, other)
    assert not decision["ok"] and decision["paired"]["n_paired"] == 0


def test_apple_knowledge_only_rows_cannot_satisfy_full_pairing(tmp_path):
    apple = gate._appleh
    summary = {"schema": apple.SCHEMA_RUN, "tasks": {"n": 20, "passed": 18},
               "knowledge": {"n": 24, "passed": 24, "score": 1.0},
               "knowledge_items": [{"id": rid, "pass": True} for rid in apple.knowledge_ids()]}
    cand = gate.load_leg(gate.LEG_APPLE, _receipt(tmp_path / "apple-candidate.json", summary))
    base = gate.load_leg(gate.LEG_APPLE, _receipt(tmp_path / "apple-baseline.json", summary))
    result = gate.decide_leg(gate.LEG_APPLE, cand, base)
    assert not result["ok"] and result["pairing_required"]
    assert result["paired"]["n_paired"] == 24 and result["paired"]["expect_n"] == 44


def test_cli_exit_refuses_missing_pairs_even_when_candidate_floor_passes(tmp_path, capsys):
    candidate, _ = _aggregate(tmp_path, "cand", 40)
    baseline, _ = _aggregate(tmp_path, "base", 50)
    out_json, out_md = tmp_path / "decision.json", tmp_path / "decision.md"
    args = ["--candidate", f"{CANARY}={candidate}", "--baseline", f"{CANARY}={baseline}", "--require", CANARY,
            "--out-json", str(out_json), "--out-md", str(out_md)]
    assert gate.main(args) == 1
    assert not json.loads(capsys.readouterr().out)["promoted"]
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["receipts"]["baseline"][CANARY] == str(baseline)
    assert report["legs"][CANARY]["pairing_required"] and report["legs"][CANARY]["paired"] is None
    assert "Promoted: NO" in out_md.read_text(encoding="utf-8")
