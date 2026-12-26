"""Tests for scripts/gen8_promotion_gate.py - the four held-out legs, one decision.

Run: python3 -m pytest tests/test_gen8_promotion_gate.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gen8_promotion_gate as gate  # noqa: E402
import optbench_apple_heldout as apple  # noqa: E402
import optbench_v5h as v5h  # noqa: E402

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "gen8_promotion_gate.py"
V5H_IDS = [t.task_id for t in v5h.load_tasks_v5h()]
APPLE_IDS = [t.task_id for t in apple.load_tasks_apple()] + apple.knowledge_ids()


def _v5h_rows(passed: int = 42, ids=None) -> list[dict]:
    ids = ids or V5H_IDS
    return [{"task_id": tid, "solved": i < passed} for i, tid in enumerate(ids)]


def _canary(passed: int = 45) -> dict:
    return {"schema": "muse-glimmer-base-candidate-eval/1", "canary_pass": passed,
            "canary_n": 50, "canary_suite": "rsi3-print-50"}


def _general(passed: int = 5) -> dict:
    return {"results": [{"id": tid, "pass": i < passed}
                        for i, tid in enumerate(gate.GENERAL_IDS)]}


def _apple_summary(tasks: int = 18, knowledge: float = 0.9167, know_passed: int = 22) -> dict:
    return {"schema": apple.SCHEMA_RUN, "tasks": {"n": 20, "passed": tasks, "by_domain": {}},
            "knowledge": {"n": 24, "passed": know_passed, "score": knowledge}}


def _apple_rows(tasks: int = 18, knowledge: int = 22) -> list[dict]:
    return [{"task_id": tid, "solved": i < tasks if i < 20 else i - 20 < knowledge}
            for i, tid in enumerate(APPLE_IDS)]


def _write(path: Path, data) -> Path:
    if isinstance(data, list):
        path.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf-8")
    else:
        path.write_text(json.dumps(data), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# load_leg: every accepted receipt shape, fail-closed coverage
# ---------------------------------------------------------------------------

def test_load_leg_shapes(tmp_path):
    leg = gate.load_leg(gate.LEG_V5H, _write(tmp_path / "v5h.jsonl", _v5h_rows()))
    assert leg["coverage"]["ok"] and leg["coverage"]["answered"] == 42 and leg["aggregate"] is None
    assert sum(1 for _, ok in leg["items"] if ok) == 42

    leg = gate.load_leg(gate.LEG_CANARY, _write(tmp_path / "canary.json", _canary(45)))
    assert leg["aggregate"] == (45, 50) and leg["coverage"]["ok"]
    assert leg["meta"]["canary_suite"] == "rsi3-print-50"
    rows = [{"id": f"c{i}", "pass": i < 40} for i in range(50)]
    leg = gate.load_leg(gate.LEG_CANARY, _write(tmp_path / "canary.jsonl", rows))
    assert leg["aggregate"] is None and len(leg["items"]) == 50
    assert sum(1 for _, ok in leg["items"] if ok) == 40

    leg = gate.load_leg(gate.LEG_GENERAL, _write(tmp_path / "general.json", _general(4)))
    assert leg["coverage"]["ok"] and sum(1 for _, ok in leg["items"] if ok) == 4
    leg = gate.load_leg(gate.LEG_GENERAL, _write(tmp_path / "cell.json", {"value": 5, "of": 5}))
    assert leg["aggregate"] == (5, 5) and leg["coverage"]["ok"]
    leg = gate.load_leg(gate.LEG_GENERAL, _write(tmp_path / "cell4.json", {"value": 4, "of": 5}))
    assert leg["aggregate"] == (4, 5) and leg["coverage"]["ok"]      # 5 answered, 4 passed

    leg = gate.load_leg(gate.LEG_APPLE, _write(tmp_path / "apple.json", _apple_summary()))
    assert leg["aggregate"] == (40, 44) and leg["coverage"]["ok"]
    assert leg["meta"]["knowledge_score"] == 0.9167 and leg["meta"]["tasks_passed"] == 18
    leg = gate.load_leg(gate.LEG_APPLE, _write(tmp_path / "apple.jsonl", _apple_rows()))
    assert leg["aggregate"] is None and len(leg["items"]) == 44
    assert leg["meta"]["knowledge_score"] == pytest.approx(22 / 24)


def test_load_leg_fails_closed(tmp_path):
    leg = gate.load_leg(gate.LEG_V5H, _write(tmp_path / "v5h.jsonl", _v5h_rows(42, V5H_IDS[:41])))
    assert not leg["coverage"]["ok"] and leg["coverage"]["missing"] == [V5H_IDS[41]]
    leg = gate.load_leg(gate.LEG_V5H, _write(tmp_path / "v5h.jsonl", _v5h_rows(ids=V5H_IDS[:41] + ["v5-pub-001"])))
    assert not leg["coverage"]["ok"] and leg["coverage"]["unknown"] == ["v5-pub-001"]
    with pytest.raises(ValueError, match="no optbench_v5h rows"):
        gate.load_leg(gate.LEG_V5H, _write(tmp_path / "x.jsonl", [{"task_id": "v5-hld-001"}]))
    with pytest.raises(ValueError, match=r"canary_n=49 != 50"):
        gate.load_leg(gate.LEG_CANARY, _write(tmp_path / "c.json", {**_canary(), "canary_n": 49}))
    with pytest.raises(ValueError, match="expected 50 canary rows"):
        gate.load_leg(gate.LEG_CANARY, _write(tmp_path / "c.jsonl", [{"id": "c", "pass": True}]))
    leg = gate.load_leg(gate.LEG_GENERAL, _write(tmp_path / "g.json", {"value": 4, "of": 4}))
    assert not leg["coverage"]["ok"] and leg["coverage"]["missing"] == ["count"]
    with pytest.raises(ValueError, match="no general_5 rows"):
        gate.load_leg(gate.LEG_GENERAL, _write(tmp_path / "g.json", {"foo": 1}))
    leg = gate.load_leg(gate.LEG_APPLE, _write(tmp_path / "a.jsonl", _apple_rows()[:43]))
    assert not leg["coverage"]["ok"] and leg["coverage"]["missing"] == [APPLE_IDS[43]]
    leg = gate.load_leg(gate.LEG_APPLE, _write(tmp_path / "a.json", {**_apple_summary(), "tasks": {"n": 19, "passed": 18}}))
    assert not leg["coverage"]["ok"] and leg["coverage"]["missing"] == ["tasks"]
    with pytest.raises(ValueError, match="empty receipt"):
        gate.load_leg(gate.LEG_V5H, _write(tmp_path / "e.jsonl", []))
    (tmp_path / "bad.jsonl").write_text("{not json}\n")
    with pytest.raises(ValueError, match="invalid JSON"):
        gate.load_leg(gate.LEG_V5H, tmp_path / "bad.jsonl")
    with pytest.raises(ValueError, match="unknown leg"):
        gate.load_leg("optbench_v4", tmp_path / "x.json")


# ---------------------------------------------------------------------------
# decisions
# ---------------------------------------------------------------------------

def test_decide_leg_floors_coverage_knowledge_and_pairing(tmp_path):
    def loaded(leg, name, data):
        return gate.load_leg(leg, _write(tmp_path / name, data))

    canary = loaded(gate.LEG_CANARY, "c.json", _canary(39))
    d = gate.decide_leg(gate.LEG_CANARY, canary)
    assert not d["ok"] and d["reasons"] == ["floor: 39/50 < 40"]
    d = gate.decide_leg(gate.LEG_CANARY, canary, min_pass=39)
    assert d["ok"] and d["passed"] == 39 and d["of"] == 50 and d["pass_rate"] == pytest.approx(0.78)

    incomplete = loaded(gate.LEG_V5H, "v.jsonl", _v5h_rows(42, V5H_IDS[:41]))
    d = gate.decide_leg(gate.LEG_V5H, incomplete)
    assert not d["ok"] and d["reasons"][0].startswith("coverage: answered 41/42, missing ['v5-hld-042']")
    assert d["floor"] == {"min_pass": None, "ok": True}       # v5h has no floor of its own

    d = gate.decide_leg(gate.LEG_APPLE, loaded(gate.LEG_APPLE, "a.json", _apple_summary(knowledge=0.75)))
    assert not d["ok"] and d["reasons"] == ["knowledge: 0.750 < 0.8"]
    assert d["knowledge"] == {"score": 0.75, "min": 0.8, "ok": False}
    d = gate.decide_leg(gate.LEG_APPLE, loaded(gate.LEG_APPLE, "a15.json", _apple_summary(tasks=15)))
    assert d["reasons"] == ["floor: 15/20 < 16"] and (d["passed"], d["of"]) == (15, 20)
    d = gate.decide_leg(gate.LEG_APPLE, loaded(gate.LEG_APPLE, "a18.json", _apple_summary(tasks=18)),
                        min_knowledge=0.95)
    assert not d["ok"] and d["reasons"] == ["knowledge: 0.917 < 0.95"]

    # paired: candidate fails where the baseline passes -> a significant loss never promotes
    cand = loaded(gate.LEG_V5H, "cv.jsonl", _v5h_rows(30))
    base = loaded(gate.LEG_V5H, "bv.jsonl", _v5h_rows(42))
    d = gate.decide_leg(gate.LEG_V5H, cand, base)
    assert d["paired"]["c_base_only"] == 12 and d["paired"]["b_cand_only"] == 0
    assert d["paired"]["n_paired"] == 42 and d["paired"]["expect_n"] == 42
    assert not d["ok"] and any(r.startswith("paired: McNemar direction wrong") for r in d["reasons"])
    d = gate.decide_leg(gate.LEG_V5H, base, cand)
    assert d["paired"]["b_cand_only"] == 12 and d["ok"]
    # aggregate-only legs cannot be paired; an incomplete leg pairs with expect_n=0 (fails)
    d = gate.decide_leg(gate.LEG_CANARY, canary, canary)
    assert d["paired"] is None


def test_build_gate_requires_every_leg(tmp_path):
    def loaded(leg, name, data):
        return gate.load_leg(leg, _write(tmp_path / name, data))

    cand = {
        gate.LEG_V5H: loaded(gate.LEG_V5H, "v.jsonl", _v5h_rows()),
        gate.LEG_CANARY: loaded(gate.LEG_CANARY, "c.json", _canary()),
        gate.LEG_GENERAL: loaded(gate.LEG_GENERAL, "g.json", _general()),
        gate.LEG_APPLE: loaded(gate.LEG_APPLE, "a.json", _apple_summary()),
    }
    report = gate.build_gate(cand)
    assert report["schema"] == gate.SCHEMA and report["promoted"] is True and report["reasons"] == []
    assert list(report["legs"]) == list(gate.LEGS) and report["require"] == list(gate.LEGS)
    assert all(report["legs"][leg]["ok"] for leg in gate.LEGS)
    md = gate.render_markdown(report)
    assert md.isascii() and "**Promoted: YES**" in md
    assert md.count("| yes |") == 4 and "FAIL" not in md
    assert "| Coding Canary-50 | yes | 45 | 50 | ok | 40 | n/a | n/a | PASS |" in md
    assert "0.917 >= 0.8" in md

    partial = {k: v for k, v in cand.items() if k != gate.LEG_APPLE}
    report = gate.build_gate(partial)
    assert not report["promoted"] and report["reasons"] == ["optbench_apple_heldout: no candidate receipt"]
    assert report["legs"][gate.LEG_APPLE]["present"] is False
    assert "| OptBench-Apple held-out (20 + 24 knowledge) | no |" in gate.render_markdown(report)
    report = gate.build_gate(partial, require=[gate.LEG_V5H, gate.LEG_CANARY, gate.LEG_GENERAL])
    assert report["promoted"] is True

    weak = dict(cand)
    weak[gate.LEG_CANARY] = loaded(gate.LEG_CANARY, "c39.json", _canary(39))
    weak[gate.LEG_APPLE] = loaded(gate.LEG_APPLE, "a75.json", _apple_summary(knowledge=0.75))
    report = gate.build_gate(weak)
    assert not report["promoted"]
    assert "coding_canary_50: floor: 39/50 < 40" in report["reasons"]
    assert "optbench_apple_heldout: knowledge: 0.750 < 0.8" in report["reasons"]
    assert "**Promoted: NO**" in gate.render_markdown(report)
    report = gate.build_gate(weak, floors={gate.LEG_CANARY: 39}, min_knowledge=0.7)
    assert report["promoted"] is True

    base = {gate.LEG_V5H: loaded(gate.LEG_V5H, "bv.jsonl", _v5h_rows(42))}
    losing = dict(cand)
    losing[gate.LEG_V5H] = loaded(gate.LEG_V5H, "lv.jsonl", _v5h_rows(30))
    report = gate.build_gate(losing, base)
    assert not report["promoted"] and any("paired: McNemar direction wrong" in r for r in report["reasons"])
    md = gate.render_markdown(report)
    assert "b=0 c=12" in md and "(loss)" in md


def test_cli_exit_codes(tmp_path):
    def w(name, data):
        return str(_write(tmp_path / name, data))

    good = ["--candidate", f"optbench_v5h={w('v.jsonl', _v5h_rows())}",
            "--candidate", f"coding_canary_50={w('c.json', _canary())}",
            "--candidate", f"general_5={w('g.json', _general())}",
            "--candidate", f"optbench_apple_heldout={w('a.json', _apple_summary())}"]
    out_json, out_md = tmp_path / "gate.json", tmp_path / "gate.md"
    r = subprocess.run([sys.executable, str(SCRIPT), *good, "--out-json", str(out_json), "--out-md", str(out_md)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {"promoted": True, "legs": {leg: True for leg in gate.LEGS}}
    report = json.loads(out_json.read_text())
    assert report["promoted"] and report["receipts"]["candidate"]["optbench_apple_heldout"].endswith("a.json")
    assert out_md.read_text().startswith("# Gen-8 promotion gate")
    weak = [a.replace("c.json", "c39.json") if "coding_canary_50=" in a else a for a in good]
    _write(tmp_path / "c39.json", _canary(39))
    r = subprocess.run([sys.executable, str(SCRIPT), *weak], capture_output=True, text=True)
    assert r.returncode == 1 and "**Promoted: NO**" in r.stdout and "floor: 39/50 < 40" in r.stdout
    r = subprocess.run([sys.executable, str(SCRIPT), *good[:2]], capture_output=True, text=True)
    assert r.returncode == 1 and "general_5: no candidate receipt" in r.stdout
    r = subprocess.run([sys.executable, str(SCRIPT), "--candidate", f"optbench_v4={tmp_path / 'v.jsonl'}"],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "unknown leg" in r.stderr
    r = subprocess.run([sys.executable, str(SCRIPT), "--candidate", f"optbench_v5h={tmp_path / 'missing.jsonl'}"],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "gen8_promotion_gate:" in r.stderr
    r = subprocess.run([sys.executable, str(SCRIPT), "--candidate", "optbench_v5h"], capture_output=True, text=True)
    assert r.returncode == 2 and "LEG=PATH" in r.stderr
# ---------------------------------------------------------------------------
# override boundaries: a malformed override must refuse, never silently
# weaken the gate (empty require promoted with zero receipts; a negative
# floor never binds; a NaN alpha silently moves the McNemar decision).
# ---------------------------------------------------------------------------

def test_build_gate_refuses_an_empty_or_unknown_require():
    with pytest.raises(ValueError, match="require is empty"):
        gate.build_gate({}, require=[])
    with pytest.raises(ValueError, match="unknown legs in require"):
        gate.build_gate({}, require=["optbench_v5h", "nonsense"])


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.5, 1.5, float("nan"), float("inf"), True, "0.05"])
def test_alpha_must_be_a_fraction(alpha, tmp_path):
    with pytest.raises(ValueError, match="alpha must be a finite number in \\(0, 1\\)"):
        gate.build_gate({}, alpha=alpha)
    canary = gate.load_leg(gate.LEG_CANARY, _write(tmp_path / "c.json", _canary()))
    with pytest.raises(ValueError, match="alpha must be a finite number in \\(0, 1\\)"):
        gate.decide_leg(gate.LEG_CANARY, canary, alpha=alpha)


@pytest.mark.parametrize("floor", [-3, 40.5, True])
def test_floor_overrides_must_be_non_negative_integers(floor):
    with pytest.raises(ValueError, match="non-negative integer"):
        gate.build_gate({}, floors={gate.LEG_CANARY: floor})
    with pytest.raises(ValueError, match="unknown leg in floors"):
        gate.build_gate({}, floors={"optbench_v4": 10})


@pytest.mark.parametrize("value", [float("nan"), 1.5, -0.1, "0.8", True])
def test_min_knowledge_must_be_a_fraction(value):
    with pytest.raises(ValueError, match="min_knowledge must be None or a finite number in \\[0, 1\\]"):
        gate.build_gate({}, min_knowledge=value)


def test_cli_refuses_weakening_overrides(tmp_path):
    def w(name, data):
        return str(_write(tmp_path / name, data))

    good = ["--candidate", f"optbench_v5h={w('v.jsonl', _v5h_rows())}",
            "--candidate", f"coding_canary_50={w('c.json', _canary())}",
            "--candidate", f"general_5={w('g.json', _general())}",
            "--candidate", f"optbench_apple_heldout={w('a.json', _apple_summary())}"]
    for extra, message in [
            (["--require", ""], "--require names no legs"),
            (["--require", ","], "--require names no legs"),
            (["--require", "optbench_v5h,nonsense"], "unknown legs in --require"),
            (["--min-pass", "coding_canary_50=-3"], "non-negative integer"),
            (["--alpha", "nan"], "alpha must be a finite number"),
            (["--min-knowledge", "1.5"], "min_knowledge must be None or a finite number")]:
        r = subprocess.run([sys.executable, str(SCRIPT), *good, *extra],
                           capture_output=True, text=True)
        assert r.returncode == 2, (extra, r.stdout, r.stderr)
        assert message in r.stderr, (extra, r.stderr)
    # a legitimate subset override still promotes, and 0 floors stay expressible
    r = subprocess.run([sys.executable, str(SCRIPT), *good,
                        "--min-pass", "coding_canary_50=45", "--require", "coding_canary_50"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "**Promoted: YES**" in r.stdout and "(alpha 0.05; required legs: coding_canary_50)" in r.stdout
