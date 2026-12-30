"""Tests for scripts/soup_grid_eval.py — Gen-7 MoE multi-checkpoint soup grid evaluator.

Run: python3 -m pytest tests/test_soup_grid_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import soup_grid_eval as sge  # noqa: E402


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------

def _grid(tmp_path: Path, names=("ties", "dare_ties", "breadcrumbs", "slerp", "curvature_dwm")):
    """Fake adapter_soup_lab --build-grid-only output."""
    gdir = tmp_path / "grid"
    manifest = []
    for n in names:
        d = gdir / n
        d.mkdir(parents=True)
        (d / "adapter_config.json").write_text(json.dumps({"r": 64, "lora_alpha": 128}))
        manifest.append({"name": n, "method": n.upper(), "adapter_dir": str(d)})
    (gdir / "sweep_manifest.json").write_text(json.dumps(manifest))
    return gdir


def _leg_script(tmp_path: Path, metrics: dict, name: str = "leg.py", mode: str = "out"):
    """Tiny eval harness: writes metrics JSON to --out or prints it."""
    p = tmp_path / name
    body = json.dumps(metrics)
    if mode == "out":
        src = (
            "import json,sys\n"
            "out=sys.argv[sys.argv.index('--out')+1]\n"
            f"open(out,'w').write({body!r})\n"
        )
    elif mode == "stdout":
        src = f"import sys\nprint('log line')\nprint({body!r})\n"
    else:  # bad
        src = "import sys\nprint('not json')\nsys.exit(3)\n"
    p.write_text(src)
    return p


INCUMBENT = {"optbench_v4": 10, "python_bpb": 0.9, "coding_canary": 40}


def _metrics(**kw):
    m = dict(INCUMBENT)
    m.update(kw)
    return m


def _tts(total=1000, completion=800, gen_s=20.0):
    return {
        "tasks": 4, "solved": 3, "prompt_tokens": 200,
        "completion_tokens": completion, "reasoning_tokens": 0,
        "total_tokens": total, "total_wall_s": 30.0, "total_gen_s": gen_s,
        "effective_solve_tps": round(completion / gen_s, 2),
    }


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------

def test_discover_from_manifest(tmp_path):
    gdir = _grid(tmp_path)
    found = sge.discover_adapters(gdir)
    assert [a["name"] for a in found] == ["ties", "dare_ties", "breadcrumbs", "slerp", "curvature_dwm"]
    assert found[0]["method"] == "TIES"
    assert all(a["adapter_dir"].is_dir() for a in found)


def test_discover_glob_fallback(tmp_path):
    gdir = tmp_path / "grid"
    for n in ("soup_b", "soup_a"):
        (gdir / n).mkdir(parents=True)
    (gdir / "notes.txt").write_text("x")
    found = sge.discover_adapters(gdir)
    assert [a["name"] for a in found] == ["soup_a", "soup_b"]
    assert all(a["method"] == "adapter" for a in found)


def test_discover_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        sge.discover_adapters(tmp_path / "nope")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        sge.discover_adapters(empty)
    gdir = tmp_path / "bad"
    gdir.mkdir()
    (gdir / "sweep_manifest.json").write_text(
        json.dumps([{"name": "x", "method": "m", "adapter_dir": str(gdir / "missing")}]))
    with pytest.raises(FileNotFoundError):
        sge.discover_adapters(gdir)


# ---------------------------------------------------------------------------
# leg runner
# ---------------------------------------------------------------------------

def test_leg_receipt_and_stdout_modes(tmp_path):
    out_leg = _leg_script(tmp_path, {"optbench_v4": 7})
    r = sge.run_eval_leg(
        f"{sys.executable} {out_leg} --out {{out}}",
        {"out": str(tmp_path / "r.json"), "adapter_dir": "/a", "name": "n",
         "method": "m", "workdir": str(tmp_path)},
        timeout=30,
    )
    assert r["status"] == "measured" and r["metrics"]["optbench_v4"] == 7
    assert r["wall_s"] >= 0

    so_leg = _leg_script(tmp_path, {"coding_canary": 42}, name="so.py", mode="stdout")
    r2 = sge.run_eval_leg(
        f"{sys.executable} {so_leg}",
        {"adapter_dir": "/a", "name": "n", "method": "m", "workdir": str(tmp_path)},
        timeout=30,
    )
    assert r2["status"] == "measured" and r2["metrics"]["coding_canary"] == 42


def test_leg_stale_receipt_unlinked_and_bad_json_fails(tmp_path):
    out_path = tmp_path / "stale.json"
    out_path.write_text(json.dumps({"optbench_v4": 999}))
    bad_leg = _leg_script(tmp_path, {}, name="bad.py", mode="bad")
    r = sge.run_eval_leg(
        f"{sys.executable} {bad_leg} --out {{out}}",
        {"out": str(out_path), "adapter_dir": "/a", "name": "n",
         "method": "m", "workdir": str(tmp_path)},
        timeout=30,
    )
    assert r["status"] == "failed"  # stale receipt never re-attributed


def test_leg_timeout(tmp_path):
    slow = tmp_path / "slow.py"
    slow.write_text("import time; time.sleep(30)")
    r = sge.run_eval_leg(
        f"{sys.executable} {slow}",
        {"adapter_dir": "/a", "name": "n", "method": "m", "workdir": str(tmp_path)},
        timeout=0.5,
    )
    assert r["status"] == "failed" and r["reason"] == "timeout"


def test_first_metric_aliases_and_nesting():
    assert sge._first_metric({"gpu_wins": 5}, ("optbench_v4", "gpu_wins")) == 5
    assert sge._first_metric({"metrics": {"bpb": 0.7}}, ("python_bpb", "bpb")) == 0.7
    assert sge._first_metric({"optbench_v4": float("nan")}, ("optbench_v4",)) is None
    assert sge._first_metric({"optbench_v4": True}, ("optbench_v4",)) is None
    assert sge._first_metric({}, ("optbench_v4",)) is None


# ---------------------------------------------------------------------------
# gate (parity with adapter_soup_lab.evaluate_promotion_gate)
# ---------------------------------------------------------------------------

def test_gate_eligible_no_gain_regressed():
    g = sge.zero_regression_gate(_metrics(optbench_v4=11), INCUMBENT)
    assert g["eligible"] and g["beats_primary"] and g["primary_gain"] == 1.0

    g = sge.zero_regression_gate(_metrics(), INCUMBENT)
    assert not g["eligible"] and not g["beats_primary"]

    g = sge.zero_regression_gate(_metrics(optbench_v4=12, python_bpb=0.95), INCUMBENT)
    assert not g["eligible"] and g["beats_primary"]
    assert g["regressions"] == [{
        "metric": "python_bpb", "reference": "incumbent",
        "candidate": 0.95, "ref_value": 0.9, "direction": "lower",
    }]


def test_gate_sft_reference_and_fail_closed():
    sft = {"coding_canary": 45}
    g = sge.zero_regression_gate(
        _metrics(optbench_v4=12, coding_canary=44), INCUMBENT, sft_metrics=sft)
    assert not g["eligible"]
    assert g["regressions"][0]["reference"] == "sft"

    with pytest.raises(ValueError):
        sge.zero_regression_gate({"optbench_v4": 12}, INCUMBENT)  # missing guards
    with pytest.raises(ValueError):
        sge.zero_regression_gate(
            _metrics(optbench_v4=12, python_bpb=float("inf")), INCUMBENT)


def test_gate_parity_with_adapter_soup_lab(tmp_path):
    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import adapter_soup_lab as lab  # noqa: E402

    cand = _metrics(optbench_v4=12, python_bpb=0.88, coding_canary=41)
    mine = sge.zero_regression_gate(cand, INCUMBENT, sft_metrics={"coding_canary": 39})
    theirs = lab.evaluate_promotion_gate(
        cand, INCUMBENT, sft_metrics={"coding_canary": 39})
    assert mine["eligible"] == theirs["eligible"]
    assert mine["beats_primary"] == theirs["beats_primary"]
    assert mine["regressions"] == theirs["regressions"]

    huge = 10 ** 400
    with pytest.raises(ValueError, match="not a finite number"):
        sge.zero_regression_gate(
            _metrics(optbench_v4=huge, python_bpb=0.88, coding_canary=41),
            INCUMBENT)
    # the adapter_soup_lab twin refuses the same way since #365; the parity
    # holdout above pins sge alone


def test_first_metric_treats_an_out_of_range_whole_number_as_absent():
    huge = 10 ** 400
    assert sge._first_metric({"optbench_v4": huge, "primary": 12},
                             ["optbench_v4", "primary"]) == 12.0
    assert sge._first_metric({"optbench_v4": huge}, ["optbench_v4"]) is None


def test_tokens_summary_ignores_a_nonfinite_total():
    assert sge._tokens_summary({"total_tokens_to_solve": float("inf")}) is None
    assert sge._tokens_summary({"total_tokens_to_solve": 1234}) == \
        {"tasks": 1, "solved": 0, "total_tokens": 1234}
    huge = 10 ** 400
    assert sge._tokens_summary({"total_tokens_to_solve": huge}) == \
        {"tasks": 1, "solved": 0, "total_tokens": huge}


def test_gate_refuses_a_huge_int_metric_not_a_traceback():
    # A candidate receipt with a whole number past the float range must fail
    # the gate's named ValueError, not overflow float() with a traceback.
    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import adapter_soup_lab as lab  # noqa: E402

    huge = 10 ** 400
    with pytest.raises(ValueError, match="is not finite"):
        lab._finite_metric({"optbench_v4": huge}, "optbench_v4", "candidate")
    with pytest.raises(ValueError, match="is not finite"):
        lab.evaluate_promotion_gate(
            _metrics(optbench_v4=huge, python_bpb=0.88, coding_canary=41),
            INCUMBENT)
    with pytest.raises(ValueError, match="is not finite"):
        lab.evaluate_promotion_gate(
            _metrics(optbench_v4=12, python_bpb=0.88, coding_canary=41),
            {**INCUMBENT, "python_bpb": huge})


# ---------------------------------------------------------------------------
# evaluate_adapter + run_grid_eval + render + CLI
# ---------------------------------------------------------------------------

def _three_leg_cmds(tmp_path, metrics_by_leg):
    cmds = {}
    for flag, metrics in metrics_by_leg.items():
        leg = _leg_script(tmp_path, metrics, name=f"{flag}.py")
        cmds[flag] = f"{sys.executable} {leg} --out {{out}}"
    return cmds


def test_evaluate_adapter_merges_legs_and_times(tmp_path):
    (tmp_path / "ad").mkdir()
    cmds = _three_leg_cmds(tmp_path, {
        "optbench": {"optbench_v4": 12, "total_tokens_to_solve": _tts(1000, 800, 20.0)},
        "canary": {"canary_pass": 45, "total_tokens_to_solve": _tts(500, 400, 10.0)},
        "bpb": {"bpb": 0.87},
    })
    row = sge.evaluate_adapter("ties", "TIES", tmp_path / "ad", cmds, tmp_path / "w", 30)
    assert row["failed_legs"] == []
    m = row["metrics"]
    assert m["optbench_v4"] == 12
    assert m["coding_canary"] == 45
    assert m["python_bpb"] == pytest.approx(0.87)
    assert m["tok_per_s"] == pytest.approx(40.0)
    assert m["total_tokens_to_solve"]["total_tokens"] == 1500
    assert m["total_tokens_to_solve"]["tasks"] == 8
    assert m["wall_clock_s"] > 0
    assert all(leg["status"] == "measured" for leg in row["legs"].values())


def test_evaluate_adapter_failed_leg_marks_row(tmp_path):
    (tmp_path / "ad").mkdir()
    cmds = _three_leg_cmds(tmp_path, {
        "optbench": {"gpu_wins": 11},
        "canary": {"canary_pass": 41},
        "bpb": {"unrelated": 1},  # receipt lands but lacks the canonical metric
    })
    row = sge.evaluate_adapter("slerp", "SLERP", tmp_path / "ad", cmds, tmp_path / "w", 30)
    assert row["failed_legs"] == ["bpb"]
    assert row["legs"]["bpb"]["status"] == "failed"


def _end_to_end(tmp_path, cand_metrics):
    gdir = _grid(tmp_path, names=list(cand_metrics))
    cmds = {}
    for flag in ("optbench", "canary", "bpb"):
        leg = tmp_path / f"{flag}.py"
        # emit per-adapter metrics: read name from --name arg
        per = {n: cm[flag] for n, cm in cand_metrics.items()}
        leg.write_text(
            "import json,sys\n"
            "n=sys.argv[sys.argv.index('--name')+1]\n"
            "out=sys.argv[sys.argv.index('--out')+1]\n"
            f"data={per!r}\n"
            "open(out,'w').write(json.dumps(data[n]))\n"
        )
        cmds[flag] = f"{sys.executable} {leg} --name {{name}} --out {{out}}"
    return gdir, cmds


def test_run_grid_eval_promote_and_hold(tmp_path):
    cand = {
        "ties": {"optbench": {"optbench_v4": 13}, "canary": {"coding_canary": 42},
                 "bpb": {"python_bpb": 0.88}},
        "slerp": {"optbench": {"optbench_v4": 14}, "canary": {"coding_canary": 40},
                  "bpb": {"python_bpb": 0.9}},
        "dare": {"optbench": {"optbench_v4": 15}, "canary": {"coding_canary": 30},
                 "bpb": {"python_bpb": 0.9}},  # canary regresses -> ineligible
    }
    gdir, cmds = _end_to_end(tmp_path, cand)
    report = sge.run_grid_eval(
        sge.discover_adapters(gdir), cmds, INCUMBENT, workdir=tmp_path / "w", timeout=30)
    assert report["schema"] == "soup-grid-eval/1"
    assert report["decision"] == "PROMOTE" and report["winner"] == "slerp"
    rows = {r["name"]: r for r in report["candidates"]}
    assert rows["ties"]["gate"]["eligible"]
    assert rows["dare"]["gate"]["eligible"] is False
    assert any(r["metric"] == "coding_canary" for r in rows["dare"]["gate"]["regressions"])

    # nobody beats the incumbent -> HOLD
    flat = {n: {"optbench": {"optbench_v4": 9}, "canary": {"coding_canary": 40},
                "bpb": {"python_bpb": 0.9}} for n in ("ties", "slerp")}
    gdir2, cmds2 = _end_to_end(tmp_path / "case2", flat)
    report2 = sge.run_grid_eval(
        sge.discover_adapters(gdir2), cmds2, INCUMBENT, workdir=tmp_path / "w2", timeout=30)
    assert report2["decision"] == "HOLD" and report2["winner"] is None


def test_run_grid_eval_incomplete_adapter_fail_closed(tmp_path):
    cand = {
        "good": {"optbench": {"optbench_v4": 12}, "canary": {"coding_canary": 41},
                 "bpb": {"python_bpb": 0.89}},
        "broken": {"optbench": {"optbench_v4": 99}, "canary": {"coding_canary": 50},
                   "bpb": {"nope": 1}},
    }
    gdir, cmds = _end_to_end(tmp_path, cand)
    report = sge.run_grid_eval(
        sge.discover_adapters(gdir), cmds, INCUMBENT, workdir=tmp_path / "w", timeout=30)
    rows = {r["name"]: r for r in report["candidates"]}
    assert rows["broken"]["gate"]["verdict"] == "INCOMPLETE"
    assert not rows["broken"]["gate"]["eligible"]  # 99-win adapter can never promote on a failed leg
    assert report["winner"] == "good"


def test_render_grid_markdown(tmp_path):
    cand = {
        "ties": {"optbench": {"optbench_v4": 12, "total_tokens_to_solve": _tts()},
                 "canary": {"coding_canary": 41, "total_tokens_to_solve": _tts(500, 400, 10)},
                 "bpb": {"python_bpb": 0.89}},
    }
    gdir, cmds = _end_to_end(tmp_path, cand)
    report = sge.run_grid_eval(
        sge.discover_adapters(gdir), cmds, INCUMBENT, workdir=tmp_path / "w", timeout=30)
    md = sge.render_grid_markdown(report)
    assert md.startswith("# Gen-7 MoE Soup Grid Evaluation")
    assert "**PROMOTE**" in md and "`ties`" in md
    for col in ("optbench_v4", "python_bpb", "coding_canary",
                    "Tokens to Solve", "tok/solved", "Wall s", "tok/s",
                    "TCO x", "Verdict"):
        assert col in md
    assert "| (incumbent) | baseline |" in md
    assert "ELIGIBLE" in md and "BASELINE" in md
    assert "1,500 tok" in md  # merged token cell via format_tokens_to_solve


def test_render_unified_accounting_columns(tmp_path):
    """tok/solved + TCO x appear on every row and normalize to the incumbent."""
    tts = _tts(1500, 1200, 30.0)          # merged: 1500 tok / 3 solved = 500
    cand = {
        "ties": {"optbench": {"optbench_v4": 12, "total_tokens_to_solve": tts},
                 "canary": {"coding_canary": 41},
                 "bpb": {"python_bpb": 0.89}},
    }
    inc = _metrics(tok_per_s=20.0)
    gdir, cmds = _end_to_end(tmp_path, cand)
    report = sge.run_grid_eval(
        sge.discover_adapters(gdir), cmds, inc, workdir=tmp_path / "w", timeout=30)
    row = report["candidates"][0]
    # merged leg tts: completion 1200 / gen_s 30 -> 40 tok/s vs incumbent 20 -> 2x
    assert row["metrics"]["tco_multiplier"] == 2.0
    md = sge.render_grid_markdown(report)
    line = next(r for r in md.splitlines() if r.startswith("| ties "))
    cells = [c.strip() for c in line.split("|")]
    assert cells[7] == "500"               # tok/solved column
    assert cells[10] == "2"                # TCO x column
    base = next(r for r in md.splitlines() if r.startswith("| (incumbent) "))
    assert base.split("|")[-2].strip() == "BASELINE"  # sanity on the row itself
    bcells = [c.strip() for c in base.split("|")]
    assert bcells[10] == "1"               # incumbent normalizes to 1.0


def test_tco_multiplier_weights_machine_cost(tmp_path):
    """cost_per_h turns the column into a real throughput-per-dollar ratio."""
    cand = {"tok_per_s": 40.0, "cost_per_h": 4.0}
    inc = {"tok_per_s": 20.0, "cost_per_h": 1.0}
    assert sge.tco_multiplier(cand, inc) == 0.5    # 4x the box for 2x the speed
    assert sge.tco_multiplier({"tok_per_s": 10.0}, inc) == 0.5
    assert sge.tco_multiplier({"tok_per_s": 0}, inc) is None
    assert sge.tco_multiplier({"tok_per_s": 40}, {}) is None
    # float("inf") throughput is not a real receipt
    assert sge.tco_multiplier({"tok_per_s": float("inf")}, inc) is None


def test_tokens_per_solved_unifies_receipt_shapes(tmp_path):
    assert sge.tokens_per_solved(
        {"total_tokens_to_solve": {"tokens_per_solved_task": 500.0}}) == 500.0
    # fall back to total/solved when the merged block lacks the derived field
    assert sge.tokens_per_solved(
        {"total_tokens_to_solve": {"total_tokens": 1500, "solved": 3}}) == 500.0
    assert sge.tokens_per_solved({}) is None
    assert sge.tokens_per_solved(
        {"total_tokens_to_solve": {"total_tokens": 1500, "solved": 0}}) is None


def test_pos_finite_treats_a_whole_number_past_the_float_range_as_absent():
    huge = 10 ** 400
    assert sge._pos_finite(huge) is None
    assert sge.tco_multiplier({"tok_per_s": huge, "cost_per_h": 4.0},
                              {"tok_per_s": 90.0, "cost_per_h": 4.0}) is None
    assert sge._pos_finite(120.0) == 120.0


def test_main_end_to_end(tmp_path, capsys):
    cand = {
        "ties": {"optbench": {"optbench_v4": 12}, "canary": {"coding_canary": 41},
                 "bpb": {"python_bpb": 0.89}},
        "slerp": {"optbench": {"optbench_v4": 11}, "canary": {"coding_canary": 41},
                  "bpb": {"python_bpb": 0.89}},
    }
    gdir, cmds = _end_to_end(tmp_path, cand)
    inc = tmp_path / "inc.json"
    inc.write_text(json.dumps(INCUMBENT))
    out_json = tmp_path / "r.json"
    out_md = tmp_path / "lb.md"
    rc = sge.main([
        "--grid-dir", str(gdir), "--incumbent-metrics", str(inc),
        "--optbench-cmd", cmds["optbench"], "--canary-cmd", cmds["canary"],
        "--bpb-cmd", cmds["bpb"],
        "--out-json", str(out_json), "--out-md", str(out_md),
    ])
    assert rc == 0
    report = json.loads(out_json.read_text())
    assert report["decision"] == "PROMOTE" and report["winner"] == "ties"
    md = out_md.read_text()
    assert "ties" in md and "ELIGIBLE" in md
    assert "| Adapter | Method |" in md
    assert "# Gen-7 MoE Soup Grid Evaluation" in capsys.readouterr().out


def test_main_no_legs_errors_and_all_fail_returns_1(tmp_path):
    gdir = _grid(tmp_path, names=["ties"])
    inc = tmp_path / "inc.json"
    inc.write_text(json.dumps(INCUMBENT))
    with pytest.raises(SystemExit) as exc:
        sge.main(["--grid-dir", str(gdir), "--incumbent-metrics", str(inc)])
    assert exc.value.code == 2

    bad = _leg_script(tmp_path, {}, name="bad.py", mode="bad")
    rc = sge.main([
        "--grid-dir", str(gdir), "--incumbent-metrics", str(inc),
        "--optbench-cmd", f"{sys.executable} {bad} --out {{out}}",
    ])
    assert rc == 1


@pytest.mark.parametrize("text,match", [
    ("{oops", "invalid JSON"),
    (json.dumps({"adapters": []}), "expected a list of adapter entries"),
    (json.dumps(["ties"]), "entry 1 needs a non-empty string"),
    (json.dumps([{"name": "x", "method": "m"}]), "entry 1 needs a non-empty string"),
    (json.dumps([{"adapter_dir": 5}]), "entry 1 needs a non-empty string"),
    (json.dumps([{"adapter_dir": ""}]), "entry 1 needs a non-empty string"),
    (json.dumps([{"adapter_dir": "ties"}, "dare_ties"]), "entry 2 needs a non-empty string"),
])
def test_discover_names_a_malformed_manifest(tmp_path, text, match):
    gdir = tmp_path / "grid"
    (gdir / "ties").mkdir(parents=True)
    (gdir / "sweep_manifest.json").write_text(text)
    with pytest.raises(ValueError, match=match):
        sge.discover_adapters(gdir)
