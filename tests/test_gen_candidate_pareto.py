"""Tests for scripts/gen_candidate_pareto.py (#15594)."""

from __future__ import annotations

import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import gen_candidate_pareto as gp  # noqa: E402


def _tts(tasks=100, solved=80, total_tokens=40000, wall_s=800.0):
    return {
        "tasks": tasks,
        "solved": solved,
        "prompt_tokens": total_tokens // 2,
        "completion_tokens": total_tokens // 2,
        "total_tokens": total_tokens,
        "tokens_per_solved_task": round(total_tokens / solved, 1),
        "total_wall_s": wall_s,
        "total_gen_s": wall_s * 0.8,
        "median_tokens_solved": 400.0,
        "effective_solve_tps": 55.0,
        "estimated_tasks": 0,
    }


def _flat_receipt(name="cand", tts=None, extra_metrics=None):
    metrics = {
        "total_tokens_to_solve": {"status": "measured", "value": 1, **(tts or _tts())}
    }
    if extra_metrics:
        metrics.update(extra_metrics)
    return {"model": name, "metrics": metrics}


def _write(tmp_path: Path, name: str, doc: dict) -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return p


def test_normalize_flat_metrics_candidate():
    cands = gp.load_candidates([f"g6=gen6={_write_cand_tmp(_flat_receipt())}"])
    assert len(cands) == 1
    c = cands[0]
    assert c["status"] == "ok"
    assert c["tasks"] == 100 and c["solved"] == 80
    assert c["solve_rate"] == 0.8
    assert c["tokens_per_solved"] == 500.0
    assert c["wall_s_per_solved"] == 10.0
    assert c["total_tokens"] == 40000
    assert c["total_wall_s"] == 800.0


def _write_cand_tmp(doc):
    import tempfile

    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(doc, f)
    f.close()
    return f.name


def test_optbench_summary_shape(tmp_path):
    doc = {
        "model": "sf-35b",
        "eval_schema": "optbench-v5/1",
        "total_tokens_to_solve": _tts(
            tasks=180, solved=150, total_tokens=90000, wall_s=3000.0
        ),
        "solved": 150,
    }
    p = _write(tmp_path, "ob.json", doc)
    cands = gp.load_candidates([f"moe=gen7_moe={p}"])
    assert len(cands) == 1
    c = cands[0]
    assert c["status"] == "ok"
    assert c["tokens_per_solved"] == 600.0
    assert c["wall_s_per_solved"] == 20.0


def test_head_to_head_report_yields_two_sides(tmp_path):
    doc = {
        "schema": "selfforge-gen7-head-to-head/1",
        "models": {
            "dense": {"label": "SelfForge-30B-Dense", "model": "dense-x"},
            "moe": {"label": "SelfForge-35B Gen-7 (MoE)", "model": "moe-x"},
        },
        "metrics": {
            "total_tokens_to_solve": {
                "label": "T",
                "direction": "lower",
                "dense": {"status": "measured", "value": 40000, **_tts(wall_s=700.0)},
                "moe": {
                    "status": "measured",
                    "value": 50000,
                    **_tts(solved=85, wall_s=900.0),
                },
            },
            "optbench_v4": {
                "label": "OB4",
                "direction": "higher",
                "dense": {"status": "measured", "value": 47, "of": 60},
                "moe": {"status": "measured", "value": 46, "of": 60},
            },
        },
    }
    p = _write(tmp_path, "h2h.json", doc)
    cands = gp.load_candidates([f"gen7-{{side}}=gen7={p}"])
    names = {c["name"] for c in cands}
    assert names == {"gen7-dense", "gen7-moe"}
    by = {c["name"]: c for c in cands}
    assert by["gen7-dense"]["label"] == "SelfForge-30B-Dense"
    assert by["gen7-dense"]["quality"]["optbench_v4"]["value"] == 47
    assert by["gen7-moe"]["solve_rate"] == 0.85


def test_grid_eval_rows_become_candidates(tmp_path):
    doc = {
        "schema": "selfforge-soup-grid-eval/1",
        "decision": "HOLD",
        "candidates": [
            {
                "name": "uniform-80-20",
                "method": "linear",
                "metrics": {
                    "total_tokens_to_solve": _tts(solved=82),
                    "optbench_v4": {"status": "measured", "value": 46, "of": 60},
                },
            },
            {
                "name": "ties-d35",
                "method": "ties",
                "metrics": {"total_tokens_to_solve": _tts(solved=84)},
            },
        ],
    }
    p = _write(tmp_path, "grid.json", doc)
    cands = gp.load_candidates([f"soupgrid-{{name}}=soup={p}"])
    names = {c["name"] for c in cands}
    assert any("uniform-80-20" in n for n in names)
    assert any("ties-d35" in n for n in names)


def test_pareto_dominance_and_frontier():
    mk = lambda name, fam, rate, tok, wall: {  # noqa: E731
        "name": name,
        "family": fam,
        "status": "ok",
        "solve_rate": rate,
        "tokens_per_solved": tok,
        "wall_s_per_solved": wall,
        "total_tokens": 1,
        "total_wall_s": 1,
    }
    a = mk("a", "gen6", 0.80, 500.0, 10.0)  # dominated by b
    b = mk("b", "gen7_moe", 0.85, 480.0, 9.0)  # frontier
    c = mk("c", "gen7_dense", 0.82, 490.0, 11.0)  # dominated by b (worse on all 3 axes)
    d = mk("d", "soup", 0.90, 600.0, 8.0)  # frontier (higher rate+wall tradeoff)
    report = gp.build_report([a, b, c, d], baseline="a")
    front = set(report["pareto_front"])
    assert "a" not in front and "c" not in front
    assert {"b", "d"} <= front
    by = {x["name"]: x for x in report["candidates"]}
    assert by["a"]["dominated_by"] == ["b"]
    assert by["c"]["dominated_by"] == ["b"]
    assert by["b"]["pareto"] is True
    assert report["baseline"] == "a"
    assert by["b"]["delta_vs_baseline"]["d_tokens_per_solved_pct"] == -4.0
    assert by["d"]["delta_vs_baseline"]["d_solve_rate_pp"] == 10.0


def test_unsolved_and_missing_data_excluded():
    ok = {
        "name": "ok",
        "family": "gen6",
        "status": "ok",
        "solve_rate": 0.5,
        "tokens_per_solved": 100.0,
        "wall_s_per_solved": 1.0,
    }
    zero = {
        "name": "zero",
        "family": "gen6",
        "status": "unsolved",
        "solve_rate": 0.0,
        "tokens_per_solved": None,
        "wall_s_per_solved": None,
    }
    nodata = {"name": "nodata", "family": "gen6", "status": "no_token_data"}
    report = gp.build_report([ok, zero, nodata])
    assert report["pareto_front"] == ["ok"]
    md = gp.render_markdown(report)
    assert "Excluded candidates" in md
    assert "`zero`" in md and "`nodata`" in md


def test_family_best_prefers_frontier_member():
    mk = lambda name, fam, rate, tok, wall: {  # noqa: E731
        "name": name,
        "family": fam,
        "status": "ok",
        "solve_rate": rate,
        "tokens_per_solved": tok,
        "wall_s_per_solved": wall,
    }
    dominated = mk("dom", "gen7_moe", 0.8, 300.0, 3.0)
    frontier = mk("fr", "gen7_moe", 0.9, 250.0, 2.0)
    other = mk("oth", "gen6", 0.7, 500.0, 5.0)
    report = gp.build_report([dominated, frontier, other])
    assert report["family_best"]["gen7_moe"] == "fr"
    assert report["family_best"]["gen6"] == "oth"


def test_markdown_and_svg_render():
    mk = lambda name, fam, rate, tok, wall: {  # noqa: E731
        "name": name,
        "family": fam,
        "status": "ok",
        "solve_rate": rate,
        "tokens_per_solved": tok,
        "wall_s_per_solved": wall,
        "total_tokens": 40000,
        "total_wall_s": 800.0,
        "quality": {},
    }
    report = gp.build_report(
        [
            mk("gen6-a", "gen6", 0.8, 500.0, 10.0),
            mk("moe-b", "gen7_moe", 0.85, 480.0, 9.0),
        ]
    )
    md = gp.render_markdown(report)
    assert "Pareto frontier" in md
    assert "`moe-b`" in md and "gen6-a" in md
    svg = gp.render_svg(report)
    assert svg.startswith("<svg") and "</svg>" in svg
    assert "moe-b" in svg


def test_cli_end_to_end(tmp_path, capsys):
    p1 = _write(tmp_path, "a.json", _flat_receipt("a", _tts(solved=80)))
    p2 = _write(tmp_path, "b.json", _flat_receipt("b", _tts(solved=85)))
    out_json = tmp_path / "out" / "pareto.json"
    out_md = tmp_path / "out" / "pareto.md"
    rc = gp.main(
        [
            "--candidate",
            f"a=gen6={p1}",
            "--candidate",
            f"b=gen7_moe={p2}",
            "--baseline",
            "a",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text())
    assert report["schema"] == gp.SCHEMA
    assert out_md.read_text().startswith("# Candidate Pareto report")
    captured = capsys.readouterr().out
    assert "frontier" in captured
