"""Tests for scripts/render_shootout_report.py - unified TIES/shootout report renderer.

Run: python3 -m pytest tests/test_render_shootout_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import render_shootout_report as rsr  # noqa: E402
import winners_curse as wc  # noqa: E402


def _tasks(solved_ids, all_ids):
    return {task_id: task_id in set(solved_ids) for task_id in all_ids}


def _shootout(models):
    return {"schema": "multi-model-shootout/1", "models": models}


ALL10 = [f"t{i}" for i in range(10)]


# ---------------------------------------------------------------------------
# matched accuracy + pairwise McNemar
# ---------------------------------------------------------------------------

def test_matched_accuracy_and_pairwise_mcnemar():
    receipt = _shootout([
        {"name": "qwen4-35b", "tasks": _tasks(ALL10[:9], ALL10),
         "metrics": {"tok_per_s": 41.2, "wall_clock_s": 102.5,
                     "vram_gib": 17.2,
                     "total_tokens_to_solve": {"total_tokens": 41000,
                                               "solved": 9}}},
        {"name": "gen6-flagship", "tasks": _tasks(ALL10[:8], ALL10)},
        {"name": "ties_80_20_d35", "tasks": _tasks(ALL10[:1], ALL10)},
    ])
    report = rsr.build_report([receipt], sources=["shootout.json"])

    assert report["schema"] == "shootout-report/1"
    assert report["matched"]["n"] == 10
    models = {m["name"]: m for m in report["models"]}
    assert models["qwen4-35b"]["matched_passed"] == 9
    assert models["qwen4-35b"]["matched_accuracy"] == 0.9
    assert models["gen6-flagship"]["matched_accuracy"] == 0.8
    assert models["qwen4-35b"]["tok_per_s"] == 41.2
    assert models["qwen4-35b"]["wall_clock_s"] == 102.5
    assert models["qwen4-35b"]["vram_gib"] == 17.2
    assert models["qwen4-35b"]["tokens_per_solved"] == round(41000 / 9, 1)
    assert models["qwen4-35b"]["sources"] == ["shootout.json"]

    pairs = {(p["a"], p["b"]): p for p in report["pairwise"]}
    first = pairs[("qwen4-35b", "gen6-flagship")]
    assert (first["n_paired"], first["a_only"], first["b_only"]) == (10, 1, 0)
    assert first["p_value"] == wc.mcnemar_exact_two_sided(1, 0)

    second = pairs[("qwen4-35b", "ties_80_20_d35")]
    assert (second["a_only"], second["b_only"]) == (8, 0)
    assert second["p_value"] == wc.mcnemar_exact_two_sided(8, 0)
    assert second["p_value"] == 0.0078125
    assert second["significant"] is True


def test_matched_accuracy_uses_intersection_of_task_ids():
    receipt = _shootout([
        {"name": "a", "tasks": {"t1": True, "t2": True, "t3": True, "t4": False}},
        {"name": "b", "tasks": {"t2": True, "t3": True, "t4": False, "t5": True}},
    ])
    report = rsr.build_report([receipt])
    models = {m["name"]: m for m in report["models"]}

    assert report["matched"]["n"] == 3
    assert report["matched"]["task_ids"] == ["t2", "t3", "t4"]
    assert models["a"]["matched_passed"] == 2 and models["a"]["matched_n"] == 3
    assert models["a"]["matched_accuracy"] == 2 / 3
    assert models["b"]["matched_accuracy"] == 2 / 3
    # own (unmatched) accuracy stays 3/4 for both
    assert models["a"]["accuracy"] == 0.75
    assert models["b"]["accuracy"] == 0.75
    assert report["pairwise"][0]["n_paired"] == 3


def test_disjoint_task_sets_yield_zero_matched_and_fallback_accuracy():
    receipt = _shootout([
        {"name": "a", "tasks": {"t1": True, "t2": True}},
        {"name": "b", "tasks": {"t3": True, "t4": False}},
    ])
    report = rsr.build_report([receipt])
    assert report["matched"]["n"] == 0
    assert report["models"][0]["matched_accuracy"] is None
    assert report["pairwise"][0]["n_paired"] == 0
    assert report["pairwise"][0]["p_value"] == wc.mcnemar_exact_two_sided(0, 0)


# ---------------------------------------------------------------------------
# metric aliases + token/VRAM accounting
# ---------------------------------------------------------------------------

def test_metric_alias_normalization_on_sweep_receipt():
    receipt = {
        "schema": "ties-micro-sweep/1",
        "candidates": [
            {"name": "ties_80_20_d35",
             "accuracy": 90.0,                  # percent -> 0.90
             "tok_s": 55.5,
             "wall_clock_seconds": 3661.0,
             "vram_mib": 16384,                 # -> 16.0 GiB
             "total_tokens_to_solve": 41000,    # number -> total tokens
             "tasks": _tasks(["t1", "t2", "t3"], ["t1", "t2", "t3", "t4", "t5"])},
            {"name": "breadcrumbs_80_20_d35",
             "metrics": {"tok_per_s": 52.0, "wall_clock_s": 4000.0,
                         "vram": {"gib": 24.0},
                         "tokens_per_solved_task": 1500.0},
             "results": [{"task_id": "t1", "solved": True},
                         {"task_id": "t2", "solved": False}]},
        ],
    }
    report = rsr.build_report([receipt])
    a, b = report["models"]

    assert a["name"] == "ties_80_20_d35"
    assert a["accuracy"] == 0.9
    assert a["passed"] == 3 and a["total"] == 5
    assert a["tok_per_s"] == 55.5
    assert a["wall_clock_s"] == 3661.0
    assert a["vram_gib"] == 16.0
    assert a["total_tokens"] == 41000
    assert a["tokens_per_solved"] == round(41000 / 3, 1)

    assert b["tok_per_s"] == 52.0
    assert b["wall_clock_s"] == 4000.0
    assert b["vram_gib"] == 24.0
    assert b["tokens_per_solved"] == 1500.0
    assert b["tasks"] == {"t1": True, "t2": False}
    assert b["accuracy"] == 0.5


def test_tokens_per_solved_from_explicit_block_field():
    receipt = _shootout([{
        "name": "m",
        "metrics": {"total_tokens_to_solve": {
            "total_tokens": 1000, "solved": 10, "tokens_per_solved_task": 100.0}},
    }])
    report = rsr.build_report([receipt])
    assert report["models"][0]["tokens_per_solved"] == 100.0


def test_pass_total_counts_derive_accuracy_without_tasks():
    receipt = _shootout([{"name": "m", "metrics": {"passed": 99, "total": 110}}])
    report = rsr.build_report([receipt])
    model = report["models"][0]
    assert model["passed"] == 99 and model["total"] == 110
    assert model["accuracy"] == 0.9


# ---------------------------------------------------------------------------
# receipt shapes
# ---------------------------------------------------------------------------

def test_long_format_rows_group_by_model():
    receipt = {"results": [
        {"model": "a", "task_id": "t1", "solved": True},
        {"model": "b", "task_id": "t1", "solved": False},
        {"model": "a", "task_id": "t2", "solved": True},
        {"model": "b", "task_id": "t2", "solved": True},
    ]}
    report = rsr.build_report([receipt])
    names = [m["name"] for m in report["models"]]
    assert names == ["a", "b"]
    assert report["models"][0]["tasks"] == {"t1": True, "t2": True}
    assert report["models"][1]["tasks"] == {"t1": False, "t2": True}
    assert report["models"][0]["matched_accuracy"] == 1.0
    assert report["models"][1]["matched_accuracy"] == 0.5
    assert report["pairwise"][0]["a_only"] == 1
    assert report["pairwise"][0]["b_only"] == 0


def test_bare_list_of_long_rows_is_accepted():
    rows = [
        {"model": "a", "task_id": "t1", "pass": True},
        {"model": "b", "task_id": "t1", "pass": False},
    ]
    report = rsr.build_report([rows])
    assert [m["name"] for m in report["models"]] == ["a", "b"]
    assert report["models"][0]["tasks"] == {"t1": True}


def test_soup_grid_eval_receipt_includes_incumbent():
    receipt = {
        "schema": "soup-grid-eval/1",
        "decision": "PROMOTE",
        "winner": "ties_x",
        "incumbent_metrics": {"tok_per_s": 20.0, "wall_clock_s": 200.0},
        "candidates": [
            {"name": "ties_x", "method": "ties",
             "metrics": {"tok_per_s": 25.0, "wall_clock_s": 180.0}},
        ],
    }
    report = rsr.build_report([receipt])
    assert [m["name"] for m in report["models"]] == ["(incumbent)", "ties_x"]
    assert report["models"][0]["tok_per_s"] == 20.0
    assert report["models"][1]["tok_per_s"] == 25.0

    receipt["incumbent"] = "gen6-flagship"
    report = rsr.build_report([receipt])
    assert report["models"][0]["name"] == "gen6-flagship"


def test_mapping_style_candidates_uses_keys_as_names():
    receipt = {"candidates": {"ties_a": {"tok_s": 30.0},
                              "ties_b": {"tok_s": 31.0}}}
    report = rsr.build_report([receipt])
    assert [m["name"] for m in report["models"]] == ["ties_a", "ties_b"]
    assert report["models"][0]["tok_per_s"] == 30.0


def test_duplicate_model_names_merge_missing_fields():
    sweep = {"candidates": [{"name": "ties_x", "accuracy": 0.81}]}
    holdout = {"models": [{"name": "ties_x", "tasks": {"t1": True, "t2": False},
                           "tok_per_s": 44.0}]}
    report = rsr.build_report([sweep, holdout], sources=["sweep.json", "holdout.json"])
    assert len(report["models"]) == 1
    model = report["models"][0]
    assert model["accuracy"] == 0.81
    assert model["tasks"] == {"t1": True, "t2": False}
    assert model["tok_per_s"] == 44.0
    assert model["sources"] == ["sweep.json", "holdout.json"]


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------

def test_markdown_emits_all_six_tables_without_em_dash_or_license_text():
    receipt = _shootout([
        {"name": "qwen4-35b", "tasks": _tasks(ALL10[:9], ALL10),
         "metrics": {"tok_per_s": 41.2, "wall_clock_s": 102.5,
                     "vram_gib": 17.2, "tokens_per_solved": 4555.6}},
        {"name": "ties_80_20_d35", "tasks": _tasks(ALL10[:1], ALL10),
         "metrics": {"tok_per_s": 39.0, "wall_clock_s": 130.0,
                     "vram_gib": 16.9, "tokens_per_solved": 5200.0}},
    ])
    report = rsr.build_report([receipt])
    md = rsr.render_markdown(report)

    for heading in ("## Matched accuracy", "## Pairwise McNemar p-values",
                    "## Throughput (tok/s)", "## Wall-clock solve (s)",
                    "## Total tokens per solved task", "## VRAM footprint (GiB)"):
        assert heading in md

    assert "| qwen4-35b | 9 | 10 | 90.0% |" in md
    assert "| qwen4-35b | 41.2 |" in md
    assert "| qwen4-35b | 102.5 |" in md
    assert "| qwen4-35b | 4,555.6 |" in md
    assert "| qwen4-35b | 17.20 |" in md
    assert "| qwen4-35b | ties_80_20_d35 | 10 | 8 | 0 | 0.007812 |" in md

    assert "\u2014" not in md       # no em-dashes
    assert "license" not in md.lower()


def test_missing_metrics_render_na_and_skip_pairwise():
    report = rsr.build_report([_shootout([{"name": "bare"}])])
    md = rsr.render_markdown(report)

    assert "| bare | n/a | n/a | n/a |" in md
    assert "| bare | n/a |" in md
    assert "No pairwise test available" in md
    assert "\u2014" not in md


def test_pipe_in_model_name_is_escaped():
    report = rsr.build_report([_shootout([{"name": "a|b"}])])
    md = rsr.render_markdown(report)
    assert "| a\\|b |" in md


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_writes_markdown_and_json(tmp_path):
    sweep = tmp_path / "sweep.json"
    shootout = tmp_path / "shootout.json"
    out_md = tmp_path / "report.md"
    out_json = tmp_path / "report.json"
    sweep.write_text(json.dumps({
        "schema": "ties-micro-sweep/1",
        "candidates": [{"name": "ties_80_20_d35",
                        "metrics": {"tok_per_s": 40.0, "wall_clock_s": 100.0,
                                    "vram_gib": 17.0}},
                       {"name": "ties_85_15_d30",
                        "metrics": {"tok_per_s": 39.5, "wall_clock_s": 105.0,
                                    "vram_gib": 17.0}}],
    }), encoding="utf-8")
    shootout.write_text(json.dumps(_shootout([
        {"name": "qwen4-35b", "tasks": _tasks(ALL10[:9], ALL10)},
        {"name": "ties_80_20_d35", "tasks": _tasks(ALL10[:8], ALL10)},
    ])), encoding="utf-8")

    rc = rsr.main([str(sweep), str(shootout),
                   "--out-md", str(out_md), "--out-json", str(out_json)])
    assert rc == 0
    md = out_md.read_text(encoding="utf-8")
    report = json.loads(out_json.read_text(encoding="utf-8"))

    assert "# Shootout report" in md
    assert "\u2014" not in md and "license" not in md.lower()
    assert report["schema"] == "shootout-report/1"
    assert report["matched"]["n"] == 10
    assert len(report["models"]) == 3
    assert len(report["pairwise"]) == 1
    assert report["pairwise"][0]["a"] == "ties_80_20_d35"
    assert report["pairwise"][0]["b"] == "qwen4-35b"
    assert report["pairwise"][0]["a_only"] == 0
    assert report["pairwise"][0]["b_only"] == 1


def test_cli_prints_markdown_to_stdout_when_no_out_paths(tmp_path, capsys):
    receipt = tmp_path / "r.json"
    receipt.write_text(json.dumps(_shootout([{"name": "m"}])), encoding="utf-8")
    assert rsr.main([str(receipt)]) == 0
    assert "# Shootout report" in capsys.readouterr().out


def test_cli_returns_2_on_missing_file(tmp_path):
    assert rsr.main([str(tmp_path / "nope.json")]) == 2


def test_cli_returns_2_on_receipt_without_models(tmp_path):
    receipt = tmp_path / "empty.json"
    receipt.write_text(json.dumps({"foo": "bar"}), encoding="utf-8")
    assert rsr.main([str(receipt)]) == 2


def test_cli_reads_jsonl_task_rows(tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text("\n".join(json.dumps(r) for r in [
        {"model": "a", "task_id": "t1", "solved": True},
        {"model": "b", "task_id": "t1", "solved": False},
    ]) + "\n", encoding="utf-8")
    payload = rsr.load_receipt(rows)
    assert isinstance(payload, list) and len(payload) == 2
    report = rsr.build_report([payload])
    assert report["models"][0]["tasks"] == {"t1": True}
    assert report["pairwise"][0]["a_only"] == 1
