"""Tests for scripts/rsi3_apple_report.py — Apple RSI-3 analyzer + promotion reporter (#15675).

Run: python3 -m pytest tests/test_rsi3_apple_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rsi3_apple_report as rep  # noqa: E402

GLSL_BASE = "#version 460\nlayout(local_size_x=64) in;\nvoid main() { x[i]=x[i]+1.0; }\n"
GLSL_CAND = "#version 460\nlayout(local_size_x=64) in;\nvoid main() { x[i]=subgroupAdd(x[i]); }\n"
TRITON_CAND = "import triton\nimport triton.language as tl\n@triton.jit\ndef k(x): pass\n"


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def vk_row(trace_id, speedup, host="16m1mbp", op="gemv", **kw):
    row = {
        "trace_id": trace_id, "op": op, "backend": "vulkan",
        "target_arch": "apple-m5", "gpu": "M5", "host": host,
        "baseline_code": GLSL_BASE, "candidate_source": GLSL_CAND,
        "parity_pass": True, "speedup_vs_prod": speedup,
        "baseline_median_ms": 0.012, "cand_median_ms": 0.012 / speedup,
        "abba_rounds": 4,
    }
    row.update(kw)
    return row


def cuda_row(trace_id, speedup, host="spark-cuda"):
    return {
        "trace_id": trace_id, "op": "gemv", "backend": "cuda",
        "target_arch": "sm_89", "gpu": "L4", "host": host,
        "candidate_source": TRITON_CAND,
        "parity_pass": True, "speedup_vs_prod": speedup,
        "baseline_median_ms": 0.02, "cand_median_ms": 0.02 / speedup,
        "abba_rounds": 2,
    }


# ---------------------------------------------------------------------------


def test_analyze_counts_wins_and_hosts(tmp_path):
    traces = _write_jsonl(tmp_path / "t.jsonl", [
        vk_row("w1", 1.35, host="16m1mbp"),
        vk_row("w2", 1.10, host="spark"),
        vk_row("loss", 0.90, host="16m1mbp"),          # regression, not a win
        cuda_row("c1", 1.50),                          # non-apple: totals only
    ])
    report = rep.analyze([traces])
    assert report["totals"] == {"attempts": 4, "wins": 3, "win_rate": 0.75}
    assert report["apple"] == {"attempts": 3, "wins": 2, "win_rate": 0.6667}
    assert report["by_host"]["16m1mbp"] == {"attempts": 2, "wins": 1, "win_rate": 0.5}
    assert report["by_host"]["spark"]["wins"] == 1
    assert report["grade_counts"]["regression"] == 1


def test_analyze_dedups_exact_rows_across_overlapping_exports(tmp_path):
    first = vk_row("t1", 1.10)
    second = vk_row("t2", 1.50)
    loss = vk_row("loss", 0.90)
    export_a = _write_jsonl(tmp_path / "a.jsonl", [first, second])
    reordered_copy = dict(reversed(list(first.items())))
    export_b = _write_jsonl(tmp_path / "b.jsonl", [reordered_copy, loss])

    report = rep.analyze([export_a, export_b])

    assert report["exact_duplicates"] == 1
    assert report["totals"] == {"attempts": 3, "wins": 2, "win_rate": 0.6667}
    retained = next(a for a in report["attempts"] if a["trace_id"] == "t1")
    assert retained["source_trace"] == str(export_a)
    table = rep.kernel_table(report)[0]
    assert table["attempts"] == 3
    assert table["median_speedup"] == 1.3


def test_analyze_keeps_changed_rows_with_the_same_trace_id(tmp_path):
    original = vk_row("same-id", 1.10)
    changed = vk_row("same-id", 1.50)
    traces = _write_jsonl(tmp_path / "traces.jsonl", [original, changed])

    report = rep.analyze([traces])

    assert report["exact_duplicates"] == 0
    assert report["totals"]["attempts"] == 2
    assert [a["speedup"] for a in report["attempts"]] == [1.10, 1.50]


def test_kernel_table_reports_median_and_best(tmp_path):
    traces = _write_jsonl(tmp_path / "t.jsonl", [
        vk_row("t1", 1.10, op="gemv"),
        vk_row("t2", 1.50, op="gemv", host="spark"),
        vk_row("t3", 1.30, op="gemv"),
        vk_row("t4", 1.20, op="rmsnorm"),
        vk_row("loss", 0.80, op="rmsnorm"),
    ])
    report = rep.analyze([traces])
    table = {r["family"]: r for r in rep.kernel_table(report)}
    g = table["gemv"]
    assert g["attempts"] == 3 and g["wins"] == 3
    assert g["median_speedup"] == 1.3 and g["best_speedup"] == 1.5
    assert g["best_trace_id"] == "t2" and g["best_host"] == "spark"
    r = table["rmsnorm"]
    assert r["attempts"] == 2 and r["wins"] == 1 and r["best_speedup"] == 1.2


def test_promotion_queue_keeps_best_per_kernel_and_filters_repo(tmp_path):
    foreign = vk_row("foreign", 1.60, op="softmax",
                     target_repo="other/engine", target_shader="shaders/x.comp")
    traces = _write_jsonl(tmp_path / "t.jsonl", [
        vk_row("t1", 1.10, op="gemv"),
        vk_row("t2", 1.50, op="gemv"),          # same family, higher speedup wins the slot
        vk_row("t4", 1.20, op="rmsnorm"),
        cuda_row("c1", 1.90),                    # apple wins only
        foreign,                                 # maps to a different repo — excluded
    ])
    report = rep.analyze([traces])
    queue = rep.promotion_queue(report)
    assert [a["family"] for a in queue] == ["gemv", "rmsnorm"]
    gemv = queue[0]
    assert gemv["trace_id"] == "t2" and gemv["speedup"] == 1.5
    assert gemv["target"]["target_repo"] == rep.DEFAULT_REPO
    assert gemv["target"]["target_shader"].endswith("gemv_f32.comp")


def test_emit_pr_bundles_layout(tmp_path):
    traces = _write_jsonl(tmp_path / "t.jsonl", [
        vk_row("w1", 1.35, host="16m1mbp"),
    ])
    report = rep.analyze([traces])
    queue = rep.promotion_queue(report)
    out = tmp_path / "prs"
    export = rep.emit_pr_bundles(queue, out)

    bundle = out / "gemv-vulkan-w1"
    patch = (bundle / "patch.diff").read_text()
    assert patch.startswith("--- a/gemv.comp") and "subgroupAdd" in patch
    receipt = json.loads((bundle / "receipt.json").read_text())
    assert receipt["schema"] == "selfforge-rsi3-abba-receipt/1"
    assert receipt["speedup_vs_compiled_baseline"] == 1.35
    assert receipt["abba"]["baseline_median_ms"] == 0.012
    assert receipt["runs_executed"] == 0            # nothing re-measured
    body = (bundle / "pr_body.md").read_text()
    assert "1.35" in body and "w1" in body and "16m1mbp" in body
    assert "gemv_f32.comp" in body and "Author-Model" in body
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["suggested_branch"] == "rsi3/gemv-vulkan-w1"
    assert manifest["target_repo"] == rep.DEFAULT_REPO

    grouped = json.loads((out / "export-manifest.json").read_text())
    assert grouped["by_repo"] == {rep.DEFAULT_REPO: ["gemv-vulkan-w1"]}
    assert export["candidates"][0]["family"] == "gemv"


def test_render_markdown_tables(tmp_path):
    traces = _write_jsonl(tmp_path / "t.jsonl", [
        vk_row("w1", 1.35, host="16m1mbp"),
        vk_row("w2", 1.10, host="spark"),
        cuda_row("c1", 1.50),
    ])
    report = rep.analyze([traces])
    md = rep.render_markdown(report, rep.kernel_table(report),
                             rep.promotion_queue(report))
    assert "2 verified Apple wins / 2 Apple attempts" in md
    assert "3 total attempts across 3 hosts" in md
    for col in ("Kernel", "Median speedup", "Best", "Trace"):
        assert col in md
    assert "| gemv | vulkan |" in md
    assert "| 16m1mbp | 1 | 1 |" in md and "| spark | 1 | 1 |" in md
    assert "joshuaswarren/omarchy-mlx promotion queue (1 kernels)" in md
    assert "rsi3/gemv-vulkan-w1" in md


def test_main_writes_report_and_bundles(tmp_path, capsys):
    traces = _write_jsonl(tmp_path / "t.jsonl", [
        vk_row("w1", 1.35), vk_row("w2", 1.10, host="spark"),
    ])
    rc = rep.main([
        "--traces", str(traces),
        "--out-md", str(tmp_path / "report.md"),
        "--out-json", str(tmp_path / "report.json"),
        "--pr-dir", str(tmp_path / "prs"),
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "2 verified Apple wins / 2 Apple attempts" in out
    rec = json.loads((tmp_path / "report.json").read_text())
    assert rec["schema"] == rep.SCHEMA and rec["promoted"] == 1  # best gemv win only
    assert len(rec["kernel_table"]) == 1           # gemv only in this fixture
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "prs" / "export-manifest.json").exists()
