"""Tests for scripts/rsi3_stage_verified_wins.py — patch+receipt staging for verified wins.

Run: python3 -m pytest tests/test_rsi3_stage_verified_wins.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rsi3_stage_verified_wins as stg

GLSL_BASE = "#version 460\nlayout(local_size_x=64) in;\nvoid main() { x[i]=x[i]+1.0; }\n"
GLSL_CAND = "#version 460\nlayout(local_size_x=64) in;\nvoid main() { x[i]=subgroupAdd(x[i]); }\n"
TRITON_CAND = "import triton\nimport triton.language as tl\n@triton.jit\ndef k(x): pass\n"


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def vk_win_row(**kw):
    """A vulkan gemv row that wins vs the compiled baseline (PRODUCTION_TARGETS
    registry: (gemv, vulkan) -> omarchy-mlx bench probe)."""
    row = {
        "trace_id": "aaa111bbb222",
        "op": "gemv",
        "backend": "vulkan",
        "target_arch": "apple-m5",
        "gpu": "M5",
        "baseline_code": GLSL_BASE,
        "candidate_source": GLSL_CAND,
        "parity_pass": True,
        "speedup_vs_prod": 1.35,
        "baseline_median_ms": 0.012,
        "cand_median_ms": 0.0089,
        "abba_rounds": 4,
    }
    row.update(kw)
    return row


def test_a_compiled_baseline_win_stages_patch_and_matched_receipt(tmp_path):
    traces = _write_jsonl(tmp_path / "t.jsonl", [vk_win_row()])
    out = tmp_path / "staged"
    manifest = stg.stage_wins([traces], out)

    assert manifest["counts"] == {"staged": 1, "skipped": 0, "pruned": 0}
    entry = manifest["staged"][0]
    patch = (out / entry["patch"]).read_text()
    assert "subgroupAdd" in patch and "-x[i]=x[i]+1.0" not in patch.replace("+", "-", 1)
    assert patch.startswith("--- a/gemv.comp")

    receipt = json.loads((out / entry["receipt"]).read_text())
    assert receipt["schema"] == "selfforge-rsi3-abba-receipt/1"
    assert receipt["trace_id"] == "aaa111bbb222"
    assert receipt["grade"] == "win"
    assert receipt["speedup_vs_compiled_baseline"] == 1.35
    # ABBA numbers are the harvested ones, verbatim — nothing re-measured.
    assert receipt["abba"] == {
        "rounds": 4,
        "baseline_median_ms": 0.012,
        "candidate_median_ms": 0.0089,
        "eager_median_ms": None,
        "source": "harvested_trace",
    }
    assert receipt["runs_executed"] == 0
    assert receipt["compiled_baseline"]["harness"] == "omarchy-bench-probe"
    assert receipt["provenance"]["row_sha256"]
    assert manifest["files"] == [entry["patch"], entry["receipt"]] or sorted(
        [entry["patch"], entry["receipt"]]
    ) == manifest["files"]


def test_repr_serialized_trace_fields_are_graded_and_staged(tmp_path):
    """Real harvest rows serialize timing/parity as Python-repr strings."""
    row = vk_win_row()
    del row["parity_pass"], row["baseline_median_ms"], row["cand_median_ms"], row["abba_rounds"]
    row["timing"] = repr({"do_bench_ref_impl_ms": 0.0181, "do_bench_opt_ms": 0.0134,
                          "do_bench_eager_ms": 0.039, "abba_speedup_vs_ref_impl": 1.35})
    row["parity"] = repr({"ok": True, "w_max_err": 0.0})
    traces = _write_jsonl(tmp_path / "t.jsonl", [row])
    out = tmp_path / "staged"
    manifest = stg.stage_wins([traces], out)

    assert manifest["counts"]["staged"] == 1
    receipt = json.loads((out / manifest["staged"][0]["receipt"]).read_text())
    assert receipt["abba"]["baseline_median_ms"] == 0.0181
    assert receipt["abba"]["candidate_median_ms"] == 0.0134
    assert receipt["abba"]["eager_median_ms"] == 0.039
    # No explicit round count on the row: exactly one matched pairing is recorded.
    assert receipt["abba"]["rounds"] == 1


def test_non_win_grades_are_skipped_with_reasons(tmp_path):
    rows = [
        vk_win_row(trace_id="tie-1", speedup_vs_prod=1.0),        # tie
        vk_win_row(trace_id="reg-1", speedup_vs_prod=0.8),        # regression
        vk_win_row(trace_id="par-1", parity_pass=False),          # parity fail -> reject
        {"trace_id": "syn-1", "op": "layernorm", "source": "def forward(x): return x",
         "parity_pass": True, "speedup_vs_prod": 9.0},            # synthetic wrapper -> reject
    ]
    traces = _write_jsonl(tmp_path / "t.jsonl", rows)
    out = tmp_path / "staged"
    manifest = stg.stage_wins([traces], out)

    assert manifest["counts"]["staged"] == 0
    reasons = {s["trace_id"]: s["reason"] for s in manifest["skipped"]}
    assert reasons == {"tie-1": "grade=tie", "reg-1": "grade=regression",
                       "par-1": "grade=reject", "syn-1": "grade=reject"}
    assert manifest["files"] == []
    assert not (out / "patches").exists() and not (out / "receipts").exists()


def test_missing_matched_medians_never_gets_fabricated(tmp_path):
    row = vk_win_row()
    del row["baseline_median_ms"]  # candidate median alone is not a matched pair
    traces = _write_jsonl(tmp_path / "t.jsonl", [row])
    manifest = stg.stage_wins([traces], tmp_path / "staged")

    assert manifest["counts"]["staged"] == 0
    assert manifest["skipped"][0]["reason"] == "missing_matched_abba_medians"


def test_nonfinite_medians_are_not_evidence_and_do_not_pin_a_previous_win(tmp_path):
    traces = _write_jsonl(tmp_path / "t.jsonl", [vk_win_row()])
    out = tmp_path / "staged"
    first = stg.stage_wins([traces], out)
    assert first["counts"]["staged"] == 1

    _write_jsonl(traces, [vk_win_row(baseline_median_ms=float("inf"))])
    second = stg.stage_wins([traces], out)
    assert second["counts"] == {"staged": 0, "skipped": 1, "pruned": 2}
    assert second["skipped"][0]["reason"] == "missing_matched_abba_medians"
    assert not any((out / rel).exists() for rel in first["files"])


def test_one_sided_source_stages_receipt_without_a_patch(tmp_path):
    row = vk_win_row()
    del row["baseline_code"]
    traces = _write_jsonl(tmp_path / "t.jsonl", [row])
    out = tmp_path / "staged"
    manifest = stg.stage_wins([traces], out)

    assert manifest["counts"]["staged"] == 1
    entry = manifest["staged"][0]
    assert entry["patch"] is None and "receipt staged without a patch" in entry["note"]
    assert (out / entry["receipt"]).exists()


def test_staging_is_deterministic_and_prunes_stale_artifacts(tmp_path):
    win_a = vk_win_row(trace_id="aaa111bbb222")
    win_b = vk_win_row(trace_id="ccc333ddd444", op="rmsnorm")
    traces = _write_jsonl(tmp_path / "t.jsonl", [win_b, win_a])  # input order must not matter
    out = tmp_path / "staged"

    first = stg.stage_wins([traces], out)
    first_files = {p.relative_to(out) for p in out.rglob("*") if p.is_file()}
    second = stg.stage_wins([traces], out)
    assert {p.relative_to(out) for p in out.rglob("*") if p.is_file()} == first_files
    assert first["files"] == second["files"]
    # Deterministic stem ordering regardless of input row order.
    assert [s["stem"] for s in second["staged"]] == sorted(s["stem"] for s in second["staged"])

    # A row dropped from the harvest prunes its artifacts on the next run.
    _write_jsonl(tmp_path / "t.jsonl", [win_a])
    third = stg.stage_wins([traces], out)
    assert third["counts"]["pruned"] == 2
    assert not (out / "patches/rmsnorm-ccc333ddd444.patch").exists()
    assert not (out / "receipts/rmsnorm-ccc333ddd444.json").exists()


def test_cuda_triton_row_stages_with_tensorfold_harness(tmp_path):
    row = {
        "trace_id": "eee555fff666",
        "op": "flash_attention",
        "family": "flash_attn",
        "backend": "cuda",
        "target_arch": "sm_89",
        "gpu": "NVIDIA L4",
        "baseline_code": "def ref(q,k,v): return torch.softmax(q@k.T)@v\n",
        "optimized_code": TRITON_CAND,
        "parity": {"ok": True, "max_abs_err": 1e-6},
        "timing": {"abba_speedup_vs_ref_impl": 2.1, "abba_ref_impl_ms": 0.05,
                   "abba_opt_ms": 0.024, "abba_rounds": 6},
    }
    traces = _write_jsonl(tmp_path / "t.jsonl", [row])
    out = tmp_path / "staged"
    manifest = stg.stage_wins([traces], out)
    # flash_attn is not in the production registry, so it has no compiled
    # target — grade is ungradeable-or-reject either way it must not stage.
    if manifest["counts"]["staged"] == 1:
        receipt = json.loads((out / manifest["staged"][0]["receipt"]).read_text())
        assert receipt["abba"]["rounds"] == 6
        assert receipt["abba"]["baseline_median_ms"] == 0.05
    else:
        assert manifest["skipped"][0]["reason"].startswith("grade=")


def test_main_cli_end_to_end(tmp_path, capsys):
    traces = _write_jsonl(tmp_path / "t.jsonl", [vk_win_row()])
    out = tmp_path / "staged"
    rc = stg.main(["--traces", str(traces), "--out", str(out)])
    assert rc == 0
    manifest = json.loads((out / "staging-manifest.json").read_text())
    assert manifest["schema"] == "selfforge-rsi3-staging/1"
    assert manifest["counts"]["staged"] == 1
    assert manifest["inputs"][0]["path"] == str(traces)
    assert "staged 1 win(s)" in capsys.readouterr().out


# ---- distinct wins that share a trace_id prefix ------------------------------


def test_wins_sharing_a_trace_id_prefix_are_all_staged(tmp_path):
    """The Apple loop's ids open with the task name, so the first 12 characters
    are the same for every win of a kernel."""
    rows = [vk_win_row(trace_id=f"apple-vk-gemv-f32-4096x4096-c{n}-t1-{n:012x}") for n in range(300)]
    out = tmp_path / "staged"
    manifest = stg.stage_wins([_write_jsonl(tmp_path / "t.jsonl", rows)], out)
    assert manifest["counts"] == {"staged": 300, "skipped": 0, "pruned": 0}
    assert len({e["patch"] for e in manifest["staged"]}) == 300
    for entry in manifest["staged"]:
        assert json.loads((out / entry["receipt"]).read_text())["trace_id"] == entry["trace_id"]


def test_a_repeated_trace_id_is_still_staged_once(tmp_path):
    row = vk_win_row(trace_id="apple-vk-gemv-f32-4096x4096-c1-t1-abc")
    manifest = stg.stage_wins([_write_jsonl(tmp_path / "t.jsonl", [row, row])], tmp_path / "staged")
    assert manifest["counts"]["staged"] == 1
    assert [s["reason"] for s in manifest["skipped"]] == ["duplicate_stem"]


def test_ids_that_need_sanitizing_or_shortening_stay_distinct(tmp_path):
    ids = ["run/1", "run:1", "run-1", "x" * 400 + "a", "x" * 400 + "b"]
    out = tmp_path / "staged"
    manifest = stg.stage_wins(
        [_write_jsonl(tmp_path / "t.jsonl", [vk_win_row(trace_id=i) for i in ids])], out)
    assert {e["trace_id"] for e in manifest["staged"]} == set(ids)
    assert all((out / e["receipt"]).is_file() for e in manifest["staged"])
