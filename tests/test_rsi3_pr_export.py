"""Tests for scripts/rsi3_pr_export.py — validated engine-PR bundles for verified wins.

Run: python3 -m pytest tests/test_rsi3_pr_export.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import rsi3_pr_export as exp
import rsi3_stage_verified_wins as stg

GLSL_BASE = "#version 460\nlayout(local_size_x=64) in;\nvoid main() { x[i]=x[i]+1.0; }\n"
GLSL_CAND = "#version 460\nlayout(local_size_x=64) in;\nvoid main() { x[i]=subgroupAdd(x[i]); }\n"
CU_BASE = "__global__ void k(float* x) { x[0] += 1.f; }\n"
CU_CAND = "__global__ void k(float* x) { x[0] = fmaf(x[0], 2.f, 0.f); }\n"


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _stage_dir(tmp_path: Path, rows: list[dict]) -> Path:
    traces = _write_jsonl(tmp_path / "t.jsonl", rows)
    out = tmp_path / "staged"
    stg.stage_wins([traces], out)
    return out


def _vk_row(**kw):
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


def _queue_row(**kw):
    """A selfforge-rsi3-pr-candidate/1 row as rsi3_promote_wins promote emits it."""
    row = {
        "schema": "selfforge-rsi3-pr-candidate/1",
        "candidate_id": "rsi3-rmsnorm-sm120-deadbeef",
        "status": "ready_for_pr",
        "target_repo": "ashhart/TensorFold",
        "target_shader": "tools/clef2_cuda/clef_cuda.cu",
        "target_arch": "sm_120",
        "kernel_family": "rmsnorm",
        "kernel_kind": "real_cuda_c",
        "source_trace_id": "cuda-trace-9",
        "verification_mode": "trace_abba_verified",
        "head_to_head_speedup": 1.5,
        "baseline_median_ms": 0.03,
        "cand_median_ms": 0.02,
        "abba_rounds": 4,
        "parity_pass": True,
        "max_abs_err": 0.0,
        "candidate_sha256": "deadbeefcafe",
        "suggested_branch": "rsi3/rmsnorm-sm120-deadbe",
        "suggested_pr_title": "perf(rmsnorm): +50.0% (1.50x) on sm_120 via RSI-3 verified kernel",
        "baseline_source": CU_BASE,
        "candidate_source": CU_CAND,
    }
    row.update(kw)
    return row


def test_staged_vulkan_win_exports_a_validated_bundle(tmp_path):
    staged = _stage_dir(tmp_path, [_vk_row()])
    out = tmp_path / "out"
    manifest = exp.export_candidates(out, staging_dirs=[staged])

    assert manifest["counts"] == {"exported": 1, "skipped": 0}
    entry = manifest["bundles"][0]
    bundle = out / entry["candidate_id"]
    assert entry["target_repo"] == "joshuaswarren/omarchy-mlx"
    assert entry["target_file"] == "overlay/benchmarks/omarchy/glsl/gemv_f32.comp"

    patch = (bundle / "patch.diff").read_text()
    assert "subgroupAdd" in patch
    receipt = json.loads((bundle / "receipt.json").read_text())
    assert receipt["schema"] == "selfforge-rsi3-abba-receipt/1"
    assert receipt["abba"]["baseline_median_ms"] == 0.012
    assert receipt["abba"]["candidate_median_ms"] == 0.0089
    m = json.loads((bundle / "manifest.json").read_text())
    assert m["schema"] == "selfforge-rsi3-pr-export/1"
    assert m["validation"]["ok"] is True
    assert m["target"]["bench_op"] == "gemv_f32"
    body = (bundle / "pr_body.md").read_text()
    assert m["candidate_id"] in body and "0.012" in body
    assert exp.validate_dir(out)["ok"] is True


def test_queue_row_exports_patch_when_baseline_source_present(tmp_path):
    queue = _write_jsonl(tmp_path / "q.jsonl", [_queue_row()])
    out = tmp_path / "out"
    manifest = exp.export_candidates(out, queue_paths=[queue])

    assert manifest["counts"] == {"exported": 1, "skipped": 0}
    entry = manifest["bundles"][0]
    assert entry["target_repo"] == "ashhart/TensorFold"
    assert entry["branch"] == "rsi3/rmsnorm-sm120-deadbe"
    bundle = out / entry["candidate_id"]
    patch = (bundle / "patch.diff").read_text()
    assert "fmaf" in patch and patch.startswith("--- a/rmsnorm.cu")
    receipt = json.loads((bundle / "receipt.json").read_text())
    assert receipt["abba"] == {"rounds": 4, "baseline_median_ms": 0.03,
                             "candidate_median_ms": 0.02, "eager_median_ms": None,
                             "source": "harvested_trace"}
    assert manifest["by_repo"] == {"ashhart/TensorFold": ["rsi3-rmsnorm-sm120-deadbeef"]}


def test_queue_row_without_baseline_exports_source_payload(tmp_path):
    queue = _write_jsonl(tmp_path / "q.jsonl", [_queue_row()])
    row = json.loads(queue.read_text().strip())
    del row["baseline_source"]
    queue = _write_jsonl(tmp_path / "q2.jsonl", [row])
    out = tmp_path / "out"
    manifest = exp.export_candidates(out, queue_paths=[queue])

    assert manifest["counts"]["exported"] == 1
    bundle = out / manifest["bundles"][0]["candidate_id"]
    assert (bundle / "source.cu").read_text() == CU_CAND
    assert not (bundle / "patch.diff").exists()
    assert exp.validate_dir(out)["ok"] is True


def test_neuralsplice_is_a_known_engine(tmp_path):
    queue = _write_jsonl(tmp_path / "q.jsonl", [_queue_row(
        candidate_id="rsi3-moe-rtx-l0l0l0",
        target_repo="joshuaswarren/neuralsplice",
        target_shader="composer/moe_router.cu")])
    out = tmp_path / "out"
    manifest = exp.export_candidates(out, queue_paths=[queue])
    assert manifest["counts"] == {"exported": 1, "skipped": 0}
    assert manifest["by_repo"] == {"joshuaswarren/neuralsplice": ["rsi3-moe-rtx-l0l0l0"]}


def test_unknown_repo_and_bad_schema_are_skipped(tmp_path):
    rows = [
        _queue_row(candidate_id="rsi3-x-1", target_repo="someone/elsewhere"),
        {"schema": "selfforge-rsi3-audit/1", "candidate_id": "rsi3-x-2"},
    ]
    queue = _write_jsonl(tmp_path / "q.jsonl", rows)
    manifest = exp.export_candidates(tmp_path / "out", queue_paths=[queue])
    assert manifest["counts"] == {"exported": 0, "skipped": 2}
    assert {s["reason"] for s in manifest["skipped"]} == {"validation_failed", "bad_schema"}
    assert "target_repo_known" in manifest["skipped"][0]["failures"]


def test_validator_rejects_each_broken_contract(tmp_path):
    staged = _stage_dir(tmp_path, [_vk_row()])
    out = tmp_path / "out"
    manifest = exp.export_candidates(out, staging_dirs=[staged])
    bundle = out / manifest["bundles"][0]["candidate_id"]

    receipt = json.loads((bundle / "receipt.json").read_text())

    def rerun(mutate):
        d = tmp_path / "broken"
        if d.exists():
            import shutil
            shutil.rmtree(d)
        import shutil
        shutil.copytree(bundle, d)
        mutate(d)
        return exp.validate_bundle(d)["failures"]

    # a "win" that is not faster is not a win
    def flip(d):
        r = json.loads((d / "receipt.json").read_text())
        r["abba"]["baseline_median_ms"], r["abba"]["candidate_median_ms"] = 0.0089, 0.012
        r["speedup_vs_compiled_baseline"] = 0.74
        (d / "receipt.json").write_text(json.dumps(r))
    fails = rerun(flip)
    assert "abba_win_direction" in fails

    # parity with a recorded nonzero error is not bit-exact
    def noisy(d):
        r = json.loads((d / "receipt.json").read_text())
        r["parity"] = {"ok": True, "max_err": 0.01}
        (d / "receipt.json").write_text(json.dumps(r))
    fails = rerun(noisy)
    assert "parity_bit_exact" in fails

    # claimed speedup that disagrees with the medians fails
    def lie(d):
        r = json.loads((d / "receipt.json").read_text())
        r["speedup_vs_compiled_baseline"] = 9.9
        (d / "receipt.json").write_text(json.dumps(r))
    fails = rerun(lie)
    assert "speedup_consistent" in fails

    # a non-diff payload is not a patch
    (bundle / "patch.diff").write_text("garbage\n")
    assert "payload_wellformed" in exp.validate_bundle(bundle)["failures"]
    assert receipt["schema"] == "selfforge-rsi3-abba-receipt/1"


def test_compiler_output_is_not_exported(tmp_path):
    generated = f"# AOT ID: ['4_inference']\n{CU_CAND}"
    queue = _write_jsonl(tmp_path / "q.jsonl", [_queue_row(candidate_source=generated)])
    manifest = exp.export_candidates(tmp_path / "out", queue_paths=[queue])
    assert manifest["counts"] == {"exported": 0, "skipped": 1}
    assert manifest["skipped"][0]["reason"] == "missing_candidate_source"


def test_missing_source_and_duplicate_ids_skip_without_bundles(tmp_path):
    rows = [
        _queue_row(candidate_id="rsi3-nosrc", candidate_source="", baseline_source=""),
        _queue_row(candidate_id="rsi3-dup"),       # first copy exports
        _queue_row(candidate_id="rsi3-dup"),       # second is a duplicate
    ]
    queue = _write_jsonl(tmp_path / "q.jsonl", rows)
    manifest = exp.export_candidates(tmp_path / "out", queue_paths=[queue])
    assert manifest["counts"] == {"exported": 1, "skipped": 2}
    reasons = [s["reason"] for s in manifest["skipped"]]
    assert reasons == ["missing_candidate_source", "duplicate"]


def test_export_is_deterministic_and_skips_receipt_only_entries(tmp_path):
    # A staged win with no paired sources stages a receipt without a patch —
    # the exporter skips it rather than shipping a patchless bundle.
    row = _vk_row()
    del row["baseline_code"]
    staged = _stage_dir(tmp_path, [row])
    out = tmp_path / "out"
    manifest = exp.export_candidates(out, staging_dirs=[staged])
    assert manifest["counts"] == {"exported": 0, "skipped": 1}
    assert manifest["skipped"][0]["reason"] == "no_payload_receipt_only"

    staged2 = _stage_dir(tmp_path, [_vk_row()])
    a = exp.export_candidates(tmp_path / "a", staging_dirs=[staged2])
    b = exp.export_candidates(tmp_path / "b", staging_dirs=[staged2])
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_validate_dir_fails_closed_on_invalid_and_empty(tmp_path):
    assert exp.validate_dir(tmp_path / "nowhere")["ok"] is False
    out = tmp_path / "out"
    staged = _stage_dir(tmp_path, [_vk_row()])
    exp.export_candidates(out, staging_dirs=[staged])
    report = exp.validate_dir(out)
    assert report["ok"] is True and report["counts"] == {"valid": 1, "invalid": 0}


def test_failed_validation_leaves_no_bundle_dir(tmp_path):
    """_export_one used to write out/<candidate_id>/ before validation and never
    clean up on failure, so a mixed queue left invalid bundle dirs behind and
    validate_dir failed on the whole export."""
    rows = [
        _queue_row(candidate_id="rsi3-good"),
        _queue_row(candidate_id="rsi3-bad", parity_pass=False),  # fails parity gate
    ]
    queue = _write_jsonl(tmp_path / "q.jsonl", rows)
    out = tmp_path / "out"
    manifest = exp.export_candidates(out, queue_paths=[queue])
    assert manifest["counts"] == {"exported": 1, "skipped": 1}
    assert manifest["skipped"][0]["reason"] == "validation_failed"
    assert "parity_bit_exact" in manifest["skipped"][0]["failures"]
    assert (out / "rsi3-good").is_dir()
    assert not (out / "rsi3-bad").exists()
    # no leftover staging dirs — only the published bundle + export manifest
    assert sorted(p.name for p in out.iterdir()) == ["export-manifest.json", "rsi3-good"]
    report = exp.validate_dir(out)
    assert report["ok"] is True and report["counts"] == {"valid": 1, "invalid": 0}

    # staged-path failure (tampered staged receipt) is cleaned the same way
    staged = _stage_dir(tmp_path, [_vk_row()])
    rec_path = next((staged / "receipts").glob("*.json"))
    rec = json.loads(rec_path.read_text())
    rec["parity"]["ok"] = False
    rec_path.write_text(json.dumps(rec))
    out2 = tmp_path / "out2"
    manifest2 = exp.export_candidates(out2, staging_dirs=[staged])
    assert manifest2["counts"] == {"exported": 0, "skipped": 1}
    assert manifest2["skipped"][0]["reason"] == "validation_failed"
    assert sorted(p.name for p in out2.iterdir()) == ["export-manifest.json"]


def test_bool_values_do_not_bypass_int_validation(tmp_path):
    """bool is a subclass of int: `abba_rounds: true` laundered through
    int(True) -> 1 and `max_err: false` satisfied `!= 0` via False == 0."""
    # queue path: True used to reach the receipt as int() -> 1
    row = _queue_row(candidate_id="rsi3-bool", abba_rounds=True,
                     parity_pass=True, max_abs_err=False)
    queue = _write_jsonl(tmp_path / "q.jsonl", [row])
    out = tmp_path / "out"
    manifest = exp.export_candidates(out, queue_paths=[queue])
    assert manifest["counts"] == {"exported": 0, "skipped": 1}
    skip = manifest["skipped"][0]
    assert skip["reason"] == "validation_failed"
    assert "abba_rounds" in skip["failures"]
    assert "parity_bit_exact" in skip["failures"]
    assert not (out / "rsi3-bool").exists()

    # staged/crafted receipt carrying raw bools must fail the same checks
    staged = _stage_dir(tmp_path, [_vk_row()])
    out2 = tmp_path / "ok"
    exp.export_candidates(out2, staging_dirs=[staged])
    bundle = next(p for p in out2.iterdir() if p.is_dir())
    rec = json.loads((bundle / "receipt.json").read_text())
    rec["abba"]["rounds"] = True
    (bundle / "receipt.json").write_text(json.dumps(rec))
    assert "abba_rounds" in exp.validate_bundle(bundle)["failures"]
    rec["abba"]["rounds"] = 4
    rec["parity"]["max_err"] = False
    (bundle / "receipt.json").write_text(json.dumps(rec))
    assert "parity_bit_exact" in exp.validate_bundle(bundle)["failures"]


def test_unsafe_candidate_id_rejected_before_path_join(tmp_path):
    """candidate_id lands in out/<candidate_id> unchecked — crafted queue rows
    could traverse out of the export root."""
    bad_ids = ["../evil", "..\\evil", "/abs/evil", "nested/dir", ".."]
    rows = [_queue_row(candidate_id=cid) for cid in bad_ids]
    queue = _write_jsonl(tmp_path / "q.jsonl", rows)
    out = tmp_path / "out"
    manifest = exp.export_candidates(out, queue_paths=[queue])
    assert manifest["counts"]["exported"] == 0
    assert len(manifest["skipped"]) == len(bad_ids)
    assert all(s["reason"] == "unsafe_candidate_id" for s in manifest["skipped"])
    # nothing escaped or nested under the export root
    assert not (tmp_path / "evil").exists()
    assert [p.name for p in out.iterdir()] == ["export-manifest.json"]

    # _export_one refuses unsafe ids directly as a second line of defense
    raised = False
    try:
        exp._export_one(out, "../evil", {}, payload_text="x",
                        payload_name="patch.diff", target={}, trace_id=None)
    except ValueError:
        raised = True
    assert raised
    assert not (tmp_path / "evil").exists()
