"""Tests for scripts/gpumode_datasets.py: schema-validated loaders for
GPUMODE/KernelBook (18,162 torch->triton pairs) and GPUMODE/kernelbot-data
(641,728 submissions across 9 configs). Rows are synthetic fixtures shaped
exactly like the upstream schemas in data/gpumode_datasets.json.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gpumode_datasets as gd

CFG = gd.load_config()


def _kb_row(uuid=1, **kw):
    row = {"entry_point": "ModelNew", "original_triton_code": "def k():pass",
           "python_code": "import torch\nclass M(torch.nn.Module): pass",
           "triton_code": "import triton\n@triton.jit\ndef k(): pass",
           "repo_name": "a/b", "module_name": "M", "synthetic": False,
           "uuid": uuid, "licenses": ["MIT"], "stars": 10,
           "sha": "deadbeef", "repo_link": "https://github.com/a/b"}
    row.update(kw)
    return row


def _flat_sub(sid=1, passed=True, **kw):
    row = {"submission_id": sid, "leaderboard_id": 763,
           "problem_name": "amd-mxfp4-mm", "user_id": "u1",
           "user_name": "alice", "code_id": 9, "file_name": "sub.py",
           "submission_time": "2026-06-01T00:00:00", "status": "done",
           "score": 0.001, "passed": passed, "mode": "benchmark",
           "runner": "mi300", "code": "# triton kernel"}
    row.update(kw)
    return row


def _amd_sub(sid=1, run_passed=True, **kw):
    row = {"submission_id": sid, "leaderboard_id": 430, "user_id": 7,
           "submission_time": "2026-06-01T00:00:00", "file_name": "s.py",
           "code": b"kernel bytes", "code_id": 9, "run_id": 3,
           "run_start_time": "2026-06-01T00:00:01",
           "run_end_time": "2026-06-01T00:00:02", "run_mode": "test",
           "run_score": 0.5, "run_passed": run_passed,
           "run_result": {}, "run_compilation": {}, "run_meta": {},
           "run_system_info": {}}
    row.update(kw)
    return row


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


# ---------- schema/validation ----------

def test_registry_covers_order_counts():
    kb = CFG["datasets"]["kernelbook"]
    assert kb["expected_rows"] == 18162
    kd = CFG["datasets"]["kernelbot"]
    assert kd["expected_rows"] == 641728
    total = sum(c["expected_rows"] for c in kd["configs"].values())
    assert total == 641728


def test_kernelbook_valid_row():
    conf = gd.config_cfg(CFG, "kernelbook", "dataset_permissive")
    errs, extras = gd.validate_record(_kb_row(), conf)
    assert errs == [] and extras == []


def test_kernelbook_missing_required():
    conf = gd.config_cfg(CFG, "kernelbook", "dataset_permissive")
    row = _kb_row()
    del row["triton_code"]
    errs, _ = gd.validate_record(row, conf)
    assert any("triton_code" in e for e in errs)


def test_type_check_rejects_wrong_type_and_bool_int():
    conf = gd.config_cfg(CFG, "kernelbook", "dataset_permissive")
    errs, _ = gd.validate_record(_kb_row(uuid="not-an-int"), conf)
    assert any("uuid" in e for e in errs)
    # bool is not a valid int (json/sql family members keep them distinct)
    errs, _ = gd.validate_record(_kb_row(uuid=True), conf)
    assert any("uuid" in e for e in errs)


def test_undeclared_fields_are_warnings_not_errors():
    conf = gd.config_cfg(CFG, "kernelbook", "dataset_permissive")
    errs, extras = gd.validate_record(_kb_row(new_col=1), conf)
    assert errs == [] and extras == ["new_col"]


# ---------- loaders keep failed+passing ----------

def test_iter_records_keeps_failed_and_passing(tmp_path):
    f = _write(tmp_path / "subs.jsonl",
               [_flat_sub(1, True), _flat_sub(2, False)])
    stats = {}
    rows = list(gd.iter_records("kernelbot", "amd_1_1m_competition",
                              f, stats, cfg=CFG))
    assert stats["rows"] == 2 and stats["errors"] == 0
    assert [r["passed"] for r in rows] == [True, False]


def test_iter_records_strict_raises_on_bad_rows(tmp_path):
    bad = _flat_sub(3)
    del bad["code"]
    f = _write(tmp_path / "subs.jsonl", [_flat_sub(1), bad])
    with pytest.raises(gd.SchemaError):
        list(gd.iter_records("kernelbot", "amd_1_1m_competition",
                             f, {}, cfg=CFG))
    stats = {}
    rows = list(gd.iter_records("kernelbot", "amd_1_1m_competition",
                              f, stats, strict=False, cfg=CFG))
    assert len(rows) == 1 and stats["errors"] == 1


def test_amd_runs_family_binary_code_and_run_passed(tmp_path):
    rows = [_amd_sub(1, True, code="kernel text"),
            _amd_sub(2, False, code="kernel text")]
    f = _write(tmp_path / "amd.jsonl", rows)
    stats = {}
    rows = list(gd.iter_records("kernelbot", "amd_submissions",
                              f, stats, cfg=CFG))
    assert stats["errors"] == 0 and len(rows) == 2
    # run_passed maps to the pass/fail tag; binary code decodes to utf-8
    conf = gd.config_cfg(CFG, "kernelbot", "amd_submissions")
    ds = gd.dataset_cfg(CFG, "kernelbot")
    pair = gd.to_pair("kernelbot", "amd_submissions",
                      _amd_sub(1, True), ds, conf)
    assert pair["response"] == "kernel bytes"  # binary -> utf-8 text
    assert "passed" in pair["tags"]
    pair = gd.to_pair("kernelbot", "amd_submissions",
                      _amd_sub(2, False), ds, conf)
    assert "failed" in pair["tags"]


def test_json_array_input(tmp_path):
    f = tmp_path / "kb.json"
    f.write_text(json.dumps([_kb_row(1), _kb_row(2, synthetic=True)]))
    stats = {}
    list(gd.iter_records("kernelbook", "dataset_permissive",
                       f, stats, cfg=CFG))
    assert stats["rows"] == 2


def test_parquet_input(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa
    f = tmp_path / "kb.parquet"
    pq.write_table(pa.Table.from_pylist([_kb_row(1)]), f)
    stats = {}
    rows = list(gd.iter_records("kernelbook", "dataset_permissive",
                              f, stats, cfg=CFG))
    assert stats["rows"] == 1 and rows[0]["python_code"].startswith("import")


# ---------- pair projection ----------

def test_kernelbook_pair_shape():
    ds = gd.dataset_cfg(CFG, "kernelbook")
    conf = gd.config_cfg(CFG, "kernelbook", "dataset_permissive")
    p = gd.to_pair("kernelbook", "dataset_permissive", _kb_row(42),
                   ds, conf)
    assert p["id"] == "kernelbook-dataset_permissive-42"
    assert "python_code" not in p  # projected, not raw
    assert p["response"].startswith("import triton")
    assert "real-repo" in p["tags"]
    # flat-pair contract prepare_corpus.py consumes
    assert set(p) == {"id", "topic", "tags", "sources", "prompt", "response"}


def test_kernelbot_pair_tags_pass_fail():
    ds = gd.dataset_cfg(CFG, "kernelbot")
    conf = gd.config_cfg(CFG, "kernelbot", "nvidia_nvfp4_submissions")
    ok = gd.to_pair("kernelbot", "nvidia_nvfp4_submissions",
                    _flat_sub(1, True), ds, conf)
    bad = gd.to_pair("kernelbot", "nvidia_nvfp4_submissions",
                     _flat_sub(2, False), ds, conf)
    assert "passed" in ok["tags"] and "failed" in bad["tags"]
    assert "nvidia_nvfp4_submissions" in ok["tags"]


def test_pairs_cli(tmp_path):
    f = _write(tmp_path / "subs.jsonl",
               [_flat_sub(1, True), _flat_sub(2, False), _flat_sub(3, True)])
    out = tmp_path / "pairs.jsonl"
    rc = gd.main(["pairs", "kernelbot", "amd_1_1m_competition",
                  "--input", str(f), "--out", str(out)])
    assert rc == 0
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert len(rows) == 3  # failed kept by default
    rc = gd.main(["pairs", "kernelbot", "amd_1_1m_competition",
                  "--input", str(f), "--out", str(out),
                  "--only-passing"])
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert len(rows) == 2


def test_pairs_refuses_pairless_config(tmp_path, capsys):
    # leaderboards is stats/validate-only (no pair projection); pairs must
    # refuse cleanly instead of crashing on conf["pair"], and must not
    # clobber the output file.
    f = _write(tmp_path / "lb.jsonl", [{"id": 1, "name": "x"}])
    out = tmp_path / "lb_pairs.jsonl"
    out.write_text("sentinel\n")
    rc = gd.main(["pairs", "kernelbot", "leaderboards",
                  "--input", str(f), "--out", str(out)])
    assert rc == 2
    assert out.read_text() == "sentinel\n"
    assert "no pair projection" in capsys.readouterr().err


def test_unknown_dataset_and_config():
    with pytest.raises(gd.SchemaError):
        gd.dataset_cfg(CFG, "nope")
    with pytest.raises(gd.SchemaError):
        gd.config_cfg(CFG, "kernelbot", "nope")


def test_configs_cli_lists_all(capsys):
    assert gd.main(["configs"]) == 0
    out = capsys.readouterr().out
    assert "amd_1_1m_competition" in out and "leaderboards" in out


def test_pairs_refuses_same_path_output(tmp_path, capsys):
    f = _write(tmp_path / "subs.jsonl", [_flat_sub(1), _flat_sub(2)])
    before = f.read_text()
    rc = gd.main(["pairs", "kernelbot", "amd_1_1m_competition",
                  "--input", str(f), "--out", str(f)])
    assert rc == 2
    assert f.read_text() == before
    assert "same file" in capsys.readouterr().err
    # aliases by another name: symlink and hardlink
    link = tmp_path / "sym.jsonl"
    link.symlink_to(f)
    hard = tmp_path / "hard.jsonl"
    hard.hardlink_to(f)
    for alias in (link, hard, tmp_path / "." / "subs.jsonl"):
        rc = gd.main(["pairs", "kernelbot", "amd_1_1m_competition",
                      "--input", str(f), "--out", str(alias)])
        assert rc == 2
        assert f.read_text() == before


def test_pairs_strict_failure_keeps_existing_output(tmp_path):
    bad = _flat_sub(2)
    del bad["code"]
    f = _write(tmp_path / "subs.jsonl", [_flat_sub(1), bad])
    out = tmp_path / "pairs.jsonl"
    out.write_text("previous\n")
    rc = gd.main(["pairs", "kernelbot", "amd_1_1m_competition",
                  "--input", str(f), "--out", str(out)])
    assert rc == 2
    assert out.read_text() == "previous\n"
    assert [p.name for p in tmp_path.iterdir()
            if p.name.endswith(".tmp")] == []  # staging file cleaned up
    # no pre-existing output: a failed run must not leave one behind
    new = tmp_path / "new.jsonl"
    rc = gd.main(["pairs", "kernelbot", "amd_1_1m_competition",
                  "--input", str(f), "--out", str(new)])
    assert rc == 2 and not new.exists()
    # success still replaces atomically
    ok = _write(tmp_path / "ok.jsonl", [_flat_sub(1)])
    assert gd.main(["pairs", "kernelbot", "amd_1_1m_competition",
                    "--input", str(ok), "--out", str(out)]) == 0
    assert len(out.read_text().splitlines()) == 1
