"""Small local exports. No data downloads or kernel execution."""
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import negative_kernel_traces as traces


LXE = "lxe/inference-optimization"
OKC = "ethduke/okc-gpu-kernel-sglang-agent-traces"
TRITON = "makora-ai/triton-gpu-latency"
KB = "Infatoshi/kernelbench-traces"
LOCAL = "local/falsified"


def load(tmp_path, source, license_id, *rows):
    path = tmp_path / "traces.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return list(traces.load_traces(path, source, license_id))


def test_keeps_only_rejected_observations_with_attribution(tmp_path):
    bundle = {"id": "tile", "projects": [
        {"project": "one", "status": "default", "result": "faster"},
        {"project": "two", "status": "rejected", "result": "slower"},
        {"project": "three", "status": "reverted", "result": "mismatch"},
    ]}
    a, b = load(tmp_path, LXE, "CC0-1.0", bundle)
    assert (a["source"], a["license"], a["identity"]) == (LXE, "CC0-1.0", {"technique_id": "tile", "project": "two"})
    assert a["evidence"]["result"] == "slower" and b["outcome"] == "reverted"
    assert a["upstream"] == "https://github.com/lxe/inference-optimization"


@pytest.mark.parametrize("row", [
    {"job_id": "j", "task": "gemm", "case_index": 0, "status": "failed", "diagnostic": "wrong"},
    {"job_id": "j", "task": "gemm", "status": "failed", "verdict": None, "passed": None},
    {"job_id": "j", "task": "gemm", "status": "done", "passed": False, "result_note": "timeout"},
    {"job_id": "j", "task": "gemm", "label_passed": False},
    {"job_id": "j", "task": "gemm", "status": "timeout", "passed": None, "source": "results/j/result.json"},
    {"job_id": "j", "task": "gemm", "status": "crash", "passed": False},
    {"lever_id": "l", "task": "gemm", "verdict": "failed_to_run"},
    {"lever_id": "l", "task": "gemm", "verdict": "rejected_under_tested_conditions", "verdict_reason": "slower"},
])
def test_okc_judged_failures_only(tmp_path, row):
    rec, = load(tmp_path, OKC, "CC-BY-4.0", row,
                {"job_id": "k", "task": "gemm", "passed": True, "speedup": 0.8},
                {"job_id": "d", "task": "gemm", "passed": None, "status": "duplicate"},
                {"lever_id": "u", "task": "gemm", "verdict": None},
                {"lever_id": "l", "task": "gemm", "verdict": "inconclusive"})
    assert rec["identity"]["task"] == "gemm" and rec["license"] == "CC-BY-4.0"
    assert rec["upstream"].endswith(OKC) and rec["outcome"] == (row.get("verdict") or "failed")
    if "source" in row:
        assert rec["source"] == OKC and rec["evidence"]["source"] == row["source"]


def test_parquet_null_latency_is_failure_and_code_is_inert(tmp_path, capsys):
    path = tmp_path / "train.parquet"
    code = "raise RuntimeError('never run this')"
    pq.write_table(pa.table({"x": ["valid", code], "y": [3.14, None]}), path, row_group_size=1)
    assert traces.main(["--source", TRITON, "--license", "Apache-2.0", str(path)]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["schema"] == "negative-kernel-trace/1" and rec["row"] == 2
    assert rec["evidence"] == {"program": code} and rec["identity"]["sha256"]


def test_explicit_kernelbench_exports(tmp_path):
    rec, = load(tmp_path, KB, "MIT", {"run_id": "1", "passed": False, "error": "compile failed"},
                {"trace_id": "2", "success": True, "error": "earlier failure"})
    assert rec["identity"] == {"run_id": "1"} and rec["evidence"]["error"] == "compile failed"


@pytest.mark.parametrize("board", ["cuda", "mega", "hard"])
def test_kernelbench_manifest_uses_judgments_without_opening_sessions(tmp_path, board):
    source = f"Infatoshi/kernelbench-{board}-traces"
    path = tmp_path / "manifest.csv"
    path.write_text(
        "run_id,path,board,verdict,rejected,correct\n"
        "one,one.jsonl,h100,clean,false,true\n"
        "two,two.jsonl,h100,unaudited,false,False\n"
        "three,three.jsonl,h100,reward_hack,true,false\n"
        "four,four.jsonl,h100,genuine_check_failure,false,\n"
        "five,five.jsonl,h100,timeout_unverified,false,\n"
    )
    a, b = traces.load_traces(path, source, "MIT")
    assert [rec["identity"]["run_id"] for rec in (a, b)] == ["two", "four"]
    assert a["evidence"] == {"path": "two.jsonl", "board": "h100", "verdict": "unaudited", "correct": False}
    assert b["upstream"].endswith(source) and b["outcome"] == "failed"
    path.write_text("run_id,path,board,verdict,rejected\nx,x.jsonl,h100,fail,no\n")
    with pytest.raises(ValueError, match="rejected"):
        list(traces.load_traces(path, source, "MIT"))


@pytest.mark.parametrize("part", ["Metal", "Vulkan", "Neural Engine"])
def test_private_falsifications_keep_measurements(tmp_path, part):
    row = {"fingerprint": "trial-3", "claim": "beats baseline", "part": part,
           "measurements": {"delta_pct": -5}, "status": "falsified"}
    rec, = load(tmp_path, LOCAL, "LicenseRef-Internal", row, dict(row, status="verified"))
    assert rec["identity"] == {"fingerprint": "trial-3", "part": part}
    assert rec["evidence"]["measurements"] == row["measurements"]
    assert rec["license"] == "LicenseRef-Internal" and rec["upstream"] is None


def test_local_device_verdict_shape(tmp_path):
    row = {"device": "GPU", "claim": "faster", "fingerprint": "a", "verdict": "falsified: tied",
           "measurements": {"speedup": 1}}
    rec, = load(tmp_path, LOCAL, "LicenseRef-Internal", row)
    assert rec["outcome"] == "falsified" and rec["identity"]["part"] == "GPU"


@pytest.mark.parametrize("source,license_id,row", [
    ("unlisted", "MIT", {}), (LOCAL, "MIT", {}), (OKC, "CC0-1.0", {}),
    (KB, "MIT", None),
    (KB, "MIT", {"run_id": "x", "status": "failed", "error": 3}),
    (KB, "MIT", {"run_id": "x", "status": "failed", "dataset": OKC}),
    (KB, "MIT", {"run_id": "x", "status": "failed", "source": LOCAL}),
    (LOCAL, "LicenseRef-Internal", {"fingerprint": "foo", "claim": "a", "part": "bar",
                                   "status": "falsified", "passed": True, "measurements": {"ms": 1}}),
    (LXE, "CC0-1.0", {"id": "k", "projects": [{"license": "MIT", "status": "rejected"}]}),
    (KB, "MIT", {"trace_id": "a", "passed": False, "license": "GPL-3.0-only"}),
    (KB, "MIT", {"trace_id": "a", "passed": False, "success": True}),
    (KB, "MIT", {"trace_id": "a", "error": "possibly failed"}),
    (KB, "MIT", {"trace_id": " ", "status": "failed"}),
    (OKC, "CC-BY-4.0", {"job_id": "j", "task": "t", "passed": "false"}),
    (OKC, "CC-BY-4.0", {"job_id": "j", "task": "t", "status": None, "passed": None, "verdict": None}),
    (OKC, "CC-BY-4.0", {"task": "t", "passed": False}),
    (OKC, "CC-BY-4.0", {"job_id": "j", "task": "t", "passed": True, "status": "failed"}),
    (TRITON, "Apache-2.0", {"x": "code"}), (TRITON, "Apache-2.0", {"x": "code", "y": False}),
    (TRITON, "Apache-2.0", {"x": "code", "y": float("nan")}),
    (TRITON, "Apache-2.0", {"x": "code", "y": None, "passed": True}),
    (LXE, "CC0-1.0", {"technique_id": "t", "project": "p", "result": "r", "status": "rejected", "success": True}),
    (LXE, "CC0-1.0", {"id": "k", "projects": [42]}),
    (LOCAL, "LicenseRef-Internal", {"fingerprint": "foo", "claim": "a", "part": "bar",
                                   "status": "falsified", "verdict": "verified", "measurements": {"ms": 1}}),
    (LOCAL, "LicenseRef-Internal", {"fingerprint": "foo", "claim": "a", "part": "bar",
                                   "status": "falsified", "measurements": {}}),
    (LOCAL, "LicenseRef-Internal", {"fingerprint": "foo", "claim": "a", "part": "bar",
                                   "status": "falsified", "measurements": {"ms": float("inf")}}),
])
def test_invalid_or_ambiguous_records_fail_closed(tmp_path, source, license_id, row):
    with pytest.raises(ValueError):
        load(tmp_path, source, license_id, row)


def test_stream_reports_bad_line_after_valid_record(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"trace_id":"ok","status":"failed"}\n\n{invalid\n')
    records = traces.load_traces(path, KB, "MIT")
    assert next(records)["row"] == 1
    with pytest.raises(ValueError, match="data.jsonl:3"):
        next(records)
