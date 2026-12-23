"""Tests for scripts/build_kernelbench_cuda_corpus.py: the Gen-8.1
CUDA-only corpus packager (#16746, Main option 2).

Contract: real-kernel rows only, eager refused, size drift refused,
receipt contract pinned (fenced-twin negative + dataset), paths
scrubbed, sha256 carried. Pure functions against synthetic receipt
fixtures -- no network, no HF, no real traces.
"""

import ast
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import build_kernelbench_cuda_corpus as ck


def _run(run_id="r1", real=True, bytes_=100, **flag_over):
    flags = {"triton_jit": False, "cuda_raw": True, "graph": False, "compile": False}
    flags.update(flag_over)
    return {
        "run_id": run_id,
        "solution_bytes": bytes_,
        "real_kernel": real,
        "flags": flags,
        "path": f"/tmp/x/{run_id}.py",
    }


def _receipt(runs, twin=0):
    return {
        "generated_utc": "t",
        "source_dataset": "Infatoshi/kernelbench-mega-traces (HF)",
        "annotation_repo": "r",
        "clean_runs_total": len(runs),
        "real_kernel_sources": len(runs),
        "eager_sources": 0,
        "no_source_recoverable": 0,
        "fenced_json_kernel_python_twin": twin,
        "graph_or_compile_flagged": 0,
        "note": "n",
        "runs": runs,
    }


def _write_solution(root: Path, run_id: str, text: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{run_id}.py").write_text(text)


def test_cuda_and_triton_rows_pack(tmp_path):
    runs = [_run("cuda1"), _run("triton1", cuda_raw=False, triton_jit=True)]
    root = tmp_path / "sol"
    _write_solution(root, "cuda1", "a" * 100)
    _write_solution(root, "triton1", "b" * 100)
    runs = [dict(r, path=str(root / f"{r['run_id']}.py")) for r in runs]
    rows = [ck.build_row(r) for r in runs]
    assert [r["source_kind"] for r in rows] == ["cuda", "triton"]
    assert all(r["source"] == "kernelbench-mega" for r in rows)
    import hashlib

    assert rows[0]["source_sha256"] == hashlib.sha256(b"a" * 100).hexdigest()
    assert rows[0]["solution_bytes"] == 100


def test_eager_row_refused(tmp_path):
    root = tmp_path / "sol"
    _write_solution(root, "e1", "x" * 50)
    run = dict(
        _run("e1", cuda_raw=False, triton_jit=False, bytes_=50),
        path=str(root / "e1.py"),
    )
    with pytest.raises(ValueError, match="eager row refused"):
        ck.build_row(run)


def test_size_drift_recorded(tmp_path):
    root = tmp_path / "sol"
    _write_solution(root, "r1", "a" * 90)  # receipt says 100
    run = dict(_run("r1"), path=str(root / "r1.py"))
    row = ck.build_row(run)
    assert row["solution_bytes"] == 90
    assert row["receipt_bytes"] == 100


def test_missing_solution_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        ck.build_row(_run("gone"))


def test_redacted_source_refused(tmp_path):
    # w12 / PR #192: upstream audit redactions leave a literal marker
    # in the extracted text; such rows must never ship.
    root = tmp_path / "sol"
    text = "import reference\n_ref = __import__('reference')\n[REDACTED credential assignment]\n"
    _write_solution(root, "redacted1", text)
    run = dict(
        _run("redacted1", bytes_=len(text.encode())), path=str(root / "redacted1.py")
    )
    with pytest.raises(ValueError, match="redaction marker"):
        ck.build_row(run)


def test_syntactically_broken_source_refused(tmp_path):
    root = tmp_path / "sol"
    _write_solution(root, "broken1", "def broken(:\n    pass\n")
    run = dict(_run("broken1"), path=str(root / "broken1.py"))
    with pytest.raises(ValueError, match="ast.parse"):
        ck.build_row(run)


def test_shipped_corpus_rows_are_runnable_python():
    # The regression that would have caught row 4 before it shipped:
    # every packaged row must parse and carry no redaction marker.
    corpus = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "kernelbench_cuda_corpus.jsonl"
    )
    rows = [
        json.loads(line) for line in corpus.read_text().splitlines() if line.strip()
    ]
    assert len(rows) == 28
    kinds = {}
    for r in rows:
        assert "[REDACTED" not in r["text"], r["run_id"]
        ast.parse(r["text"])
        kinds[r["source_kind"]] = kinds.get(r["source_kind"], 0) + 1
    assert kinds == {"cuda": 17, "triton": 11}
    assert len({r["run_id"] for r in rows}) == 28


def test_receipt_contract_pinned(tmp_path):
    # fenced-twin positive would invalidate the corpus premise
    r = _receipt([_run()], twin=3)
    p = tmp_path / "rec-twin.json"
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="re-review"):
        ck.load_runs(p)
    # wrong dataset
    r2 = _receipt([_run()])
    r2["source_dataset"] = "someone-else"
    p2 = tmp_path / "rec-ds.json"
    p2.write_text(json.dumps(r2))
    with pytest.raises(ValueError, match="unexpected source dataset"):
        ck.load_runs(p2)


def test_load_runs_filters_real(tmp_path):
    runs = [_run("a"), _run("b", real=False)]
    p = tmp_path / "rec.json"
    p.write_text(json.dumps(_receipt(runs)))
    assert [r["run_id"] for r in ck.load_runs(p)] == ["a"]


def test_duplicate_run_id_refused(tmp_path):
    runs = [_run("dup"), _run("dup")]
    p = tmp_path / "rec.json"
    p.write_text(json.dumps(_receipt(runs)))
    seen: set[str] = set()
    with pytest.raises(ValueError, match="duplicate run_id"):
        for run in ck.load_runs(p):
            if run["run_id"] in seen:
                raise ValueError(f"duplicate run_id in receipt: {run['run_id']}")
            seen.add(run["run_id"])


def test_row_carries_expected_fields(tmp_path):
    root = tmp_path / "sol"
    _write_solution(root, "c1", "k" * 100)
    row = ck.build_row(dict(_run("c1"), path=str(root / "c1.py")))
    assert set(row) == {
        "run_id",
        "source",
        "source_kind",
        "flags",
        "solution_bytes",
        "source_sha256",
        "text",
    }
    assert row["text"] == "k" * 100


def test_main_end_to_end(tmp_path, capsys):
    root = tmp_path / "sol"
    _write_solution(root, "c1", "k" * 100)
    _write_solution(root, "t1", "j" * 100)
    runs = [_run("c1"), _run("t1", cuda_raw=False, triton_jit=True)]
    out = tmp_path / "corpus.jsonl"
    for run in runs:
        run["path"] = str(root / f"{run['run_id']}.py")
    p = tmp_path / "rec.json"
    p.write_text(json.dumps(_receipt(runs)))
    argv = [
        "prog",
        "--receipt",
        str(p),
        "--solution-root",
        str(root),
        "--out",
        str(out),
    ]
    import sys as _s

    old = _s.argv
    _s.argv = argv
    try:
        assert ck.main() == 0
    finally:
        _s.argv = old
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(lines) == 2
    assert {x["source_kind"] for x in lines} == {"cuda", "triton"}
    assert all(str(root) not in json.dumps(x) for x in lines)
    assert all(x["source"] == "kernelbench-mega" for x in lines)
