"""Parallel gate path for the Gen-8 packer: byte-identical outputs, any worker count (#17938 Track 1)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import gen8_shard_packager as pkg  # noqa: E402

from test_gen8_shard_packager import (  # noqa: E402
    _jsonl,
    _row,
)

# ---------------------------------------------------------------- helpers


def _corpus(tmp_path: Path, n: int = 48) -> Path:
    """Mixed-outcome harvest corpus: wins, masked, budgeted, private-split."""
    rows = []
    for i in range(n):
        roll = i % 8
        kw: dict = {}
        if roll == 1:
            kw["platform_failure"] = True
        elif roll == 2:
            kw["out_of_budget"] = True
        elif roll == 3:
            kw["task_id"] = f"v5-cfm-t-{i}"
        elif roll == 5:
            kw["gpu"] = "Apple M4"
            kw["target_arch"] = "vulkan"
        rows.append(_row(f"par-{i:04d}", **kw))
    return _jsonl(tmp_path / "traces.jsonl", rows)


def _digest_tree(out: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes()
            for p in sorted(out.iterdir()) if p.is_file()}


def _pack(traces: Path, base: Path, tag: str, workers: int,
          shards: int = 3) -> tuple[Path, dict[str, bytes]]:
    out = base / f"out-{tag}"
    pkg.package([traces], out, shard_count=shards, workers=workers)
    return out, _digest_tree(out)


# ---------------------------------------------------------------- byte equality


def test_parallel_matches_serial_byte_for_byte(tmp_path):
    traces = _corpus(tmp_path, 64)
    out1, d1 = _pack(traces, tmp_path, "serial", 1)
    out4, d4 = _pack(traces, tmp_path, "par4", 4)
    assert set(d1) == set(d4)
    assert d1 == d4
    m1 = json.loads((out1 / "shard-manifest.json").read_text())
    m4 = json.loads((out4 / "shard-manifest.json").read_text())
    assert m1 == m4
    assert m1["counts"]["trace_rows"] == 64
    assert m1["counts"]["scored"] > 0
    assert m1["counts"]["skipped"] > 0
    # Skip accounting is preserved identically (order and reasons).
    assert m1["skipped_rows"] == m4["skipped_rows"]


def test_two_workers_and_shard_matrix_stay_deterministic(tmp_path):
    traces = _corpus(tmp_path, 40)
    _, d2 = _pack(traces, tmp_path, "w2", 2, shards=1)
    _, d2b = _pack(traces, tmp_path, "w2b", 2, shards=1)
    _, d8 = _pack(traces, tmp_path, "w8", 8, shards=5)
    assert d2 == d2b
    _, d1 = _pack(traces, tmp_path, "w1s5", 1, shards=5)
    assert d1 == d8


# ---------------------------------------------------------------- API surface


def test_workers_below_one_is_refused(tmp_path):
    traces = _corpus(tmp_path, 4)
    with pytest.raises(ValueError, match="workers"):
        pkg.package([traces], tmp_path / "bad", workers=0)


def test_empty_input_with_workers_is_clean(tmp_path):
    traces = _jsonl(tmp_path / "empty.jsonl", [])
    out = tmp_path / "out-empty"
    m = pkg.package([traces], out, workers=8)
    assert m["counts"]["trace_rows"] == 0
    assert m["counts"]["scored"] == 0


def test_staging_receipt_crosscheck_survives_parallel_path(tmp_path):
    traces = _corpus(tmp_path, 16)
    staging = tmp_path / "staging"
    staging.mkdir()
    # Package once serially, harvest the win ids, then compare parallel.
    out1, _ = _pack(traces, tmp_path, "ref", 1)
    m1 = json.loads((out1 / "shard-manifest.json").read_text())
    grpo = out1 / m1["files"][1] if len(m1["files"]) > 1 else None
    if grpo is None:
        return
    for line in grpo.read_text().splitlines():
        row = json.loads(line)
        if row.get("reward") == 1.0:
            staging.joinpath(f"{row['trace_id']}.json").write_text("{}")
    out_par, _ = _pack(traces, tmp_path, "par", 3)
    m_par = json.loads((out_par / "shard-manifest.json").read_text())
    assert m_par["wins_missing_staged_receipt"] == m1["wins_missing_staged_receipt"]


# ---------------------------------------------------------------- bench script


def test_bench_script_reports_and_proves_equality(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import bench_gen8_pack_parallel as bench  # noqa: E402

    corpus = bench.build_corpus(24, seed=17309)
    assert len(corpus) == 24
    assert corpus[0]["trace_id"] == "bench-000000"
    traces = _jsonl(tmp_path / "bench.jsonl",
                    [{k: v for k, v in r.items()} for r in corpus])
    out_s = tmp_path / "b-serial"
    out_p = tmp_path / "b-parallel"
    pkg.package([traces], out_s, workers=1)
    pkg.package([traces], out_p, workers=2)
    assert _digest_tree(out_s) == _digest_tree(out_p)
