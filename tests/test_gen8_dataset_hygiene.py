"""Tests for scripts/gen8_dataset_hygiene.py — Gen-8 trace dedup + contamination gate.

Run: python3 -m pytest tests/test_gen8_dataset_hygiene.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gen8_dataset_hygiene as hy  # noqa: E402

SECRET_PHRASE = ("the rotary position embedding applies a fixed rotation "
                 "matrix to each pair of query and key channels before "
                 "the attention dot product")


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _traces(tmp_path: Path, rows: list[dict]) -> Path:
    return _write_jsonl(tmp_path / "traces.jsonl", rows)


def _bench(tmp_path: Path, rows: list[dict], name="bench") -> dict:
    p = _write_jsonl(tmp_path / f"{name}.jsonl", rows)
    return {name: hy.load_bench(p)}


def _benches(tmp_path: Path) -> dict:
    return _bench(tmp_path, [
        {"task_id": "v5-pub-001", "prompt": SECRET_PHRASE,
         "ref_impl": "def forward(x): return x"},
        {"task_id": "canary-07", "prompt": "write fizzbuzz in python"},
    ])


# ---------------------------------------------------------------------------
# dedup

def test_exact_dedup_first_copy_wins(tmp_path):
    rows = [
        {"prompt": "optimize softmax"},
        {"prompt": "  OPTIMIZE   SOFTMAX "},        # same after normalization
        {"prompt": "different task entirely"},
    ]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path))
    c = rep["counts"]
    assert c["input"] == 3 and c["exact_duplicates"] == 1 and c["clean"] == 2
    assert rep["quarantine"][0]["reason"] == "exact-duplicate"
    kept = [r["prompt"] for r in rep["clean"]]
    assert kept == ["optimize softmax", "different task entirely"]


def test_near_dedup_drops_near_identical_suffix(tmp_path):
    base = "kernel improvement " + " ".join(f"tok{i}" for i in range(50))
    near = base + " tok50 tok51"                     # ~94% shingle overlap
    far = "completely unrelated " + " ".join(f"other{i}" for i in range(50))
    rows = [{"prompt": base}, {"prompt": near}, {"prompt": far}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path))
    c = rep["counts"]
    assert c["near_duplicates"] == 1 and c["clean"] == 2
    assert rep["quarantine"][0]["reason"] == "near-duplicate"
    assert rep["quarantine"][0]["row"]["prompt"] == near  # earliest wins


def test_no_near_dedup_flag(tmp_path):
    base = "kernel improvement " + " ".join(f"tok{i}" for i in range(50))
    near = base + " tok50 tok51"
    rows = [{"prompt": base}, {"prompt": near}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path),
                         near_dedup=False)
    assert rep["counts"]["clean"] == 2


# ---------------------------------------------------------------------------
# contamination

def test_ngram_contamination_is_flagged(tmp_path):
    rows = [
        {"trace_id": "t1", "prompt": f"the task: {SECRET_PHRASE} verbatim"},
        {"trace_id": "t2", "prompt": "an honest kernel attempt"},
    ]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path))
    c = rep["counts"]
    assert c["contaminated"] == 1 and c["clean"] == 1
    hit = rep["contamination"][0]
    assert hit["index"] == 0
    assert hit["hits"][0]["bench"] == "bench"
    assert hit["hits"][0]["matched_grams"] >= 1
    assert hit["hits"][0]["sample_grams"]            # provenance samples recorded
    assert rep["benches"]["bench"]["hits"] == 1


def test_task_id_collision_is_flagged_even_without_text_overlap(tmp_path):
    rows = [{"task_id": "V5-PUB-001", "prompt": "totally unrelated text here"}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path))
    assert rep["counts"]["contaminated"] == 1
    assert rep["contamination"][0]["hits"][0]["task_id_hit"] == ["v5-pub-001"]


def test_short_overlap_below_ngram_floor_is_clean(tmp_path):
    # shares "rotary position embedding applies" (5 words) — under the 13-gram firewall
    rows = [{"prompt": "the rotary position embedding applies everywhere now"}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path))
    assert rep["counts"]["contaminated"] == 0 and rep["counts"]["clean"] == 1


def test_bench_v5_registry_loads(tmp_path):
    b = hy.bench_v5()
    assert b["docs"] == 180 * 4 and len(b["ids"]) == 180 and len(b["grams"]) > 0


def test_bench_v5_catches_a_v5_prompt_leak(tmp_path):
    import optbench_v5 as v5
    leaked = v5.load_tasks_v5()[0].to_public_row()["prompt"]
    rows = [{"trace_id": "leak", "prompt": leaked + " again please"}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)],
                         {"optbench-v5": hy.bench_v5()})
    assert rep["counts"]["contaminated"] == 1
    assert rep["contamination"][0]["hits"][0]["bench"] == "optbench-v5"


def test_bench_v5h_registry_loads(tmp_path):
    b = hy.bench_v5h()
    assert b["docs"] == 42 * 4 and len(b["ids"]) == 42


def test_bench_v5h_catches_a_heldout_spec_leak(tmp_path):
    """A trace quoting a held-out task's spec is flagged — field-level grams
    reach past the to_public_row split firewall."""
    import optbench_v5h as v5h
    leaked = v5h.load_tasks_v5h()[0].spec
    rows = [{"trace_id": "leak", "prompt": leaked + " now solve it"}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)],
                         {"optbench-v5h": hy.bench_v5h()})
    assert rep["counts"]["contaminated"] == 1
    assert rep["contamination"][0]["hits"][0]["bench"] == "optbench-v5h"


# ---------------------------------------------------------------------------
# outputs + cli

def test_write_outputs_layout(tmp_path):
    rows = [{"prompt": "keep me"}, {"prompt": f"leak: {SECRET_PHRASE}"}]
    rep = hy.run_hygiene([_traces(tmp_path, rows)], _benches(tmp_path))
    hy.write_outputs(rep, tmp_path / "out")
    clean = (tmp_path / "out" / "clean.jsonl").read_text()
    quarantine = (tmp_path / "out" / "quarantine.jsonl").read_text()
    assert '"keep me"' in clean and "leak" not in clean
    assert '"contamination"' in quarantine and '"leak:' in quarantine
    receipt = json.loads((tmp_path / "out" / "report.json").read_text())
    assert receipt["schema"] == hy.SCHEMA
    assert "clean" not in receipt and "quarantine" not in receipt  # rows live in jsonl
    assert receipt["benches"]["bench"]["grams_sha256"]


def test_main_exit_codes(tmp_path):
    clean = _traces(tmp_path, [{"prompt": "honest row only"}])
    dirty = _write_jsonl(tmp_path / "dirty.jsonl", [{"prompt": SECRET_PHRASE}])
    bench_file = _write_jsonl(tmp_path / "b.jsonl",
                              [{"task_id": "x", "prompt": SECRET_PHRASE}])
    assert hy.main(["--traces", str(clean), "--bench", f"b:{bench_file}",
                    "--out-dir", str(tmp_path / "o1")]) == 0
    assert hy.main(["--traces", str(dirty), "--bench", f"b:{bench_file}",
                    "--out-dir", str(tmp_path / "o2")]) == 1


def test_glob_expansion(tmp_path):
    _write_jsonl(tmp_path / "a.jsonl", [{"prompt": "row a"}])
    _write_jsonl(tmp_path / "b.jsonl", [{"prompt": "row b"}])
    found = hy._expand([str(tmp_path / "*.jsonl")])
    assert {p.name for p in found} == {"a.jsonl", "b.jsonl"}
