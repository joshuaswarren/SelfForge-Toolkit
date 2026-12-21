"""OptBench-v5 HF packager: schema validator, multi-file export, dataset card (#15594/#15615)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import optbench_v5 as v5  # noqa: E402
import optbench_v5_hf as hf  # noqa: E402


def _valid_row() -> dict:
    return v5.load_tasks_v5()[0].to_public_row()


# ------------------------------------------------------------- row schema

def test_validate_task_row_accepts_canonical_rows():
    for t in v5.load_tasks_v5():
        assert hf.validate_task_row(t.to_public_row()) == [], t.task_id


def test_validate_task_row_flags_every_schema_break():
    row = _valid_row()
    assert hf.validate_task_row(row) == []

    cases = [
        ("task_id", "v5-cfm-001"),        # private prefix in a public row
        ("task_id", "not-an-id"),
        ("tier", "bogus_tier"),
        ("family", "not_a_family"),
        ("variant", 6),
        ("variant", "0"),
        ("regime", ""),
        ("inputs", []),
        ("dtypes", "fp32"),
        ("shapes_json", "not json"),
        ("tolerance", 0),
        ("min_speedup", -1.0),
        ("vram_mult", "16"),
        ("spec", ""),
        ("prompt", "   "),
        ("ref_impl", "def not_forward():"),
        ("bench_impl", ""),
        ("input_meta", []),
        ("split", "private_confirm_manifest"),
    ]
    for key, bad in cases:
        broken = dict(row)
        broken[key] = bad
        issues = hf.validate_task_row(broken)
        assert issues, f"expected an issue for {key}={bad!r}"
        assert any(key in i for i in issues)

    # arity mismatch: shapes must line up with inputs/dtypes
    broken = dict(row)
    broken["shapes_json"] = json.dumps([[4, 4]])
    assert any("arity" in i for i in hf.validate_task_row(broken))

    # right arity, but a zero dim inside one shape
    shapes = json.loads(row["shapes_json"])
    shapes[0][-1] = 0
    broken = dict(row)
    broken["shapes_json"] = json.dumps(shapes)
    assert any("shapes_json" in i for i in hf.validate_task_row(broken))


def test_validate_result_row_enforces_solve_accounting():
    good = {"task_id": "v5-pub-001", "solved": True, "prompt_tokens": 300,
            "completion_tokens": 120, "reasoning_tokens": 20, "total_tokens": 420,
            "wall_s": 1.1, "gen_s": 0.6}
    assert hf.validate_result_row(good) == []
    good2 = {"task_id": "v5-pub-002", "verdict": "fail", "wall_s": 0.0}
    assert hf.validate_result_row(good2) == []

    assert hf.validate_result_row({"task_id": "v5-cfm-001", "solved": True})
    assert hf.validate_result_row({"task_id": "v5-pub-001"})          # no outcome
    assert hf.validate_result_row({"task_id": "v5-pub-001", "solved": "yes"})
    assert hf.validate_result_row({"task_id": "v5-pub-001", "solved": True,
                                   "total_tokens": 10, "prompt_tokens": 20,
                                   "completion_tokens": 5})
    assert hf.validate_result_row({"task_id": "v5-pub-001", "solved": True, "wall_s": -0.1})
    assert hf.validate_result_row({"task_id": "v5-pub-001", "solved": True,
                                   "prompt_tokens": 1.5})


# ------------------------------------------------------- whole-file replay

def test_validate_public_jsonl_replays_the_pinned_table(tmp_path):
    rec = v5.export_public_jsonl(v5.load_tasks_v5(), tmp_path / "pub.jsonl")
    check = hf.validate_public_jsonl(tmp_path / "pub.jsonl")
    assert check["ok"] and check["issues"] == []
    assert check["rows"] == 180
    assert check["manifest_sha256"] == v5.PUBLIC_MANIFEST_SHA256
    assert check["sha256"] == rec["sha256"]


def test_validate_public_jsonl_catches_drift_duplicates_and_missing(tmp_path):
    rows = [t.to_public_row() for t in v5.load_tasks_v5()]

    tampered = [dict(r) for r in rows]
    tampered[3]["tolerance"] = 9.9
    p = tmp_path / "tampered.jsonl"
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in tampered))
    check = hf.validate_public_jsonl(p)
    assert not check["ok"]
    assert any("differs from the pinned table" in i for i in check["issues"])

    dup = rows + [rows[0]]
    p2 = tmp_path / "dup.jsonl"
    p2.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in dup))
    check2 = hf.validate_public_jsonl(p2)
    assert not check2["ok"]
    assert any("duplicate" in i for i in check2["issues"])

    p3 = tmp_path / "short.jsonl"
    p3.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows[:10]))
    check3 = hf.validate_public_jsonl(p3)
    assert not check3["ok"]
    assert any("missing" in i for i in check3["issues"])

    p4 = tmp_path / "broken.jsonl"
    p4.write_text('{"task_id": "v5-pub-001"\nnot json\n')
    assert not hf.validate_public_jsonl(p4)["ok"]

    assert not hf.validate_public_jsonl(tmp_path / "nope.jsonl")["ok"]


# ------------------------------------------------------------ multi-file

def test_export_hf_dataset_multifile_layout_and_manifest(tmp_path):
    rec = hf.export_hf_dataset(tmp_path / "ds")
    assert rec["tasks"] == 180 and rec["validation_ok"] is True
    out = tmp_path / "ds"
    assert (out / "data" / "public_benchmark.jsonl").is_file()
    assert (out / "README.md").is_file()
    assert (out / "MANIFEST.json").is_file()

    t0 = v5.load_tasks_v5()[0]
    tdir = out / "tasks" / t0.task_id
    for name in hf.TASK_FILE_SET:
        assert (tdir / name).is_file(), name
    meta = json.loads((tdir / "meta.json").read_text())
    assert meta["task_id"] == t0.task_id and meta["files"] == list(hf.TASK_FILE_SET)
    assert "prompt" not in meta and "ref_impl" not in meta  # those live in their own files
    assert (tdir / "prompt.md").read_text().strip() == v5.task_prompt_v5(t0).strip()
    assert "def forward(" in (tdir / "ref_impl.py").read_text()

    # MANIFEST covers every emitted file with a correct sha256
    man = json.loads((out / "MANIFEST.json").read_text())
    rels = {str(f.relative_to(out)) for f in out.rglob("*") if f.is_file() and f.name != "MANIFEST.json"}
    assert set(man["files"]) == rels
    for rel, sha in man["files"].items():
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == sha

    # every one of the 180 tasks got its own directory
    assert len(list((out / "tasks").iterdir())) == 180


def test_export_is_deterministic(tmp_path):
    r1 = hf.export_hf_dataset(tmp_path / "a")
    r2 = hf.export_hf_dataset(tmp_path / "b")
    assert r1["data_sha256"] == r2["data_sha256"]
    assert (tmp_path / "a/README.md").read_bytes() == (tmp_path / "b/README.md").read_bytes()
    assert (tmp_path / "a/MANIFEST.json").read_bytes() == (tmp_path / "b/MANIFEST.json").read_bytes()


def test_export_never_writes_private_rows(tmp_path):
    private = [v5.TaskV5(task_id="v5-cfm-001", tier=v5.TIERS[0], family="x",
                         variant=0, regime="r", inputs=("x",), dtypes=("fp32",),
                         shapes=((4, 4),), tolerance=1e-4, min_speedup=1.5,
                         vram_mult=16.0, spec="s", ref_impl="def forward(x): return x",
                         bench_impl="def forward(x): return x",
                         split=v5.PRIVATE_CONFIRM_SPLIT)]
    with pytest.raises(PermissionError):
        hf.export_hf_dataset(tmp_path / "ds", tasks=private)


# ------------------------------------------------------------ dataset card

def test_dataset_card_frontmatter_and_content():
    tasks = v5.load_tasks_v5()
    card = hf.build_dataset_card(tasks, data_sha256="d" * 64, manifest_sha256="m" * 64)
    assert card.startswith("---\n")
    fm = card.split("---\n")[1]
    assert f"license: {hf.LICENSE_ID}" in fm
    assert "pretty_name: OptBench-v5" in fm
    assert "data_files: data/public_benchmark.jsonl" in fm
    for key in ("task_id", "tier", "family", "shapes_json", "prompt", "ref_impl"):
        assert f"name: {key}" in fm
    assert "| `moe_routed_combine` | 36 |" in card
    assert "tokens to solve" in card and "wall_s" in card
    assert "v5-cfm-" in card  # documents the private split's exclusion
    assert "m" * 64 in card and "d" * 64 in card


# --------------------------------------------------------------------- CLI

def test_cli_export_and_validate(tmp_path, capsys):
    rc = hf.main(["--export", str(tmp_path / "ds")])
    assert rc == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["validation_ok"] and rec["tasks"] == 180

    rc = hf.main(["--validate", str(tmp_path / "ds/data/public_benchmark.jsonl")])
    assert rc == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["ok"] and rec["rows"] == 180

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"task_id": "bogus"}\n')
    assert hf.main(["--validate", str(bad)]) == 1
