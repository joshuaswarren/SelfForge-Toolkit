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

    # Receipts may name any v5 namespace — holdout and private-confirm runs
    # produce result rows too; the pub-only firewall lives on task rows.
    assert hf.validate_result_row({"task_id": "v5-cfm-001", "solved": True}) == []
    assert hf.validate_result_row({"task_id": "v5-hld-007", "verdict": "pass"}) == []
    assert hf.validate_result_row({"task_id": "v5-hld-042", "verdict": "fail"}) == []
    # ...but an unknown namespace is still rejected.
    assert hf.validate_result_row({"task_id": "v5-zzz-001", "solved": True})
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
    assert f"path: data/{hf.PARQUET_NAME}" in fm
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


# ------------------------------------------------- HF publish surface (post-mortem)

def test_dataset_card_has_no_em_dashes():
    """HF dataset cards must be plain ASCII prose."""
    card = hf.build_dataset_card(
        v5.load_tasks_v5(), data_sha256="d" * 64, manifest_sha256="m" * 64)
    assert "\u2014" not in card
    assert "\u2013" not in card


def test_export_writes_license_and_parquet(tmp_path):
    hf.export_hf_dataset(tmp_path / "ds", v5.load_tasks_v5()[:5])
    ds = tmp_path / "ds"
    lic = (ds / "LICENSE").read_text()
    assert "Apache License" in lic and "Version 2.0" in lic
    parquet = ds / "data" / hf.PARQUET_NAME
    assert parquet.is_file() and parquet.stat().st_size > 0
    manifest = json.loads((ds / "MANIFEST.json").read_text())
    assert "LICENSE" in manifest["files"]
    assert f"data/{hf.PARQUET_NAME}" in manifest["files"]


def test_parquet_schema_matches_declared_features(tmp_path):
    """Every column in the parquet must match the YAML dtype declared in the card."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    yaml = pytest.importorskip("yaml")
    hf.export_hf_dataset(tmp_path / "ds", v5.load_tasks_v5()[:5])
    ds = tmp_path / "ds"
    table = pq.read_table(ds / "data" / hf.PARQUET_NAME)
    fm = yaml.safe_load((ds / "README.md").read_text().split("---\n")[1])
    declared = {}
    for feat in fm["dataset_info"]["features"]:
        dtype = feat.get("dtype")
        if dtype is None and "list" in feat:
            dtype = "list<string>"
        declared[feat["name"]] = dtype
    assert set(declared) == set(table.schema.names)
    for field in table.schema:
        declared_dtype = declared[field.name]
        if declared_dtype.startswith("list<"):
            assert pa.types.is_list(field.type), field.name
        else:
            assert field.type == pa.type_for_alias(declared_dtype), (
                f"{field.name}: parquet {field.type} != declared {declared_dtype}")


_VALID_HF_DTYPES = {
    "bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
    "uint64", "float16", "float32", "float64", "string", "large_string",
    "binary", "date32", "date64", "time32", "time64", "timestamp",
    "json", "audio", "image", "video",
}


def test_card_features_use_only_valid_hf_dtypes():
    """Regression: `dtype: struct` / `list[string]` crashed load_dataset on publish."""
    yaml = pytest.importorskip("yaml")
    card = hf.build_dataset_card(
        v5.load_tasks_v5(), data_sha256="d" * 64, manifest_sha256="m" * 64)
    fm = yaml.safe_load(card.split("---\n")[1])
    for feat in fm["dataset_info"]["features"]:
        dtype = feat.get("dtype")
        if dtype is None:
            assert "list" in feat, f"{feat['name']}: no dtype/list declared"
            assert feat["list"] in _VALID_HF_DTYPES, feat
        else:
            assert dtype in _VALID_HF_DTYPES, (
                f"{feat['name']}: '{dtype}' is not a datasets feature dtype")


def test_card_dataset_info_parses_through_datasets(tmp_path):
    """The hub path: DatasetCard -> DatasetInfosDict must parse with no TypeError."""
    card_mod = pytest.importorskip("huggingface_hub")
    info_mod = pytest.importorskip("datasets.info")
    hf.export_hf_dataset(tmp_path / "ds", v5.load_tasks_v5()[:5])
    card = card_mod.DatasetCard.load(str(tmp_path / "ds" / "README.md"))
    infos = info_mod.DatasetInfosDict.from_dataset_card_data(card.data)
    feats = infos["default"].features
    assert feats["input_meta"].dtype == "string"
    assert feats["variant"].dtype == "int32"
    assert feats["inputs"].feature.dtype == "string"
    assert infos["default"].splits["public_benchmark"].num_examples == 5


def test_load_dataset_reads_exported_parquet(tmp_path):
    """datasets.load_dataset on the exported shard returns typed rows."""
    datasets = pytest.importorskip("datasets")
    hf.export_hf_dataset(tmp_path / "ds", v5.load_tasks_v5()[:5])
    parquet = tmp_path / "ds" / "data" / hf.PARQUET_NAME
    ds = datasets.load_dataset(
        "parquet", data_files={"public_benchmark": str(parquet)})
    table = ds["public_benchmark"]
    assert table.num_rows == 5
    row = table[0]
    assert row["task_id"].startswith("v5-pub-")
    assert row["split"] == "public_benchmark"
    assert json.loads(row["input_meta"]) == {} or isinstance(
        json.loads(row["input_meta"]), dict)


# ------------------------------------- malformed input is a report, not a crash

@pytest.mark.parametrize("raw,kind", [("[1, 2]", "list"), ("42", "int"), ('"text"', "str"),
                                      ("null", "NoneType"), ("true", "bool")])
def test_validate_public_jsonl_names_a_line_that_is_not_an_object(tmp_path, raw, kind):
    rows = [t.to_public_row() for t in v5.load_tasks_v5()]
    path = tmp_path / "public_benchmark.jsonl"
    path.write_text(json.dumps(rows[0]) + "\n" + raw + "\n", encoding="utf-8")
    report = hf.validate_public_jsonl(path)
    assert report["ok"] is False
    assert f"line 2: not a JSON object ({kind})" in report["issues"]
    assert report["rows"] == 1


@pytest.mark.parametrize("bad_id", [["v5-pub-001"], {"id": "v5-pub-001"}])
def test_validate_public_jsonl_reports_an_unhashable_task_id(tmp_path, bad_id):
    rows = [t.to_public_row() for t in v5.load_tasks_v5()]
    path = tmp_path / "public_benchmark.jsonl"
    path.write_text(json.dumps(rows[0]) + "\n"
                    + json.dumps({**rows[1], "task_id": bad_id}) + "\n", encoding="utf-8")
    report = hf.validate_public_jsonl(path)
    assert report["ok"] is False
    assert any("task_id" in issue and "must match" in issue for issue in report["issues"])
    assert report["rows"] == 2


@pytest.mark.parametrize("bad", [None, "10", [10], {"n": 10}])
def test_validate_result_row_token_sum_skips_a_non_number(bad):
    # total_tokens is a valid int, so the coverage sum used to run on the raw operands
    # and raised TypeError; the row must be reported instead.
    row = {"task_id": "v5-pub-001", "solved": True, "prompt_tokens": bad,
           "completion_tokens": 20, "total_tokens": 30}
    issues = hf.validate_result_row(row)
    assert any("prompt_tokens must be a non-negative int" in issue for issue in issues)
