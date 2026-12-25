"""Tests for selfforge/swap_replay.py (G07: automated base-model swap replay).

Offline, standard library and pytest only. Packs are built under tmp_path with
selfforge/upgrade_pack.py, the same way tests/test_upgrade_pack.py builds them.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from selfforge import swap_replay as sr  # noqa: E402
from selfforge import upgrade_pack as up  # noqa: E402

WHEN = "2026-12-25T08:00:00Z"
OLD = {"id": "selfforge/gen8", "revision": "a1b2c3d"}
LLAMA = "meta-llama/Meta-Llama-3-8B"
QWEN = "Qwen/Qwen2-7B"

MEMORY = {"facts/2026-12-01/tools.md": "The gen8 adapter drops the last tool call.\n",
          "IDENTITY.md": "café notes, kept across base models\n"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(value) -> str:
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def put_rows(path: Path, values: list) -> None:
    path.write_text("".join(json.dumps(value) + "\n" for value in values))


def tree(folder: Path) -> dict[str, bytes]:
    return {path.relative_to(folder).as_posix(): path.read_bytes()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def reseal(pack: Path, repair: bool = False) -> None:
    """Bring the manifest back in line with the files of a directory pack, as in test_upgrade_pack.
    With `repair`, the evidence that names other files by digest (in-pack provenance, the baseline
    counts) is brought along too, so an edited file reaches the replay instead of dying in verify."""
    manifest = json.loads((pack / "manifest.json").read_text())
    if repair:
        files = tree(pack)
        for baseline in manifest["baselines"]:
            rows = json.loads((pack / f"baselines/{baseline['id']}/results.json").read_text())["cases"]
            baseline["cases"], baseline["passed"] = len(rows), sum(row["passed"] for row in rows)
        for dataset in manifest["failure_datasets"]:
            rows = [json.loads(line) for line in (pack / f"failures/{dataset['id']}/records.jsonl").read_text().splitlines()]
            for row in rows:
                source = row.get("provenance", {}).get("source", "")
                if source.startswith("pack:") and source[5:] in files:
                    row["provenance"]["sha256"] = sha(files[source[5:]])
            put_rows(pack / f"failures/{dataset['id']}/records.jsonl", rows)
    names = sorted(name for name in tree(pack) if name != "manifest.json")
    manifest["files"] = [{"path": name, "sha256": sha((pack / name).read_bytes()), "bytes": (pack / name).stat().st_size}
                         for name in names]
    for key, folder in up.KINDS.items():
        for component in manifest[key]:
            root = f"{folder}/{component['id']}/"
            component["content_sha256"] = digest(sorted(
                [entry["path"][len(root):], entry["sha256"], entry["bytes"]]
                for entry in manifest["files"] if entry["path"].startswith(root)))
    suites = {suite["id"]: suite["content_sha256"] for suite in manifest["eval_suites"]}
    for baseline in manifest["baselines"]:
        baseline["suite_content_sha256"] = suites.get(baseline["suite"], baseline["suite_content_sha256"])
    manifest.pop("manifest_sha256", None)
    manifest["manifest_sha256"] = digest(manifest)
    (pack / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))


def write_inputs(root: Path, results: dict[str, bool] | None = None, grader: str | None = None) -> dict:
    results = results or {"c1": True, "c2": True, "c3": False}
    (root / "suite" / "graders").mkdir(parents=True)
    put_rows(root / "suite" / "cases.jsonl", [{"id": case, "prompt": f"question {case}", "expected": case.upper()}
                                               for case in results])
    grader = grader or "def grade(output, case):\n    return output.strip() == case[\"expected\"].strip()\n"
    (root / "suite" / "graders" / "exact.py").write_text(grader)
    raw = json.dumps({"schema": up.BASELINE_SCHEMA,
                      "metrics": {"pass_rate": sum(results.values()) / len(results), "cases": len(results)},
                      "cases": [{"id": case, "passed": passed, "output": case.upper() if passed else "?"}
                                for case, passed in results.items()]}, indent=1).encode()
    (root / "results.json").write_bytes(raw)
    put_rows(root / "failures.jsonl", [
        {"id": "f1", "kind": "regression", "suite": "sixcat", "case_id": "c3", "observed": "?",
         "provenance": {"source": "pack:baselines/sixcat/results.json", "sha256": sha(raw)}},
        {"id": "f2", "kind": "failure", "input": "call two tools", "observed": "one call",
         "provenance": {"source": "runs/gen8/trace-0412.jsonl", "sha256": sha(b"trace 0412")}},
    ])
    listed = sorted(({"path": path, "sha256": sha(text.encode()), "bytes": len(text.encode())}
                     for path, text in MEMORY.items()), key=lambda entry: entry["path"])
    remnic = {"format": "openclaw-engram-export", "schemaVersion": 1, "files": listed}
    (root / "memory").mkdir()
    (root / "memory" / "manifest.json").write_text(json.dumps(remnic, indent=2))
    (root / "memory" / "bundle.json").write_text(json.dumps(
        {"manifest": remnic, "records": [{"path": path, "content": text} for path, text in MEMORY.items()]}, indent=2))
    (root / "capsule").mkdir()
    (root / "capsule" / "store.capsule.json.gz").write_bytes(b"\x1f\x8b\x08 not opened by the pack")
    return {
        "source_model": OLD,
        "eval_suites": [{"id": "sixcat", "version": "0.9.0", "root": "suite", "cases": "cases.jsonl"}],
        "baselines": [{"id": "sixcat", "suite": "sixcat", "results": "results.json", "model": OLD, "frozen_at": WHEN}],
        "failure_datasets": [{"id": "curated", "records": "failures.jsonl"}],
        "memory_snapshots": [{"id": "remnic", "root": "memory", "format": up.REMNIC_FORMAT},
                             {"id": "capsule", "root": "capsule", "format": "opaque"}],
    }


PROBES = [
    {"id": "p1", "snapshot": "remnic", "query": "gen8 adapter tool call", "expect": ["facts/2026-12-01/tools.md"]},
    {"id": "p2", "snapshot": "remnic", "query": "café notes base models", "expect": ["IDENTITY.md"]},
]


@pytest.fixture
def made(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    request = write_inputs(source)
    up.export_pack(request, tmp_path / "pack.tar", base=source, created_at=WHEN)
    up.export_pack(request, tmp_path / "pack", base=source, created_at=WHEN)
    probes = tmp_path / "probes.jsonl"
    put_rows(probes, PROBES)
    return SimpleNamespace(tmp=tmp_path, src=source, request=request,
                           tar=tmp_path / "pack.tar", dir=tmp_path / "pack", probes=probes)


def run(pack, probes, *extra, run_graders: bool = True) -> tuple[int, dict | None, str]:
    """main() of the module, capturing stdout and stderr."""
    import contextlib
    import io
    out, err = io.StringIO(), io.StringIO()
    argv = [str(pack), "--swap", LLAMA, "--swap", QWEN, "--created-at", WHEN, *extra]
    if run_graders:
        argv += ["--run-graders"]
    if probes is not None:
        argv += ["--probes", str(probes)]
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = sr.main(argv)
    text = out.getvalue().strip()
    return code, (json.loads(text) if text else None), err.getvalue()


# ---- the honest case: a verified pack replays 100% on both swaps -------------------

def test_a_verified_pack_replays_at_full_parity_on_both_swaps(made):
    for pack in (made.tar, made.dir):
        code, receipt, err = run(pack, made.probes)
        assert code == 0, err
        assert receipt["pass"] is True and receipt["parity"] == 1.0
        assert [swap["model"] for swap in receipt["swaps"]] == [LLAMA, QWEN]
        assert all(swap["pass"] is True and swap["parity"] == 1.0 for swap in receipt["swaps"])
        assert receipt["evals"]["parity"] == 1.0 and receipt["evals"]["cases"] == 3 and receipt["evals"]["matched"] == 3
        assert receipt["failures"]["parity"] == 1.0 and receipt["failures"]["records"] == 2
        # f2 was taken from a trace outside the pack: re-derived on its digest, and named
        assert receipt["failures"]["provenance_outside_the_pack"] == 1
        assert receipt["memory"]["parity"] == 1.0 and receipt["memory"]["probes"] == 2 and receipt["memory"]["passed"] == 2
        assert receipt["memory"]["not_replayed"] == {"opaque_snapshots": ["capsule"]}
        assert receipt["swap_scope"].startswith("pipeline replay parity")


def test_the_receipt_is_deterministic_at_a_pinned_time(made):
    first = run(made.tar, made.probes)[1]
    second = run(made.tar, made.probes)[1]
    assert first == second


# ---- negative controls: broken input must not pass -----------------------------------

def test_a_flipped_frozen_verdict_misses_parity_and_names_the_case(made):
    results = json.loads((made.dir / "baselines" / "sixcat" / "results.json").read_text())
    results["cases"][0]["passed"] = not results["cases"][0]["passed"]
    (made.dir / "baselines" / "sixcat" / "results.json").write_text(json.dumps(results, indent=1))
    reseal(made.dir, repair=True)
    code, receipt, err = run(made.dir, made.probes)
    assert code == 4, err
    assert receipt["pass"] is False and receipt["parity"] < 1.0
    detail = receipt["evals"]["detail"]["sixcat"]
    assert detail["matched"] == detail["cases"] - 1
    assert detail["mismatches"][0]["case"] == "c1"
    assert all(swap["pass"] is False for swap in receipt["swaps"])


def test_a_result_row_without_a_recorded_output_refuses(made):
    results = json.loads((made.dir / "baselines" / "sixcat" / "results.json").read_text())
    for row in results["cases"]:
        row.pop("output", None)
    (made.dir / "baselines" / "sixcat" / "results.json").write_text(json.dumps(results, indent=1))
    reseal(made.dir, repair=True)
    code, receipt, err = run(made.dir, made.probes)
    assert code == 1 and receipt is None
    assert "no recorded output" in err


def test_a_suite_without_a_grader_refuses(made):
    import shutil
    shutil.rmtree(made.dir / "evals" / "sixcat" / "graders")
    reseal(made.dir)
    code, receipt, err = run(made.dir, made.probes)
    assert code == 1 and "exactly one grader" in err


def test_a_grader_returning_a_non_bool_refuses(made):
    (made.dir / "evals" / "sixcat" / "graders" / "exact.py").write_text(
        "def grade(output, case):\n    return output.strip()\n")
    reseal(made.dir)
    code, receipt, err = run(made.dir, made.probes)
    assert code == 1 and "not bool" in err


def test_a_tampered_failure_record_is_refused_before_replay(made):
    rows = [json.loads(line) for line in (made.dir / "failures" / "curated" / "records.jsonl").read_text().splitlines()]
    rows[0]["observed"] = "edited after freezing"
    put_rows(made.dir / "failures" / "curated" / "records.jsonl", rows)
    code, receipt, err = run(made.dir, made.probes)
    assert code == 1 and receipt is None
    assert "REFUSED" in err


def test_a_probe_mismatch_misses_parity_and_names_the_probe(made):
    put_rows(made.probes, [PROBES[0], {**PROBES[1], "expect": ["IDENTITY.md", "facts/nope.md"]}])
    code, receipt, err = run(made.dir, made.probes)
    assert code == 4, err
    assert receipt["pass"] is False
    failing = receipt["memory"]["detail"]["remnic"]["failing"]
    assert failing[0]["probe"] == "p2" and failing[0]["recalled"] == ["IDENTITY.md"]


def test_a_pack_with_a_remnic_snapshot_and_no_probes_refuses(made):
    code, receipt, err = run(made.dir, None)
    assert code == 1 and "--probes is required" in err


def test_a_probe_for_an_unknown_snapshot_refuses(made):
    put_rows(made.probes, [*PROBES, {"id": "p3", "snapshot": "elsewhere", "query": "x", "expect": ["IDENTITY.md"]}])
    code, receipt, err = run(made.dir, made.probes)
    assert code == 1 and "p3" in err and "elsewhere" in err


def test_a_malformed_probe_row_refuses(made, tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "p1", "query": "gen8", "expect": []}) + "\n")
    code, receipt, err = run(made.dir, bad)
    assert code == 1 and "exactly id, snapshot, query, expect" in err


def test_a_tampered_memory_record_is_refused_before_replay(made):
    bundle = json.loads((made.dir / "memory" / "remnic" / "bundle.json").read_text())
    bundle["records"][0]["content"] = "edited after freezing\n"
    (made.dir / "memory" / "remnic" / "bundle.json").write_text(json.dumps(bundle, indent=2))
    reseal(made.dir)
    code, receipt, err = run(made.dir, made.probes)
    assert code == 1 and receipt is None


def test_the_same_swap_twice_refuses(made):
    import contextlib
    import io
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        code = sr.main([str(made.tar), "--swap", LLAMA, "--swap", LLAMA, "--probes", str(made.probes)])
    assert code == 1 and "twice" in err.getvalue()


def test_no_swap_is_a_usage_error(made):
    with pytest.raises(SystemExit) as error:
        sr.main([str(made.tar), "--probes", str(made.probes)])
    assert error.value.code == 2


def test_without_run_graders_the_replay_refuses_rather_than_importing_pack_code(made):
    code, receipt, err = run(made.dir, made.probes, run_graders=False)
    assert code == 1 and receipt is None
    assert "--run-graders" in err


def test_swapping_onto_the_frozen_source_model_is_not_a_swap(made):
    import contextlib
    import io
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        code = sr.main([str(made.tar), "--swap", OLD["id"], "--swap", QWEN, "--run-graders",
                        "--probes", str(made.probes)])
    assert code == 1 and "not a swap" in err.getvalue()


def test_the_scripts_wrapper_is_the_module(tmp_path):
    scripts = (ROOT / "scripts" / "swap_replay.py").read_text()
    assert "selfforge.swap_replay" in scripts
