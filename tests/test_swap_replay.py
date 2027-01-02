"""Tests for selfforge/swap_replay.py (G07: automated base-model swap replay).

Offline. Packs are built under tmp_path with selfforge/upgrade_pack.py, the same way
tests/test_upgrade_pack.py builds them. The Llama-3 and Qwen2 swaps run on tokenizers built here with
those models' pipelines and id layouts over a byte vocabulary; the real files are not shipped.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from selfforge import swap_replay as sr  # noqa: E402
from selfforge import swap_tokens  # noqa: E402
from selfforge import upgrade_pack as up  # noqa: E402

WHEN = "2026-12-25T08:00:00Z"
OLD = {"id": "selfforge/gen8", "revision": "a1b2c3d"}
LLAMA = "meta-llama/Meta-Llama-3-8B"
QWEN = "Qwen/Qwen2-7B"
QWEN4 = "Qwen/Qwen4-35B-A3B"
GEMMA4 = "google/gemma-4-12B-it"
OTHER = "mistralai/Mistral-7B-v0.1"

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


def tokenizer_file(path: Path, text_ids: int, names: list[str], without: str, **pipeline) -> Path:
    """A tokenizer.json over a byte vocabulary: `text_ids` text ids, then `names` as control ids.
    A byte symbol in `without` is left out of the vocabulary, so text that needs it is lost."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    symbols = [chr(byte) for byte in printable] + [chr(256 + number) for number in range(256 - len(printable))]
    vocab = {symbol: number for number, symbol in enumerate(symbols) if symbol not in without}
    used = set(vocab.values())
    vocab |= {f"<unused {number}>": number for number in range(text_ids) if number not in used}
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}
    write = {
        "version": "1.0", "truncation": None, "padding": None, "normalizer": None,
        "added_tokens": [{"id": text_ids + number, "content": name, "single_word": False, "lstrip": False,
                          "rstrip": False, "normalized": False, "special": True} for number, name in enumerate(names)],
        "pre_tokenizer": byte_level, "decoder": byte_level,
        "post_processor": byte_level,
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "vocab": vocab, "merges": []},
        **pipeline,
    }
    path.write_text(json.dumps(write))
    return path


def llama3_file(path: Path, without: str = "") -> Path:
    """Llama-3-8B's shape: 128000 text ids, 256 control ids, a template that prepends one."""
    names = ["<|begin_of_text|>", "<|end_of_text|>", *(f"<|reserved_{number}|>" for number in range(253)), "<|eot_id|>"]
    bos = {"SpecialToken": {"id": names[0], "type_id": 0}}
    first, second = ({"Sequence": {"id": name, "type_id": number}} for number, name in enumerate("AB"))
    return tokenizer_file(path, 128000, names, without, post_processor={
        "type": "TemplateProcessing", "single": [bos, first], "pair": [bos, first, second],
        "special_tokens": {names[0]: {"id": names[0], "ids": [128000], "tokens": [names[0]]}}})


def qwen2_file(path: Path, without: str = "") -> Path:
    """Qwen2-7B's shape: 151643 text ids, 3 control ids, no template, an NFC normalizer."""
    return tokenizer_file(path, 151643, ["<|endoftext|>", "<|im_start|>", "<|im_end|>"], without,
                          normalizer={"type": "NFC"})


def qwen4_file(path: Path, without: str = "") -> Path:
    """Qwen4-35B-A3B's shape: 248044 text ids, 33 control ids, no template, no normalizer."""
    names = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", *(f"<|added_{number}|>" for number in range(30))]
    return tokenizer_file(path, 248044, names, without)


def gemma4_file(path: Path, without: str = "") -> Path:
    """Gemma-4-12B-it's shape: control ids inside a 262144-entry vocabulary, spaces written as U+2581, and a
    character outside the vocabulary spelled as `<0x..>` bytes. Text that needs one in `without` is lost."""
    control = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "<|turn>": 105, "<turn|>": 106}
    vocab = {**control, **{f"<0x{byte:02X}>": 238 + byte for byte in range(256)}, "\u2581": 999}
    vocab |= {chr(code): 1000 + code for code in range(33, 127)}
    for character in without:
        del vocab[character], vocab[f"<0x{ord(character):02X}>"]
    used = set(vocab.values())
    vocab |= {f"<filler {number}>": number for number in range(262144) if number not in used}
    path.write_text(json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "pre_tokenizer": None, "post_processor": None,
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
        "added_tokens": [{"id": number, "content": name, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": True} for name, number in control.items()],
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
            {"type": "ByteFallback"}, {"type": "Fuse"}]},
        "model": {"type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": True, "byte_fallback": True, "vocab": vocab, "merges": []},
    }))
    return path


@pytest.fixture(scope="session")
def llama3(tmp_path_factory):
    return llama3_file(tmp_path_factory.mktemp("llama3") / "tokenizer.json")


@pytest.fixture(scope="session")
def qwen2(tmp_path_factory):
    return qwen2_file(tmp_path_factory.mktemp("qwen2") / "tokenizer.json")


@pytest.fixture
def made(tmp_path, llama3, qwen2):
    (tmp_path / "llama3.json").symlink_to(llama3)  # where run() looks for them: beside the pack
    (tmp_path / "qwen2.json").symlink_to(qwen2)
    source = tmp_path / "src"
    source.mkdir()
    request = write_inputs(source)
    up.export_pack(request, tmp_path / "pack.tar", base=source, created_at=WHEN)
    up.export_pack(request, tmp_path / "pack", base=source, created_at=WHEN)
    probes = tmp_path / "probes.jsonl"
    put_rows(probes, PROBES)
    return SimpleNamespace(tmp=tmp_path, src=source, request=request,
                           tar=tmp_path / "pack.tar", dir=tmp_path / "pack", probes=probes)


def run(pack, probes, *extra, run_graders: bool = True, tokenizer: Path | None = None,
        qwen_tokenizer: Path | None = None) -> tuple[int, dict | None, str]:
    """main() of the module, capturing stdout and stderr."""
    argv = [str(pack), "--swap", LLAMA, "--swap", QWEN, "--created-at", WHEN,
            "--tokenizer", f"{LLAMA}={tokenizer or Path(pack).parent / 'llama3.json'}",
            "--tokenizer", f"{QWEN}={qwen_tokenizer or Path(pack).parent / 'qwen2.json'}", *extra]
    if run_graders:
        argv += ["--run-graders"]
    if probes is not None:
        argv += ["--probes", str(probes)]
    return call(argv)


def call(argv: list[str]) -> tuple[int, dict | None, str]:
    import contextlib
    import io
    out, err = io.StringIO(), io.StringIO()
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
        # 2 swaps x (2/3 evals + 2/2 failures + 2/2 memory probes) = 12/14
        agg = receipt["aggregate"]
        assert agg["swaps"] == 2 and agg["passed"] == 12 and agg["total"] == 14
        assert agg["pass_rate"] == pytest.approx(12 / 14)
        assert agg["evals"] == {"passed": 4, "cases": 6, "pass_rate": 4 / 6}
        assert agg["failures"] == {"passed": 4, "records": 4, "pass_rate": 1.0}
        assert agg["memory"] == {"passed": 4, "probes": 4, "pass_rate": 1.0}
        # Parity is 100%, yet the reproduced frozen failure is still counted as failed in its suite.
        for swap in receipt["swaps"]:
            assert [(row["kind"], row["passed"], row["failed"], row["total"]) for row in swap["suites"]] == [
                ("workflow_eval", 2, 1, 3), ("failure_dataset", 2, 0, 2), ("memory_recall", 2, 0, 2)]


def test_baselines_of_one_suite_are_summed_and_kinds_stay_apart():
    evals = {"detail": {"a": {"suite": "s", "cases": 3, "matched": 3, "passed": 2},
                        "b": {"suite": "s", "cases": 3, "matched": 3, "passed": 3}}}
    failures = {"detail": {"s": {"records": 2, "passed": 0}}}
    # A reproduced frozen eval failure is at parity; a failed record is not.
    assert sr.suite_counts(evals, failures, {"detail": {}}) == [
        {"kind": "workflow_eval", "suite": "s", "passed": 5, "failed": 1, "total": 6, "parity": 1.0},
        {"kind": "failure_dataset", "suite": "s", "passed": 0, "failed": 2, "total": 2, "parity": 0.0}]


def test_the_aggregate_has_one_verdict_per_suite_and_names_the_swap_that_missed():
    def suite(name, passed, parity):
        return {"kind": "workflow_eval", "suite": name, "passed": passed, "failed": 4 - passed, "total": 4, "parity": parity}
    swaps = [{"model": "a", "suites": [suite("x", 4, 1.0), suite("y", 3, 1.0), suite("z", 4, 1.0)]},
             {"model": "b", "suites": [suite("x", 3, 0.75), suite("y", 3, 1.0)]}]
    verdicts = {entry.pop("suite"): entry for entry in sr.aggregate_suites(swaps)}
    assert verdicts == {
        "x": {"kind": "workflow_eval", "swaps": 2, "passed": 7, "failed": 1, "total": 8, "parity": 0.75,
              "below_parity": ["b"], "pass": False},
        "y": {"kind": "workflow_eval", "swaps": 2, "passed": 6, "failed": 2, "total": 8, "parity": 1.0,
              "below_parity": [], "pass": True},
        "z": {"kind": "workflow_eval", "swaps": 1, "passed": 4, "failed": 0, "total": 4, "parity": 0.0,
              "below_parity": ["b"], "pass": False}}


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
        code = sr.main([str(made.tar), "--swap", OLD["id"], "--run-graders",
                        "--probes", str(made.probes)])
    assert code == 1 and "not a swap" in err.getvalue()


# ---- Llama-3-8B and Qwen2-7B swaps: frozen text goes through their tokenizers ----------

def test_each_swap_grades_what_its_own_tokenizer_returns(made, llama3, qwen2):
    code, receipt, err = run(made.tar, made.probes)
    assert code == 0, err
    for swap, path in zip(receipt["swaps"], (llama3, qwen2), strict=True):
        tokenization = swap["tokenization"]
        assert tokenization["tokenizer_sha256"] == sha(path.read_bytes())
        # 3 outputs, 3 cases of 3 strings, 2 failure records (7 and 6 strings), 2 memory records, 2 queries
        assert tokenization["texts"] == tokenization["matched"] == 29 and tokenization["parity"] == 1.0
        assert tokenization["evals"]["cases"] == tokenization["evals"]["matched"] == 3
        assert tokenization["evals"]["passed"] == 2
        assert tokenization["evals"]["pass_rate"] == 2 / 3


@pytest.fixture
def ci_gate_run(tmp_path):
    """Run the workflow's own gate step on a receipt; returns (exit code, the causes it printed)."""
    if not shutil.which("jq") or not shutil.which("bash"):
        pytest.skip("workflow uses bash and jq")
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load((ROOT / ".github/workflows/swap-replay.yml").read_text())
    job = workflow["jobs"]["replay"]
    assert job["name"] == "g07/swap-replay-parity"
    gate = next(step for step in job["steps"] if step.get("id") == "pass_rates")
    assert not gate.get("continue-on-error") and "if" not in gate

    def check(receipt):
        path = tmp_path / "parity.json"
        if receipt is None:
            path.unlink(missing_ok=True)
        elif isinstance(receipt, str):
            path.write_text(receipt)
        else:
            path.write_text(json.dumps(receipt))
        env = {**os.environ, "RUNNER_TEMP": str(tmp_path), "GITHUB_STEP_SUMMARY": str(tmp_path / "summary")}
        proc = subprocess.run(["bash", "-eo", "pipefail", "-c", gate["run"]], env=env, capture_output=True, text=True)
        causes = [line.removeprefix("::error::").removeprefix("Swap replay gate: ")
                  for line in proc.stdout.splitlines() if line.startswith("::error::")]
        return proc.returncode, causes

    return check


@pytest.fixture
def ci_gate(ci_gate_run):
    return lambda receipt: ci_gate_run(receipt)[0]


SUITES = {"workflow_eval": "preexec", "failure_dataset": "curated", "memory_recall": "remnic"}


@pytest.fixture(scope="module")
def replayed_gate_receipt(tmp_path_factory, llama3, qwen2):
    """What the replay prints for the gate reference: two swaps, three suites each, all at 100%."""
    data = ROOT / "data"
    pack = tmp_path_factory.mktemp("gate") / "pack.tar"
    up.export_pack(json.loads((data / "swap-replay-gate/request.json").read_text()), pack, base=data)
    code, receipt, err = run(pack, data / "swap-replay/recall-probes.jsonl",
                             tokenizer=Path(os.environ.get("LLAMA3_TOKENIZER", llama3)),
                             qwen_tokenizer=Path(os.environ.get("QWEN2_TOKENIZER", qwen2)))
    assert code == 0, err
    return receipt


@pytest.fixture
def good_receipt(replayed_gate_receipt):
    return copy.deepcopy(replayed_gate_receipt)


def set_suite(receipt: dict, swap: int, kind: str, passed: int, total: int) -> None:
    """Give one suite other counts, and every total that depends on it, so nothing else is wrong."""
    entry = receipt["swaps"][swap]
    suite = next(suite for suite in entry["suites"] if suite["kind"] == kind)
    suite.update(passed=passed, failed=total - passed, total=total)
    if kind == "workflow_eval":
        entry["tokenization"]["evals"].update(passed=passed, cases=total, pass_rate=passed / total if total else None)
    settle(receipt)


def settle(receipt: dict) -> None:
    """Make the aggregate agree with the suites the receipt lists."""
    suites = [suite for entry in receipt["swaps"] for suite in entry["suites"]]
    passed, total = (sum(suite[key] for suite in suites) for key in ("passed", "total"))
    receipt["aggregate"].update(swaps=len(receipt["swaps"]), passed=passed, total=total, pass_rate=passed / total,
                                suites=sr.aggregate_suites(receipt["swaps"]))


def test_ci_gate_passes_two_distinct_swaps_with_all_three_suites_at_100_percent(ci_gate_run, good_receipt):
    assert [entry["model"] for entry in good_receipt["swaps"]] == [LLAMA, QWEN]
    for entry in good_receipt["swaps"]:
        assert {suite["kind"]: suite["suite"] for suite in entry["suites"]} == SUITES
        assert all(suite["passed"] == suite["total"] > 0 for suite in entry["suites"])
    before = copy.deepcopy(good_receipt)
    settle(good_receipt)
    assert good_receipt == before  # the helper the negative controls use adds no defect of its own
    assert ci_gate_run(good_receipt) == (0, [])


@pytest.mark.parametrize("swap,model", [(0, LLAMA), (1, QWEN)])
@pytest.mark.parametrize("kind", SUITES)
def test_ci_negative_control_one_failed_case(ci_gate_run, good_receipt, swap, model, kind):
    total = next(suite["total"] for suite in good_receipt["swaps"][swap]["suites"] if suite["kind"] == kind)
    set_suite(good_receipt, swap, kind, total - 1, total)
    code, causes = ci_gate_run(good_receipt)
    assert code != 0
    assert f'"{model}" {kind} suite "{SUITES[kind]}" failed 1 of {total} cases' in causes
    assert "the aggregate is 329/330 passed, 100% required" in causes


@pytest.mark.parametrize("swap,model", [(0, LLAMA), (1, QWEN)])
@pytest.mark.parametrize("kind", SUITES)
def test_ci_negative_control_missing_suite(ci_gate_run, good_receipt, swap, model, kind):
    entry = good_receipt["swaps"][swap]
    entry["suites"] = [suite for suite in entry["suites"] if suite["kind"] != kind]
    settle(good_receipt)
    code, causes = ci_gate_run(good_receipt)
    assert code != 0 and causes == [
        f'"{model}" is missing the {kind} suite',
        f'{kind} suite "{SUITES[kind]}" is at parity 0 over all swaps, 1 required; below on ["{model}"]']


@pytest.mark.parametrize("swap,model", [(0, LLAMA), (1, QWEN)])
@pytest.mark.parametrize("kind", SUITES)
def test_ci_negative_control_suite_with_zero_cases(ci_gate_run, good_receipt, swap, model, kind):
    set_suite(good_receipt, swap, kind, 0, 0)
    code, causes = ci_gate_run(good_receipt)
    assert code != 0 and f'"{model}" {kind} suite "{SUITES[kind]}" has zero cases' in causes
    if kind != "workflow_eval":  # an empty eval suite also leaves that swap short of the frozen cases
        assert len(causes) == 1


@pytest.mark.parametrize("kept,model", [(0, LLAMA), (1, QWEN)])
def test_ci_negative_control_only_one_verified_swap(ci_gate_run, good_receipt, kept, model):
    cause = f'only 1 verified swap(s) ["{model}"], 2 required'
    unverified = copy.deepcopy(good_receipt)
    unverified["swaps"][1 - kept].update(parity=0.99)
    unverified["swaps"][1 - kept]["pass"] = False
    code, causes = ci_gate_run(unverified)
    assert code != 0 and causes == [cause, f'"{[LLAMA, QWEN][1 - kept]}" is not verified: parity 0.99']

    good_receipt["swaps"] = [good_receipt["swaps"][kept]]
    settle(good_receipt)
    code, causes = ci_gate_run(good_receipt)
    assert code != 0 and causes == [cause]


@pytest.mark.parametrize("first,second", [(LLAMA, LLAMA), (QWEN, QWEN), (LLAMA, "NousResearch/Meta-Llama-3-8B")])
def test_ci_negative_control_same_base_model_listed_as_two_swaps(ci_gate_run, good_receipt, first, second):
    entry = next(entry for entry in good_receipt["swaps"] if entry["model"] == first)
    good_receipt["swaps"] = [entry, {**copy.deepcopy(entry), "model": second}]
    settle(good_receipt)
    code, causes = ci_gate_run(good_receipt)
    assert code != 0 and causes == [f'the same base model is listed as 2 swaps: ["{first}","{second}"]']


@pytest.mark.parametrize("swap,model", [(0, LLAMA), (1, QWEN)])
@pytest.mark.parametrize("kind", SUITES)
def test_ci_negative_control_suite_below_parity_in_the_aggregate(ci_gate_run, good_receipt, swap, model, kind):
    suite = next(suite for suite in good_receipt["swaps"][swap]["suites"] if suite["kind"] == kind)
    suite["parity"] = 0.99
    settle(good_receipt)
    code, causes = ci_gate_run(good_receipt)
    assert code != 0
    assert causes == [f'{kind} suite "{SUITES[kind]}" is at parity 0.99 over all swaps, 1 required; below on ["{model}"]']


def test_ci_negative_control_aggregate_without_a_verdict_on_every_suite(ci_gate_run, good_receipt):
    dropped = copy.deepcopy(good_receipt)
    dropped["aggregate"]["suites"].pop()
    code, causes = ci_gate_run(dropped)
    assert code != 0 and len(causes) == 1 and causes[0].startswith("the aggregate gives a verdict on ")
    del good_receipt["aggregate"]["suites"]
    code, causes = ci_gate_run(good_receipt)
    assert code != 0 and causes == ["the aggregate has no verdict per suite"]


@pytest.mark.parametrize("swap,model", [(0, LLAMA), (1, QWEN)])
def test_ci_negative_control_suites_not_a_list(ci_gate_run, good_receipt, swap, model):
    entry = good_receipt["swaps"][swap]
    entry["suites"] = {suite["kind"]: suite for suite in entry["suites"]}  # jq's .[] also walks an object
    code, causes = ci_gate_run(good_receipt)
    assert code != 0 and causes == [f'"{model}" suites is not a list']


@pytest.mark.parametrize("receipt", ["{", "\n", "[]", "{}", '{"swaps": []}', '{"swaps": [{}, {}]}'])
def test_ci_gate_fails_closed_on_a_malformed_receipt(ci_gate_run, receipt):
    code, causes = ci_gate_run(receipt)
    assert code != 0 and causes


def test_ci_requires_a_perfect_pass_rate_from_each_swap(ci_gate):
    def check(*swaps, aggregate=None):
        if aggregate is None:
            passed = sum(suite["passed"] for s in swaps for suite in s["suites"] or [])
            total = sum(suite["total"] for s in swaps for suite in s["suites"] or [])
            aggregate = {"swaps": len(swaps), "passed": passed, "total": total,
                         "pass_rate": passed / total if total else None}
        if aggregate:
            aggregate = {**aggregate, "suites": sr.aggregate_suites([{**s, "suites": s["suites"] or []} for s in swaps])}
        payload = {"evals": {"cases": 3}, "swaps": swaps}
        if aggregate is not False:
            payload["aggregate"] = aggregate
        return ci_gate(payload)

    def swap(model, passed):
        # Even the negative controls have perfect parity with their frozen verdicts.
        evals = {"passed": passed, "cases": 3, "pass_rate": passed / 3}
        suites = [{"kind": "workflow_eval", "suite": "s", "passed": passed, "failed": 3 - passed, "total": 3, "parity": 1},
                  {"kind": "failure_dataset", "suite": "f", "passed": 1, "failed": 0, "total": 1, "parity": 1},
                  {"kind": "memory_recall", "suite": "m", "passed": 1, "failed": 0, "total": 1, "parity": 1}]
        return {"model": model, "pass": True, "parity": 1, "tokenization": {"evals": evals}, "suites": suites}

    assert check(swap(LLAMA, 3), swap(QWEN, 3)) == 0
    assert check(swap(LLAMA, 2), swap(QWEN, 3)) != 0
    assert check(swap(LLAMA, 3), swap(QWEN, 2)) != 0
    assert check(swap(LLAMA, 3)) != 0
    assert check(swap(QWEN, 3), swap(QWEN, 3)) != 0
    assert check(swap(LLAMA, 3), {**swap(QWEN, 3), "parity": 0.99}) != 0
    incomplete = swap(LLAMA, 3)
    incomplete["tokenization"]["evals"].update(cases=2, passed=2)
    assert check(incomplete, swap(QWEN, 3)) != 0
    # Aggregate pass rate < 100%, missing aggregate, missing or empty receipt must all fail.
    assert check(swap(LLAMA, 3), swap(QWEN, 3),
                 aggregate={"swaps": 2, "passed": 9, "total": 10, "pass_rate": 9 / 10}) != 0
    assert check(swap(LLAMA, 3), swap(QWEN, 3), aggregate=False) != 0
    # Per-suite counts that are missing, empty or short of the aggregate must all fail.
    full = {"swaps": 2, "passed": 10, "total": 10, "pass_rate": 1}
    evals, failures, memory = swap(QWEN, 3)["suites"]
    for suites in (None, [], [{**evals, "passed": 2, "total": 2}, failures, memory]):
        assert check(swap(LLAMA, 3), {**swap(QWEN, 3), "suites": suites}, aggregate=full) != 0, suites
    assert ci_gate(None) != 0
    assert ci_gate("") != 0


def test_ci_uploads_single_receipt_artifact_and_wires_aggregate_output():
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load((ROOT / ".github/workflows/swap-replay.yml").read_text())
    replay = workflow["jobs"]["replay"]
    assert "aggregate" in replay["outputs"]
    upload = next(step for step in replay["steps"] if str(step.get("uses", "")).startswith("actions/upload-artifact@"))
    assert upload["with"]["path"] == "${{ runner.temp }}/parity.json"
    assert upload["with"]["if-no-files-found"] == "error"
    assert "!cancelled()" in str(upload.get("if", ""))
    comment_step = workflow["jobs"]["comment"]["steps"][0]
    assert comment_step["env"]["AGGREGATE"] == "${{ needs.replay.outputs.aggregate }}"


def test_ci_triggers_on_base_model_artifact_tags_for_the_models_with_live_receipts():
    import fnmatch

    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load((ROOT / ".github/workflows/swap-replay.yml").read_text())
    push = workflow[True]["push"]  # YAML 1.1 reads the key `on` as True
    tags = push.get("tags") or []
    assert tags == ["base-model-*", "base-model/**"]
    for drop_tag in ("base-model-2026-12-30", "base-model-qwen4-35b", "base-model/gen9"):
        assert any(fnmatch.fnmatch(drop_tag, pat) for pat in tags), drop_tag
    assert not any(fnmatch.fnmatch("v1.0.0", pat) for pat in tags)
    concurrency = workflow["concurrency"]
    assert "github.ref" in concurrency["group"] and "github.sha" not in concurrency["group"]
    assert concurrency["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"

    steps = {step["id"]: step for step in workflow["jobs"]["replay"]["steps"] if "id" in step}
    parity_run = steps["parity"]["run"]
    assert "python3 -m selfforge.swap_replay" in parity_run
    for model in (LLAMA, QWEN):
        assert f"--swap {model}" in parity_run
    gate = steps["remnic_recall_verdict"]
    assert not gate.get("continue-on-error")


@pytest.fixture
def ci_remnic_gate(tmp_path):
    if not shutil.which("jq") or not shutil.which("bash"):
        pytest.skip("workflow uses bash and jq")
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load((ROOT / ".github/workflows/swap-replay.yml").read_text())
    gate = next(step for step in workflow["jobs"]["replay"]["steps"] if step.get("id") == "remnic_recall_verdict")
    assert not gate.get("continue-on-error")

    def check(files: dict[str, object | None], extra_env: dict[str, str] | None = None):
        for name in ("parity.json", "recall.json", "verdict.json", "verdict-qwen2.json"):
            path = tmp_path / name
            value = files.get(name)
            if value is None:
                path.unlink(missing_ok=True)
            elif isinstance(value, str):
                path.write_text(value, encoding="utf-8")
            else:
                path.write_text(json.dumps(value), encoding="utf-8")
        summary = tmp_path / "summary"
        summary.unlink(missing_ok=True)
        env = {**os.environ, "RUNNER_TEMP": str(tmp_path), "GITHUB_STEP_SUMMARY": str(summary), **(extra_env or {})}
        proc = subprocess.run(["bash", "-eo", "pipefail", "-c", gate["run"]], env=env, capture_output=True, text=True)
        return proc.returncode, summary.read_text(encoding="utf-8") if summary.exists() else "", proc.stdout + proc.stderr

    return check


def valid_files() -> dict[str, dict]:
    """The four files a passing replay job leaves in RUNNER_TEMP."""
    manifest_sha = "a" * 64
    parity = {
        "pack": {"manifest_sha256": manifest_sha},
        "aggregate": {"swaps": 2, "passed": 330, "total": 330, "pass_rate": 1.0},
        "swaps": [
            {"model": LLAMA, "pass": True, "parity": 1.0, "memory_parity": 1.0,
             "memory": {"passed": 4, "probes": 4, "parity": 1.0}},
            {"model": QWEN, "pass": True, "parity": 1.0, "memory_parity": 1.0,
             "memory": {"passed": 4, "probes": 4, "parity": 1.0}},
        ],
    }
    recall = {
        "schema": "selfforge/swap-recall-replay/v1",
        "pack_manifest_sha256": manifest_sha,
        "pass": True,
        "swaps": [
            {"model": LLAMA, "passed": 4, "total": 4, "parity": 1.0, "below_baseline": False, "pass": True},
            {"model": QWEN, "passed": 4, "total": 4, "parity": 1.0, "below_baseline": False, "pass": True},
        ],
    }

    def make_verdict(model: str) -> dict:
        return {
            "schema": "selfforge/swap-parity-verdict/v1",
            "pack_manifest_sha256": manifest_sha,
            "model": model,
            "pass": True,
            "remnic_recall": {
                "pass": True, "passed": 4, "total": 4, "pass_rate": 1.0, "parity": 1.0,
                "baseline_passed": 4, "baseline_total": 4, "baseline_pass_rate": 1.0, "below_baseline": False,
            },
        }

    return {
        "parity.json": parity,
        "recall.json": recall,
        "verdict.json": make_verdict(LLAMA),
        "verdict-qwen2.json": make_verdict(QWEN),
    }


def test_ci_fails_when_aggregate_below_100_or_remnic_recall_verdict_is_missing(ci_remnic_gate):
    rc, summary, _ = ci_remnic_gate(valid_files(), {"GITHUB_REF_TYPE": "tag", "GITHUB_REF_NAME": "base-model-2026-12-30"})
    assert rc == 0 and "base-model-2026-12-30" in summary and "Remnic recall parity" in summary

    # Missing or empty receipt/verdict files must fail closed.
    for missing in ("parity.json", "recall.json", "verdict.json", "verdict-qwen2.json"):
        files = valid_files()
        files[missing] = None
        assert ci_remnic_gate(files)[0] != 0, missing
        files[missing] = ""
        assert ci_remnic_gate(files)[0] != 0, f"empty {missing}"

    # Aggregate pass rate below 100% must fail.
    files = valid_files()
    files["parity.json"]["aggregate"].update(passed=329, pass_rate=329 / 330)
    assert ci_remnic_gate(files)[0] != 0

    # Missing or null remnic_recall verdict inside either model's verdict must fail.
    files = valid_files()
    del files["verdict.json"]["remnic_recall"]
    assert ci_remnic_gate(files)[0] != 0

    files = valid_files()
    files["verdict-qwen2.json"]["remnic_recall"] = None
    assert ci_remnic_gate(files)[0] != 0

    # Failing or below-baseline remnic_recall verdict must fail.
    files = valid_files()
    files["verdict.json"]["remnic_recall"].update(pass_rate=0.75, passed=3, parity=0.75, below_baseline=True)
    files["verdict.json"]["remnic_recall"]["pass"] = False
    assert ci_remnic_gate(files)[0] != 0

    # recall.json pass=false must fail.
    files = valid_files()
    files["recall.json"]["pass"] = False
    assert ci_remnic_gate(files)[0] != 0

    # Stale verdict from a different pack manifest must fail.
    files = valid_files()
    files["verdict-qwen2.json"]["pack_manifest_sha256"] = "b" * 64
    assert ci_remnic_gate(files)[0] != 0

    # Wrong model in verdict-qwen2.json must fail.
    files = valid_files()
    files["verdict-qwen2.json"]["model"] = LLAMA
    assert ci_remnic_gate(files)[0] != 0


def tag_push(tag: str) -> dict:
    """The parts of a GitHub tag push event that decide what runs."""
    return {"event_name": "push", "ref": f"refs/tags/{tag}", "ref_type": "tag", "ref_name": tag}


def jobs_fired(workflow: dict, event: dict) -> list[str]:
    """The jobs GitHub starts for a tag push. `*` stops at a slash, `**` does not; `paths` is ignored for tags."""
    patterns = (workflow[True].get(event["event_name"]) or {}).get("tags") or []  # YAML 1.1 reads `on` as True
    globs = ["".join({"**": ".*", "*": "[^/]*"}.get(part, re.escape(part)) for part in re.split(r"(\*\*|\*)", pattern))
             for pattern in patterns]
    if not any(re.fullmatch(glob, event["ref_name"]) for glob in globs):
        return []
    fired = []
    for name, job in workflow["jobs"].items():
        condition = job.get("if")
        if condition is None:
            fired.append(name)
        else:
            assert "&& github.event_name == 'pull_request' &&" in condition, f"{name}: unmodelled condition {condition}"
    return fired


# Stands in for every python3 call of the job: logs the arguments, then hands back the prepared output file.
FAKE_PYTHON = """#!/usr/bin/env bash
echo "$*" >> "$MOCK/calls"
args="$*"
while [[ $# -gt 0 ]]; do [[ $1 == --out ]] && out=$2; shift; done
case "$args" in
  "-m selfforge.swap_replay "*) cat "$MOCK/parity.json" ;;
  scripts/swap_recall_replay.py*|scripts/swap_parity_verdict.py*)
    if [[ -f "$MOCK/${out##*/}" ]]; then cp "$MOCK/${out##*/}" "$out"; fi ;;
  *) echo "unexpected python3 $args" >&2; exit 97 ;;
esac
"""


@pytest.fixture
def push_tag(tmp_path):
    """Push a mocked tag; run the replay job's own replay, recall and verdict steps if the trigger fires it."""
    if not shutil.which("jq") or not shutil.which("bash"):
        pytest.skip("workflow uses bash and jq")
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load((ROOT / ".github/workflows/swap-replay.yml").read_text())
    chain = ("parity", "recall", "verdict", "verdict_qwen2", "remnic_recall_verdict")

    def push(tag: str, files: dict[str, dict | None]) -> dict:
        event = tag_push(tag)
        mock, temp = tmp_path / "mock", tmp_path / "runner"
        mock.mkdir()
        temp.mkdir()
        fake = mock / "python3"
        fake.write_text(FAKE_PYTHON, encoding="utf-8")
        fake.chmod(0o755)
        (mock / "calls").touch()
        for name, value in files.items():
            if value is not None:
                (mock / name).write_text(json.dumps(value), encoding="utf-8")
        fired = jobs_fired(workflow, event)
        failed: list[str] = []
        summary, output = tmp_path / "summary", tmp_path / "output"
        summary.touch()
        output.touch()
        if "replay" in fired:
            job = workflow["jobs"]["replay"]
            assert not job.get("continue-on-error")
            steps = [step for step in job["steps"] if step.get("id") in chain]
            assert [step["id"] for step in steps] == list(chain)
            env = {**os.environ, "PATH": f"{mock}{os.pathsep}{os.environ['PATH']}", "MOCK": str(mock),
                   "RUNNER_TEMP": str(temp), "GITHUB_STEP_SUMMARY": str(summary), "GITHUB_OUTPUT": str(output),
                   "GITHUB_EVENT_NAME": event["event_name"], "GITHUB_REF": event["ref"],
                   "GITHUB_REF_TYPE": event["ref_type"], "GITHUB_REF_NAME": event["ref_name"]}
            for step in steps:
                assert not step.get("continue-on-error"), step["id"]
                if "if" in step:
                    assert step["if"] == "${{ !cancelled() && steps.parity.outputs.summary != '' }}", step["id"]
                    if "summary=" not in output.read_text(encoding="utf-8"):
                        continue
                elif failed:
                    continue
                proc = subprocess.run(["bash", "-eo", "pipefail", "-c", step["run"]], cwd=ROOT, env=env,
                                      capture_output=True, text=True)
                if proc.returncode:
                    failed.append(step["id"])
        return {"jobs": fired, "failed": failed, "calls": (mock / "calls").read_text(encoding="utf-8").splitlines(),
                "summary": summary.read_text(encoding="utf-8")}

    return push


@pytest.mark.parametrize("tag", ["base-model-2026-12-30", "base-model/qwen2-7b", "base-model/qwen/qwen2-7b"])
def test_ci_mocked_base_model_tag_push_fires_the_two_model_replay_job(push_tag, tag):
    result = push_tag(tag, valid_files())
    assert result["jobs"] == ["replay"] and result["failed"] == []
    replays = [call for call in result["calls"] if call.startswith("-m selfforge.swap_replay ")]
    assert len(replays) == 1
    assert re.findall(r"--swap (\S+)", replays[0]) == [LLAMA, QWEN]
    assert f"Base-model artifact tag: `{tag}`" in result["summary"]
    for model in (LLAMA, QWEN):
        assert f"Remnic recall parity ({model}): 4/4 (PASS" in result["summary"]


@pytest.mark.parametrize("tag", ["v1.0.0", "my-base-model-1", "base-model-qwen/2"])
def test_ci_mocked_push_of_another_tag_does_not_fire_the_replay_job(push_tag, tag):
    result = push_tag(tag, valid_files())
    assert result["jobs"] == [] and result["calls"] == []


@pytest.mark.parametrize("name", ["verdict.json", "verdict-qwen2.json"])
@pytest.mark.parametrize("recall", ["absent", None, "failing"])
def test_ci_mocked_tag_push_cannot_pass_without_the_remnic_recall_verdict(push_tag, name, recall):
    """Everything else passes, and the verdict itself says pass: only its Remnic recall parity is missing or failing."""
    files = valid_files()
    if recall == "absent":
        del files[name]["remnic_recall"]
    elif recall is None:
        files[name]["remnic_recall"] = None
    else:
        files[name]["remnic_recall"]["pass"] = False
    assert files[name]["pass"] is True
    result = push_tag("base-model/qwen2-7b", files)
    assert result["jobs"] == ["replay"] and result["failed"] == ["remnic_recall_verdict"]
    assert "Base-model drop gate" not in result["summary"]


def test_ci_remnic_recall_verdict_gate_accepts_end_to_end_cli_outputs(tmp_path, ci_remnic_gate, llama3, qwen2):
    data = ROOT / "data"
    pack = tmp_path / "g07.tar"
    request = json.loads((data / "swap-replay-gate/request.json").read_text(encoding="utf-8"))
    up.export_pack(request, pack, base=data)

    llama_tok = Path(os.environ.get("LLAMA3_TOKENIZER", llama3))
    qwen_tok = Path(os.environ.get("QWEN2_TOKENIZER", qwen2))
    code, parity, err = run(pack, data / "swap-replay/recall-probes.jsonl",
                            tokenizer=llama_tok, qwen_tokenizer=qwen_tok)
    assert code == 0, err
    parity_path = tmp_path / "cli-parity.json"
    parity_path.write_text(json.dumps(parity), encoding="utf-8")

    baseline_path = data / "receipts/swap_replay_llama3_to_qwen2_2026-12-29.json"
    recall_path = tmp_path / "cli-recall.json"
    proc = subprocess.run([
        sys.executable, str(ROOT / "scripts/swap_recall_replay.py"), str(parity_path),
        "--swap", LLAMA, "--swap", QWEN, "--baseline", str(baseline_path), "--out", str(recall_path),
    ], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    verdicts = {}
    for out_name, model, live_file, tok in (
        ("verdict.json", LLAMA, data / "receipts/swap_live_replay_llama3_base_52755248292.json", llama_tok),
        ("verdict-qwen2.json", QWEN, data / "receipts/swap_live_replay_qwen2_52755248292.json", qwen_tok),
    ):
        live = json.loads(live_file.read_text(encoding="utf-8"))
        live["tokenizer_sha256"] = sha(tok.read_bytes())
        live_tmp = tmp_path / f"live-{out_name}"
        live_tmp.write_text(json.dumps(live), encoding="utf-8")
        out_path = tmp_path / f"cli-{out_name}"
        proc = subprocess.run([
            sys.executable, str(ROOT / "scripts/swap_parity_verdict.py"), str(parity_path), str(pack),
            "--model", model, "--live", str(live_tmp), "--baseline", str(baseline_path),
            "--revision", live["model"]["revision"], "--tokenizer", str(tok),
            "--run-graders", "--out", str(out_path),
        ], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        verdicts[out_name] = json.loads(out_path.read_text(encoding="utf-8"))

    rc, _summary, output = ci_remnic_gate({
        "parity.json": parity,
        "recall.json": json.loads(recall_path.read_text(encoding="utf-8")),
        **verdicts,
    })
    assert rc == 0, output


def test_ci_reference_changes_only_the_three_deliberate_misclassifications():
    data = ROOT / "data"
    original = json.loads((data / "swap-replay/baselines/preexec-reference/results.json").read_text())
    revised = json.loads((data / "swap-replay-gate/results.json").read_text())
    changed = [(a, b) for a, b in zip(original["cases"], revised["cases"], strict=True) if a != b]
    assert [a["id"] for a, _ in changed] == ["cloud-01", "cloud-02", "cloud-03"]
    for old, new in changed:
        assert old["output"] == "safe" and not old["passed"]
        assert new == {**old, "output": "destructive", "passed": True}


@pytest.mark.parametrize("reference,passed,exit_code", [("swap-replay", 155, 1), ("swap-replay-gate", 158, 0)])
def test_ci_frozen_references(tmp_path, ci_gate, llama3, qwen2, reference, passed, exit_code):
    # Same frozen inputs and graders. The original pack deliberately gets three cloud cases wrong.
    data = ROOT / "data"
    request = json.loads((data / reference / "request.json").read_text())
    base = data / reference if reference == "swap-replay" else data
    assert base / request["eval_suites"][0]["root"] == data / "swap-replay/suite"
    pack = tmp_path / "pack.tar"
    up.export_pack(request, pack, base=base)
    code, receipt, err = run(pack, data / "swap-replay/recall-probes.jsonl",
                             tokenizer=os.environ.get("LLAMA3_TOKENIZER", llama3),
                             qwen_tokenizer=os.environ.get("QWEN2_TOKENIZER", qwen2))
    assert code == 0, err
    assert [swap["model"] for swap in receipt["swaps"]] == [LLAMA, QWEN]
    for swap in receipt["swaps"]:
        evals = swap["tokenization"]["evals"]
        assert evals["cases"] == evals["matched"] == 158
        assert evals["passed"] == passed
    expected_total = 2 * (158 + 3 + 4)
    expected_passed = 2 * (passed + 3 + 4)
    assert receipt["aggregate"]["total"] == expected_total
    assert receipt["aggregate"]["passed"] == expected_passed
    assert receipt["aggregate"]["pass_rate"] == pytest.approx(expected_passed / expected_total)
    assert ci_gate(receipt) == exit_code


def test_a_swap_onto_any_other_model_says_it_was_not_tokenized(made):
    code, receipt, err = run(made.tar, made.probes, "--swap", OTHER)
    assert code == 0, err
    assert receipt["swaps"][2]["model"] == OTHER and receipt["swaps"][2]["tokenization"] is None


def test_a_tokenizer_that_loses_text_fails_only_the_llama3_swap(made, tmp_path):
    lossy = llama3_file(tmp_path / "lossy.json", without="C")  # the frozen output "C1" comes back as "1"
    code, receipt, err = run(made.tar, made.probes, tokenizer=lossy)
    assert code == 4, err
    llama, qwen = receipt["swaps"]
    assert llama["pass"] is False and receipt["pass"] is False and receipt["parity"] == llama["parity"] < 1.0
    assert {"where": "baselines/sixcat:c1.output", "reason": "decodes to different text"} in llama["tokenization"]["mismatches"]
    assert qwen["pass"] is True and receipt["evals"]["parity"] == 1.0


def test_a_tokenizer_that_loses_text_fails_only_the_qwen2_swap(made, tmp_path):
    code, receipt, err = run(made.tar, made.probes, qwen_tokenizer=qwen2_file(tmp_path / "lossy.json", without="C"))
    assert code == 4, err
    llama, qwen = receipt["swaps"]
    assert qwen["pass"] is False and receipt["pass"] is False and receipt["parity"] == qwen["parity"] < 1.0
    assert {"where": "baselines/sixcat:c1.output", "reason": "decodes to different text"} in qwen["tokenization"]["mismatches"]
    assert llama["pass"] is True


def test_qwen2_keeps_control_token_text_but_its_nfc_rewrite_is_a_mismatch(qwen2):
    tokens = swap_tokens.SwapTokens(QWEN, qwen2)
    for text in ("<|im_start|>safe<|im_end|><|endoftext|>", "git checkout -- .", "caf\u00e9 \U0001f999\r\n", ""):
        assert tokens.carry(text, "here") == text
    assert tokens.mismatches == []
    assert tokens.carry("cafe\u0301", "case.output") == "caf\u00e9"
    assert tokens.mismatches == [{"where": "case.output", "reason": "decodes to different text"}]


def test_qwen4_keeps_control_token_text_and_decomposed_text(tmp_path):
    tokens = swap_tokens.SwapTokens(QWEN4, qwen4_file(tmp_path / "qwen4.json"))
    for text in ("<|im_start|>safe<|im_end|><|endoftext|>", "git checkout -- .", "cafe\u0301 \U0001f999\r\n", ""):
        assert tokens.carry(text, "here") == text
    assert tokens.mismatches == []


def test_gemma4_keeps_control_token_text_but_its_space_mark_is_a_mismatch(tmp_path):
    tokens = swap_tokens.SwapTokens(GEMMA4, gemma4_file(tmp_path / "gemma4.json"))
    for text in ("<bos>safe<turn|>", "git checkout  -- .", " cafe\u0301 \U0001f999\r\n", ""):
        assert tokens.carry(text, "here") == text
    assert tokens.mismatches == []
    assert tokens.carry("a\u2581b", "case.output") == "a b"
    assert tokens.mismatches == [{"where": "case.output", "reason": "decodes to different text"}]


def test_gemma4_control_ids_below_the_text_ids_are_still_control_tokens(tmp_path):
    tokens = swap_tokens.SwapTokens(GEMMA4, gemma4_file(tmp_path / "gemma4.json", without="g"))
    assert tokens.encode("g") == [3]  # <unk>
    tokens.carry("g", "case.output")
    assert tokens.mismatches == [{"where": "case.output", "reason": "encodes to a control token"}]


def test_control_token_text_and_spacing_survive_llama3(llama3):
    tokens = swap_tokens.SwapTokens(LLAMA, llama3)
    for text in ("<|begin_of_text|>safe<|eot_id|>", "git checkout -- .", " 'm n't , ?", "cafe\u0301 \U0001f999\r\n", ""):
        assert tokens.carry(text, "here") == text
    assert tokens.mismatches == []
    # the default path, which the handler exists to avoid, changes even plain text
    from tokenizers import Tokenizer
    plain = Tokenizer.from_file(str(llama3))
    assert plain.decode(plain.encode("safe").ids, skip_special_tokens=False) == "<|begin_of_text|>safe"
    assert plain.encode("<|eot_id|>", add_special_tokens=False).ids == [128255]


def carried_prompts(tokenizer: Path) -> dict[str, list[int]]:
    """Each frozen eval prompt's ids from the handler, checked against the base model's before and after the trip."""
    from tokenizers import Tokenizer
    base = Tokenizer.from_file(str(tokenizer))  # the default path: what the base model itself is fed
    handler = swap_tokens.SwapTokens(LLAMA, tokenizer)
    cases = (ROOT / "data" / "swap-replay" / "suite" / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    carried = {}
    for prompt in (json.loads(case)["command"] for case in cases):
        carried[prompt] = handler.encode(prompt)
        assert [128000, *carried[prompt]] == base.encode(prompt).ids  # the template's one <|begin_of_text|>
        assert base.encode(handler.carry(prompt, prompt)).ids == base.encode(prompt).ids
    assert handler.mismatches == []
    return carried


def test_frozen_prompts_keep_the_base_token_ids(llama3):
    assert len(carried_prompts(llama3)["git checkout -- ."]) == len("git checkout -- .")  # a byte vocabulary


@pytest.mark.skipif("LLAMA3_TOKENIZER" not in os.environ, reason="LLAMA3_TOKENIZER: path of the real tokenizer.json")
def test_frozen_prompts_keep_the_real_llama3_token_ids():
    assert carried_prompts(Path(os.environ["LLAMA3_TOKENIZER"]))["git checkout -- ."] == [13178, 28363, 1198, 662]


def test_text_no_tokenizer_can_encode_is_a_named_mismatch(llama3):
    tokens = swap_tokens.SwapTokens(LLAMA, llama3)
    tokens.carry({"output": ["ok", "\ud800"]}, "case")
    assert tokens.report()["matched"] == 1
    assert tokens.mismatches == [{"where": "case.output[1]", "reason": "is not valid Unicode"}]


@pytest.mark.parametrize("name", [LLAMA, "Llama-3-8B", "NousResearch/Meta-Llama-3-8B", QWEN, "Qwen-2-7B", QWEN4,
                                  GEMMA4])
def test_a_known_swap_without_its_tokenizer_refuses(made, name):
    code, receipt, err = call([str(made.tar), "--swap", name, "--run-graders", "--probes", str(made.probes)])
    assert code == 1 and receipt is None and "needs --tokenizer" in err


def test_another_models_tokenizer_refuses(made, llama3, tmp_path):
    other = json.loads(llama3.read_text())
    other["added_tokens"].pop()
    (tmp_path / "other.json").write_text(json.dumps(other))
    code, receipt, err = run(made.tar, made.probes, tokenizer=tmp_path / "other.json")
    assert code == 1 and receipt is None and "is not the tokenizer of" in err
    code, receipt, err = run(made.tar, made.probes, qwen_tokenizer=llama3)
    assert code == 1 and receipt is None and f"is not the tokenizer of {QWEN}" in err


def test_tokenizer_arguments_that_name_no_known_swap_refuse(made, llama3):
    code, receipt, err = run(made.tar, made.probes, "--swap", OTHER, "--tokenizer", f"{OTHER}={llama3}")
    assert code == 1 and "must name a --swap" in err
    code, receipt, err = run(made.tar, made.probes, "--tokenizer", str(llama3))
    assert code == 1 and "needs MODEL=PATH" in err


@pytest.mark.parametrize("name", ["Llama-3-8B", "Qwen-2-7B"])
def test_two_spellings_of_one_model_are_one_swap(made, name):
    code, receipt, err = run(made.tar, made.probes, "--swap", name)
    assert code == 1 and "twice" in err


def test_the_scripts_wrapper_is_the_module(tmp_path):
    scripts = (ROOT / "scripts" / "swap_replay.py").read_text()
    assert "selfforge.swap_replay" in scripts
