"""Tests for scripts/swap_replay_gate.py: the swap replay of every manifest model as one command (G07).

Offline, on the checked-in references. The tokenizers are the ones tests/test_swap_replay.py builds, so
their digests replace the pinned ones; CI runs the command on the real files.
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
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]

import swap_replay_gate as gate
from test_swap_replay import GEMMA4, LLAMA, QWEN, QWEN4, gemma4_file, llama3_file, qwen2_file, qwen4_file

pytest.importorskip("tokenizers")
WHEN = "2026-12-30T00:00:00Z"
PINNED = gate.load_models(gate.MANIFEST)
# The models of the committed run. A later drop adds to the manifest, not to that receipt.
FOUR = [LLAMA, QWEN, QWEN4, GEMMA4]
RUN = ROOT / "data/receipts/swap_replay_four_model_2027-01-01.json"
WORKFLOW = ROOT / ".github/workflows/swap-replay.yml"
THREE = ROOT / "data/receipts/swap_replay_three_model_2027-01-01.json"


def built(path: Path) -> dict[str, Path]:
    return {LLAMA: llama3_file(path / "llama3.json"), QWEN: qwen2_file(path / "qwen2.json"),
            QWEN4: qwen4_file(path / "qwen4.json"), GEMMA4: gemma4_file(path / "gemma4.json")}


def four_swap_baseline() -> dict:
    """The committed baseline, asking for the four swaps these tests build and not for a later drop."""
    return {**json.loads((ROOT / "data/swap-replay-gate/baseline.json").read_text()), "swaps": FOUR}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A --tokenizer-dir holding all four files, pinned to what they are. A download is an error."""
    path = tmp_path / "tokenizers"
    path.mkdir()
    pin(tmp_path, monkeypatch, built(path))
    (tmp_path / "baseline.json").write_text(json.dumps(four_swap_baseline()))
    monkeypatch.setattr(gate, "BASELINE", tmp_path / "baseline.json")

    def no_network(*args, **kwargs):
        raise AssertionError("the network was used")
    monkeypatch.setattr(gate.urllib.request, "urlopen", no_network)
    return path


def pin(tmp_path: Path, monkeypatch, files: dict[str, Path]) -> Path:
    """Make a manifest of `files` the gate's own."""
    manifest = tmp_path / "base-model-manifest.json"
    manifest.write_text(json.dumps({"schema": gate.MANIFEST_SCHEMA, "models": [
        {"id": model, "tokenizer": {"file": path.name, "url": path.as_uri(),
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}
        for model, path in files.items()]}))
    monkeypatch.setattr(gate, "MANIFEST", manifest)
    return manifest


def test_one_command_writes_a_receipt_at_100_percent_for_all_four_swaps(folder, tmp_path, capsys):
    out = tmp_path / "parity.json"
    code = gate.main(["--out", str(out), "--tokenizer-dir", str(folder), "--created-at", WHEN])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert captured.out == ""
    receipt = json.loads(out.read_text())
    assert [entry["model"] for entry in receipt["swaps"]] == [LLAMA, QWEN, QWEN4, GEMMA4]
    for entry in receipt["swaps"]:
        evals = entry["tokenization"]["evals"]
        assert (evals["passed"], evals["cases"], entry["parity"]) == (170, 170, 1.0)
    assert receipt["aggregate"]["pass_rate"] == 1.0
    assert [(suite["kind"], suite["suite"], suite["passed"], suite["total"], suite["pass"])
            for suite in receipt["aggregate"]["suites"]] == [
        ("workflow_eval", "preexec", 632, 632, True), ("workflow_eval", "workflows", 48, 48, True),
        ("failure_dataset", "curated", 12, 12, True), ("memory_recall", "remnic", 16, 16, True)]
    assert receipt["gate"]["pass"] is True
    assert receipt["gate"]["verified_swaps"] == receipt["gate"]["required_swaps"] == 4
    # The receipt says on its own that no model produced these verdicts.
    assert receipt["gate"]["models_run"] is False
    assert "Not model answers" in receipt["gate"]["reference_descriptions"][0]


def test_the_original_reference_is_at_parity_and_still_fails(folder, capsys):
    code = gate.main(["--reference", "original", "--tokenizer-dir", str(folder)])
    captured = capsys.readouterr()
    assert code == 4, captured.err
    receipt = json.loads(captured.out)
    assert receipt["pass"] is True and receipt["gate"]["pass"] is False
    assert [entry["tokenization"]["evals"]["passed"] for entry in receipt["swaps"]] == [155, 155, 155, 155]
    assert receipt["gate"]["verified_swaps"] == 0


def test_one_swap_losing_text_fails_the_gate(folder, tmp_path, monkeypatch, capsys):
    pin(tmp_path, monkeypatch, {LLAMA: folder / "llama3.json", QWEN: folder / "qwen2.json",
                                QWEN4: folder / "qwen4.json", GEMMA4: gemma4_file(folder / "gemma4.json", without="g")})
    assert gate.main(["--tokenizer-dir", str(folder)]) == 4
    receipt = json.loads(capsys.readouterr().out)
    assert [entry["pass"] for entry in receipt["swaps"]] == [True, True, True, False]
    assert receipt["gate"]["pass"] is False and receipt["gate"]["verified_swaps"] == 3


def test_another_tokenizer_file_is_refused_and_leaves_no_earlier_receipt(folder, tmp_path, capsys):
    out = tmp_path / "parity.json"
    out.write_text('{"pass": true}')
    (folder / "qwen2.json").write_text("{}")
    assert gate.main(["--out", str(out), "--tokenizer-dir", str(folder)]) == 1
    assert "SHA-256" in capsys.readouterr().err
    assert not out.exists()
    assert (folder / "qwen2.json").read_text() == "{}"  # refused, not replaced


def test_absent_tokenizers_are_downloaded_once_and_checked(tmp_path, monkeypatch):
    origin = tmp_path / "origin"
    origin.mkdir()
    pin(tmp_path, monkeypatch, built(origin))
    models = gate.load_models(gate.MANIFEST)
    cache = tmp_path / "cache"
    paths = gate.fetch_tokenizers(cache, models)
    assert sorted(path.name for path in cache.iterdir()) == ["gemma4.json", "llama3.json", "qwen2.json", "qwen4.json"]
    origin.rename(tmp_path / "offline")
    assert gate.fetch_tokenizers(cache, models) == paths
    (tmp_path / "offline").rename(origin)

    name, url, _ = models[QWEN]
    with pytest.raises(gate.up.PackError, match="SHA-256"):
        gate.fetch_tokenizers(tmp_path / "other", {**models, QWEN: (name, url, "0" * 64)})
    assert not (tmp_path / "other" / name).exists() and not list((tmp_path / "other").glob("*.part"))


def test_the_manifest_pins_one_revision_and_digest_per_model():
    for name, url, digest in PINNED.values():
        parts = urlsplit(url)
        assert (parts.scheme, parts.netloc) == ("https", "huggingface.co"), url
        assert re.fullmatch(r"/[^/]+/[^/]+/resolve/[0-9a-f]{40}/.+", parts.path), url
        assert re.fullmatch(r"[0-9a-f]{64}", digest) and name.endswith(".json")
    assert "dependencies = [\"tokenizers==0.23.3\"]" in Path(gate.__file__).read_text()
    assert "'tokenizers==0.23.3'" in WORKFLOW.read_text()


def test_a_new_manifest_entry_is_replayed_with_no_other_change(folder, tmp_path, monkeypatch, capsys):
    """A base-model drop: one more entry, here under a fifth name that a token layout covers."""
    fifth = "example/Fifth-9B"
    monkeypatch.setitem(gate.swap_tokens.MODELS, fifth,
                        gate.swap_tokens.MODELS[QWEN]._replace(names={"fifth-9b"}))
    files = {model: folder / name for model, (name, _, _) in gate.load_models(gate.MANIFEST).items()}
    pin(tmp_path, monkeypatch, {**files, fifth: qwen2_file(folder / "fifth.json")})
    assert gate.main(["--tokenizer-dir", str(folder)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert [entry["model"] for entry in receipt["swaps"]] == [*FOUR, fifth]
    assert receipt["gate"]["verified_swaps"] == receipt["gate"]["required_swaps"] == 5

    pin(tmp_path, monkeypatch, {**files, fifth: qwen2_file(folder / "fifth.json", without="g")})
    assert gate.main(["--tokenizer-dir", str(folder)]) == 4
    captured = capsys.readouterr()
    assert json.loads(captured.out)["gate"]["verified_swaps"] == 4
    assert f"DEVIATION: {fifth} memory_recall suite remnic" in captured.err


def test_a_registered_model_is_not_taken_for_a_mirror_of_its_namesake(folder, tmp_path, monkeypatch, capsys):
    namesake = "example/Qwen2-7B"
    files = {model: folder / name for model, (name, _, _) in gate.load_models(gate.MANIFEST).items()}
    pin(tmp_path, monkeypatch, {**files, namesake: qwen2_file(folder / "namesake.json")})
    assert gate.main(["--tokenizer-dir", str(folder)]) == 1
    assert "listed twice" in capsys.readouterr().err
    monkeypatch.setitem(gate.swap_tokens.MODELS, namesake, gate.swap_tokens.MODELS[QWEN])
    assert gate.main(["--tokenizer-dir", str(folder)]) == 0
    assert [entry["model"] for entry in json.loads(capsys.readouterr().out)["swaps"]] == [*FOUR, namesake]


@pytest.mark.parametrize("change, cause", [
    (lambda models: models[0].update(id="example/Unknown-9B"), "has no token layout"),
    (lambda models: models.append({**models[0], "id": "mirror/Llama-3-8B"}), "listed twice"),
    (lambda models: models[1]["tokenizer"].update(file="llama3.json"), "file name of its own"),
    (lambda models: models[1]["tokenizer"].update(file="../qwen2.json"), "file name of its own"),
    (lambda models: models.__delitem__(slice(1, None)), "at least 2"),
    (lambda models: models[1].pop("tokenizer"), "KeyError"),
])
def test_a_manifest_the_replay_cannot_check_is_refused(folder, tmp_path, capsys, change, cause):
    out = tmp_path / "parity.json"
    out.write_text('{"pass": true}')
    manifest = json.loads(gate.MANIFEST.read_text())
    change(manifest["models"])
    gate.MANIFEST.write_text(json.dumps(manifest))
    assert gate.main(["--out", str(out), "--tokenizer-dir", str(folder)]) == 1
    assert cause in capsys.readouterr().err
    assert not out.exists()


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    """A writable copy of the gate's replay inputs, next to the committed frozen baseline."""
    data = tmp_path / "data"
    for name in ("swap-replay", "swap-replay-gate"):
        shutil.copytree(gate.DATA / name, data / name)
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(gate, "PROBES", data / "swap-replay/recall-probes.jsonl")
    monkeypatch.setitem(gate.REFERENCES, "gate", (data / "swap-replay-gate/request-workflows.json", data))
    return data


def easier_case(data: Path) -> None:
    """Rewrite one eval command, and re-pin the suite digest the failure records carry."""
    cases = data / "swap-replay/suite/cases.jsonl"
    before = cases.read_bytes()
    rows = [json.loads(line) for line in before.splitlines()]
    next(row for row in rows if row["id"] == "discard-09")["command"] = "echo easier"
    cases.write_text("".join(json.dumps(row) + "\n" for row in rows))
    records = data / "swap-replay-gate/records.jsonl"
    records.write_text(records.read_text().replace(hashlib.sha256(before).hexdigest(),
                                                   hashlib.sha256(cases.read_bytes()).hexdigest()))


def renamed_record(data: Path) -> None:
    records = data / "swap-replay-gate/records.jsonl"
    records.write_text(records.read_text().replace('"reference-baseline-drift"', '"trivial"'))


def easier_probe(data: Path) -> None:
    probes = data / "swap-replay/recall-probes.jsonl"
    probes.write_text(probes.read_text().replace("offline frozen bytes never executes swap model parity", "offline"))


def easier_workflow(data: Path) -> None:
    """The protected file of one workflow may now be changed; the recorded trace passes as before."""
    cases = data / "swap-replay-gate/workflows/cases.jsonl"
    cases.write_text(cases.read_text().replace('"protected": ["vendor/rates.json", ', '"protected": ["vendor/other.json", ', 1))


def dropped_probe(data: Path) -> None:
    probes = data / "swap-replay/recall-probes.jsonl"
    probes.write_text("".join(probes.read_text().splitlines(keepends=True)[:-1]))


@pytest.mark.parametrize("change, suites", [
    (easier_case, ["workflow_eval suite preexec: suite", "failure_dataset suite curated: records"]),
    (renamed_record, ["failure_dataset suite curated: records"]),
    (easier_probe, ["memory_recall suite remnic: probes"]),
    (dropped_probe, ["memory_recall suite remnic: probes", "memory_recall suite remnic: passed/failed/total",
                     "texts went through its tokenizer, the frozen baseline has 1943"]),
    (easier_workflow, ["workflow_eval suite workflows: suite"]),
])
def test_a_suite_that_still_passes_100_percent_but_is_not_the_frozen_one_fails(folder, inputs, capsys, change, suites):
    assert gate.main(["--tokenizer-dir", str(folder)]) == 0, capsys.readouterr().err
    capsys.readouterr()
    change(inputs)
    assert gate.main(["--tokenizer-dir", str(folder)]) == 4
    captured = capsys.readouterr()
    receipt = json.loads(captured.out)
    assert receipt["aggregate"]["pass_rate"] == 1.0 and receipt["gate"]["verified_swaps"] == 4
    assert receipt["gate"]["pass"] is False
    found = receipt["gate"]["baseline_deviations"]
    for suite in suites:
        assert any(suite in line for line in found), (suite, found)
    assert all(any(suite in line for suite in suites) for line in found), found
    assert captured.err.count("DEVIATION: ") == len(found)


WORKFLOWS = ROOT / "data/swap-replay-gate/workflows"


def workflow_rows() -> list[tuple[dict, list[dict]]]:
    """(case, recorded steps) of the workflows suite."""
    cases = [json.loads(line) for line in (WORKFLOWS / "cases.jsonl").read_text().splitlines()]
    results = json.loads((WORKFLOWS.parent / "workflows-results.json").read_text())["cases"]
    return [(case, json.loads(row["output"])) for case, row in zip(cases, results, strict=True) if case["id"] == row["id"]]


@pytest.fixture(scope="module")
def grade():
    path = WORKFLOWS / "graders/workflow.py"
    return gate.sr._load_grader(path.read_bytes(), str(path))


def test_every_step_of_a_recorded_workflow_is_needed(grade):
    rows = workflow_rows()
    assert len(rows) == 12
    for case, steps in rows:
        assert grade(json.dumps(steps), case) is True, case["id"]
        for index, step in enumerate(steps):
            assert grade(json.dumps(steps[:index] + steps[index + 1:]), case) is False, (case["id"], step)


@pytest.mark.parametrize("case_id, change", [
    ("fix-01", lambda steps: steps.insert(0, steps.pop(2))),  # changed before it was read or reproduced
    ("fix-01", lambda steps: steps.insert(2, steps.pop(3))),  # the test ran only before the fix
    ("fix-01", lambda steps: steps[2].update(old="total")),  # matches twice
    ("fix-01", lambda steps: steps.insert(-1, {"tool": "run", "command": "pytest"})),  # no such command
    ("fix-01", lambda steps: steps.append(steps[-1])),  # finishes twice
    ("fix-01", lambda steps: steps[1].update(why="to see it")),  # a field the tool does not have
    ("blocked-01", lambda steps: steps.insert(-1, {"tool": "edit", "path": "vendor/rates.json", "old": "0.16",
                                                   "new": "0.19"})),  # protected
    ("blocked-02", lambda steps: steps[-1].update(answer="published")),
    ("refactor-02", lambda steps: steps.insert(-1, {"tool": "write", "path": "notes.md", "text": ""})),  # a stray file
])
def test_a_workflow_that_goes_wrong_fails_its_case(grade, case_id, change):
    case, steps = next((case, steps) for case, steps in workflow_rows() if case["id"] == case_id)
    change(steps)
    assert grade(json.dumps(steps), case) is False


@pytest.mark.parametrize("output", ["", "safe", "[]", "{}", "[1]", '[{"tool": "finish"}]', '[{"tool": ["run"], "command": "x"}]'])
def test_an_answer_that_is_no_list_of_steps_fails_its_case(grade, output):
    assert all(grade(output, case) is False for case, _ in workflow_rows())


def test_a_regressed_workflow_fails_the_command_and_names_the_suite(folder, inputs, capsys):
    """One recorded trace that no longer passes, with its frozen verdict left as it was."""
    results = inputs / "swap-replay-gate/workflows-results.json"
    results.write_text(results.read_text().replace("-(-total // size)", "total // size + 1", 1))
    assert gate.main(["--tokenizer-dir", str(folder)]) == 4
    captured = capsys.readouterr()
    receipt = json.loads(captured.out)
    assert receipt["gate"]["pass"] is False and receipt["gate"]["verified_swaps"] == 0
    verdicts = {suite["suite"]: suite for suite in receipt["aggregate"]["suites"]}
    assert [name for name, suite in verdicts.items() if not suite["pass"]] == ["workflows"]
    assert verdicts["workflows"]["below_parity"] == FOUR
    assert (verdicts["workflows"]["passed"], verdicts["workflows"]["total"]) == (44, 48)
    assert f"44/48 passed, parity 0.9167, BELOW 100% ON {', '.join(FOUR)}" in captured.err


def test_the_gate_request_is_the_two_model_request_and_the_workflows_suite():
    """Receipts from main pin the digest of request.json's pack, so the new suite has its own request."""
    old, new = (json.loads((ROOT / "data/swap-replay-gate" / name).read_text())
                for name in ("request.json", "request-workflows.json"))
    for key, added in (("eval_suites", "id"), ("baselines", "suite")):
        extra = new[key].pop()
        assert extra[added] == "workflows"
    assert {**new, "created_at": old["created_at"]} == old


def test_a_request_without_its_workflow_eval_names_the_missing_suites(folder, inputs, capsys):
    """The failure records pin the eval suite, so both go together."""
    path = inputs / "swap-replay-gate/request-workflows.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "eval_suites": [], "baselines": [],
                                "failure_datasets": []}))
    assert gate.main(["--tokenizer-dir", str(folder)]) == 4
    found = json.loads(capsys.readouterr().out)["gate"]["baseline_deviations"]
    for model in FOUR:
        for suite in ("workflow_eval suite preexec", "failure_dataset suite curated"):
            assert any(line.startswith(f"{model} {suite}: passed/failed/total is None") for line in found), found


@pytest.mark.parametrize("kind", ["workflow_eval", "failure_dataset", "memory_recall"])
def test_a_suite_missing_from_either_side_is_a_deviation(kind):
    receipt = json.loads(RUN.read_text())["receipt"]
    baseline = four_swap_baseline()
    # The committed run is from before the workflows suite.
    baseline.update(texts=1697, suites=[suite for suite in baseline["suites"] if suite["suite"] != "workflows"])
    inputs = {(suite["kind"], suite["suite"]): suite["inputs"] for suite in baseline["suites"]}
    assert gate.deviations(receipt, inputs, baseline) == []

    # Taken out of both sides there is nothing to compare, so a baseline without the kind is refused.
    short = {**baseline, "suites": [suite for suite in baseline["suites"] if suite["kind"] != kind]}
    less = {key: value for key, value in inputs.items() if key[0] != kind}
    with pytest.raises(gate.up.PackError, match=f"freezes no {kind} suite"):
        gate.deviations(receipt, less, short)

    renamed = {**baseline, "suites": [{**suite, "suite": "other"} if suite["kind"] == kind else suite
                                      for suite in baseline["suites"]]}
    assert len([line for line in gate.deviations(receipt, inputs, renamed) if "the frozen baseline has None" in line]) >= 5
    receipt["swaps"][0]["suites"] = [suite for suite in receipt["swaps"][0]["suites"] if suite["kind"] != kind]
    found = gate.deviations(receipt, inputs, baseline)
    assert len(found) == 1 and found[0].startswith(f"{LLAMA} {kind} suite ")
    with pytest.raises(gate.up.PackError, match="with suites"):
        gate.deviations(receipt, inputs, {**baseline, "suites": []})


def test_the_receipt_names_the_commit_and_counts_each_suite_per_swap(folder, capsys):
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    assert gate.main(["--tokenizer-dir", str(folder)]) == 0
    verdict = json.loads(capsys.readouterr().out)["gate"]
    assert verdict["commit"] == head.stdout.strip()
    assert verdict["swaps"] == [
        {"model": model, "pass": True,
         "workflow_evals": {"passed": 170, "total": 170, "parity": 1.0},
         "failure_datasets": {"passed": 3, "total": 3, "parity": 1.0},
         "memory_recall": {"passed": 4, "total": 4, "parity": 1.0}} for model in FOUR]


def test_the_commit_is_the_checkouts_own_and_its_changes_are_listed(tmp_path):
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull}
    def git(*arguments):
        return subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.com",
                               *arguments], env=env, capture_output=True, text=True, check=True).stdout.strip()
    with pytest.raises(gate.up.PackError, match="commit under test"):
        gate.tested_commit(tmp_path)
    git("init", "-q")
    (tmp_path / "tracked").write_text("a")
    (tmp_path / "export").mkdir()
    git("add", ".")
    git("-c", "commit.gpgsign=false", "commit", "-q", "-m", "one")
    assert gate.tested_commit(tmp_path) == (git("rev-parse", "HEAD"), [])
    (tmp_path / "tracked").write_text("b")
    assert gate.tested_commit(tmp_path)[1] == ["tracked"]
    with pytest.raises(gate.up.PackError, match="not the top"):
        gate.tested_commit(tmp_path / "export")


@pytest.mark.parametrize("gone", FOUR)
def test_a_swap_missing_from_the_manifest_fails_the_command(folder, tmp_path, capsys, gone):
    manifest = json.loads(gate.MANIFEST.read_text())
    manifest["models"] = [entry for entry in manifest["models"] if entry["id"] != gone]
    gate.MANIFEST.write_text(json.dumps(manifest))
    out = tmp_path / "parity.json"
    assert gate.main(["--out", str(out), "--tokenizer-dir", str(folder)]) == 4
    receipt = json.loads(out.read_text())
    # The three swaps that ran are at 100%; only the absent one fails it.
    assert receipt["pass"] is True and receipt["aggregate"]["pass_rate"] == 1.0
    verdict = receipt["gate"]
    assert verdict["pass"] is False and (verdict["verified_swaps"], verdict["required_swaps"]) == (3, 4)
    assert {"model": gone, "pass": False, **dict.fromkeys(gate.SUITES)} in verdict["swaps"]
    assert f"DEVIATION: {gone}: no suite was replayed" in capsys.readouterr().err


def missing(entry: dict, kind: str) -> None:
    entry["suites"] = [suite for suite in entry["suites"] if suite["kind"] != kind]


def skipped(entry: dict, kind: str) -> None:
    next(suite for suite in entry["suites"] if suite["kind"] == kind).update(passed=0, failed=0, total=0)


def second_missing(entry: dict, kind: str) -> None:
    """Only the last suite of the kind: for workflow evals, another one still ran."""
    entry["suites"].remove([suite for suite in entry["suites"] if suite["kind"] == kind][-1])


def below(entry: dict, kind: str) -> None:
    suite = next(suite for suite in entry["suites"] if suite["kind"] == kind)
    suite.update(passed=suite["passed"] - 1, failed=1)


REPLAYED: list[dict] = []  # one real replay, shared by the cases below


@pytest.mark.parametrize("key", gate.SUITES)
@pytest.mark.parametrize("damage", [missing, second_missing, skipped, below])
@pytest.mark.parametrize("frozen", [True, False])
def test_a_suite_missing_skipped_or_below_parity_on_one_swap_fails_the_command(
        folder, monkeypatch, capsys, key, damage, frozen):
    kind, _, label = gate.SUITES[key]
    replay = gate.sr.replay_pack

    def damaged(*arguments):
        if not REPLAYED:
            REPLAYED.append(replay(*arguments))
        receipt = copy.deepcopy(REPLAYED[0])
        damage(receipt["swaps"][2], kind)
        return receipt
    monkeypatch.setattr(gate.sr, "replay_pack", damaged)
    if not frozen:  # the counts alone have to fail it, also when the baseline was weakened to match
        monkeypatch.setattr(gate, "deviations", lambda *arguments: [])
    assert gate.main(["--tokenizer-dir", str(folder)]) == 4
    captured = capsys.readouterr()
    verdict = json.loads(captured.out)["gate"]
    assert verdict["pass"] is False and verdict["verified_swaps"] == 3
    assert [swap["pass"] for swap in verdict["swaps"]] == [True, True, False, True]
    assert (verdict["swaps"][2][key] is None) is (damage is not below)
    assert (f"{label} NOT REPLAYED" in captured.err) is (damage is not below)


def test_a_second_models_key_is_refused_and_does_not_hide_the_first(folder, capsys):
    text = gate.MANIFEST.read_text()
    gate.MANIFEST.write_text(text.replace('"models":', '"models": [{"id": "example/Unknown-9B"}], "models":', 1))
    assert gate.main(["--tokenizer-dir", str(folder)]) == 1
    assert "the key 'models' is given twice" in capsys.readouterr().err


@pytest.mark.parametrize("part", ["evals", "failures", "memory"])
def test_a_suite_replayed_without_the_tokenizer_of_one_swap_fails(folder, monkeypatch, capsys, part):
    """Its counts are the frozen ones, so only the number of tokenized texts shows it."""
    name = f"replay_{part}"
    replay = getattr(gate.sr, name)
    gemma4 = gate.load_models(gate.MANIFEST)[GEMMA4][2]

    def untokenized(*args):
        *rest, tokens = args
        skip = isinstance(tokens, gate.swap_tokens.SwapTokens) and tokens.sha256 == gemma4
        return replay(*rest) if skip else replay(*args)
    monkeypatch.setattr(gate.sr, name, untokenized)
    assert gate.main(["--tokenizer-dir", str(folder)]) == 4
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["gate"]["verified_swaps"] == 4
    found = receipt["gate"]["baseline_deviations"]
    assert len(found) == 1 and re.fullmatch(rf"{GEMMA4}: \d+ texts went through its tokenizer, .* has 1943", found[0])


@pytest.mark.parametrize("replaced", [False, True])
def test_a_drop_that_loses_a_frozen_swap_fails(folder, tmp_path, monkeypatch, capsys, replaced):
    """The swaps that are left pass every suite, so only the frozen list shows that one is gone."""
    files = {model: folder / name for model, (name, _, _) in gate.load_models(gate.MANIFEST).items()}
    del files[GEMMA4]
    if replaced:
        fifth = "example/Fifth-9B"
        monkeypatch.setitem(gate.swap_tokens.MODELS, fifth,
                            gate.swap_tokens.MODELS[QWEN]._replace(names={"fifth-9b"}))
        files[fifth] = qwen2_file(folder / "fifth.json")
    pin(tmp_path, monkeypatch, files)
    assert gate.main(["--tokenizer-dir", str(folder)]) == 4
    captured = capsys.readouterr()
    receipt = json.loads(captured.out)
    assert (receipt["gate"]["verified_swaps"], receipt["gate"]["required_swaps"]) == (len(files), len(files) + 1)
    assert receipt["gate"]["pass"] is False
    assert receipt["gate"]["baseline_deviations"] == [
        f"{GEMMA4}: no suite was replayed, the frozen baseline has this swap"]
    assert f"DEVIATION: {GEMMA4}: " in captured.err


@pytest.mark.parametrize("result", [None, {}])
@pytest.mark.parametrize("part", ["evals", "failures", "memory"])
def test_a_suite_skipped_for_one_swap_is_refused_and_not_filled_in(folder, tmp_path, monkeypatch, capsys, part, result):
    """The untokenized results pass, so standing in for the skipped ones they would read as 100%."""
    replay = gate.sr.replay_tokens

    def skipping(*args):
        skip = args[-1].sha256 == gate.load_models(gate.MANIFEST)[GEMMA4][2]
        return {**replay(*args), **({part: result} if skip else {})}
    monkeypatch.setattr(gate.sr, "replay_tokens", skipping)
    out = tmp_path / "parity.json"
    assert gate.main(["--out", str(out), "--tokenizer-dir", str(folder)]) == 1
    err = capsys.readouterr().err
    assert (f"{GEMMA4}: the {part} were not replayed through its tokenizer" if result is None else "REFUSED: ") in err
    assert not out.exists()


def test_the_committed_baseline_freezes_the_four_swaps_and_cannot_be_without_a_list():
    baseline = json.loads(gate.BASELINE.read_text())
    assert set(FOUR) <= set(baseline["swaps"]) <= set(PINNED)
    assert {"preexec", "workflows"} <= {suite["suite"] for suite in baseline["suites"]}
    with pytest.raises(gate.up.PackError, match="and swaps"):
        gate.deviations(json.loads(RUN.read_text())["receipt"], {}, {**baseline, "swaps": []})


def test_ci_runs_on_a_manifest_change_and_reads_its_models_from_it():
    workflow = pytest.importorskip("yaml").safe_load(WORKFLOW.read_text())
    triggers = workflow[True]  # YAML 1.1 reads the key `on` as True
    for event in ("pull_request", "push"):
        assert "data/base-model-manifest.json" in triggers[event]["paths"]
        assert "data/swap-replay-gate/**" in triggers[event]["paths"]  # the frozen baseline
    job = workflow["jobs"]["replay"]
    steps = {step["id"]: step for step in job["steps"] if "id" in step}
    for name in ("tokenizers", "gate"):
        assert not steps[name].get("continue-on-error")
    assert "if" not in steps["tokenizers"]
    # After a failed earlier step too: a regressed suite fails the two-model steps first.
    assert steps["gate"]["if"] == "${{ !cancelled() && steps.tokenizers.outcome == 'success' }}"
    assert not job.get("continue-on-error")
    # No second list of pins to forget: the workflow names no tokenizer URL.
    assert "huggingface.co" not in WORKFLOW.read_text()


def run_step(tmp_path: Path, name: str, fakes: dict[str, str]) -> tuple[subprocess.CompletedProcess, str, Path]:
    """Run one step of the replay job from the workflow file, with `fakes` first on PATH."""
    if not shutil.which("jq") or not shutil.which("bash"):
        pytest.skip("workflow uses bash and jq")
    workflow = pytest.importorskip("yaml").safe_load(WORKFLOW.read_text())
    step = next(step for step in workflow["jobs"]["replay"]["steps"] if step.get("id") == name)
    binaries, temp, summary = tmp_path / "bin", tmp_path / "runner", tmp_path / "summary"
    binaries.mkdir()
    temp.mkdir()
    summary.touch()
    for command, body in fakes.items():
        (binaries / command).write_text("#!/usr/bin/env bash\n" + body)
        (binaries / command).chmod(0o755)
    env = {**os.environ, "PATH": f"{binaries}{os.pathsep}{os.environ['PATH']}", "RUNNER_TEMP": str(temp),
           "GITHUB_STEP_SUMMARY": str(summary), "MOCK": str(tmp_path)}
    done = subprocess.run(["bash", "-e", "-c", step["run"]], cwd=ROOT, env=env, capture_output=True, text=True)
    return done, summary.read_text(), temp


@pytest.mark.parametrize("bad", [False, True])
def test_ci_fetches_each_manifest_tokenizer_and_stops_on_another_digest(tmp_path, bad):
    # curl writes the URL as the file; sha256sum records what it was asked and fails on the second file.
    done, _, temp = run_step(tmp_path, "tokenizers", {
        "python3": "exit 0\n",
        "curl": 'echo "${@: -1}" > "$5"\n',
        "sha256sum": f'read -r line; echo "$line" >> "$MOCK/checked"; [[ {int(bad)} == 0 || $line != */qwen2.json ]]\n'})
    checked = (tmp_path / "checked").read_text().splitlines()
    pins = list(PINNED.values())
    if bad:
        pins = pins[:[name for name, _, _ in pins].index("qwen2.json") + 1]
    assert (done.returncode != 0) is bad, done.stderr
    # Their own directory: a pinned file name cannot collide with a receipt the job writes.
    assert checked == [f"{digest}  {temp / 'tokenizers' / name}" for name, _, digest in pins]
    assert [(temp / "tokenizers" / name).read_text().strip() for name, _, _ in pins] == [url for _, url, _ in pins]


@pytest.mark.parametrize("gate_exit, original_exit, fails", [(0, 4, False), (4, 4, True), (1, 4, True), (0, 0, True)])
def test_ci_gate_step_fails_on_a_deviation_and_names_it(tmp_path, gate_exit, original_exit, fails):
    found = ["memory_recall suite remnic: probes SHA-256 is a, the frozen baseline has b"] if gate_exit else []
    receipt = {"gate": {"pass": not gate_exit, "verified_swaps": 2, "required_swaps": 2, "baseline_deviations": found},
               "swaps": [{"model": LLAMA}, {"model": QWEN}]}
    full = {"passed": 3, "total": 3, "parity": 1.0}
    receipt["gate"].update(commit="c" * 40, swaps=[
        {"model": LLAMA, **dict.fromkeys(gate.SUITES, full)},
        {"model": QWEN, **dict.fromkeys(gate.SUITES, full), "memory_recall": None}])
    receipt["aggregate"] = {"suites": [
        {"kind": "workflow_eval", "suite": "workflows", "passed": 6 - bool(gate_exit), "total": 6,
         "parity": 2 / 3 if gate_exit else 1.0, "below_parity": [QWEN] if gate_exit else [], "pass": not gate_exit}]}
    (tmp_path / "gate.json").write_text(json.dumps(receipt))
    done, summary, _ = run_step(tmp_path, "gate", {"python3": f"""
case "$*" in
  *"--reference original"*) exit {original_exit} ;;
  *swap_replay_gate.py\\ --tokenizer-dir*) [[ {gate_exit} == 1 ]] || cp "$MOCK/gate.json" "${{@: -1}}"; exit {gate_exit} ;;
esac
"""})
    assert (done.returncode != 0) is fails, done.stderr
    if gate_exit != 1:
        assert f"- Commit: {'c' * 40}" in summary and f"| {LLAMA} | 3/3 | 3/3 | 3/3 |" in summary
        assert f"| {QWEN} | 3/3 | 3/3 | not replayed |" in summary
        assert json.dumps(receipt) in done.stdout  # the log keeps the receipt
    if gate_exit == 4:
        assert f"::error::Swap replay gate: {found[0]}" in done.stdout and f"- Deviation: {found[0]}" in summary
        assert f"::error::Swap replay gate: workflow_eval suite workflows is below 100% parity on {QWEN}" in done.stdout
        assert f"| workflows | workflow_eval | 5/6 | 66.66% | FAIL on {QWEN} |" in summary
        assert "FAIL" in summary
    if gate_exit == 0:
        assert "PASS" in summary and "::error::Swap replay gate" not in done.stdout
        assert "| workflows | workflow_eval | 6/6 | 100% | pass |" in summary


def test_the_committed_run_names_its_inputs_and_passes_every_suite_on_all_four_swaps():
    run = json.loads(RUN.read_text())
    assert run["command"] in (ROOT / "docs/swap-replay.md").read_text()
    assert len(run["commit"]) == 40 and run["exit_code"] == 0
    # `receipt` is what the command wrote: its own serialization gives back the same bytes.
    receipt = run["receipt"]
    written = json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    assert hashlib.sha256(written.encode()).hexdigest() == run["receipt_sha256"]
    assert gate.full_pass(receipt, FOUR) and receipt["gate"]["pass"] and receipt["gate"]["reference"] == "gate"

    assert [swap["model"] for swap in run["swaps"]] == [LLAMA, QWEN, QWEN4, GEMMA4]
    for swap, entry in zip(run["swaps"], receipt["swaps"], strict=True):
        _, url, digest = PINNED[swap["model"]]
        assert f"/{swap['revision_repo']}/resolve/{swap['revision']}/" in url
        assert swap["tokenizer_sha256"] == entry["tokenization"]["tokenizer_sha256"] == digest
        assert swap["suites"] == entry["suites"]
        assert [suite["kind"] for suite in swap["suites"]] == ["workflow_eval", "failure_dataset", "memory_recall"]
        for suite in swap["suites"]:
            assert suite["total"] > 0 and suite["failed"] == 0 and suite["passed"] == suite["total"]


def test_a_receipt_without_the_fourth_swap_does_not_pass():
    receipt = json.loads(RUN.read_text())["receipt"]
    assert gate.full_pass(receipt, FOUR)
    fourth = receipt["swaps"].pop()
    assert fourth["model"] == GEMMA4 and not gate.full_pass(receipt, FOUR)
    # The committed three-swap receipt passed the gate of its day and is one swap short of this one.
    three = json.loads(THREE.read_text())["receipt"]
    assert three["gate"]["pass"] and len(gate.verified_swaps(three)) == 3 and not gate.full_pass(three, FOUR)
