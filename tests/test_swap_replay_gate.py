"""Tests for scripts/swap_replay_gate.py: the four-model swap replay as one command (G07).

Offline, on the checked-in references. The tokenizers are the ones tests/test_swap_replay.py builds, so
their digests replace the pinned ones; CI runs the command on the real files.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]

import swap_replay_gate as gate
from test_swap_replay import GEMMA4, LLAMA, QWEN, QWEN4, gemma4_file, llama3_file, qwen2_file, qwen4_file

pytest.importorskip("tokenizers")
WHEN = "2026-12-30T00:00:00Z"
PINNED = dict(gate.TOKENIZERS)
RUN = ROOT / "data/receipts/swap_replay_four_model_2027-01-01.json"
THREE = ROOT / "data/receipts/swap_replay_three_model_2027-01-01.json"


def built(path: Path) -> dict[str, Path]:
    return {LLAMA: llama3_file(path / "llama3.json"), QWEN: qwen2_file(path / "qwen2.json"),
            QWEN4: qwen4_file(path / "qwen4.json"), GEMMA4: gemma4_file(path / "gemma4.json")}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A --tokenizer-dir holding all four files, pinned to what they are. A download is an error."""
    path = tmp_path / "tokenizers"
    path.mkdir()
    pin(monkeypatch, built(path))

    def no_network(*args, **kwargs):
        raise AssertionError("the network was used")
    monkeypatch.setattr(gate.urllib.request, "urlopen", no_network)
    return path


def pin(monkeypatch, files: dict[str, Path]) -> None:
    monkeypatch.setattr(gate, "TOKENIZERS", {
        model: (path.name, path.as_uri(), hashlib.sha256(path.read_bytes()).hexdigest())
        for model, path in files.items()})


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
        assert (evals["passed"], evals["cases"], entry["parity"]) == (158, 158, 1.0)
    assert receipt["aggregate"]["pass_rate"] == 1.0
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


def test_one_swap_losing_text_fails_the_gate(folder, monkeypatch, capsys):
    pin(monkeypatch, {LLAMA: folder / "llama3.json", QWEN: folder / "qwen2.json", QWEN4: folder / "qwen4.json",
                      GEMMA4: gemma4_file(folder / "gemma4.json", without="g")})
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
    pin(monkeypatch, built(origin))
    cache = tmp_path / "cache"
    paths = gate.fetch_tokenizers(cache)
    assert sorted(path.name for path in cache.iterdir()) == ["gemma4.json", "llama3.json", "qwen2.json", "qwen4.json"]
    origin.rename(tmp_path / "offline")
    assert gate.fetch_tokenizers(cache) == paths
    (tmp_path / "offline").rename(origin)

    model, (name, url, _) = QWEN, gate.TOKENIZERS[QWEN]
    monkeypatch.setitem(gate.TOKENIZERS, model, (name, url, "0" * 64))
    with pytest.raises(gate.up.PackError, match="SHA-256"):
        gate.fetch_tokenizers(tmp_path / "other")
    assert not (tmp_path / "other" / name).exists() and not list((tmp_path / "other").glob("*.part"))


def test_the_pins_are_the_workflows():
    workflow = (ROOT / ".github/workflows/swap-replay.yml").read_text()
    for name, url, digest in PINNED.values():
        assert url in workflow and f"{digest}  $RUNNER_TEMP/{name}" in workflow
    assert "dependencies = [\"tokenizers==0.23.3\"]" in Path(gate.__file__).read_text()
    assert "'tokenizers==0.23.3'" in workflow


def test_the_committed_run_names_its_inputs_and_passes_every_suite_on_all_four_swaps():
    run = json.loads(RUN.read_text())
    assert run["command"] in (ROOT / "docs/swap-replay.md").read_text()
    assert len(run["commit"]) == 40 and run["exit_code"] == 0
    # `receipt` is what the command wrote: its own serialization gives back the same bytes.
    receipt = run["receipt"]
    written = json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    assert hashlib.sha256(written.encode()).hexdigest() == run["receipt_sha256"]
    assert gate.full_pass(receipt) and receipt["gate"]["pass"] and receipt["gate"]["reference"] == "gate"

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
    assert gate.full_pass(receipt)
    fourth = receipt["swaps"].pop()
    assert fourth["model"] == GEMMA4 and not gate.full_pass(receipt)
    # The committed three-swap receipt passed the gate of its day and is one swap short of this one.
    three = json.loads(THREE.read_text())["receipt"]
    assert three["gate"]["pass"] and len(gate.verified_swaps(three)) == 3 and not gate.full_pass(three)
