"""scripts/swap_parity_verdict.py: one verdict from the offline replay and the committed live receipt (G07)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import swap_parity_verdict as step  # noqa: E402
from selfforge import upgrade_pack  # noqa: E402

LLAMA = "meta-llama/Meta-Llama-3-8B"
QWEN = "Qwen/Qwen2-7B"
RECEIPTS = ROOT / "data" / "receipts"
RECEIPT = RECEIPTS / "swap_live_replay_llama3_base_52755248292.json"
QWEN_RECEIPT = RECEIPTS / "swap_live_replay_qwen2_52755248292.json"
GATE_RECEIPT = RECEIPTS / "swap_replay_gate_52798309647.json"


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    """The gate pack the CI job exports."""
    path = tmp_path_factory.mktemp("pack") / "g07.tar"
    assert upgrade_pack.main(["export", "--base", str(ROOT / "data"), "--out", str(path),
                              "--request", str(ROOT / "data/swap-replay-gate/request.json")]) == 0
    return path


@pytest.fixture
def judge(pack, tmp_path, capsys):
    """Run the script on the real receipt and a perfect offline replay, after `change(live, parity)`."""
    def call(change=lambda live, parity: None, model=LLAMA, receipt=RECEIPT):
        tokenizer = tmp_path / "tokenizer.json"
        tokenizer.write_text("{}")
        live = json.loads(receipt.read_text())
        revision = live["model"]["revision"]
        live["tokenizer_sha256"] = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
        parity = {"pack": {"manifest_sha256": upgrade_pack.verify_pack(pack).manifest["manifest_sha256"]},
                  "swaps": [{"model": model, "pass": True, "parity": 1.0, "memory": {"passed": 4, "probes": 4},
                             "tokenization": {"evals": {"cases": 158, "passed": 158}}}]}
        change(live, parity)
        (tmp_path / "live.json").write_text(json.dumps(live))
        (tmp_path / "parity.json").write_text(json.dumps(parity))
        out = tmp_path / "verdict.json"
        out.unlink(missing_ok=True)
        capsys.readouterr()
        code = step.main([str(tmp_path / "parity.json"), str(pack), "--model", model, "--revision", revision,
                          "--live", str(tmp_path / "live.json"), "--tokenizer", str(tokenizer),
                          "--run-graders", "--out", str(out)])
        printed = capsys.readouterr()
        return code, json.loads(out.read_text()) if out.exists() else None, printed.out + printed.err
    return call


def test_the_committed_receipt_and_a_perfect_replay_pass(judge):
    code, result, text = judge()
    assert code == 0 and result["pass"] is True and result["live"]["mismatches"] == []
    assert f"{LLAMA} swap parity verdict: PASS" in text
    # The low live rate stays visible next to the pass.
    assert "not part of the verdict: 76/158 (48.10%), below the frozen baseline of 155/158" in text


def test_the_committed_qwen2_receipt_passes_with_its_low_live_rate_visible(judge):
    code, result, text = judge(model=QWEN, receipt=QWEN_RECEIPT)
    assert code == 0 and result["pass"] is True and result["live"]["mismatches"] == []
    assert f"{QWEN} swap parity verdict: PASS" in text
    assert "not part of the verdict: 95/158 (60.13%), below the frozen baseline of 155/158" in text


def test_the_recorded_main_run_replayed_the_gate_pack_at_100_percent_on_both_swaps(pack):
    recorded = json.loads(GATE_RECEIPT.read_text())
    assert recorded["pack"]["manifest_sha256"] == upgrade_pack.verify_pack(pack).manifest["manifest_sha256"]
    assert recorded["pass"] is True and [swap["model"] for swap in recorded["swaps"]] == [LLAMA, QWEN]
    for swap in recorded["swaps"]:
        evals = swap["tokenization"]["evals"]
        assert swap["parity"] == 1 and evals["passed"] == evals["cases"] == 158
        assert swap["failures"]["passed"] == swap["failures"]["records"] == 3
        assert swap["memory"]["passed"] == swap["memory"]["probes"] == 4


def test_an_offline_miss_fails_the_verdict(judge):
    def miss(_live, parity):
        parity["swaps"][0].update({"pass": False, "parity": 157 / 158})
    code, result, text = judge(miss)
    assert code == 4 and result["pass"] is False and result["live"]["pass"] is True and "verdict: FAIL" in text

    def frozen_failures(_live, parity):  # at parity, but three reproduced verdicts are failures
        parity["swaps"][0]["tokenization"]["evals"]["passed"] = 155
    assert judge(frozen_failures)[0] == 4


def drop_a_miss(live, _parity):
    """Every count is raised to match, so only the confusion matrix still knows."""
    live["failed_cases"].pop()
    live["passed"], live["failed"], live["pass_rate"] = 77, 81, 77 / 158
    live["pass_rates"]["workflow_evals"].update(passed=77, pass_rate=77 / 158)


def pass_a_miss(live, _parity):
    row = live["failed_cases"][0]
    row["answered"] = row["expected"]


def raise_the_rate(live, _parity):
    live["pass_rate"] = 0.99


def raise_the_failure_rate(live, _parity):
    live["pass_rates"]["failure_datasets"]["passed"] = 2


@pytest.mark.parametrize("change, why", [
    (drop_a_miss, "confusion matrix"), (pass_a_miss, "discard-01 is listed as failed"),
    (raise_the_rate, "pass_rate: the receipt says 0.99"), (raise_the_failure_rate, "pass_rates.failure_datasets"),
])
def test_a_live_number_that_does_not_re_derive_fails_the_verdict(judge, change, why):
    code, result, text = judge(change)
    assert code == 4 and result["pass"] is False and result["offline"]["pass"] is True
    assert why in text


@pytest.mark.parametrize("change, why", [
    (lambda live, _: live["model"].update(id=LLAMA + "-Instruct"), "model"),
    (lambda live, _: live["model"].update(revision="0" * 64), "weights"),
    (lambda live, _: live.update(tokenizer_sha256="0" * 64), "tokenizer"),
    (lambda live, _: live.update(cases_sha256="0" * 64), "cases"),
    (lambda live, _: live["ci"].update(ref="refs/pull/579/merge"), "ref"),
    (lambda _, parity: parity["pack"].update(manifest_sha256="0" * 64), "another pack"),
    (lambda _, parity: parity.update(swaps=[]), "exactly one swap"),
    (lambda _, parity: parity["swaps"][0].update(tokenization=None), "tokenizer"),
])
def test_halves_that_do_not_belong_together_are_refused(judge, change, why):
    code, result, text = judge(change)
    assert code == 1 and result is None and "refused" in text and why in text


@pytest.mark.parametrize("model,path,step_id", [(LLAMA, RECEIPT, "verdict"), (QWEN, QWEN_RECEIPT, "verdict_qwen2")])
def test_ci_runs_the_step_on_the_pinned_weights_and_does_not_mask_it(model, path, step_id):
    yaml = pytest.importorskip("yaml")
    workflows = ROOT / ".github/workflows"
    replay = yaml.safe_load((workflows / "swap-replay.yml").read_text())
    found = next(entry for entry in replay["jobs"]["replay"]["steps"] if entry.get("id") == step_id)
    receipt = path.relative_to(ROOT).as_posix()
    assert f"--live {receipt}" in found["run"] and 'exit "$rc"' in found["run"]
    assert not found.get("continue-on-error")
    assert receipt in replay[True]["pull_request"]["paths"]  # YAML 1.1 reads the key `on` as true
    live = yaml.safe_load((workflows / "swap-live-replay.yml").read_text())
    base = next(row for row in live["jobs"]["measure"]["strategy"]["matrix"]["include"] if row["model"] == model)
    assert f"--revision {base['sha256']}" in found["run"]


def test_ci_uploads_both_verdicts_even_when_the_pass_rate_gate_fails():
    yaml = pytest.importorskip("yaml")
    job = yaml.safe_load((ROOT / ".github/workflows/swap-replay.yml").read_text())["jobs"]["replay"]
    steps = {entry["id"]: entry for entry in job["steps"] if "id" in entry}
    upload = steps["upload"]
    assert upload["uses"].startswith("actions/upload-artifact@")
    # Without a status function GitHub adds success(), which would skip the upload on a red gate.
    assert upload["if"] == "${{ !cancelled() && steps.parity.outputs.summary != '' }}"
    assert upload["with"]["if-no-files-found"] == "error"
    names = [line.removeprefix("${{ runner.temp }}/") for line in upload["with"]["path"].split("\n") if line]
    assert names == ["parity.json", "verdict.json", "verdict-qwen2.json"]
    for name, writer in zip(names, ("parity", "verdict", "verdict_qwen2"), strict=True):
        assert f'"$RUNNER_TEMP/{name}"' in steps[writer]["run"]
