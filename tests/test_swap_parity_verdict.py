"""scripts/swap_parity_verdict.py: one verdict from the offline replay and the committed live receipt (G07)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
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
BASELINE_RECEIPT = RECEIPTS / "swap_replay_llama3_to_qwen2_2026-12-29.json"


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
    def call(change=lambda live, parity: None, model=LLAMA, receipt=RECEIPT, baseline=BASELINE_RECEIPT):
        tokenizer = tmp_path / "tokenizer.json"
        tokenizer.write_text("{}")
        live = json.loads(receipt.read_text())
        revision = live["model"]["revision"]
        live["tokenizer_sha256"] = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
        parity = {"pack": {"manifest_sha256": upgrade_pack.verify_pack(pack).manifest["manifest_sha256"]},
                  "swaps": [{"model": model, "pass": True, "parity": 1.0,
                             "memory_parity": 1.0, "memory": {"passed": 4, "probes": 4, "parity": 1.0, "detail": {}},
                             "tokenization": {"evals": {"cases": 158, "passed": 158}}}]}
        change(live, parity)
        (tmp_path / "live.json").write_text(json.dumps(live))
        (tmp_path / "parity.json").write_text(json.dumps(parity))
        out = tmp_path / "verdict.json"
        out.unlink(missing_ok=True)
        args = [str(tmp_path / "parity.json"), str(pack), "--model", model, "--revision", revision,
                "--live", str(tmp_path / "live.json"), "--tokenizer", str(tokenizer),
                "--run-graders", "--out", str(out)]
        if baseline is not None:
            baseline_path = baseline if isinstance(baseline, Path) else tmp_path / "baseline.json"
            if not isinstance(baseline, Path):
                baseline_path.write_text(json.dumps(baseline))
            args += ["--baseline", str(baseline_path)]
        capsys.readouterr()
        code = step.main(args)
        printed = capsys.readouterr()
        return code, json.loads(out.read_text()) if out.exists() else None, printed.out + printed.err
    return call


def test_the_committed_receipt_and_a_perfect_replay_pass(judge):
    code, result, text = judge()
    assert code == 0 and result["pass"] is True and result["live"]["mismatches"] == []
    assert result["remnic_recall"] == {
        "pass": True, "passed": 4, "total": 4, "pass_rate": 1.0, "parity": 1.0,
        "baseline_passed": 4, "baseline_total": 4, "baseline_pass_rate": 1.0, "below_baseline": False,
        "live_passed": 4, "live_total": 4, "live_pass_rate": 1.0, "failing": [],
    }
    assert f"{LLAMA} swap parity verdict: PASS" in text
    assert "Remnic memory recall: ok, 4/4 (100.00%), meets frozen baseline 4/4 (100.00%)" in text
    # The low live rate stays visible next to the pass.
    assert "not part of the verdict: 76/158 (48.10%), below the frozen baseline of 155/158" in text


def test_the_committed_qwen2_receipt_passes_with_its_low_live_rate_visible(judge):
    code, result, text = judge(model=QWEN, receipt=QWEN_RECEIPT)
    assert code == 0 and result["pass"] is True and result["live"]["mismatches"] == []
    assert result["remnic_recall"]["pass"] is True
    assert (result["remnic_recall"]["passed"], result["remnic_recall"]["total"]) == (4, 4)
    assert (result["remnic_recall"]["baseline_passed"], result["remnic_recall"]["baseline_total"]) == (4, 4)
    assert result["remnic_recall"]["below_baseline"] is False
    assert f"{QWEN} swap parity verdict: PASS" in text
    assert "Remnic memory recall: ok, 4/4 (100.00%), meets frozen baseline 4/4 (100.00%)" in text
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


def test_the_recorded_base_model_tag_run_replayed_the_gate_pack_at_100_percent_on_both_swaps(pack):
    """Run 52850884126: the first run the base-model/** tag trigger fired (tag base-model/qwen2-7b)."""
    recorded = json.loads((RECEIPTS / "swap_replay_base_model_tag_52850884126.json").read_text())
    assert recorded["pack"]["manifest_sha256"] == upgrade_pack.verify_pack(pack).manifest["manifest_sha256"]
    assert recorded["pass"] is True and [swap["model"] for swap in recorded["swaps"]] == [LLAMA, QWEN]
    assert (recorded["aggregate"]["passed"], recorded["aggregate"]["total"],
            recorded["aggregate"]["pass_rate"]) == (330, 330, 1.0)
    for swap in recorded["swaps"]:
        evals = swap["tokenization"]["evals"]
        assert swap["parity"] == 1 and evals["passed"] == evals["cases"] == 158
        assert swap["failures"]["passed"] == swap["failures"]["records"] == 3
        remnic = swap["memory"]["detail"]["remnic"]
        assert remnic["passed"] == remnic["probes"] == 4 and remnic["records_verified"] == 3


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


@pytest.mark.parametrize("model,receipt", [(LLAMA, RECEIPT), (QWEN, QWEN_RECEIPT)])
def test_remnic_recall_below_frozen_baseline_fails_the_verdict(judge, model, receipt):
    def drop_recall(live, parity):
        # Even if both halves agree on 3/4 and swap.pass wasn't lowered, recall below frozen baseline fails.
        parity["swaps"][0].update(memory_parity=0.75, memory={
            "passed": 3, "probes": 4, "parity": 0.75,
            "detail": {"remnic": {"failing": [{"probe": "runbook-offline", "expect": ["a.md"], "recalled": []}]}}})
        live["pass_rates"]["remnic_recall"].update(passed=3, pass_rate=0.75, below_baseline=True)

    code, result, text = judge(drop_recall, model=model, receipt=receipt)
    assert code == 4 and result["pass"] is False and result["live"]["pass"] is True
    recall = result["remnic_recall"]
    assert recall["pass"] is False and recall["below_baseline"] is True
    assert (recall["passed"], recall["total"], recall["baseline_passed"], recall["baseline_total"]) == (3, 4, 4, 4)
    assert recall["failing"] == [{"snapshot": "remnic", "probe": "runbook-offline", "expect": ["a.md"], "recalled": []}]
    assert "Remnic memory recall: FAIL, 3/4 (75.00%), below frozen baseline 4/4 (100.00%)" in text


def test_tampered_live_recall_baseline_fails_the_verdict(judge):
    def lower_live_baseline(live, _parity):
        live["pass_rates"]["remnic_recall"]["baseline_passed"] = 3
        live["pass_rates"]["remnic_recall"]["baseline_pass_rate"] = 0.75

    code, result, text = judge(lower_live_baseline)
    assert code == 4 and result["pass"] is False and result["live"]["pass"] is False
    assert "pass_rates.remnic_recall.baseline" in text


@pytest.mark.parametrize("change, baseline, why", [
    (lambda _, parity: parity["swaps"][0].pop("memory"), BASELINE_RECEIPT, "memory"),
    (lambda _, parity: parity["swaps"][0]["memory"].update(passed=0, probes=0, parity=0.0), BASELINE_RECEIPT, "invalid"),
    (lambda _, parity: parity["swaps"][0]["memory"].update(passed=3, probes=4, parity=1.0), BASELINE_RECEIPT, "parity"),
    (lambda _, parity: parity["swaps"][0]["memory"].update(passed=3, probes=3, parity=1.0), BASELINE_RECEIPT, "frozen baseline has 4"),
    (lambda _, _p: None, {"swaps": [{"model": QWEN, "memory": {"passed": 4, "probes": 4}}]}, f"baseline swap onto {LLAMA}"),
    (lambda live, _: live["pass_rates"]["remnic_recall"].update(passed=True), BASELINE_RECEIPT, "invalid field types"),
])
def test_invalid_recall_or_baseline_inputs_are_refused(judge, change, baseline, why):
    code, result, text = judge(change, baseline=baseline)
    assert code == 1 and result is None and "refused" in text and why in text


def test_verdict_without_explicit_baseline_derives_full_probe_threshold(judge):
    code, result, _ = judge(baseline=None)
    assert code == 0 and result["pass"] is True and result["remnic_recall"]["pass"] is True
    assert (result["remnic_recall"]["baseline_passed"], result["remnic_recall"]["baseline_total"]) == (4, 4)


@pytest.mark.parametrize("model,receipt", [(LLAMA, RECEIPT), (QWEN, QWEN_RECEIPT)])
def test_recorded_gate_receipt_passes_verdict_with_frozen_recall_baseline(pack, tmp_path, model, receipt):
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("{}")
    live = json.loads(receipt.read_text())
    live["tokenizer_sha256"] = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    recorded = json.loads(GATE_RECEIPT.read_text())
    baseline = json.loads(BASELINE_RECEIPT.read_text())
    result = step.verdict(recorded, pack, live, model, live["model"]["revision"], tokenizer, baseline=baseline)
    assert result["pass"] is True and result["remnic_recall"]["pass"] is True
    assert (result["remnic_recall"]["passed"], result["remnic_recall"]["total"]) == (4, 4)
    assert (result["remnic_recall"]["baseline_passed"], result["remnic_recall"]["baseline_total"]) == (4, 4)


@pytest.mark.parametrize("model,path,step_id", [(LLAMA, RECEIPT, "verdict"), (QWEN, QWEN_RECEIPT, "verdict_qwen2")])
def test_ci_runs_the_step_on_the_pinned_weights_and_does_not_mask_it(model, path, step_id):
    yaml = pytest.importorskip("yaml")
    workflows = ROOT / ".github/workflows"
    replay = yaml.safe_load((workflows / "swap-replay.yml").read_text())
    found = next(entry for entry in replay["jobs"]["replay"]["steps"] if entry.get("id") == step_id)
    receipt = path.relative_to(ROOT).as_posix()
    baseline = BASELINE_RECEIPT.relative_to(ROOT).as_posix()
    assert f"--live {receipt}" in found["run"] and 'exit "$rc"' in found["run"]
    assert f"--baseline {baseline}" in found["run"]
    assert ".remnic_recall.passed" in found["run"] and ".remnic_recall.baseline_passed" in found["run"]
    assert not found.get("continue-on-error")
    assert receipt in replay[True]["pull_request"]["paths"]  # YAML 1.1 reads the key `on` as true
    assert baseline in replay[True]["pull_request"]["paths"]
    live = yaml.safe_load((workflows / "swap-live-replay.yml").read_text())
    base = next(row for row in live["jobs"]["measure"]["strategy"]["matrix"]["include"] if row["model"] == model)
    assert f"--revision {base['sha256']}" in found["run"]


# --- CI wiring: the base-model artifact tag trigger and the Remnic recall verdict gate ---


@pytest.fixture
def verdict_gate():
    """Run the workflow's verdict-gate step with bash, over receipts placed in RUNNER_TEMP."""
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load((ROOT / ".github/workflows/swap-replay.yml").read_text())
    gate = next(step for step in workflow["jobs"]["replay"]["steps"] if step.get("id") == "verdict_gate")

    def check(receipts: dict[str, object]) -> int:
        temp = Path(os.environ.get("TMPDIR", "/tmp")) / f"g07-gate-{os.getpid()}"
        temp.mkdir(exist_ok=True)
        for name, receipt in receipts.items():
            path = temp / name
            if isinstance(receipt, str):  # malformed or empty on purpose
                path.write_text(receipt)
            elif receipt is not None:
                path.write_text(json.dumps(receipt))
        env = {**os.environ, "RUNNER_TEMP": str(temp), "GITHUB_STEP_SUMMARY": str(temp / "summary.md")}
        try:
            return subprocess.run(["bash", "-eo", "pipefail", "-c", gate["run"]], env=env).returncode
        finally:
            import shutil

            shutil.rmtree(temp, ignore_errors=True)

    return check


def test_ci_runs_the_two_model_replay_on_a_new_base_model_artifact_tag():
    """A push of a base-model/** tag runs the full two-model swap replay job.

    `paths` cannot gate the tag push: GitHub does not evaluate path filters for tags, which is
    exactly why the tag filter needs its own list next to `branches`.
    """
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load((ROOT / ".github/workflows/swap-replay.yml").read_text())
    push = workflow[True]["push"]  # YAML 1.1 reads the key `on` as true
    assert push["tags"] == ["base-model/**"]
    assert push["branches"] == ["main"]
    assert workflow[True]["workflow_dispatch"] is None
    assert workflow["jobs"]["replay"]["name"] == "g07/swap-replay-parity"
    # The two-model replay, not a lighter variant: both swaps, both verdicts, the aggregate gate.
    ids = [step.get("id") for step in workflow["jobs"]["replay"]["steps"]]
    for wanted in ("parity", "recall", "verdict", "verdict_qwen2", "verdict_gate", "pass_rates"):
        assert wanted in ids


def test_ci_gate_requires_a_passing_remnic_recall_verdict_from_both_swaps(judge, verdict_gate, tmp_path):
    """The gate accepts the real verdicts and fails a missing or non-pass Remnic recall verdict."""
    assert judge()[0] == 0
    llama = json.loads((tmp_path / "verdict.json").read_text())
    code, qwen, _ = judge(model=QWEN, receipt=QWEN_RECEIPT)
    assert code == 0 and llama["pass"] is True and qwen["pass"] is True
    good = {"verdict.json": llama, "verdict-qwen2.json": qwen}
    assert verdict_gate(good) == 0

    def broken(how):
        receipts = json.loads(json.dumps(good))
        how(receipts)
        return receipts

    # Missing: a refusal or a red step leaves no receipt behind, and the check must still run.
    assert verdict_gate({}) != 0
    assert verdict_gate({"verdict-qwen2.json": qwen}) != 0
    assert verdict_gate({"verdict.json": llama}) != 0
    # Non-pass: a FAIL verdict, a recall line that misses or disagrees with its own numbers,
    # receipts swapped between models, a foreign schema, and unparsable or empty files.
    assert verdict_gate(broken(lambda rs: rs["verdict.json"].update(**{"pass": False}))) != 0
    assert verdict_gate(broken(lambda rs: rs["verdict.json"]["remnic_recall"].update(**{"pass": False}))) != 0
    assert verdict_gate(broken(lambda rs: rs["verdict.json"]["remnic_recall"].update(passed=3))) != 0
    assert verdict_gate(broken(lambda rs: rs["verdict.json"]["remnic_recall"].update(below_baseline=True))) != 0
    swapped = {"verdict.json": qwen, "verdict-qwen2.json": llama}
    assert verdict_gate(swapped) != 0
    assert verdict_gate(broken(lambda rs: rs["verdict-qwen2.json"].update(schema="selfforge/swap-parity-verdict/v0"))) != 0
    assert verdict_gate({"verdict.json": "{not json", "verdict-qwen2.json": qwen}) != 0
    assert verdict_gate({"verdict.json": "", "verdict-qwen2.json": qwen}) != 0


def test_ci_gate_runs_after_a_red_step_and_reports_the_missing_verdict():
    yaml = pytest.importorskip("yaml")
    job = yaml.safe_load((ROOT / ".github/workflows/swap-replay.yml").read_text())["jobs"]["replay"]
    ids = [step.get("id") for step in job["steps"]]
    assert ids.index("verdict") < ids.index("verdict_qwen2") < ids.index("verdict_gate")
    gate = next(step for step in job["steps"] if step.get("id") == "verdict_gate")
    assert gate["if"] == "${{ !cancelled() }}"  # also runs when a verdict step already failed
    assert not gate.get("continue-on-error")
    assert '"meta-llama/Meta-Llama-3-8B verdict.json" "Qwen/Qwen2-7B verdict-qwen2.json"' in gate["run"]
    assert 'path="$RUNNER_TEMP/$receipt"' in gate["run"]
    assert "::error::" in gate["run"] and "is missing" in gate["run"] and "is not a PASS" in gate["run"]
    # The verdict steps themselves never mask a failure either.
    for step_id in ("verdict", "verdict_qwen2"):
        found = next(step for step in job["steps"] if step.get("id") == step_id)
        assert 'exit "$rc"' in found["run"] and not found.get("continue-on-error")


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
