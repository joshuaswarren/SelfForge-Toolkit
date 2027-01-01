"""Tests for scripts/rollout_verifier.py: the local rollout verifier harness.

The harness must (a) fail closed on malformed rollout records, (b) score
every rollout against the pinned local verifiers (CUDA parity, Metal
rules+oracle, unit exact answers) with no silent skips, (c) record verifier
errors as errors that fail the receipt rather than a score, and (d) keep
the committed sample receipt reproducible from the committed sample file.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import rollout_verifier as rv  # noqa: E402

SAMPLE = Path(__file__).parent.parent / "data" / "rollouts" / "teacher_594b_sample_rollouts.jsonl"
COMMITTED_RECEIPT = (Path(__file__).parent.parent / "data" / "receipts"
                     / "rollout_verify_594b_samples_receipt.json")

# The committed sample file is built from known-good and known-bad rollouts;
# every one of these verdicts is pinned so a verifier that stops scoring
# honestly shows up as a test failure, not a shifted receipt.
EXPECTED_SAMPLE_VERDICTS = {
    "smp-cuda-001": "pass", "smp-cuda-002": "pass", "smp-cuda-003": "fail", "smp-cuda-004": "fail",
    "smp-metal-001": "pass", "smp-metal-002": "pass", "smp-metal-003": "pass",
    "smp-metal-004": "fail", "smp-metal-005": "fail",
    "smp-unit-001": "pass", "smp-unit-002": "pass", "smp-unit-003": "fail", "smp-unit-004": "fail",
}


def _rec(**over):
    r = {"rollout_id": "r1", "family": "unit", "task_id": "unit-v5-task-count",
         "response": "180 tasks in the frozen public table"}
    r.update(over)
    return r


# ---------------- record loading fails closed ----------------

def test_malformed_lines_fail_closed(tmp_path):
    bad = tmp_path / "rollouts.jsonl"
    bad.write_text('{"rollout_id": "a", "family": "unit", "task_id": "unit-v5-task-count", "response": "180"}\n'
                   "not json\n")
    with pytest.raises(ValueError, match="line 2: not valid JSON"):
        rv.load_rollouts(bad)


def test_missing_fields_and_unknown_family_fail_closed(tmp_path):
    bad = tmp_path / "rollouts.jsonl"
    bad.write_text(json.dumps({"rollout_id": "a", "family": "cuda", "response": "x"}) + "\n")
    with pytest.raises(ValueError, match=r"line 1: missing/empty required fields"):
        rv.load_rollouts(bad)
    bad.write_text(json.dumps(_rec(family="tpu")) + "\n")
    with pytest.raises(ValueError, match="unknown family 'tpu'"):
        rv.load_rollouts(bad)


def test_duplicate_ids_and_empty_files_fail_closed(tmp_path):
    bad = tmp_path / "rollouts.jsonl"
    bad.write_text((json.dumps(_rec()) + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate rollout_id 'r1'"):
        rv.load_rollouts(bad)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n")
    with pytest.raises(ValueError, match="no rollout records"):
        rv.load_rollouts(empty)


# ---------------- cuda family: pinned parity, unknown ids error ----------------

def test_cuda_parity_scores_known_good_and_known_bad():
    records = rv.load_rollouts(SAMPLE)
    cuda = [r for r in records if r["family"] == "cuda"]
    receipt = rv.run_harness(cuda, device="cpu", min_rollouts=1)
    got = {r["rollout_id"]: r["verdict"] for r in receipt["rollouts"]}
    assert got == {k: v for k, v in EXPECTED_SAMPLE_VERDICTS.items() if k.startswith("smp-cuda")}
    assert receipt["by_family"]["cuda"]["n_error"] == 0
    # the parity detail is kept on the receipt row
    passed = receipt["rollouts"][0]
    assert passed["verdict"] == "pass" and passed["max_abs_err"] is not None
    failed = receipt["rollouts"][2]
    assert failed["verdict"] == "fail" and "max_abs_err" in failed["reason"]
    assert failed["failed_dists"] == ["uniform"]


def test_cuda_unknown_task_id_is_an_error_not_a_score():
    receipt = rv.run_harness([_rec(family="cuda", task_id="v5-pub-999", response="def forward(x): return x")],
                             device="cpu", min_rollouts=1)
    row = receipt["rollouts"][0]
    assert row["verdict"] == "error" and "ValueError" in row["reason"]
    assert receipt["n_error"] == 1 and receipt["verdict"] == "FAIL"
    assert "errored" in receipt["failures"][0]


def test_cuda_device_falls_back_to_cpu_without_a_gpu():
    torch = pytest.importorskip("torch")
    assert rv.cuda_device("cpu") == "cpu"
    if torch.cuda.is_available():
        assert rv.cuda_device(None) == "cuda" and rv.cuda_device("cuda") == "cuda"
    else:
        assert rv.cuda_device(None) == "cpu" and rv.cuda_device("cuda") == "cpu"


# ---------------- metal family: rules, oracle, live runner ----------------

def test_metal_layers_are_recorded_on_the_receipt_rows():
    records = {r["rollout_id"]: r for r in rv.load_rollouts(SAMPLE)}
    good = rv.verify_metal(records["smp-metal-001"],
                           _apple_task("apl-hld-004"))
    assert good["verdict"] == "pass" and good["oracle_ok"] and good["failed_rules"] is None
    bad_twin = rv.verify_metal(records["smp-metal-004"], _apple_task("apl-hld-008"))
    assert bad_twin["verdict"] == "fail" and not bad_twin["oracle_ok"]
    no_guard = rv.verify_metal(records["smp-metal-005"], _apple_task("apl-hld-005"))
    assert no_guard["verdict"] == "fail" and no_guard["failed_rules"]
    assert no_guard["oracle_ok"]  # only the static layer failed


def test_metal_live_failure_is_final_and_a_live_pass_never_waives_rules():
    records = {r["rollout_id"]: r for r in rv.load_rollouts(SAMPLE)}
    task = _apple_task("apl-hld-004")
    ok = rv.verify_metal(records["smp-metal-001"], task,
                         live_runner=lambda t, s: {"ok": True, "speedup": 1.4})
    assert ok["verdict"] == "pass" and ok["live_ok"]
    dead = rv.verify_metal(records["smp-metal-001"], task,
                           live_runner=lambda t, s: {"ok": False, "reason": "glslc failed"})
    assert dead["verdict"] == "fail" and "live: glslc failed" in dead["reason"]
    # a live pass never waives the static rules
    sneaky = rv.verify_metal(records["smp-metal-005"], _apple_task("apl-hld-005"),
                             live_runner=lambda t, s: {"ok": True})
    assert sneaky["verdict"] == "fail"


def _apple_task(task_id):
    import optbench_apple_heldout as oah
    return {t.task_id: t for t in oah.load_tasks_apple()}[task_id]


# ---------------- unit family: pinned answers, knowledge suite ----------------

def test_unit_exact_short_grades_case_insensitively():
    assert rv.grade_unit("unit-v5-task-count", "there are 180 TASKS pinned")["verdict"] == "pass"
    assert rv.grade_unit("unit-v5-task-count", "128 tasks")["verdict"] == "fail"
    assert "exact_short miss" in rv.grade_unit("unit-v5-task-count", "24")["reason"]


def test_unit_answers_come_from_the_pinned_manifests_not_the_record():
    tasks = rv.unit_tasks()
    import optbench_apple_heldout as oah
    import optbench_v5 as v5
    assert tasks["unit-v5-manifest-sha256"]["answer"] == v5.PUBLIC_MANIFEST_SHA256
    assert tasks["unit-apple-manifest-sha256"]["answer"] == oah.APPLE_MANIFEST_SHA256
    assert tasks["unit-v5-task-count"]["answer"] == str(len(v5._canonical_task_table()))
    assert tasks["unit-apple-task-count"]["answer"] == str(len(oah.load_tasks_apple()))


def test_unit_knowledge_item_grades_the_reply_letter():
    import optbench_apple_heldout as oah
    item = oah.APPLE_KNOWLEDGE[0]
    good = rv.grade_unit(item["id"], f'```json\n{{"{item["id"]}": "{item["answer"]}"}}\n```')
    assert good["verdict"] == "pass" and good["answered"] == item["answer"]
    wrong = rv.grade_unit(item["id"], f'{{"{item["id"]}": "A"}}'
                          if item["answer"] != "A" else f'{{"{item["id"]}": "B"}}')
    assert wrong["verdict"] == "fail" and "expected" in wrong["reason"]
    missing = rv.grade_unit(item["id"], "I am not sure about that one")
    assert missing["verdict"] == "fail" and missing["answered"] is None


def test_unit_unknown_id_raises():
    with pytest.raises(ValueError, match="is not pinned"):
        rv.grade_unit("unit-not-a-task", "anything")


# ---------------- receipt verdict policy ----------------

def test_errors_fail_the_receipt_and_are_excluded_from_the_pass_rate():
    records = [_rec(rollout_id="ok"), _rec(rollout_id="broken", family="cuda", task_id="v5-pub-999")]
    receipt = rv.run_harness(records, device="cpu", min_rollouts=1)
    assert receipt["n_error"] == 1 and receipt["n_scored"] == 1
    assert receipt["pass_rate"] == 1.0  # scored rollouts only; the error never becomes a score
    assert receipt["verdict"] == "FAIL"


def test_min_rollouts_gate_defaults_to_ten():
    receipt = rv.run_harness([_rec(rollout_id=f"r{i}") for i in range(9)])
    assert receipt["verdict"] == "FAIL" and "need >= 10" in receipt["failures"][0]
    receipt = rv.run_harness([_rec(rollout_id=f"r{i}") for i in range(10)])
    assert receipt["verdict"] == "PASS"


def test_min_pass_rate_gate():
    records = [_rec(rollout_id="good"),
               _rec(rollout_id="bad", task_id="unit-apple-task-count", response="24")]
    assert rv.run_harness(records, min_rollouts=2, min_pass_rate=0.5)["verdict"] == "PASS"
    receipt = rv.run_harness(records, min_rollouts=2, min_pass_rate=0.9)
    assert receipt["verdict"] == "FAIL" and "pass_rate 0.5 < required 0.9" in receipt["failures"]


def test_devices_snapshot_records_missing_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # `import torch` raises ImportError
    snap = rv.devices_snapshot("cpu")
    assert snap["torch"] is None and not snap["cuda_available"] and snap["cuda_verify_device"] == "cpu"


# ---------------- the committed sample receipt stays reproducible ----------------

def test_sample_file_scores_exactly_like_the_committed_receipt():
    records = rv.load_rollouts(SAMPLE)
    receipt = rv.run_harness(records, device="cpu", min_rollouts=10)
    assert receipt["verdict"] == "PASS" and receipt["n_rollouts"] == 13
    assert receipt["n_pass"] == 7 and receipt["n_fail"] == 6 and receipt["n_error"] == 0
    got = {r["rollout_id"]: r["verdict"] for r in receipt["rollouts"]}
    assert got == EXPECTED_SAMPLE_VERDICTS
    committed = json.loads(COMMITTED_RECEIPT.read_text())
    committed_verdicts = {r["rollout_id"]: r["verdict"] for r in committed["rollouts"]}
    assert committed_verdicts == got
    assert committed["n_pass"] == receipt["n_pass"] and committed["n_fail"] == receipt["n_fail"]
    # provenance: the receipt pins the exact sample file it scored
    import hashlib
    assert committed["source"]["sha256"] == hashlib.sha256(SAMPLE.read_bytes()).hexdigest()


# ---------------- CLI ----------------

def test_cli_writes_the_receipt_and_returns_zero(tmp_path, capsys):
    out = tmp_path / "receipt.json"
    code = rv.main(["--rollouts", str(SAMPLE), "--out", str(out), "--device", "cpu"])
    assert code == 0
    receipt = json.loads(out.read_text())
    assert receipt["schema"] == "rollout-verify/1" and receipt["verdict"] == "PASS"
    assert receipt["source"]["record_schema"] == "rollout-record/1"
    summary = json.loads(capsys.readouterr().out)
    assert summary["n_rollouts"] == 13 and summary["n_error"] == 0


def test_cli_rejects_a_bad_file_with_exit_code_2(tmp_path, capsys):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"rollout_id": "x"}\n')
    assert rv.main(["--rollouts", str(bad)]) == 2
    assert "missing/empty required fields" in capsys.readouterr().err


def test_module_runs_as_a_script_on_the_sample_file():
    repo = Path(__file__).parent.parent
    proc = subprocess.run(
        [sys.executable, str(repo / "scripts" / "rollout_verifier.py"),
         "--rollouts", str(SAMPLE), "--device", "cpu"],
        capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert '"verdict": "PASS"' in proc.stdout
