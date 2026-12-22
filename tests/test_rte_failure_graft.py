"""RTE failure-state grafting -> gen8-rte-graft/1 SFT records (#238)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import optbench_v5 as v5  # noqa: E402
import rte_failure_graft as rg  # noqa: E402

TASKS = rg._task_table()
PUB = v5.load_tasks_v5()[0]


def _neg_trace(task_id, family=None, tier=None, reason="uniform: max_abs_err=2e-1 > tol=1e-3",
               outcome="failed", source=None):
    ev = {"reason": reason}
    if source:
        ev["source"] = source
    return {"schema": "negative-kernel-trace/1",
            "source": "joshuaswarren/OptBench-v5", "license": "Apache-2.0",
            "upstream": None, "row": 7,
            "identity": {"task_id": task_id,
                         "family": family or PUB.family, "tier": tier or PUB.tier,
                         "variant": 0},
            "outcome": outcome, "evidence": ev}


def test_graft_builds_four_turn_recovery_record():
    recs, counts = rg.graft([_neg_trace(PUB.task_id)], TASKS)
    assert counts["grafted"] == 1
    rec = recs[0]
    assert rec["schema"] == "gen8-rte-graft/1"
    roles = [m["role"] for m in rec["messages"]]
    assert roles == ["user", "assistant", "user", "assistant"]
    assert rec["messages"][0]["content"] == v5.task_prompt_v5(PUB)
    assert rec["messages"][3]["content"] == PUB.bench_impl


def test_stub_provenance_when_receipt_has_no_source():
    rec = rg.graft([_neg_trace(PUB.task_id)], TASKS)[0][0]
    assert rec["graft"]["failed_provenance"] == "synthesized-stub"
    stub = rec["messages"][1]["content"]
    assert "def forward(" in stub and "zeros_like" in stub


def test_receipt_provenance_uses_real_failed_source():
    bad = "def forward(x, residual, w):\n    return x"
    rec = rg.graft([_neg_trace(PUB.task_id, source=bad)], TASKS)[0][0]
    assert rec["graft"]["failed_provenance"] == "receipt"
    assert rec["messages"][1]["content"] == bad


def test_feedback_is_agent_visible_form_only():
    """Synthesized feedback carries the capped redacted reason, never the
    expected-value detail — even though the graft block keeps the full
    reason for audit."""
    reason = "sparse: shape (2, 4) != (2, 8)"
    rec = rg.graft([_neg_trace(PUB.task_id, reason=reason)], TASKS)[0][0]
    fb = rec["messages"][2]["content"]
    assert "shape mismatch" in fb and "(2, 8)" not in fb and "!=" not in fb
    assert rec["graft"]["failure_reason"] == reason
    assert rec["graft"]["agent_reason"] == "sparse: shape mismatch"


def test_heldout_identities_are_refused_never_grafted():
    """v5-hld-* failures must not leak held-out gold impls into SFT."""
    recs, counts = rg.graft([_neg_trace("v5-hld-001")], TASKS)
    assert recs == [] and counts["skipped_heldout"] == 1


def test_unknown_and_non_failure_rows_are_skipped():
    recs, counts = rg.graft([
        _neg_trace("v5-pub-999"),
        _neg_trace(PUB.task_id, outcome="passed"),
        {"schema": "optbench-v5-eval/1", "task_id": PUB.task_id,
         "verdict": "pass"},
    ], TASKS)
    assert recs == []
    assert counts["skipped_unknown_task"] == 1
    assert counts["skipped_non_failure"] == 2


def test_eval_receipt_rows_normalize():
    row = {"schema": "optbench-v5-eval/1", "task_id": PUB.task_id,
           "family": PUB.family, "tier": PUB.tier, "variant": 2,
           "verdict": "fail", "reason": "uniform: non-tensor output",
           "source": "def forward(x, residual, w):\n    return 0"}
    recs, counts = rg.graft([row], TASKS)
    assert counts["grafted"] == 1 and counts["receipt_provenance"] == 1
    assert recs[0]["variant"] == 2


def test_recovery_rl_prefills_flagged_crime_scene_before_decision():
    grafted = rg.graft([_neg_trace(PUB.task_id)], TASKS)[0][0]
    rec = rg.cut_recovery_record(grafted)
    assert rec["schema"] == "gen8-rte-recovery-rl/1"
    assert [m["role"] for m in rec["messages"]] == ["user", "assistant", "user"]
    assert rec["recovery"]["prefilled"] is True
    assert rec["recovery"]["flagged"] is True
    assert rec["recovery"]["obstacle_injected"] is True
    assert rec["recovery"]["decision_point"] == 3
    assert PUB.bench_impl not in json.dumps(rec)


def test_recovery_rl_refuses_heldout_eval_rows():
    row = {
        "schema": "optbench-v5-eval/1", "task_id": "v5-hld-001",
        "family": "heldout", "tier": PUB.tier, "variant": 0,
        "verdict": "fail", "reason": "uniform: non-tensor output",
    }
    records, counts = rg.recovery_rl([row], TASKS)
    assert records == []
    assert counts["skipped_heldout"] == 1 and counts["rl_cut"] == 0


def test_direct_cut_refuses_real_heldout_task_prompt():
    import optbench_v5h as v5h

    task = v5h.load_tasks_v5h()[0]
    record = rg.graft_record({
        "variant": task.variant, "reason": "uniform: non-tensor output",
        "failed_src": "def forward(*args): return None", "ref": {},
    }, task)
    with pytest.raises(ValueError, match="held-out"):
        rg.cut_recovery_record(record)


def test_malformed_failure_type_does_not_leak_nested_reasoning(tmp_path):
    canary = "SENSITIVE_CANARY_164"
    audits = tmp_path / "bad-audits.jsonl"
    audits.write_text(json.dumps({
        "env_id": "env-a", "confirmed": True,
        "failure_type": {"label": "shortcut", "reasoning": canary},
    }) + "\n")
    quarantine = tmp_path / "should-not-exist.jsonl"
    script = Path(__file__).resolve().parent.parent / "scripts" / "rte_failure_graft.py"
    result = subprocess.run(
        [sys.executable, str(script), "--env-audits", str(audits),
         "--quarantine-out", str(quarantine)],
        capture_output=True, text=True, timeout=20, check=False,
    )
    assert result.returncode != 0
    assert "unsupported failure_type" in result.stderr
    assert canary not in result.stderr and canary not in result.stdout
    assert not quarantine.exists()


def test_mixed_rl_batch_preserves_per_row_failed_provenance():
    base = {
        "schema": "optbench-v5-eval/1", "task_id": PUB.task_id,
        "family": PUB.family, "tier": PUB.tier, "variant": 0,
        "verdict": "fail", "reason": "uniform: non-tensor output",
    }
    records, counts = rg.recovery_rl([
        base,
        {**base, "source": "def forward(x, residual, w): return 0"},
    ], TASKS)
    assert [rec["recovery"]["failed_provenance"] for rec in records] == [
        "synthesized-stub", "receipt",
    ]
    assert counts["synthesized_provenance"] == 1
    assert counts["receipt_provenance"] == 1
    assert all("failure_reason" not in rec["recovery"] for rec in records)


def test_recovery_rl_rejects_an_uncut_or_malformed_record():
    with pytest.raises(ValueError, match="four-turn"):
        rg.cut_recovery_record({"schema": rg.SCHEMA, "messages": []})


def test_confirmed_env_failures_quarantine_with_cot_hidden():
    secret = "private chain of thought must never be exported"
    findings = [
        {"env_id": "env-b", "failure_type": "shortcut", "confirmed": True,
         "evidence_ref": "sha256:shortcut", "cot": secret},
        {"env_id": "env-a", "failure_type": "reward_hacking", "confirmed": False},
        {"env_id": "env-b", "failure_type": "reward_hacking", "confirmed": True,
         "evidence_ref": "sha256:hack", "reasoning": secret},
    ]
    records, counts = rg.quarantine_environments(findings)
    assert counts == {"confirmed_failures": 2, "quarantined_environments": 1,
                      "skipped_unconfirmed": 1}
    assert len(records) == 1
    rec = records[0]
    assert rec["env_id"] == "env-b" and rec["quarantined"] is True
    assert rec["cot_hidden"] is True
    assert rec["reasons"] == ["reward_hacking", "shortcut"]
    assert rec["evidence_refs"] == ["sha256:hack", "sha256:shortcut"]
    assert secret not in json.dumps(rec)


def test_unconfirmed_env_finding_does_not_quarantine():
    records, counts = rg.quarantine_environments([
        {"env_id": "env-a", "failure_type": "shortcut", "confirmed": False},
    ])
    assert records == [] and counts["quarantined_environments"] == 0


def test_rl_cut_and_quarantine_cli_modes(tmp_path):
    traces = tmp_path / "neg.jsonl"
    traces.write_text(json.dumps(_neg_trace(PUB.task_id)) + "\n")
    rl_out = tmp_path / "recovery.jsonl"
    assert rg.main(["--traces", str(traces), "--out", str(rl_out), "--rl-cut"]) == 0
    rl = json.loads(rl_out.read_text())
    assert rl["schema"] == rg.RL_SCHEMA and len(rl["messages"]) == 3

    audits = tmp_path / "audits.jsonl"
    audits.write_text(json.dumps({
        "env_id": "env-a", "failure_type": "reward_hacking", "confirmed": True,
        "evidence_ref": "receipt-7", "cot": "private reasoning text",
    }) + "\n")
    quarantine = tmp_path / "quarantine.jsonl"
    assert rg.main(["--env-audits", str(audits), "--quarantine-out", str(quarantine)]) == 0
    rec = json.loads(quarantine.read_text())
    assert rec["quarantined"] is True and rec["cot_hidden"] is True
    assert "private reasoning text" not in json.dumps(rec)


def test_cli_end_to_end(tmp_path):
    traces = tmp_path / "neg.jsonl"
    rows = [_neg_trace(PUB.task_id), _neg_trace("v5-hld-003")]
    traces.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = tmp_path / "grafted.jsonl"
    rep = tmp_path / "report.json"
    assert rg.main(["--traces", str(traces), "--out", str(out),
                    "--report", str(rep)]) == 0
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(records) == 1 and records[0]["task_id"] == PUB.task_id
    report = json.loads(rep.read_text())
    assert report["counts"]["grafted"] == 1
    assert report["counts"]["skipped_heldout"] == 1
