"""RTE failure-state grafting -> gen8-rte-graft/1 SFT records (#238)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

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
