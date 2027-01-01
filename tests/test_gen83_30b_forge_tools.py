"""The 30B-Dense Forge dispatch and receipt tools keep the run free-only.

``tools/gen83_30b_forge_dispatch.py`` must refuse any config that is not the
free-only dispatch shape, and ``tools/gen83_30b_forge_receipt_merge.py`` must
refuse to write a receipt for a queue row that was not free, so the committed
receipt's zero-metered-spend statement rests on the queue row rather than on
the job's own claims.
"""
from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import gen83_30b_forge_dispatch as dispatch  # noqa: E402
import gen83_30b_forge_receipt_merge as merge  # noqa: E402

CONFIG = json.loads((ROOT / "configs" / "gen83-30b-dense-run.json").read_text())
FREE_ROW = {
    "id": "dh-" + "0" * 32,
    "state": "succeeded",
    "tier": "subscription_included",
    "selected_provider": "colab",
    "selected_gpu": "L4",
    "digest": "ab" * 32,
    "queued_at": "2027-01-01T04:00:00+00:00",
    "heartbeat": "2027-01-01T05:00:00+00:00",
    "gpu_util": 99,
    "compute_units_used": "2.50",
    "budget_usd": "0",
    "budget_units": "60",
    "allow_paid": False,
    "tier_policy": "free_only",
    "promo_usd": "0",
}


def test_the_committed_config_is_the_free_only_shape():
    dispatch.require_free_only(CONFIG["forge_dispatch"])


@pytest.mark.parametrize("field,value", [
    ("queue_provider", "cloudrift"), ("tier_policy", "standard"), ("tier_policy", "urgent"),
    ("allow_paid", True), ("budget_usd", "5"), ("budget_usd", "0.01"),
])
def test_dispatch_refuses_anything_but_free_only(field, value):
    block = {**CONFIG["forge_dispatch"], field: value}
    with pytest.raises(SystemExit) as caught:
        dispatch.require_free_only(block)
    assert field in str(caught.value) and repr(value) in str(caught.value)


def test_add_never_reaches_the_queue_when_the_config_is_not_free(monkeypatch, tmp_path):
    bad = tmp_path / "run.json"
    bad.write_text(json.dumps({**CONFIG, "forge_dispatch": {**CONFIG["forge_dispatch"], "allow_paid": True}}))
    monkeypatch.setattr(dispatch, "CONFIG", bad)
    reached = []
    monkeypatch.setattr(dispatch, "queue", lambda: reached.append(1))
    with pytest.raises(SystemExit):
        dispatch.add()
    assert reached == []


def test_zero_spend_verdict_reads_the_queue_row():
    ok, coverage = merge.zero_spend_verdict(FREE_ROW)
    assert ok and coverage == merge.INCLUDED_TIERS["subscription_included"]
    # Own hardware is included coverage too.
    assert merge.zero_spend_verdict({**FREE_ROW, "tier": "local_ssh"})[0]
    # Unset cost fields read as zero: the queue omits them for SSH jobs.
    assert merge.zero_spend_verdict({"tier": "local_ssh"}) == (True, merge.INCLUDED_TIERS["local_ssh"])
    # Reserved promotional quota is refused outright: nothing here bounds its size.
    assert merge.zero_spend_verdict({**FREE_ROW, "tier": "expiring_promo_credit", "promo_usd": "12"})[0] is False
    assert merge.zero_spend_verdict({**FREE_ROW, "tier": "expiring_promo_credit", "promo_usd": "0"})[0] is False


@pytest.mark.parametrize("mutation", [
    {"allow_paid": True}, {"budget_usd": "0.01"}, {"budget_usd": "nonsense"},
    {"tier": "paid_cloud"}, {"tier": None}, {"tier": "subscription_included", "promo_usd": "3"},
])
def test_zero_spend_verdict_refuses_a_row_that_was_not_free(mutation):
    ok, why = merge.zero_spend_verdict({**FREE_ROW, **mutation})
    assert not ok and why


def _run_dir(tmp_path: Path, job_id: str) -> Path:
    run_dir = tmp_path / "forge" / "runs" / job_id
    run_dir.mkdir(parents=True)
    ckpt = tmp_path / "staging" / "checkpoints"
    ckpt.mkdir(parents=True)
    (ckpt / "run_receipt.json").write_text(json.dumps({"forge_job_id": job_id, "training": {"eval_loss": 1.5}}))
    with tarfile.open(run_dir / "checkpoints.tar", "w") as archive:
        archive.add(ckpt, arcname="checkpoints")
    return run_dir


def _queue_file(tmp_path: Path, row: dict) -> Path:
    path = tmp_path / "compute-queue.json"
    path.write_text(json.dumps({"jobs": [row]}))
    return path


def test_merge_writes_the_receipt_with_the_spend_statement(tmp_path, monkeypatch, capsys):
    row = dict(FREE_ROW)
    out = tmp_path / "receipt.json"
    monkeypatch.setattr(sys, "argv", ["merge", "--run-dir", str(_run_dir(tmp_path, row["id"])),
                                      "--job-id", row["id"], "--queue", str(_queue_file(tmp_path, row)),
                                      "--out", str(out)])
    assert merge.main() == 0
    receipt = json.loads(out.read_text())
    assert receipt["forge_job"]["state"] == "succeeded"
    assert receipt["spend_check"] == {
        "metered_spend_usd": "0",
        "coverage": merge.INCLUDED_TIERS["subscription_included"],
        "compute_units_used": "2.50",
    }
    assert receipt["training"] == {"eval_loss": 1.5} and receipt["extracted_from_tar"] is True
    assert receipt["checkpoint_tar_sha256"] == merge.sha256_file(tmp_path / "forge" / "runs" / row["id"] / "checkpoints.tar")
    assert "state=succeeded units=2.50" in capsys.readouterr().out


@pytest.mark.parametrize("mutation", [{"allow_paid": True}, {"budget_usd": "3"}, {"tier": "paid_cloud"}])
def test_merge_refuses_to_write_a_receipt_for_a_paid_row(tmp_path, monkeypatch, mutation):
    row = {**FREE_ROW, **mutation}
    out = tmp_path / "receipt.json"
    monkeypatch.setattr(sys, "argv", ["merge", "--run-dir", str(_run_dir(tmp_path, row["id"])),
                                      "--job-id", row["id"], "--queue", str(_queue_file(tmp_path, row)),
                                      "--out", str(out)])
    with pytest.raises(SystemExit) as caught:
        merge.main()
    assert str(caught.value).startswith("44 refused") and not out.exists()


def test_merge_refuses_a_non_succeeded_or_mismatched_job(tmp_path, monkeypatch):
    row = {**FREE_ROW, "state": "failed"}
    out = tmp_path / "receipt.json"
    monkeypatch.setattr(sys, "argv", ["merge", "--run-dir", str(_run_dir(tmp_path, row["id"])),
                                      "--job-id", row["id"], "--queue", str(_queue_file(tmp_path, row)),
                                      "--out", str(out)])
    with pytest.raises(SystemExit) as caught:
        merge.main()
    assert "is not 'succeeded'" in str(caught.value)
    # Same synced artifacts requested under another job id: the receipt names the real job.
    other = "dh-" + "f" * 32
    monkeypatch.setattr(sys, "argv", ["merge", "--run-dir", str(tmp_path / "forge" / "runs" / row["id"]),
                                      "--job-id", other, "--queue", str(_queue_file(tmp_path, {**row, "id": other, "state": "succeeded"})),
                                      "--out", str(out)])
    with pytest.raises(SystemExit) as caught:
        merge.main()
    assert "receipt job id" in str(caught.value)
    assert not out.exists()
