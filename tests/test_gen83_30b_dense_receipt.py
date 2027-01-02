"""The committed Gen-8.3 30B-Dense Forge receipt is tied to the committed run assets.

`data/receipts/gen83_30b_dense_forge_receipt.json` is the evidence that the
Gen-8.3 30B-Dense candidate was trained through the Darkhorse Forge compute
queue on included credit. These checks keep that evidence honest: the queue
row's script digest must still resolve to the committed trainer, the config and
corpus digests must still resolve to the committed files, the job must have
succeeded, and the row must pass the same zero-spend judgement the merge tool
applies before it writes a receipt.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import gen83_30b_forge_receipt_merge as merge  # noqa: E402

RECEIPT = json.loads((ROOT / "data" / "receipts" / "gen83_30b_dense_forge_receipt.json").read_text())


def _sha256(relative: str) -> str:
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def test_the_queue_row_digest_resolves_to_the_committed_trainer():
    config = json.loads((ROOT / "configs" / "gen83-30b-dense-run.json").read_text())
    assert RECEIPT["forge_job"]["digest"] == _sha256("scripts/gen83_30b_dense_forge_train.py")
    assert RECEIPT["config"]["sha256"] == RECEIPT["checkpoint"]["files_sha256"]["adapter/gen83_run_config.json"]
    assert RECEIPT["config"]["sha256"] in {
        _sha256("configs/gen83-30b-dense-run.json"),
        config.get("supersedes_config_sha256"),
    }
    assert RECEIPT["repo_ref"] == "g54/gen83-30b-dense-forge-run"


def test_the_dataset_digest_resolves_to_the_committed_corpus_and_the_config_pin():
    corpus = _sha256("data/gen83_30b_dense_corpus.jsonl")
    config = json.loads((ROOT / "configs" / "gen83-30b-dense-run.json").read_text())
    assert RECEIPT["dataset"]["sha256"] == corpus == config["dataset"]["sha256"]
    assert RECEIPT["dataset"]["masking_modes"] == ["assistant_tail"]
    assert RECEIPT["dataset"]["full_text_rows_dropped"] == []
    assert RECEIPT["dataset"]["trained_rows"] == config["dataset"]["train_rows"] == 689
    assert RECEIPT["dataset"]["eval_rows"] == config["dataset"]["val_rows"] == 80


def test_the_job_succeeded_on_an_included_tier_with_no_paid_authorization():
    job = RECEIPT["forge_job"]
    assert job["state"] == "succeeded" and RECEIPT["forge_job_id"] == job["id"]
    assert job["selected_provider"] == "colab" and job["tier"] == "subscription_included"
    ok, coverage = merge.zero_spend_verdict({**job["cost"], "tier": job["tier"]})
    assert ok and coverage == merge.INCLUDED_TIERS["subscription_included"]
    assert RECEIPT["spend_check"] == {
        "metered_spend_usd": "0",
        "coverage": coverage,
        "compute_units_used": job["cost"]["compute_units_used"],
    }
    assert RECEIPT["dispatch"]["spend_usd"] == 0 and RECEIPT["dispatch"]["allow_paid"] is False


def test_the_training_record_is_complete_and_self_consistent():
    training = RECEIPT["training"]
    assert training["optimizer_steps"] == 87 and training["micro_steps"] == 689
    assert training["lora_r"] == 32 and training["lora_alpha"] == 64
    assert training["ce"]["target_only_ce_parity_diff"] <= training["ce"]["gate"]
    assert len(training["ce"]["probe_detail"]) == 3
    # Every optimizer step but the last holds grad_accum rows; the last holds the remainder.
    assert all(e["micro_in_step"] == training["grad_accum"] for e in training["loss_curve_last"][:-1])
    assert training["loss_curve_last"][-1]["micro_in_step"] == 689 % training["grad_accum"] == 1
    assert training["eval_before_target_tokens"] == training["eval_target_tokens"]
    assert training["eval_loss"] < training["eval_before_loss"]
    assert training["peak_vram_gib"] < 22.03  # the L4's reported capacity


def test_the_checkpoint_and_generation_records_are_present():
    checkpoint = RECEIPT["checkpoint"]
    assert checkpoint["adapter_model_safetensors_sha256"] == checkpoint["files_sha256"]["adapter/adapter_model.safetensors"]
    assert len(checkpoint["adapter_model_safetensors_sha256"]) == 64
    generation = RECEIPT["generation_check"]
    assert generation["greedy"] is True and generation["new_token_count"] == generation["max_new_tokens"] == 128
    assert generation["output_text"] and generation["output_sha256"]
    assert hashlib.sha256(generation["output_text"].encode()).hexdigest() == generation["output_sha256"]
    assert RECEIPT["extracted_from_tar"] is True and len(RECEIPT["checkpoint_tar_sha256"]) == 64
