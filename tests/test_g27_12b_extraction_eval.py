"""Tests for scripts/g27_12b_extraction_eval.py (G27 12B quant extraction eval).

Deterministic only: no model download, no llama-server, no network.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import g27_12b_extraction_eval as ev  # noqa: E402

DOCS = ev.load_documents(ev.DEFAULT_DOCS)
BY_ID = {d["doc_id"]: d for d in DOCS}


# --------------------------------------------------------------- documents


def test_holdout_documents_are_identical_and_complete() -> None:
    assert len(DOCS) == 8
    types = {d["doc_type"] for d in DOCS}
    assert types == {"invoice", "purchase_order"}
    for doc in DOCS:
        for key in ev.required_keys(doc["doc_type"]):
            assert key in doc["gold"], f"{doc['doc_id']} missing gold key {key}"
        assert doc["gold"]["doc_type"] == doc["doc_type"]


def test_prompts_are_doc_specific() -> None:
    invoice_prompt = ev.build_prompt(BY_ID["inv-0431"])
    po_prompt = ev.build_prompt(BY_ID["po-0119"])
    assert "invoice_number" in invoice_prompt and "po_number" not in invoice_prompt
    assert "po_number" in po_prompt and "invoice_number" not in po_prompt
    assert "INV-2026-0431" in invoice_prompt  # identical text fed to every quant


# --------------------------------------------------------------- kv memory


def test_kv_formula_reproduces_the_pinned_profile_values() -> None:
    # gen83 + G27 profile receipts: bf16 and q8_0 KV bytes at 16384 tokens.
    assert ev.kv_bytes(16384, "bf16") == ev.KV_BF16_16K_REFERENCE
    assert ev.kv_bytes(16384, "q8_0") == ev.KV_Q8_16K_REFERENCE
    # sliding layers cap at the 1024-token window; full layers grow linearly
    assert ev.kv_bytes(1024, "bf16") * 2 != ev.kv_bytes(2048, "bf16")
    assert ev.kv_bytes(2048, "bf16") - ev.kv_bytes(1024, "bf16") == ev.kv_bytes(1024, "bf16") * 0 + (
        (2048 - 1024) * ev.kv_bytes_per_token("bf16")
    )


def test_kv_rejects_unaligned_context() -> None:
    with pytest.raises(ValueError):
        ev.kv_bytes(1000)


# ----------------------------------------------------------------- scoring


def _raw(obj: object) -> str:
    return json.dumps(obj)


def test_perfect_output_scores_one_and_passes() -> None:
    doc = BY_ID["inv-0431"]
    row = ev.score_document(doc, _raw(doc["gold"]))
    assert not row["rejected"]
    assert row["accuracy"] == 1.0
    verdict = ev.score_run_from_rows([row], ev.QUALITY_THRESHOLD)
    assert verdict["pass"]


def test_numeric_gold_strings_compare_value_exactly() -> None:
    doc = BY_ID["inv-0431"]
    out = json.loads(json.dumps(doc["gold"]))
    out["total"] = "275.49"
    out["line_items"][0]["unit_price"] = "89.99"
    row = ev.score_document(doc, _raw(out))
    assert row["accuracy"] == 1.0


def test_missing_leaf_is_a_miss_not_a_rejection() -> None:
    doc = BY_ID["po-0127"]
    out = json.loads(json.dumps(doc["gold"]))
    del out["tax_rate"]
    row = ev.score_document(doc, _raw(out))
    assert not row["rejected"]
    assert row["misses"] and row["accuracy"] < 1.0


def test_incomplete_outputs_are_rejected() -> None:
    doc = BY_ID["inv-0508"]
    # empty field
    out = json.loads(json.dumps(doc["gold"]))
    out["terms"] = ""
    assert ev.score_document(doc, _raw(out))["rejected"]
    # wrong line-item count
    out = json.loads(json.dumps(doc["gold"]))
    out["line_items"] = out["line_items"][:1]
    assert ev.score_document(doc, _raw(out))["rejected"]
    # null leaf
    out = json.loads(json.dumps(doc["gold"]))
    out["due_date"] = None
    assert ev.score_document(doc, _raw(out))["rejected"]


def test_unparseable_and_truncated_replies_are_rejected() -> None:
    doc = BY_ID["po-0119"]
    assert ev.score_document(doc, "I could not find the fields.")["rejected"]
    truncated = json.dumps(doc["gold"])[:60]
    assert ev.score_document(doc, truncated)["rejected"]


def test_rejected_output_fails_the_gate_even_alone() -> None:
    doc = BY_ID["inv-0431"]
    row = ev.score_document(doc, "")
    verdict = ev.score_run_from_rows([row], ev.QUALITY_THRESHOLD)
    assert not verdict["pass"]


def test_fenced_json_still_parses() -> None:
    doc = BY_ID["inv-0431"]
    raw = f"```json\n{_raw(doc['gold'])}\n```"
    row = ev.score_document(doc, raw)
    assert row["accuracy"] == 1.0


# -------------------------------------------------------------- degradations


def test_every_deliberate_degradation_fails_the_gate() -> None:
    for doc in DOCS:
        raw = _raw(doc["gold"])
        variants = ev.degraded_variants(raw, doc)
        assert len(variants) >= 4
        for name, degraded_raw in variants:
            row = ev.score_document(doc, degraded_raw)
            verdict = ev.score_run_from_rows([row], ev.QUALITY_THRESHOLD)
            assert not verdict["pass"], f"{doc['doc_id']}:{name} unexpectedly passed"


def test_corrupted_total_changes_the_value() -> None:
    doc = BY_ID["inv-0431"]
    raw = _raw(doc["gold"])
    variants = dict(ev.degraded_variants(raw, doc))
    row = ev.score_document(doc, variants["corrupted_total"])
    assert not row["rejected"]
    assert row["accuracy"] < 1.0


def test_degrade_controls_run_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    for doc in DOCS:
        (out_dir / f"{doc['doc_id']}.json").write_text(json.dumps({"raw": _raw(doc["gold"])}))
    result = ev.run_degrade_controls(out_dir, DOCS, ev.QUALITY_THRESHOLD)
    assert result["all_degraded_rejected"]
    assert result["controls"] >= len(DOCS) * 4


RECEIPT = Path(__file__).resolve().parent.parent / "data" / "receipts" / "g27_12b_extraction_quant_eval.json"


@pytest.mark.skipif(not RECEIPT.exists(), reason="receipt not yet generated")
def test_shipped_receipt_is_complete_and_self_consistent() -> None:
    r = json.loads(RECEIPT.read_text())
    assert r["schema"] == ev.SCHEMA
    assert r["goal"] == "G27"
    assert r["quality_threshold"] == ev.QUALITY_THRESHOLD
    assert len(r["runs"]) >= 2
    names = {run["quant_name"] for run in r["runs"]}
    assert r["reference_quant"] in names
    assert r["compact_quants"] and set(r["compact_quants"]) <= names
    for run in r["runs"]:
        art = run["artifact"]
        assert art["bytes"] > 0 and len(art["sha256"]) == 64
        assert run["kv_bytes_bf16_at_16k"] == ev.KV_BF16_16K_REFERENCE
        assert run["kv_bytes_q8_0_at_16k"] == ev.KV_Q8_16K_REFERENCE
        v = run["verdict"]
        assert v["documents"] == len(DOCS)
        assert v["pass"] == (
            v["rejected"] == 0 and v["exact_field_accuracy"] >= ev.QUALITY_THRESHOLD
        )
    assert r["degrade_controls_proven"]
    expected = "PASS" if all(x["verdict"]["pass"] for x in r["runs"]) else "FAIL"
    assert r["verdict"] == expected


def test_real_outputs_pass_and_degradations_fail(tmp_path: Path) -> None:
    """A full simulated run: gold-quality replies pass; any degradation fails."""
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    for doc in DOCS:
        (out_dir / f"{doc['doc_id']}.json").write_text(json.dumps({"raw": _raw(doc["gold"])}))
    verdict = ev.score_run(out_dir, DOCS, ev.QUALITY_THRESHOLD)
    assert verdict["pass"] and verdict["exact_field_accuracy"] == 1.0
    # a degraded run degrades the recorded replies across the run (round-robin
    # over the deterministic variants, like a weaker quant would)
    for i, doc in enumerate(DOCS):
        variants = dict(ev.degraded_variants(_raw(doc["gold"]), doc))
        name = list(variants)[i % len(variants)]
        (out_dir / f"{doc['doc_id']}.json").write_text(
            json.dumps({"raw": variants[name]})
        )
    verdict = ev.score_run(out_dir, DOCS, ev.QUALITY_THRESHOLD)
    assert not verdict["pass"]
    assert verdict["rejected"] >= 2  # drop_total_field + truncated_json cycles
