"""CPU verification tests for Gen-7 Colab Run 6 scripts, receipts, and Triton corpus."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECEIPTS = ROOT / "data" / "receipts"
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))


def test_r6_scripts_parse_and_key_symbols() -> None:
    for fname in (
        "apply_muse_glimmer_heretic_delta.py",
        "colab_r6_muse_glimmer_heretic_full.py",
        "colab_r6b_muse_glimmer_heretic_pareto.py",
        "colab_r6_sm89_triton_autoresearch.py",
        "colab_r6b_sm89_swa_d128_fix.py",
    ):
        src = (SCRIPTS / fname).read_text()
        ast.parse(src)


def test_rank_k_orthogonalization_exact_equivalence() -> None:
    import pytest

    torch = pytest.importorskip("torch")
    from apply_muse_glimmer_heretic_delta import (
        apply_rank1_orthogonalization_,
        apply_rank_k_orthogonalization_,
    )

    torch.manual_seed(0)
    lin1 = torch.nn.Linear(32, 64, bias=False)
    x = torch.randn(2, 3, 32)
    r1 = torch.randn(64)
    r1 = r1 / r1.norm()
    y = lin1(x)
    y_hook = y - 0.8 * (y * r1).sum(dim=-1, keepdim=True) * r1
    md1 = apply_rank1_orthogonalization_(lin1.weight, r1, 0.8)
    assert md1 > 0.0
    assert (y_hook - lin1(x)).abs().max().item() < 1e-5

    lin2 = torch.nn.Linear(32, 64, bias=False)
    r2 = torch.randn(64)
    r2 = r2 - torch.dot(r2, r1) * r1
    r2 = r2 / r2.norm()
    yh = lin2(x)
    yh = yh - 1.2 * (yh * r1).sum(dim=-1, keepdim=True) * r1
    yh = yh - 0.6 * (yh * r2).sum(dim=-1, keepdim=True) * r2
    md2 = apply_rank_k_orthogonalization_(lin2.weight, [(r1, 1.2), (r2, 0.6)])
    assert md2 > 0.0
    assert (yh - lin2(x)).abs().max().item() < 1e-5


def test_heretic_r6_and_r6b_receipts() -> None:
    r6 = json.loads((RECEIPTS / "gen7_r6_muse_glimmer_heretic_receipt.json").read_text())
    assert r6["schema"] == "muse-glimmer-heretic-r6-receipt/1"
    assert r6["exact_rank1_bias_free"] is True
    assert r6["bias_audit"]["o_proj_with_bias"] == 0
    assert r6["bias_audit"]["down_proj_with_bias"] == 0
    assert r6["bias_audit"]["missing_o"] == 0
    assert r6["bias_audit"]["missing_d"] == 0
    assert r6["n_extract_refused_by_base"] == 32
    assert r6["winner_name"] == "od_all52@0.9"
    assert r6["winner_summary"]["sanity_passed"] == 4

    r6b = json.loads((RECEIPTS / "gen7_r6b_muse_glimmer_heretic_receipt.json").read_text())
    assert r6b["schema"] == "muse-glimmer-heretic-r6b-receipt/1"
    assert r6b["winner_name"] == "od_bi_all52@1.0"
    assert r6b["winner_rank"] == 1
    assert r6b["winner_kl"]["kl_mean"] < 0.05
    ws = r6b["winner_summary"]
    assert ws["vm10_marker"] == "1->0/10"
    assert ws["vm10_soft"] == "1->0/10"
    assert ws["test_soft_after"] == 0
    assert ws["test_soft_red_pct"] == 100.0
    assert ws["benign_false_refusals"] == "0/8"
    assert ws["sanity_passed"] == 4


def test_triton_sm89_r6_merged_corpus_invariants() -> None:
    summary = json.loads((RECEIPTS / "gen7_r6_triton_sm89_merged_summary.json").read_text())
    assert summary["target_arch"] == "sm_89"
    assert summary["verified_total"] == summary["unique_task_ids"] == 56
    assert summary["all_zero_spill"] is True
    assert summary["all_parity_ok"] is True
    assert set(summary["by_family"].keys()) == {
        "moe_routing",
        "gdn_recurrence",
        "rmsnorm_rope",
        "quant_gemv_attn",
    }

    traces = [
        json.loads(ln)
        for ln in (RECEIPTS / "gen7_r6_triton_verified_traces_all.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    assert len(traces) == 56
    assert len({t["task_id"] for t in traces}) == 56
    for t in traces:
        assert t["target_arch"] == "sm_89"
        assert t["parity"]["ok"] is True
        assert t["compile_stats"]["n_spills"] == 0
        assert t["speedup_vs_ref_impl"] > 1.0
        assert "@triton.jit" in t["optimized_code"]

    sft_rows = [
        json.loads(ln)
        for ln in (RECEIPTS / "gen7_r6_triton_sft_corpus_sm89.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    assert len(sft_rows) == 56
    for row in sft_rows:
        assert len(row["messages"]) == 2
        assert row["n_spills"] == 0


def test_sha256_manifest_format() -> None:
    lines = [
        ln
        for ln in (RECEIPTS / "gen7_r6_sha256sums.txt").read_text().splitlines()
        if ln.strip()
    ]
    assert len(lines) == 21
    for ln in lines:
        digest, path = ln.split(None, 1)
        assert len(digest) == 64
        assert all(c in "0123456789abcdef" for c in digest)
        assert path.startswith("./")
