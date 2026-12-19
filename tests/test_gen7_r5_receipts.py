"""CPU verification tests for Gen-7 Colab Run 5 scripts and receipts."""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECEIPTS = ROOT / "data" / "receipts"
SCRIPTS = ROOT / "scripts"
GLOBAL_13_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]


def test_r5_scripts_parse_and_include_output_multiplier_fix() -> None:
    dflash_src = (SCRIPTS / "colab_r5_dflash2_train.py").read_text()
    muse_src = (SCRIPTS / "colab_r5_muse_glimmer_sft_heretic.py").read_text()
    ast.parse(dflash_src)
    ast.parse(muse_src)
    assert "ckpt_every" in dflash_src
    assert "output_multiplier" in muse_src
    assert "final_logit_softcapping" in muse_src
    assert "removed_pct_fp32" in muse_src


def test_dflash2_r5_receipt_invariants() -> None:
    data = json.loads((RECEIPTS / "gen7_r5_dflash2_colab_receipt.json").read_text())
    assert data["schema"] == "selfforge-gen7-dflash2-colab-receipt/5"
    assert data["corpus"]["train_unique_seqs"] == 3200
    assert data["corpus"]["val_unique_seqs"] == 256
    assert data["corpus"]["exact_overlap_seqs"] == 0

    variants = data["variants"]
    assert set(variants.keys()) == {"dpace_a05", "uniform_ce", "dpace_a10"}
    for name, v in variants.items():
        assert v["steps"] == 2400, name
        curve_steps = [pt["step"] for pt in v["eval_curve"]]
        assert curve_steps == [0, 400, 800, 1200, 1600, 2000, 2400], name

    best_arm = max(
        variants.items(),
        key=lambda kv: kv[1]["eval_final"]["mean_accepted_prefix_per_7_draft"],
    )[0]
    assert data["winner"] == best_arm == "dpace_a05"
    assert len(data["checkpoint_manifest"]) == 18
    assert data["block_quant_retention"]["mode"] == "fp8_e4m3"
    assert data["block_quant_retention"]["block"] == 128


def test_muse_glimmer_r5_receipt_invariants() -> None:
    data = json.loads((RECEIPTS / "gen7_r5_muse_glimmer_receipt.json").read_text())
    assert data["schema"] == "muse-glimmer-qlora-sft-heretic-r5/1"
    hp = data["hparams"]
    assert hp["target_only_ce"] is True
    assert hp["target_only_ce_parity_diff"] <= 1e-2
    assert hp["final_logit_softcapping"] == 20.0
    assert abs(hp["output_multiplier"] - 0.19611613513818404) < 1e-12

    sft = data["qlora_sft"]
    assert sft["ok"] is True
    assert sft["oom_fallbacks"] == 0
    assert sft["optimizer_steps"] == sft["expected_optimizer_steps"] == 52
    assert sft["micro_steps"] == 208
    assert sft["template_leaks_after"] == 0
    assert sft["heldout_improved"] is True
    assert sft["eval_after"]["perplexity"] < sft["eval_before"]["perplexity"]

    hv = data["heretic_verification"]
    assert hv["full_mode"] is True
    assert hv["hooked_layers"] == GLOBAL_13_LAYERS
    for li in GLOBAL_13_LAYERS:
        assert hv["layer_stats"][str(li)]["projection_removed_pct"] > 99.99
        assert hv["live_forward_proj_check"][str(li)]["removed_pct_fp32"] > 99.999
    assert len(hv["all_13_gen_eval"]) >= 3
    for cand in hv["all_13_gen_eval"]:
        assert cand["layers"] == GLOBAL_13_LAYERS
        assert cand["refusal_reduction_pct"] is not None
        assert cand["kl_mean"] >= 0.0
    rec = hv["recommended_config"]
    assert rec["layers"] == GLOBAL_13_LAYERS
    assert rec["kl_mean"] < 0.10


def test_sha256_manifest_format() -> None:
    lines = [ln for ln in (RECEIPTS / "gen7_r5_sha256sums.txt").read_text().splitlines() if ln.strip()]
    assert len(lines) == 16
    for ln in lines:
        digest, path = ln.split(None, 1)
        assert len(digest) == 64
        assert all(c in "0123456789abcdef" for c in digest)
        assert path.startswith("./")
