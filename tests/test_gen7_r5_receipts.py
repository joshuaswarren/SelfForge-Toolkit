"""CPU verification tests for Gen-7 Colab Run 5 scripts and receipts."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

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
    lines = [
        ln
        for ln in (RECEIPTS / "gen7_r5_sha256sums.txt").read_text().splitlines()
        if ln.strip()
    ]
    assert len(lines) == 16
    for ln in lines:
        digest, path = ln.split(None, 1)
        assert len(digest) == 64
        assert all(c in "0123456789abcdef" for c in digest)
        assert path.startswith("./")


def _dflash_resume_api() -> dict:
    from array import array

    class _FakeTensor:
        def __init__(self, data: list[int]) -> None:
            self._data = data

        def numpy(self):
            return array("q", self._data)

    src = (SCRIPTS / "colab_r5_dflash2_train.py").read_text()
    sha_ns: dict = {"hashlib": hashlib, "Path": Path}
    sha_start = src.index("def sha256_file")
    sha_end = src.index("def atomic_torch_save")
    exec(src[sha_start:sha_end], sha_ns)  # noqa: S102
    start = src.index("RUN_IDENTITY_SCHEMA")
    end = src.index("def build_corpus")
    class _Torch:
        Tensor = _FakeTensor

    ns: dict = {**sha_ns, "torch": _Torch}
    exec(src[start:end], ns)  # noqa: S102
    return ns


def _dflash_run_identity(epochs: int = 3):
    api = _dflash_resume_api()
    corpus = {
        "sources": ["wikitext-2:tr+1,va+1"],
        "seq_len": 256,
        "train_unique_seqs": 3200,
        "val_unique_seqs": 256,
        "exact_overlap_seqs": 0,
    }
    return api["dflash_run_identity"](
        verifier_id="Qwen/Qwen3-8B",
        tap_layers=[2, 18, 33],
        corpus_meta=corpus,
        seq_len=256,
        n_train=3200,
        n_val=256,
        batch=4,
        epochs=epochs,
        mlp_dim=6144,
        ckpt_every=400,
        eval_every=400,
        block_size=8,
        draft_dim=2048,
    )


def test_dflash_resume_refuses_epoch_3_to_4_progress_mismatch() -> None:
    api = _dflash_resume_api()
    stored = {"run_identity": _dflash_run_identity(3), "verifier": "Qwen/Qwen3-8B"}
    ok, reason = api["progress_compatible_with_run"](stored, _dflash_run_identity(4))
    assert not ok
    assert "mismatch" in reason


def test_dflash_completed_arm_requires_matching_total_steps() -> None:
    api = _dflash_resume_api()
    assert not api["can_resume_completed_variant"](
        resume_progress_ok=True,
        completed={"steps": 2400},
        total_steps=3200,
    )
    assert api["can_resume_completed_variant"](
        resume_progress_ok=True,
        completed={"steps": 2400},
        total_steps=2400,
    )


def test_dflash_mid_arm_bundle_requires_accepted_progress(tmp_path: Path) -> None:
    api = _dflash_resume_api()
    assert not api["can_resume_mid_arm_checkpoint"](
        resume_progress_ok=False, resume_bundle_exists=True
    )
    progress_path = tmp_path / "dflash2_progress_r5.json"
    # legacy verifier-only progress must not enable resume
    progress_path.write_text(
        json.dumps(
            {
                "verifier": "Qwen/Qwen3-8B",
                "tap_layers": [2, 18, 33],
                "corpus": _dflash_run_identity(3)["corpus"],
            }
        )
    )
    stored = json.loads(progress_path.read_text())
    ok, reason = api["progress_compatible_with_run"](stored, _dflash_run_identity(3))
    assert not ok
    assert "run_identity" in reason


def test_nemotron_cascade_hf_inventory_arm3() -> None:
    data = json.loads(
        (ROOT / "data" / "nemotron_cascade_hf_inventory.json").read_text()
    )
    assert data["target"] == "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
    assert data["gen7_shootout_baselines"]["nemotron_cascade_3_30b_a3b"]["rsi3_print_50_canary"] == "pending"
    assert data["heretic_run6"]["winner_template"]["name"] == "od_bi_all52@1.0"


def test_nemotron_heretic_layer_plan_cpu() -> None:
    import nemotron_cascade_heretic_abliterate as nc

    plan = nc.layer_plan_from_config(
        {
            "num_hidden_layers": 4,
            "hybrid_override_pattern": "MEM*",
        }
    )
    assert plan["full_attention_indices"] == [3]


def test_dflash_colab_wires_run_identity_resume_guards() -> None:
    src = (SCRIPTS / "colab_r5_dflash2_train.py").read_text()
    assert "run_identity" in src and "resume_progress_ok" in src
    assert "can_resume_completed_variant" in src
    assert "can_resume_mid_arm_checkpoint" in src
    assert "purge_variant_checkpoint_manifest" in src
    assert "must_purge_stale_completed_variant" in src
    assert "needs_fresh_step0_eval" in src
    assert "train_ordered_splits_sha256" in src


def test_ordered_splits_digest_same_count_different_content() -> None:
    from array import array

    class _FakeTensor:
        def __init__(self, data: list[int]) -> None:
            self._data = data

        def numpy(self):
            return array("q", self._data)

    api = _dflash_resume_api()
    digest = api["ordered_token_splits_sha256"]
    first = [_FakeTensor([1, 2, 3]), _FakeTensor([4, 5, 6])]
    tweaked = [_FakeTensor([1, 2, 3]), _FakeTensor([9, 9, 9])]
    assert digest(first) == digest(first)
    assert digest(first) != digest(tweaked)


def test_resume_bundle_requires_exact_run_identity() -> None:
    api = _dflash_resume_api()
    rid = _dflash_run_identity(3)
    ok, why = api["resume_bundle_compatible"]({}, rid, "dpace_a05")
    assert not ok and "missing run_identity" in why
    ok, why = api["resume_bundle_compatible"](
        {"run_identity": _dflash_run_identity(4), "variant": "dpace_a05"}, rid, "dpace_a05"
    )
    assert not ok and "mismatch" in why
    ok, why = api["resume_bundle_compatible"]({"run_identity": rid}, rid, "dpace_a05")
    assert not ok and "missing variant" in why
    ok, _ = api["resume_bundle_compatible"](
        {"run_identity": rid, "variant": "dpace_a05"}, rid, "dpace_a05"
    )
    assert ok


def test_completed_final_ckpt_sha256_gate(tmp_path: Path) -> None:
    api = _dflash_resume_api()
    final_path = tmp_path / "final.pt"
    final_path.write_bytes(b"weights-v1")
    expect = hashlib.sha256(b"weights-v1").hexdigest()
    ok, _ = api["completed_final_ckpt_matches"](
        final_path, {"final_ckpt": {"sha256": expect}}
    )
    assert ok
    bad, why = api["completed_final_ckpt_matches"](
        final_path, {"final_ckpt": {"sha256": "f" * 64}}
    )
    assert not bad and "mismatch" in why
    missing, why_missing = api["completed_final_ckpt_matches"](
        tmp_path / "gone.pt", {"final_ckpt": {"sha256": expect}}
    )
    assert not missing and "missing" in why_missing


def test_missing_final_checkpoint_restart_purges_manifest(tmp_path: Path) -> None:
    api = _dflash_resume_api()
    final_path = tmp_path / "dflash2_3l_draft_r5_dpace_a05_final.pt"
    completed = {"steps": 2400, "final_ckpt": {"sha256": "a" * 64}}
    assert api["must_purge_stale_completed_variant"](
        resume=True,
        completed=completed,
        final_path=final_path,
        resume_progress_ok=True,
        total_steps=2400,
    )
    progress = {
        "checkpoints": [
            {"variant": "dpace_a05", "step": s, "path": f"/ckpt/{s}.pt"}
            for s in (400, 800, 1200, 1600, 2000, 2400)
        ],
        "completed_variants": {"dpace_a05": completed},
    }
    api["purge_variant_checkpoint_manifest"](progress, "dpace_a05")
    assert progress["checkpoints"] == []
    assert "dpace_a05" not in progress["completed_variants"]


def test_purge_variant_checkpoint_manifest_drops_only_that_arm() -> None:
    api = _dflash_resume_api()
    purge = api["purge_variant_checkpoint_manifest"]
    progress = {
        "checkpoints": [
            {"variant": "dpace_a05", "step": 400, "path": "/a.pt"},
            {"variant": "uniform_ce", "step": 400, "path": "/b.pt"},
            {"variant": "dpace_a05", "step": 2400, "path": "/a-final.pt"},
        ],
        "completed_variants": {"dpace_a05": {"steps": 2400}},
    }
    purge(progress, "dpace_a05")
    assert progress["checkpoints"] == [
        {"variant": "uniform_ce", "step": 400, "path": "/b.pt"}
    ]
    assert "dpace_a05" not in progress["completed_variants"]


def test_resume_bundle_rejects_other_arm_same_run_identity() -> None:
    api = _dflash_resume_api()
    rid = _dflash_run_identity(3)
    ok, why = api["resume_bundle_compatible"](
        {"run_identity": rid, "variant": "uniform_ce"}, rid, "dpace_a05"
    )
    assert not ok and "variant" in why


def test_rejected_resume_bundle_runs_step0_eval_path() -> None:
    api = _dflash_resume_api()
    need = api["needs_fresh_step0_eval"]
    assert need(loaded_resume=False, eval_curve=[])
    assert not need(loaded_resume=True, eval_curve=[])
    assert not need(loaded_resume=False, eval_curve=[{"step": 0, "ce_mean": 1.0}])
