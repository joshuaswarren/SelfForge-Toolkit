"""Tests for scripts/quant_laws.py (Workbook #206) — quant-physics-lab
Law 2 (Walsh-Hadamard refused on NVFP4 B16/E4M3, allowed on MXFP4
B32/E8M0 only) and the FP16-over-BF16 affine scale default — plus the
Gen-7 MoE v2 config's wiring contract with the scripts it names.
All fixtures synthetic, stdlib only (no torch import needed).
"""
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import quant_laws as ql  # noqa: E402

CONFIG = ROOT / "configs" / "gen7-moe-v2-preference.yaml"


# ---------------- Law 2: rotation gate ----------------

def test_hadamard_refused_on_nvfp4():
    with pytest.raises(ql.QuantLawError, match="Law 2"):
        ql.enforce_law2("nvfp4", "hadamard", block_size=16,
                        scale_dtype="e4m3")


def test_walsh_hadamard_alias_also_refused_on_nvfp4():
    for name in ("walsh-hadamard", "FWHT", "had128", "random_hadamard",
                 "quaRot"):
        with pytest.raises(ql.QuantLawError):
            ql.enforce_law2("nvfp4", name)


def test_hadamard_allowed_on_mxfp4_b32_e8m0():
    spec = ql.enforce_law2("mxfp4", "hadamard", block_size=32,
                           scale_dtype="e8m0")
    assert spec == {"format": "mxfp4", "block_size": 32,
                    "scale_dtype": "e8m0", "rotation_ok": True}


def test_hadamard_refused_on_mxfp4_with_wrong_contract():
    # format is mxfp4 but the declared plan mismatches the contract
    with pytest.raises(ql.QuantLawError, match="B32/E8M0"):
        ql.enforce_law2("mxfp4", "hadamard", block_size=16,
                        scale_dtype="e8m0")
    with pytest.raises(ql.QuantLawError, match="B32/E8M0"):
        ql.enforce_law2("mxfp4", "hadamard", block_size=32,
                        scale_dtype="e4m3")


def test_hadamard_refused_on_unknown_format():
    with pytest.raises(ql.QuantLawError, match="Law 2"):
        ql.enforce_law2("fp8", "hadamard")


def test_no_rotation_passes_any_format_including_unknown():
    assert ql.enforce_law2("nvfp4")["rotation_ok"] is False
    assert ql.enforce_law2("fp8", None) == {"format": "fp8"}
    assert ql.enforce_law2("nvfp4", "none")["format"] == "nvfp4"


def test_non_rotation_transform_passes_nvfp4():
    spec = ql.enforce_law2("nvfp4", "gptq", block_size=16,
                           scale_dtype="e4m3")
    assert spec["format"] == "nvfp4"


# ---------------- affine scale dtype default ----------------

def test_scale_dtype_defaults_to_fp16():
    assert ql.default_scale_dtype() == "fp16"
    assert ql.default_scale_dtype("auto") == "fp16"


def test_scale_dtype_falls_back_to_bf16_when_fp16_unsupported():
    assert ql.default_scale_dtype(supported=("bf16",)) == "bf16"
    assert ql.default_scale_dtype("auto", supported=("bf16", "fp8")) == "bf16"


def test_scale_dtype_honors_explicit_request():
    assert ql.default_scale_dtype("bf16") == "bf16"


def test_scale_dtype_rejects_unsupported_request():
    with pytest.raises(ql.QuantLawError, match="not supported"):
        ql.default_scale_dtype("fp8", supported=("fp16", "bf16"))
    with pytest.raises(ql.QuantLawError):
        ql.default_scale_dtype(supported=("fp8",))


# ---------------- calibrate_nvfp4_moe wiring ----------------

def test_calibrate_cfg_format_mapping():
    import calibrate_nvfp4_moe as cal
    assert cal._cfg_format("NVFP4_AWQ_FULL_CFG") == "nvfp4"
    assert cal._cfg_format("MXFP4_DEFAULT_CFG") == "mxfp4"
    assert cal._cfg_format("FP8_DEFAULT_CFG") == "fp8"


def _calibrate_dry_run(tmp_path, *extra):
    """Run calibrate_nvfp4_moe --dry-run with a stub HF dir + corpus."""
    import calibrate_nvfp4_moe as cal
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(
        {"model_type": "qwen4_moe", "architectures": ["Qwen4MoE"]}))
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("line one\nline two\n")
    argv = ["calibrate_nvfp4_moe.py", "--dry-run", "--model", str(model),
            "--corpus", str(corpus), *extra]
    sys.argv = argv
    return cal.main()


def test_calibrate_dry_run_resolves_law2_fields(tmp_path, capsys):
    assert _calibrate_dry_run(tmp_path) == 0
    plan = json.loads(capsys.readouterr().out)["plan"]
    assert plan["format"] == "nvfp4"
    assert plan["transform"] == "none"
    assert plan["affine_scale_dtype"] == "fp16"


def test_calibrate_refuses_hadamard_on_nvfp4(tmp_path):
    with pytest.raises(SystemExit):
        _calibrate_dry_run(tmp_path, "--transform", "hadamard")


def test_calibrate_allows_hadamard_on_mxfp4(tmp_path, capsys):
    assert _calibrate_dry_run(tmp_path, "--cfg", "MXFP4_DEFAULT_CFG",
                            "--transform", "hadamard") == 0
    plan = json.loads(capsys.readouterr().out)["plan"]
    assert plan["format"] == "mxfp4"
    assert plan["transform"] == "hadamard"


# ---------------- quant_laws CLI ----------------

def test_cli_check_refuses_nvfp4_hadamard(capsys):
    rc = ql.main(["check", "--format", "nvfp4", "--block-size", "16",
                  "--scale-dtype", "e4m3", "--transform", "hadamard"])
    assert rc == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_cli_check_allows_mxfp4_hadamard(capsys):
    rc = ql.main(["check", "--format", "mxfp4", "--block-size", "32",
                  "--scale-dtype", "e8m0", "--transform", "hadamard"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["affine_scale_dtype"] == "fp16"


# ---------------- Gen-7 MoE v2 config wiring ----------------

def _flags(script: str) -> set:
    """All --long flags + positional names a script's argparse declares."""
    src = (ROOT / script).read_text()
    flags = set(re.findall(r'"(--[a-z0-9-]+)"', src))
    flags |= {f"--{n}" for n in
              re.findall(r'add_argument\("([a-z][a-z0-9_]*)"', src)}
    return flags


# Config keys that are declarative plan fields, not CLI flags of the
# named recipe (release_quant's Law-2 inputs are validated by
# scripts/quant_laws.py, not passed to calibrate_nvfp4_moe.py verbatim).
DECLARATIVE_KEYS = {"recipe", "format", "block_size", "scale_dtype"}


def test_config_exists_and_schema():
    cfg = yaml.safe_load(CONFIG.read_text())
    assert cfg["schema"] == "selfforge-gen7-moe-v2-preference/1"
    assert cfg["flagship_repo"] == "joshuaswarren/SelfForge-35B"


def test_config_recipes_exist():
    cfg = yaml.safe_load(CONFIG.read_text())
    for stage in ("corpus", "preference_train", "eval_gate",
                  "release_quant"):
        recipe = cfg[stage]["recipe"]
        assert (ROOT / recipe).is_file(), recipe


def _config_args(stage_cfg: dict) -> set:
    """Config keys that map to CLI flags (skip meta/declarative keys)."""
    return {k.replace("_", "-") for k in stage_cfg
            if k not in DECLARATIVE_KEYS}


def test_config_arg_names_match_script_flags():
    cfg = yaml.safe_load(CONFIG.read_text())
    for stage in ("corpus", "preference_train", "eval_gate",
                  "release_quant"):
        stage_cfg = cfg[stage]
        flags = _flags(stage_cfg["recipe"])
        for key in _config_args(stage_cfg):
            assert f"--{key}" in flags, \
                f"{stage}.{key} -> --{key} not in {stage_cfg['recipe']}"


def test_config_corpus_wires_minhash_and_firewall():
    cfg = yaml.safe_load(CONFIG.read_text())
    corpus = cfg["corpus"]
    assert corpus["dedup"] == "near"          # #93 MinHash-LSH near-dedup
    assert corpus["jaccard"] == 0.85
    assert corpus["shingle"] == 5
    assert corpus["ngram"] == 13              # #93 eval firewall n-gram
    assert corpus["eval_corpus"]              # firewall source named


def test_config_preference_train_wires_dpo_and_shaping():
    cfg = yaml.safe_load(CONFIG.read_text())
    pt = cfg["preference_train"]
    assert pt["recipe"] == "scripts/preference_train.py"   # #94
    assert pt["objective"] in ("dpo", "simpo")
    assert pt["shape_weight"] > 0              # R1 shaping margin on
    assert pt["think_cap"] > 0
    assert cfg["simpo_variant"]["objective"] == "simpo"


def test_config_eval_gate_wires_two_stage_confirm():
    cfg = yaml.safe_load(CONFIG.read_text())
    eg = cfg["eval_gate"]
    assert eg["recipe"] == "scripts/eval_heldout.py"       # #92
    assert eg["confirm_heldout"]               # locked confirm split
    assert eg["baseline_results"]              # paired McNemar input
    assert eg["adjust"] in ("holm", "sidak")
    assert 0 < eg["alpha"] < 1
    assert eg["aa_trials"] >= 1                # noise floor measured


def test_config_release_quant_passes_law2_and_prefers_fp16():
    cfg = yaml.safe_load(CONFIG.read_text())
    rq = cfg["release_quant"]
    spec = ql.enforce_law2(rq["format"], rq["transform"],
                           block_size=rq["block_size"],
                           scale_dtype=rq["scale_dtype"])
    assert spec["format"] == "nvfp4"
    assert ql.default_scale_dtype(
        rq["affine_scale_dtype"],
        supported=tuple(rq["scale_dtype_supported"].split(","))) == "fp16"


def test_config_release_quant_would_refuse_hadamard():
    """The same plan with a rotation must fail Law 2 — the guard is real."""
    cfg = yaml.safe_load(CONFIG.read_text())
    rq = dict(cfg["release_quant"], transform="hadamard")
    with pytest.raises(ql.QuantLawError, match="Law 2"):
        ql.enforce_law2(rq["format"], rq["transform"],
                        block_size=rq["block_size"],
                        scale_dtype=rq["scale_dtype"])
