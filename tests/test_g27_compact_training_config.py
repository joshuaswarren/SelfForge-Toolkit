"""Tests for the G27 compact 12B-30B domain-specialization config and its 16 GB zero-data-leak gate.

The config is YAML (``configs/g27-compact-12b-30b-domain-specialization.yaml``), validated
against a JSON Schema and then recomputed from the checkout by
``scripts/g27_compact_training_config.py``: corpus pin, zero-leak audit, deterministic
training peak, and hard non-swapping KV/RSS guards bound to ``selfforge/memory_guard.py``.
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import jsonschema
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import g27_12b_quant_profile_16gb as quant_profile  # noqa: E402
import g27_compact_training_config as mod  # noqa: E402
import gen8_dataset_hygiene as hygiene  # noqa: E402
import heldout_math as hmath  # noqa: E402
from selfforge import memory_guard  # noqa: E402
from selfforge.memory_guard import (  # noqa: E402
    GIB,
    KV_BLOCK_TOKENS,
    MIN_CONTEXT_TOKENS,
    PROFILE_16GB,
    page_align_down,
    rss_budget_bytes,
)

CONFIG_PATH = ROOT / "configs" / "g27-compact-12b-30b-domain-specialization.yaml"
SCHEMA_PATH = ROOT / "specs" / "g27_compact_12b_30b_domain_specialization.schema.json"
SCRIPT = ROOT / "scripts" / "g27_compact_training_config.py"
QUANT_RECEIPT_PATH = ROOT / "data" / "receipts" / "g27_12b_quant_profile_16gb.json"
FORGE_30B_RECEIPT_PATH = ROOT / "data" / "receipts" / "gen83_30b_dense_forge_receipt.json"
LIGHT_PROFILE_PATH = ROOT / "configs" / "g27-lightweight-profile.json"
CORPUS_PATH = ROOT / "data" / "gen83_12b_dense_corpus.jsonl"
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "g27-memory-guard.yml"
CI_PATH = ROOT / ".github" / "workflows" / "ci.yml"
ALL_CHECKS = ("schema", "band_model_dataset", "contamination_audit", "training_knobs", "memory_budget", "hard_guards")


def _load_config() -> dict:
    return mod.load_config_document(CONFIG_PATH)


def _validate(config: dict) -> dict:
    return mod.validate_config(config, schema=mod.load_schema(SCHEMA_PATH))


def _set(config: dict, dotted: str, value) -> dict:
    node = config
    *head, last = dotted.split(".")
    for key in head:
        node = node[key]
    node[last] = value
    return config


def _write_yaml(path: Path, config: dict) -> Path:
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def _check(report: dict, name: str) -> dict:
    (found,) = [c for c in report["checks"] if c["check"] == name]
    return found


# ---- the committed config ---------------------------------------------------------------


def test_committed_yaml_passes_every_gate_and_fits_16gb():
    report = mod.validate_config_file(CONFIG_PATH)
    assert report["schema"] == mod.REPORT_SCHEMA
    assert report["goal"] == "G27"
    assert report["verdict"] == "PASS"
    assert report["status"] == "pass"
    assert report["errors"] == []
    assert tuple(c["check"] for c in report["checks"]) == ALL_CHECKS
    assert all(c["pass"] for c in report["checks"])

    mem = report["memory"]
    assert mem["swap_bytes"] == 0
    assert mem["fits_all_profiles"] is True
    for profile_name in ("16gb-unified", "16gb-vram"):
        profile = mem["profiles"][profile_name]
        assert profile["fits"] is True, f"must fit {profile_name}"
        assert profile["headroom_bytes"] == profile["budget_bytes"] - profile["peak_bytes"] > 0

    ceiling = report["guards"]["rss_ceiling_bytes"]
    assert mem["peak_bytes"] <= ceiling
    assert ceiling == rss_budget_bytes(PROFILE_16GB) == 10 * GIB
    assert report["upper_band_reference"]["fits_16gb"] is False


def test_yaml_documents_the_ds_flash_class_16gb_target_and_names_the_tier():
    text = CONFIG_PATH.read_text(encoding="utf-8")
    for heading in ("DS-Flash-class 16 GB target", "Hard non-swapping KV/RSS guards", "Zero-data-leak tier"):
        assert heading in text, f"the YAML must document: {heading}"
    assert "MemorySwapMax=0" in text and "DS-Flash" in text

    cfg = _load_config()
    assert cfg["tier"] == {"name": "16gb-zero-data-leak", "model_class": "ds-flash", "ram_gib": 16}
    target = cfg["ds_flash_target"]
    assert target["speculator"] == "dflash2"
    assert target["speculator_profile_id"] == "dflash2-fp8-block"
    assert target["context_tokens"] % KV_BLOCK_TOKENS == 0
    assert target["fits_16gb"] is True
    assert cfg["guards"]["policy"] == "fail-closed"
    assert cfg["guards"]["scope"]["memory_swap_max_bytes"] == 0
    assert cfg["guards"]["scope"]["verify_before_exec"] is True
    # YAML scalars that must not have been coerced: lr is a float, not a string.
    assert isinstance(cfg["training"]["lr"], float) and cfg["training"]["lr"] == 1.5e-5
    assert all(isinstance(note, str) for note in cfg["notes"])


# ---- gate 1: schema ---------------------------------------------------------------------


def test_schema_is_a_valid_draft_2020_12_and_pins_the_hard_invariants():
    schema = mod.load_schema(SCHEMA_PATH)  # check_schema runs inside
    jsonschema.validate(mod.load_config_document(CONFIG_PATH), schema, jsonschema.Draft202012Validator)
    props = schema["properties"]
    assert props["tier"]["properties"]["name"] == {"const": "16gb-zero-data-leak"}
    assert props["tier"]["properties"]["model_class"] == {"const": "ds-flash"}
    assert props["parameter_band_billions"]["properties"] == {"min": {"const": 12}, "max": {"const": 30}}
    assert props["memory_budget"]["properties"]["swap_bytes"] == {"const": 0}
    assert props["guards"]["properties"]["swap_max_bytes"] == {"const": 0}
    assert props["guards"]["properties"]["scope"]["properties"]["memory_swap_max_bytes"] == {"const": 0}
    assert props["guards"]["properties"]["scope"]["properties"]["verify_before_exec"] == {"const": True}
    assert props["upper_band_reference"]["properties"]["expected_fits_16gb"] == {"const": False}
    dataset = props["domain_specialization"]["properties"]["dataset"]["properties"]
    assert dataset["heldout_suites_used"] == {"type": "array", "maxItems": 0}
    audit = props["domain_specialization"]["properties"]["contamination_audit"]["properties"]
    assert audit["overlap_rows"] == {"const": 0}
    assert schema["additionalProperties"] is False
    assert all(
        node.get("additionalProperties") is False
        for node in props.values()
        if node.get("type") == "object" and "additionalProperties" in node
    )


def test_negative_control_unknown_key_and_tier_drift_are_schema_violations():
    cfg = _load_config()
    cfg["swap_bytes"] = 0  # a key that looks harmless, at the wrong place
    report = _validate(cfg)
    assert report["verdict"] == "FAIL"
    assert _check(report, "schema")["pass"] is False
    assert "Additional properties are not allowed ('swap_bytes' was unexpected)" in report["errors"][0]

    cfg = _load_config()
    _set(cfg, "tier.ram_gib", 32)
    report = _validate(cfg)
    assert report["verdict"] == "FAIL"
    assert any("tier/ram_gib" in err for err in report["errors"])


def test_loader_refuses_duplicate_keys_merge_duplicates_and_non_finite_json(tmp_path):
    doubled = tmp_path / "doubled.yaml"
    doubled.write_text(
        "guards:\n  rss_ceiling_bytes: 12884901888\n  rss_ceiling_bytes: 10737418240\n", encoding="utf-8"
    )
    with pytest.raises(mod.DuplicateKeyError, match="duplicate key 'rss_ceiling_bytes'"):
        mod.load_config_document(doubled)

    merged = tmp_path / "merged.yaml"
    merged.write_text(
        "base: &a\n  swap_bytes: 4096\nmemory_budget:\n  <<: *a\n  swap_bytes: 0\n", encoding="utf-8"
    )
    with pytest.raises(mod.DuplicateKeyError, match="duplicate key 'swap_bytes'"):
        mod.load_config_document(merged)

    nan = tmp_path / "nan.json"
    nan.write_text('{"training": {"lr": NaN}}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        mod.load_config_document(nan)

    root = tmp_path / "list.yaml"
    root.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="root must be a mapping"):
        mod.load_config_document(root)


def test_json_document_is_accepted_by_the_validator(tmp_path):
    """The loader is format-agnostic; the committed artifact is YAML for its comments."""
    path = tmp_path / "config.json"
    path.write_text(json.dumps(_load_config()), encoding="utf-8")
    assert mod.validate_config_file(path)["verdict"] == "PASS"
    with pytest.raises(ValueError, match="unsupported config format"):
        mod.load_config_document(_write_yaml(tmp_path / "config.txt", _load_config()))


# ---- gate 2: band, model, dataset -------------------------------------------------------


def test_config_is_bound_to_committed_g27_artifacts_and_corpus():
    cfg = _load_config()
    quant_receipt = json.loads(QUANT_RECEIPT_PATH.read_text(encoding="utf-8"))
    forge_30b = json.loads(FORGE_30B_RECEIPT_PATH.read_text(encoding="utf-8"))

    assert cfg["memory_budget"]["memory_guard_profile"] == PROFILE_16GB.name == cfg["guards"]["profile"]
    assert cfg["memory_budget"]["hard_budget_bytes"] == PROFILE_16GB.total_ram_bytes
    assert cfg["memory_budget"]["profiles"]["16gb-unified"]["budget_bytes"] == (
        quant_receipt["profiles"]["16gb-unified"]["machine"]["budget_bytes"]
    )

    base = cfg["base_model"]
    src_base = quant_receipt["source_receipt"]["base_model"]
    assert (base["repo"], base["revision"], base["config_sha256"]) == (
        src_base["repo"], src_base["revision"], src_base["config_sha256"]
    )
    assert base["architecture"]["quant_4bit_weight_bytes"] == (
        quant_receipt["quant_artifacts"][cfg["ds_flash_target"]["serving_quant"]]["weights_bytes"]
    )

    ds = cfg["domain_specialization"]["dataset"]
    assert ds["sha256"] == mod.sha256_file(CORPUS_PATH)
    assert ds["heldout_suites_used"] == []
    assert cfg["upper_band_reference"]["measured_l4_peak_gib"] == forge_30b["training"]["peak_vram_gib"]


def test_negative_controls_weight_floor_corpus_pin_and_band():
    cfg = _load_config()
    _set(cfg, "base_model.architecture.quant_4bit_weight_bytes", 1024)
    report = _validate(cfg)
    assert report["verdict"] == "FAIL"
    assert _check(report, "band_model_dataset")["pass"] is False
    assert any("quant_4bit_weight_bytes" in err for err in report["errors"])

    cfg = _load_config()
    _set(cfg, "domain_specialization.dataset.sha256", "0" * 64)
    report = _validate(cfg)
    assert report["verdict"] == "FAIL"
    assert any("sha256 mismatch" in err for err in report["errors"])
    # A pin that did not verify means the audit has nothing trustworthy to screen.
    assert _check(report, "contamination_audit")["pass"] is False
    assert any("not recomputed" in err for err in report["errors"])

    cfg = _load_config()
    _set(cfg, "base_model.params_billions", 7)
    report = _validate(cfg)
    assert report["verdict"] == "FAIL"
    assert any("parameter_band_billions" in err for err in report["errors"])


# ---- gate 3: zero-data-leak audit -------------------------------------------------------


def test_zero_data_leak_is_recomputed_not_asserted():
    report = mod.validate_config_file(CONFIG_PATH)
    audit = report["contamination_audit"]
    assert _check(report, "contamination_audit")["pass"] is True
    assert audit["window_ngram"] == hygiene.DEFAULT_NGRAM
    assert set(audit["oracle_sets"]) == set(hygiene.heldout_benches())
    assert audit["screened_rows"] == 729
    assert audit["overlap_rows"] == 0
    assert audit["split_counts"] == {"train": 649, "val": 80}
    assert audit["train_val_id_overlap"] == audit["train_val_payload_overlap"] == 0
    assert audit["duplicate_ids"] == audit["duplicate_payloads"] == 0
    # The bare split word in two LXE technique names is reported, not refused.
    assert audit["split_marker_only_rows"] == 2
    assert {m["split"] for m in audit["split_marker_only"]} == {"heldout"}
    assert all(m["bench"] == "heldout-math" for m in audit["split_marker_only"])
    # Both planted controls must trip the very gate that reports the zero.
    assert [c["control"] for c in audit["controls"]] == [
        "restated held-out math statement", "reused oracle task id",
    ]
    assert all(c["tripped"] for c in audit["controls"])


def _tmp_repo(tmp_path: Path) -> Path:
    """A repo root holding the three committed inputs the validator reads by path."""
    for rel in (
        Path("data/gen83_12b_dense_corpus.jsonl"),
        Path("data/receipts/g27_12b_quant_profile_16gb.json"),
        Path("configs/g27-lightweight-profile.json"),
    ):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, tmp_path / rel)
    return tmp_path


def test_negative_control_a_leaking_corpus_is_refused_even_with_a_matching_pin(tmp_path):
    repo = _tmp_repo(tmp_path)
    corpus = repo / "data" / "gen83_12b_dense_corpus.jsonl"
    statement = next(t for t in hmath.load_heldout_math() if len(t.statement.split()) >= hygiene.DEFAULT_NGRAM)
    leak = {"id": "leak/control", "split": "train",
            "messages": [{"role": "user", "content": statement.statement},
                         {"role": "assistant", "content": statement.expected}]}
    with corpus.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(leak) + "\n")

    cfg = _load_config()
    ds = cfg["domain_specialization"]["dataset"]
    ds["sha256"] = mod.sha256_file(corpus)  # the pin is made honest for the tampered file
    ds["rows"], ds["train_rows"] = 730, 650
    report = mod.validate_config(cfg, repo_root=repo, schema=mod.load_schema(SCHEMA_PATH))
    assert _check(report, "band_model_dataset")["pass"] is True, report["errors"]
    assert report["verdict"] == "FAIL"
    assert _check(report, "contamination_audit")["pass"] is False
    assert report["contamination_audit"]["overlap_rows"] == 1
    assert any("overlap a held-out oracle set" in err and "heldout-math" in err for err in report["errors"])


def test_negative_control_heldout_suite_named_or_audit_weakened_is_refused():
    cfg = _load_config()
    _set(cfg, "domain_specialization.dataset.heldout_suites_used", ["heldout-math"])
    report = _validate(cfg)
    assert report["verdict"] == "FAIL"
    assert any("heldout_suites_used" in err for err in report["errors"])
    assert any("must be an empty list" in err for err in report["errors"])

    cfg = _load_config()
    _set(cfg, "domain_specialization.contamination_audit.oracle_sets", ["optbench-v5h"])
    report = _validate(cfg)
    assert report["verdict"] == "FAIL"
    assert any("must be exactly the held-out oracle sets" in err for err in report["errors"])

    cfg = _load_config()
    _set(cfg, "domain_specialization.contamination_audit.window_ngram", 3)
    report = _validate(cfg)
    assert report["verdict"] == "FAIL"
    assert any("window_ngram must be 13" in err for err in report["errors"])


# ---- gate 5: memory and the upper band --------------------------------------------------


def test_upper_band_30b_reference_exceeds_16gb_and_matches_measured_window():
    report = mod.validate_config_file(CONFIG_PATH)
    upper = report["upper_band_reference"]
    assert upper["family"] == "30B-Dense"
    assert upper["fits_16gb"] is False
    peak_gib = upper["peak_bytes"] / GIB
    # Empirical calibration against the committed Gen-8.3 L4 run (21.05 GiB).
    assert 19.0 <= peak_gib <= 23.0, f"unexpected 30B estimate: {peak_gib:.2f} GiB"
    assert upper["peak_bytes"] > 16 * GIB


def test_negative_control_selecting_30b_for_16gb_is_refused():
    cfg = _load_config()
    upper = cfg["upper_band_reference"]
    cfg["selected_family"] = upper["family"]
    cfg["base_model"].update({
        "repo": upper["repo"], "revision": upper["revision"],
        "model_type": upper["model_type"], "params_billions": upper["params_billions"],
        "architecture": copy.deepcopy(upper["architecture"]),
    })
    report = _validate(cfg)
    assert report["verdict"] == "FAIL"
    assert report["memory"]["fits_all_profiles"] is False
    assert any("exceeds" in err for err in report["errors"])
    assert any("hard RSS ceiling" in err for err in report["errors"])


@pytest.mark.parametrize(
    ("dotted", "value", "needle"),
    [
        ("training.quant", "bf16", "exceeds"),
        ("training.gradient_checkpointing", False, "16gb-unified"),
        ("training.batch", 4, "exceeds"),
        ("training.seq_len", 8192, "exceeds"),
        ("training.overfit_guard.token_acc_cap", 0.99, "token_acc_cap"),
        ("training.lora_r", True, "lora_r"),
        ("training.lr", float("nan"), "lr"),
        ("training.target_projections", ["gate_proj"], "cannot include MLP"),
        ("memory_budget.swap_bytes", 4096, "swap_bytes"),
        ("memory_budget.safety_margin_pct", 5, "safety_margin_pct"),
    ],
)
def test_negative_controls_training_and_budget_knobs(dotted, value, needle):
    report = _validate(_set(_load_config(), dotted, value))
    assert report["verdict"] == "FAIL", dotted
    assert any(needle in err for err in report["errors"]), (dotted, report["errors"])


# ---- gate 6: hard non-swapping KV/RSS guards --------------------------------------------


def test_hard_rss_ceiling_is_the_guards_and_binds_before_the_pool_budgets():
    """The gap this gate closes: a peak that fits the 12 GiB pool budget but not
    the guard's 10 GiB host-RAM ceiling must be refused."""
    cfg = _load_config()
    _set(cfg, "memory_budget.workspace_bytes", 2 * GIB)
    report = _validate(cfg)
    peak = report["memory"]["peak_bytes"]
    assert rss_budget_bytes(PROFILE_16GB) < peak < report["memory"]["profiles"]["16gb-unified"]["budget_bytes"]
    assert report["memory"]["profiles"]["16gb-unified"]["fits"] is True
    assert _check(report, "memory_budget")["pass"] is True, report["errors"]
    assert _check(report, "hard_guards")["pass"] is False
    assert report["verdict"] == "FAIL"
    assert any("exceeds the guard's hard RSS ceiling" in err for err in report["errors"])


@pytest.mark.parametrize(
    ("dotted", "value", "needle"),
    [
        ("guards.rss_ceiling_bytes", 12884901888, "must equal rss_budget_bytes"),
        ("guards.desktop_reserve_bytes", 0, "desktop_reserve_bytes"),
        ("guards.kv_block_tokens", 512, "kv_block_tokens"),
        ("guards.min_context_tokens", 2048, "min_context_tokens"),
        ("guards.swap_max_bytes", 4096, "swap_max_bytes"),
        ("guards.policy", "best-effort", "fail-closed"),
        ("guards.scope.memory_swap_max_bytes", 4096, "memory_swap_max_bytes"),
        ("guards.scope.verify_before_exec", False, "verify_before_exec"),
        ("guards.profile", "64gb", "known G27 guard profile"),
        ("memory_budget.memory_guard_profile", "64gb", "must equal memory_budget.memory_guard_profile"),
    ],
)
def test_guard_constants_must_equal_what_the_guard_module_computes(dotted, value, needle):
    report = _validate(_set(_load_config(), dotted, value))
    assert report["verdict"] == "FAIL", dotted
    assert _check(report, "hard_guards")["pass"] is False
    assert any(needle in err for err in report["errors"]), (dotted, report["errors"])


def test_scope_proof_comes_from_the_guards_scope_argv_not_from_the_config(monkeypatch):
    report = mod.validate_config_file(CONFIG_PATH)
    guards = report["guards"]
    assert guards["training"]["scope"] == {
        "launcher": "systemd-run",
        "memory_max_bytes": page_align_down(report["memory"]["peak_bytes"]),
        "memory_swap_max_bytes": 0,
        "verify_before_exec": True,
    }
    serving = guards["serving"]
    assert serving["scope"]["memory_max_bytes"] == page_align_down(serving["rss_limit_bytes"])
    for worker in ("training", "serving"):
        assert guards[worker]["scope"]["memory_max_bytes"] <= guards["rss_ceiling_bytes"]

    # If the guard stopped emitting MemorySwapMax=0, the config's own claim must not save it.
    real = memory_guard.scope_argv

    def leaky(argv, rss_limit_bytes, **kw):
        out, skip = [], False
        for arg in real(argv, rss_limit_bytes, **kw):
            if skip:
                skip = False
                continue
            if arg == "MemorySwapMax=0" and out and out[-1] == "-p":
                out.pop()
                continue
            out.append(arg)
        return out

    monkeypatch.setattr(mod, "scope_argv", leaky)
    report = mod.validate_config_file(CONFIG_PATH)
    assert report["verdict"] == "FAIL"
    assert sum("MemorySwapMax=" in err and "must be 0" in err for err in report["errors"]) == 2


def test_a_scope_the_guard_cannot_parse_back_is_refused_not_crashed(monkeypatch):
    monkeypatch.setattr(mod, "parse_scope_flags", lambda argv: (_ for _ in ()).throw(ValueError("bad scope")))
    report = mod.validate_config_file(CONFIG_PATH)
    assert report["verdict"] == "FAIL"
    assert _check(report, "hard_guards")["pass"] is False
    assert sum("cannot parse back" in err for err in report["errors"]) == 2


def test_ds_flash_plan_is_admitted_at_full_context_with_committed_kv_bytes():
    report = mod.validate_config_file(CONFIG_PATH)
    serving = report["guards"]["serving"]
    assert serving["fits"] is True and serving["reason"] == ""
    assert serving["guard_context_tokens"] == serving["context_tokens"] == 16384
    assert serving["guard_context_tokens"] >= MIN_CONTEXT_TOKENS
    # The 12B-Dense hybrid KV decomposes exactly as the committed quant profile computes it.
    assert serving["model_kv_bytes"] == quant_profile.kv_bytes(16384) == 603979776
    receipt = json.loads(QUANT_RECEIPT_PATH.read_text(encoding="utf-8"))
    assert serving["model_kv_bytes"] == (
        receipt["profiles"]["16gb-unified"]["quants"]["mlx-4bit-g64"]["kv_bytes"]
    )
    # The drafter is read from the committed lightweight profile, not typed into the config.
    light = json.loads(LIGHT_PROFILE_PATH.read_text(encoding="utf-8"))
    (drafter,) = [m for m in light["models"] if m["id"] == "dflash2-fp8-block"]
    assert serving["speculator_weights_bytes"] == drafter["weights_bytes"] == 600000000
    assert serving["speculator_kv_bytes_per_token"] == 3 * 2 * 64 * 2 * 2
    assert serving["weights_bytes"] == report["memory"]["weights_bytes"]
    assert serving["required_bytes"] == (
        serving["weights_bytes"] + serving["extra_bytes"] + serving["workspace_bytes"] + serving["guard_kv_bytes"]
    )
    assert serving["required_bytes"] <= report["guards"]["rss_ceiling_bytes"]
    assert serving["rss_headroom_bytes"] > 0


@pytest.mark.parametrize(
    ("dotted", "value", "needle"),
    [
        ("ds_flash_target.context_tokens", 262144, "holds only"),
        ("ds_flash_target.context_tokens", 16385, "multiple of the guard's KV block"),
        ("ds_flash_target.context_tokens", 0, "positive integer"),
        ("ds_flash_target.serving_quant", "bf16-unquantized", "not a measured artifact"),
        ("ds_flash_target.speculator_profile_id", "nope", "is not in"),
        ("ds_flash_target.kv_dtype", "fp8", "ds_flash_target/kv_dtype"),
        ("ds_flash_target.fits_16gb", False, "ds_flash_target/fits_16gb"),
        ("ds_flash_target.speculator", "eagle", "ds_flash_target/speculator"),
    ],
)
def test_negative_controls_ds_flash_plan(dotted, value, needle):
    report = _validate(_set(_load_config(), dotted, value))
    assert report["verdict"] == "FAIL", dotted
    assert any(needle in err for err in report["errors"]), (dotted, report["errors"])


# ---- CLI and CI wiring ------------------------------------------------------------------


def test_cli_validate_exit_codes_and_receipt(tmp_path):
    receipt = tmp_path / "receipt.json"
    ok = subprocess.run(
        [sys.executable, str(SCRIPT), "validate", "--config", str(CONFIG_PATH), "--receipt", str(receipt)],
        capture_output=True, text=True, check=False,
    )
    assert ok.returncode == 0, ok.stderr
    parsed = json.loads(ok.stdout)
    assert parsed["verdict"] == "PASS" and parsed["status"] == "pass"
    assert json.loads(receipt.read_text(encoding="utf-8")) == parsed
    assert parsed["config_sha256"] == mod.sha256_file(CONFIG_PATH)
    assert parsed["config_path"].endswith("g27-compact-12b-30b-domain-specialization.yaml")

    bad_path = _write_yaml(tmp_path / "swaps.yaml", _set(_load_config(), "memory_budget.swap_bytes", 4096))
    fail = subprocess.run(
        [sys.executable, str(SCRIPT), "validate", "--config", str(bad_path)],
        capture_output=True, text=True, check=False,
    )
    assert fail.returncode == 1
    assert json.loads(fail.stdout)["verdict"] == "FAIL"
    assert "REFUSED" in fail.stderr and "swap_bytes" in fail.stderr

    doubled = tmp_path / "doubled.yaml"
    doubled.write_text("guards: {}\nguards: {}\n", encoding="utf-8")
    for path in (doubled, tmp_path / "missing.yaml"):
        err = subprocess.run(
            [sys.executable, str(SCRIPT), "validate", "--config", str(path)],
            capture_output=True, text=True, check=False,
        )
        assert err.returncode == 2
        assert err.stdout == "" and "ERROR" in err.stderr


def test_gate_runs_in_the_g27_memory_guard_workflow_on_every_pr_and_push():
    workflow = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    triggers = workflow.get(True, workflow.get("on"))  # PyYAML reads the `on:` key as True
    assert "pull_request" in triggers
    assert triggers["push"]["branches"] == ["main"]
    steps = workflow["jobs"]["g27-compact-config"]["steps"]
    assert workflow["jobs"]["g27-compact-config"]["name"] == "g27/compact-12b-30b-config"
    assert all("if" not in step for step in steps), "the gate must never be skipped"
    runs = "\n".join(step.get("run", "") for step in steps)
    assert "scripts/g27_compact_training_config.py validate" in runs
    assert "configs/g27-compact-12b-30b-domain-specialization.yaml" in runs
    assert "pip install pytest pyyaml jsonschema" in "\n".join(
        step.get("run", "") for step in steps
    )
    assert "tests/test_g27_compact_training_config.py" in runs
    assert "skipped == 0" in runs
    # Negative controls run in CI too, each refused for its named reason.
    for needle in ("nonzero swap", "held-out suite used", "peak over the RSS ceiling"):
        assert needle in runs

    # The gate is not also hosted in ci.yml, where a mid-list job insertion can
    # swallow a step into a job without the venv (#709/#710).
    ci = CI_PATH.read_text(encoding="utf-8")
    assert "g27_compact_training_config" not in ci
