"""G21: the 594B attention-only LoRA training config validates against its schema, and the
validator recomputes every claim from bytes: pins, cross-receipts, verified rows, the
split fingerprint and the zero-overlap audit. Each gate has a tamper control that must
refuse, so a pass is proven, not asserted.
"""
import copy
import json
import shutil
import sys
from pathlib import Path

import jsonschema
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import clean_trace_loader as loader  # noqa: E402
import gen8_dataset_hygiene as hygiene  # noqa: E402
import validate_g21_train_config as v  # noqa: E402

CONFIG = ROOT / "configs/inkling2-small-594b-attn-lora.yaml"
SCHEMA = ROOT / "specs/inkling2_small_594b_attn_lora_train_config.schema.json"
KINDS = ("kernel", "inference", "rsi", "remnic")
GATES = ["schema", "preset", "pins", "verified_rows", "split", "contamination_audit"]


@pytest.fixture(scope="module")
def schema():
    return json.loads(SCHEMA.read_text())


@pytest.fixture(scope="module")
def committed():
    return yaml.safe_load(CONFIG.read_text())


def refused_by_schema(config, schema):
    return not jsonschema.Draft202012Validator(schema).is_valid(config)


def changed(config, *path, value):
    """A deep copy of the config with one value replaced; a misspelt path must fail the test."""
    out = copy.deepcopy(config)
    target = out
    for key in path[:-1]:
        target = target[key]
    target[path[-1]]  # KeyError here means the test edits the wrong place
    target[path[-1]] = value
    return out


def added(config, *path, key, value):
    """A deep copy of the config with one extra key under ``path``: the typo a
    closed schema must refuse."""
    out = copy.deepcopy(config)
    target = out
    for part in path:
        target = target[part]
    assert key not in target
    target[key] = value
    return out


# ---- staged roots: every pinned file under tmp_path, so bytes can be tampered with --------


def staged(tmp_path, config):
    """Copy every pinned file and cross-receipt into a tmp root at its repo-relative path."""
    for source in config["dataset"]["sources"].values():
        for entry in [*source["files"], *source.get("cross_receipts", [])]:
            rel = Path(entry["path"])
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / rel, tmp_path / rel)
    return tmp_path


def validate(config, schema, root, gates=GATES):
    receipt = v.validate(config, schema, root, Path("staged") / CONFIG.name)
    assert [c["check"] for c in receipt["checks"]] == gates, receipt
    return receipt


# ---- the schema is a schema, and it demands all four sources --------------------------


def test_schema_is_valid_draft_2020_12_and_requires_exactly_the_four_trace_kinds(schema):
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["properties"]["dataset"]["properties"]["sources"]["required"] == list(KINDS)
    assert tuple(loader.KINDS) == KINDS, "the loader and the schema must name the same kinds"
    assert schema["properties"]["dataset"]["properties"]["sources"]["additionalProperties"] is False
    assert schema["properties"]["lora"]["properties"]["scope"]["const"] == "attention-only"
    assert schema["properties"]["dataset"]["properties"]["contamination_audit"]["properties"][
        "overlap_rows"]["const"] == 0


def test_the_manifest_order_is_pinned_to_the_loader_s(committed, schema):
    """A reordered manifest is schema-valid but reads wrong; the validator names the order."""
    config = copy.deepcopy(committed)
    sources = config["dataset"]["sources"]
    config["dataset"]["sources"] = {k: sources[k] for k in reversed(list(sources))}
    assert not v.schema_errors(config, schema)
    with pytest.raises(v.Refused, match="dataset.sources must be exactly"):
        v.check_schema(config, schema)


def test_every_target_module_the_schema_permits_is_a_text_attention_projection(schema):
    allowed = schema["properties"]["lora"]["properties"]["target_modules"]["items"]["enum"]
    for module in allowed:
        is_attention, layer = v.lora_scope.classify_lora_module(f"model.layers.3.self_attn.{module}")
        assert (is_attention, layer) == (True, 3), module


# ---- the committed config -------------------------------------------------------------


def test_committed_config_satisfies_the_schema(committed, schema):
    assert not v.schema_errors(committed, schema)


def test_committed_config_passes_every_gate_from_this_checkout(committed, schema):
    receipt = validate(committed, schema, ROOT)
    assert receipt["status"] == "pass", receipt
    assert all(c["pass"] for c in receipt["checks"])
    gates = receipt["gates"]
    assert gates["verified_rows"] == {"kernel": 56, "inference": 894, "rsi": 17, "remnic": 3}
    assert gates["split"]["rows"] == committed["dataset"]["split"]["total_rows"] == 970
    assert gates["split"]["sha256"] == committed["dataset"]["split"]["fingerprint_sha256"]
    assert gates["pins"]["rsi"]["cross_receipts"] == ["data/rsi_trace_harvest_sample/receipt.json",
                                                      "data/rsi_trace_harvest_sample/SHA256SUMS"]
    audit = gates["contamination_audit"]
    assert audit["overlap_rows"] == 0
    assert set(audit["oracle_sets"]) == {"optbench-v5h", "optbench-apple-heldout", "heldout-math"}
    assert all(control["tripped"] for control in audit["controls"])


def test_every_pinned_source_is_cross_pinned_by_a_committed_receipt(committed):
    # The Remnic export is its own cross-pin: manifest.json pins each record's
    # SHA-256 and size, bundle.json carries the records (the trace verifier pairs them).
    for kind in KINDS[:-1]:
        assert committed["dataset"]["sources"][kind]["cross_receipts"], kind
    assert [f["path"] for f in committed["dataset"]["sources"]["remnic"]["files"]] == [
        "data/swap-replay/memory/manifest.json", "data/swap-replay/memory/bundle.json"]


def test_lora_block_equals_the_merged_fireworks_preset(committed):
    preset = v.fireworks_594b.load_config()
    lora = committed["lora"]
    assert (lora["rank"], lora["alpha"]) == (preset.lora_rank, preset.lora_alpha)
    assert lora["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert committed["sampling"] is False and committed["training_tier"] == "free"


# ---- schema violations: the shape of a wrong config ------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_dropping_any_one_trace_source_is_refused(committed, schema, kind):
    config = copy.deepcopy(committed)
    del config["dataset"]["sources"][kind]
    assert refused_by_schema(config, schema)


@pytest.mark.parametrize("path, value", [
    (("lora", "scope"), "all"),
    (("lora", "scope"), "attention"),
    (("lora", "target_modules"), ["q_proj", "gate_proj"]),
    (("lora", "target_modules"), ["in_proj_qkv"]),
    (("lora", "target_modules"), []),
    (("lora", "target_modules"), ["q_proj", "q_proj"]),
    (("lora", "rank"), 0),
    (("lora", "dropout"), 1.5),
    (("dataset", "contamination_policy"), "screened"),
    (("dataset", "contamination_audit", "overlap_rows"), 1),
    (("dataset", "contamination_audit", "oracle_sets"), []),
    (("dataset", "contamination_audit", "method"), "selfforge-clean-trace-loader/2"),
    (("dataset", "sources", "rsi", "files", 0, "sha256"), "8F36A03EEE1ACE04EB062FCF65D0393EA6F93077054A6E4D6DB8C9349AD6E617"),
    (("dataset", "sources", "rsi", "files", 0, "sha256"), "8f36a03e"),
    (("dataset", "sources", "rsi", "files", 0, "path"), "../etc/passwd"),
    (("dataset", "sources", "rsi", "files", 0, "path"), "data/rsi_trace_harvest_sample/../x.jsonl"),
    (("dataset", "sources", "rsi", "files", 0, "path"), "/etc/passwd"),
    (("dataset", "sources", "rsi", "files", 0, "path"), "data/rsi_trace_harvest_sample/ traces.jsonl"),
    (("dataset", "sources", "rsi", "rows"), 0),
    (("dataset", "sources", "rsi", "files"), []),
    (("dataset", "sources", "rsi", "format"), ""),
    (("schema",), "selfforge-g21-attn-lora-train-config/2"),
    (("goal",), "G22"),
    (("base_model",), "accounts/fireworks/models/inkling-2-large"),
    (("sampling",), True),
    (("training_tier",), "paid"),
    (("budget", "max_tokens"), 0),
    (("dataset", "split", "window_ngram"), 0),
])
def test_wrong_shapes_are_refused_by_the_schema(committed, schema, path, value):
    assert refused_by_schema(changed(committed, *path, value=value), schema)


@pytest.mark.parametrize("path, key, value", [
    ((), "typo", 1),
    (("lora",), "typo", 1),
    (("budget",), "max_steps", 4),
    (("dataset",), "typo", 1),
    (("dataset", "split",), "typo", 1),
    (("dataset", "contamination_audit",), "overlap_windows", 0),
    (("dataset", "sources"), "typo", {"format": "x", "rows": 1, "files": []}),
    (("dataset", "sources", "kernel"), "sha256", "a" * 64),  # a pin outside files[] is a typo, not a pin
    (("dataset", "sources", "kernel", "files", 0), "bytes", 1),
    (("dataset", "sources", "kernel", "cross_receipts", 0), "pins", "data/x"),
])
def test_unknown_keys_are_refused_by_the_closed_schema(committed, schema, path, key, value):
    assert refused_by_schema(added(committed, *path, key=key, value=value), schema)


def test_schema_errors_name_the_offending_path(committed, schema):
    config = changed(committed, "lora", "scope", value="all")
    config = changed(config, "lora", "rank", value=0)
    errors = v.schema_errors(config, schema)
    assert [e.split(":")[0] for e in errors] == ["lora/rank", "lora/scope"]


# ---- the validator refuses what the schema cannot see ----------------------------------


def test_preset_drift_is_refused_even_when_the_schema_is_happy(committed, schema, tmp_path):
    receipt = validate(changed(committed, "lora", "rank", value=8), schema, staged(tmp_path, committed),
                       gates=["schema", "preset"])
    assert "lora.rank disagrees with configs/fireworks-594b-lora.toml" in receipt["refused"]


def test_a_float_rank_passes_the_schema_but_not_the_preset_gate(committed, schema):
    """JSON Schema counts 16.0 as an integer and Python as equal to 16; the
    Fireworks preset refuses a float rank, and so must the YAML."""
    config = changed(committed, "lora", "rank", value=16.0)
    assert not v.schema_errors(config, schema)
    with pytest.raises(v.Refused, match="lora.rank disagrees"):
        v.check_preset(config)
    with pytest.raises(v.Refused, match="lora.rank disagrees"):
        v.check_preset(changed(committed, "lora", "rank", value=True))  # bool is an int subclass


@pytest.mark.parametrize("path", [("budget", "max_tokens"), ("budget", "tokens_per_step"),
                                  ("budget", "step_timeout_seconds"), ("lora", "alpha"),
                                  ("base_model",), ("training_tier",), ("sampling",)])
def test_every_preset_field_is_compared(committed, path):
    with pytest.raises(v.Refused, match="disagrees with"):
        v.check_preset(changed(committed, *path, value="drift"))


def test_a_non_attention_module_is_refused_by_the_release_auditor(committed):
    config = changed(committed, "lora", "target_modules", value=["q_proj", "gate_proj"])
    with pytest.raises(v.Refused, match="gate_proj.*not a text-attention projection"):
        v.check_preset(config)


def test_pin_drift_is_refused(committed, schema, tmp_path):
    root = staged(tmp_path, committed)
    kernel = root / committed["dataset"]["sources"]["kernel"]["files"][0]["path"]
    rows = kernel.read_bytes().splitlines(keepends=True)
    rows[0] = rows[0].replace(b'"verified": true', b'"verified": false')
    kernel.write_bytes(b"".join(rows))
    receipt = validate(committed, schema, root, gates=["schema", "preset", "pins"])
    assert "kernel: data/receipts/gen7_r6_triton_verified_traces_all.jsonl hashes to" in receipt["refused"]


def test_a_missing_pinned_file_is_refused(committed, schema, tmp_path):
    root = staged(tmp_path, committed)
    (root / "data/swap-replay/memory/bundle.json").unlink()
    receipt = validate(committed, schema, root, gates=["schema", "preset", "pins"])
    assert "remnic: pinned file is missing" in receipt["refused"]


def test_a_cross_receipt_that_no_longer_names_the_hash_is_refused(committed, schema, tmp_path):
    root = staged(tmp_path, committed)
    receipt_path = root / "data/rsi_trace_harvest_sample/receipt.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["files"]["data/rsi_trace_harvest_sample/traces.jsonl"] = "0" * 64
    receipt_path.write_text(json.dumps(receipt))
    config = copy.deepcopy(committed)
    config["dataset"]["sources"]["rsi"]["cross_receipts"][0]["sha256"] = v.sha256_file(receipt_path)
    receipt = validate(config, schema, root, gates=["schema", "preset", "pins"])
    assert "cross-receipt data/rsi_trace_harvest_sample/receipt.json no longer names" in receipt["refused"]


def test_a_cross_receipt_whose_own_bytes_moved_is_refused(committed, schema, tmp_path):
    root = staged(tmp_path, committed)
    (root / "data/rsi_trace_harvest_sample/receipt.json").write_text("{}")
    receipt = validate(committed, schema, root, gates=["schema", "preset", "pins"])
    assert "cross-receipt data/rsi_trace_harvest_sample/receipt.json hashes to" in receipt["refused"]


def test_the_row_count_is_the_verifier_s_count(committed, schema, tmp_path):
    receipt = validate(changed(committed, "dataset", "sources", "kernel", "rows", value=55), schema,
                       staged(tmp_path, committed), gates=["schema", "preset", "pins", "verified_rows"])
    assert "kernel: the verifier counts 56 rows; the config pins 55" in receipt["refused"]


def test_a_mutated_remnic_record_is_refused_before_any_count(committed, schema, tmp_path):
    root = staged(tmp_path, committed)
    bundle = root / "data/swap-replay/memory/bundle.json"
    bundle.write_text(bundle.read_text().replace("eval-suite", "eval-suite-tampered"))
    config = copy.deepcopy(committed)
    config["dataset"]["sources"]["remnic"]["files"][1]["sha256"] = v.sha256_file(bundle)
    with pytest.raises(v.Refused):
        v.load_split(config, root)


def test_total_rows_and_fingerprint_are_recomputed(committed, schema, tmp_path):
    root = staged(tmp_path, committed)
    gates = ["schema", "preset", "pins", "verified_rows", "split"]
    receipt = validate(changed(committed, "dataset", "split", "total_rows", value=969), schema, root, gates)
    assert "total_rows is 969; the split has 970" in receipt["refused"]
    receipt = validate(changed(committed, "dataset", "split", "fingerprint_sha256", value="b" * 64), schema,
                       root, gates)
    assert "fingerprint_sha256 is " + "b" * 64 in receipt["refused"]


def test_a_window_ngram_other_than_the_hygiene_gate_s_is_refused(committed):
    split = {"kernel": [("k:1", {"prompt": "a " * 20, "response": "b"})]}
    for where in ("split", "contamination_audit"):
        config = changed(committed, "dataset", where, "window_ngram", value=12)
        with pytest.raises(v.Refused, match=f"dataset.{where}.window_ngram must be {hygiene.DEFAULT_NGRAM}"):
            if where == "split":
                v.check_split(config, split)
            else:
                v.check_zero_overlap(config, split)


def test_oracle_sets_must_be_the_hygiene_gate_s_heldout_sets(committed):
    split = {"kernel": [("k:1", {"prompt": "a " * 20, "response": "b"})]}
    config = changed(committed, "dataset", "contamination_audit", "oracle_sets", value=["optbench-v5"])
    with pytest.raises(v.Refused, match="are not the held-out oracle sets"):
        v.check_zero_overlap(config, split)


def leak_an_oracle_statement(root, committed):
    """Append a restated held-out statement to the staged inference pairs and
    re-pin the config, the builder constant and the fingerprint, so every gate
    but the audit is consistent. Returns the config and the new file hash."""
    statement = next(t for t in v.hmath.load_heldout_math() if len(t.statement.split()) >= 13)
    pairs = root / "data/lxe_inference_techniques_pairs.jsonl"
    leak = {"schema": "lxe-inference-technique-pair/1", "id": "methodology/planted-leak",
            "prompt": statement.statement, "response": statement.expected}
    pairs.write_bytes(pairs.read_bytes() + json.dumps(leak).encode() + b"\n")
    digest = v.sha256_file(pairs)
    builder = root / "scripts/build_lxe_pairs.py"
    old = committed["dataset"]["sources"]["inference"]["files"][0]["sha256"]
    builder.write_text(builder.read_text().replace(old, digest))
    config = copy.deepcopy(committed)
    source = config["dataset"]["sources"]["inference"]
    source["files"][0]["sha256"] = digest
    source["rows"] += 1
    config["dataset"]["split"]["total_rows"] += 1
    config["dataset"]["split"]["fingerprint_sha256"] = v.split_fingerprint(v.load_split(config, root))["sha256"]
    return config, digest


def test_a_re_pinned_source_whose_builder_still_names_the_old_bytes_is_refused(
        committed, schema, tmp_path):
    """Re-pinning a file is not enough: the builder's COMMITTED_SHA256 must move too."""
    root = staged(tmp_path, committed)
    config, _digest = leak_an_oracle_statement(root, committed)
    # Put the builder constant back: it names the shipped bytes, not the new ones.
    (root / "scripts/build_lxe_pairs.py").write_text(
        (ROOT / "scripts/build_lxe_pairs.py").read_text())
    receipt = validate(config, schema, root, gates=["schema", "preset", "pins"])
    assert "inference: cross-receipt scripts/build_lxe_pairs.py no longer names" in receipt["refused"]


def test_a_leaked_oracle_statement_is_refused_by_a_config_that_is_otherwise_consistent(
        committed, schema, tmp_path):
    """The strongest control: a schema-valid config whose pins, cross-receipts,
    row counts and fingerprint all recompute, but whose split carries a restated
    held-out statement. Only the audit can see it, and it must refuse."""
    root = staged(tmp_path, committed)
    config, _digest = leak_an_oracle_statement(root, committed)
    assert not v.schema_errors(config, schema)
    receipt = validate(config, schema, root)
    assert receipt["status"] == "fail"
    assert [c["check"] for c in receipt["checks"] if not c["pass"]] == ["contamination_audit"]
    assert "1 row(s) of the trace split overlap a held-out oracle set" in receipt["refused"]
    assert "inference data/lxe_inference_techniques_pairs.jsonl:895 -> heldout-math" in receipt["refused"]


def test_marker_only_rows_are_reported_not_refused(committed):
    benches = hygiene.heldout_benches()
    row = {"id": "x/heldout-calibration", "prompt": "Fit the scale on the heldout split, then "
           "compare the calibrated error.", "response": "A heldout split keeps the scale honest."}
    content, marker_only = v.classify_hits(row, benches)
    assert content == []
    assert [m["bench"] for m in marker_only] == ["heldout-math"]
    receipt = v.check_zero_overlap(committed, v.load_split(committed, ROOT))
    assert receipt["overlap_rows"] == 0
    # The committed split's marker-only rows are visible in the receipt, never dropped.
    assert receipt["split_marker_only_rows"] == len(receipt["split_marker_only"]) >= 1
    assert all(m["kind"] == "inference" for m in receipt["split_marker_only"])


def test_planted_controls_trip_the_oracle_gate():
    controls = v.planted_controls(hygiene.heldout_benches())
    assert {c["control"]: c["tripped"] for c in controls} == {
        "restated oracle statement": True, "reused oracle task id": True}
    by_name = {c["control"]: c["benches"] for c in controls}
    assert by_name["restated oracle statement"] == ["heldout-math"]
    assert by_name["reused oracle task id"] == ["heldout-math"]


def test_the_split_fingerprint_is_content_identity():
    a = {"kernel": [("k:1", {"prompt": "one two three four five six seven eight nine ten eleven twelve "
                                 "thirteen fourteen", "response": "x"})]}
    b = {"kernel": [("k:1", {"prompt": "one two three four five six seven eight nine ten eleven twelve "
                                 "thirteen fifteen", "response": "x"})]}
    fa, fb = v.split_fingerprint(a)["sha256"], v.split_fingerprint(b)["sha256"]
    assert fa != fb
    assert v.split_fingerprint({"kernel": a["kernel"] * 2})["sha256"] == fa  # a duplicate row adds nothing


# ---- the CLI ----------------------------------------------------------------------------


def test_cli_passes_on_the_committed_config_and_writes_the_receipt(tmp_path, capsys):
    receipt = tmp_path / "out" / "receipt.json"
    assert v.main(["--receipt", str(receipt)]) == 0
    written = json.loads(receipt.read_text())
    assert written["status"] == "pass" and written["schema"] == v.RECEIPT_SCHEMA
    assert json.loads(capsys.readouterr().out) == written


def test_cli_fails_with_a_receipt_when_a_pin_drifts(committed, tmp_path, capsys):
    root = staged(tmp_path / "root", committed)
    (root / "data/rsi_trace_harvest_sample/traces.jsonl").write_text("{}\n")
    receipt = tmp_path / "receipt.json"
    assert v.main(["--root", str(root), "--receipt", str(receipt)]) == 1
    assert json.loads(receipt.read_text())["status"] == "fail"
    assert "REFUSED: rsi: data/rsi_trace_harvest_sample/traces.jsonl hashes to" in capsys.readouterr().err


def test_cli_fails_cleanly_on_a_missing_config(tmp_path):
    assert v.main(["--config", str(tmp_path / "nope.yaml")]) == 1


def test_cli_fails_with_a_clear_line_when_the_receipt_cannot_be_written(tmp_path, capsys):
    """The CI step promises a receipt at --receipt; a directory in its place must
    fail the step with one line, not a traceback."""
    (tmp_path / "receipt.json").mkdir()
    assert v.main(["--receipt", str(tmp_path / "receipt.json")]) == 1
    assert "g21-train-config: cannot write the receipt" in capsys.readouterr().err


# ---- the CI wiring ------------------------------------------------------------------------


def test_ci_runs_the_validator_unconditionally_in_the_python_job():
    """Always runs: on a PR, Squeal may select no pytest file for a YAML-,
    schema- or trace-only edit, so the gate cannot live in pytest alone."""
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    steps = [s for s in ci["jobs"]["python"]["steps"] if "validate_g21_train_config.py" in str(s)]
    assert len(steps) == 1
    step = steps[0]
    assert "if" not in step, "the gate must never be skipped"
    assert "--config" not in step["run"], "the step validates the committed config by default"
    assert "jsonschema" in (ROOT / ".github/workflows/ci.yml").read_text(), "the venv must install it"
