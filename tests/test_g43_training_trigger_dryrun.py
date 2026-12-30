"""G43 scheduled-trigger dry-run: the local trace harvest is the input of every Colab G4 invocation and of the
Fireworks request, the receipt names it, and a harvest that does not verify fails the run without a trigger.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import colab_g4_notebook as colab
import g43_training_trigger_dryrun as trigger
from selfforge import rsi

SAMPLE = trigger.HARVEST_SAMPLE
SAMPLE_SHA256 = hashlib.sha256(SAMPLE.read_bytes()).hexdigest()
# What the replay curator keeps of the committed sample: every 30B-Dense answer finished, three of the five
# 35B answers and two of the six 12B-Dense ones ran out of tokens and are dropped.
KEPT = {"30B-Dense": (6, 6), "35B": (5, 2), "12B-Dense": (6, 4)}
FREE_TEACHER = "accounts/fireworks/models/inkling-2-small"


def _notebook_args(tmp_path, **overrides):
    values = {
        "ttsp_gate": tmp_path / "gate.json",
        "corpus": tmp_path / "corpus",
        "work_root": tmp_path / "work",
        "model": "SelfForge-35B",
        "hf_repo": "",
        "disk_need_gb": 0.0,
        "skip_gpu_check": True,
        "allow_root_disk": True,
        "upload": False,
        "gguf": False,
        "paid_fallback_usd": "0",
        "dry_run": True,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _receipt(artifact_dir):
    return json.loads((artifact_dir / "g43-training-trigger-dryrun.json").read_text())


def _sample_rows():
    return [json.loads(line) for line in SAMPLE.read_text().splitlines()]


def test_colab_g4_notebook_delegates_to_pipeline_dryrun(tmp_path):
    cmd = colab.build_command(_notebook_args(tmp_path))
    assert cmd[1].endswith("gen6_pipeline.py")
    assert "--dryrun" in cmd
    assert "--skip-gpu-check" in cmd
    assert "--no-upload" in cmd
    assert "--no-gguf" in cmd
    assert cmd[cmd.index("--paid-fallback-usd") + 1] == "0"
    # the dry run promotes nothing, so it carries none of the gate's evidence
    assert not any(a.startswith("--release-") or a == "--incumbent-score" for a in cmd)


def test_colab_g4_notebook_forwards_the_promotion_gate_evidence(tmp_path):
    """G43: the pipeline refuses to promote without the gate's evidence, so a
    real notebook run forwards every piece of it unchanged."""
    receipt = tmp_path / "eval.json"
    cmd = colab.build_command(_notebook_args(
        tmp_path, release_receipt=receipt, incumbent_score="81", release_model="35B", release_tag="gen8.3"))
    for flag, value in (("--release-receipt", str(receipt)), ("--incumbent-score", "81"),
                        ("--release-model", "35B"), ("--release-tag", "gen8.3")):
        assert cmd[cmd.index(flag) + 1] == value


def test_trigger_dry_run_trains_every_model_on_the_local_trace_harvest(tmp_path):
    assert trigger.main(["--artifact-dir", str(tmp_path)]) == 0
    receipt = _receipt(tmp_path)
    log = (tmp_path / "g43-training-trigger-dryrun.log").read_text()

    assert receipt["schema"] == "selfforge-g43-training-trigger-dryrun/2"
    assert receipt["status"] == "pass"
    assert receipt["network"] is False
    assert receipt["gpu"] is False
    assert receipt["cloud_dispatch"] is False
    assert receipt["failures"] == []
    assert receipt["log"] == log.splitlines()

    source = receipt["input_source"]
    assert source["kind"] == "local-trace-harvest"
    assert source["collector"] == "scripts/rsi_trace_harvest.py"
    assert source["ok"] is True and source["error"] is None
    assert source["files"] == [{"path": "data/rsi_trace_harvest_sample/traces.jsonl", "sha256": SAMPLE_SHA256}]
    assert source["paths"] == ["data/rsi_trace_harvest_sample/traces.jsonl"]
    assert source["models"] == list(rsi.MODELS)
    assert source["next_rsi_iteration"] == 2
    assert source["without_kept_rows"] == []
    assert {model: (built["rows"], built["kept_rows"]) for model, built in source["corpus"].items()} == KEPT
    assert {model: built["proposer_model"] for model, built in source["corpus"].items()} == {
        "30B-Dense": "SelfForge-30B-Dense-gen7", "35B": "SelfForge-35B-Gen6", "12B-Dense": "SelfForge-12B-Dense-Gen8.2"}

    colab_rows = {row["model"]: row for row in receipt["invocations"]["colab_g4_notebook"]}
    assert list(colab_rows) == list(rsi.MODELS)  # one Colab G4 run per loop model, in loop order
    for model, row in colab_rows.items():
        built = source["corpus"][model]
        assert row["backend"] == "colab-g4"
        assert row["notebook_driver"] == "scripts/colab_g4_notebook.py"
        assert row["invoked"] is True and row["dry_run"] is True and row["returncode"] == 0
        assert row["argv"][row["argv"].index("--model") + 1] == built["proposer_model"]
        assert row["argv"][row["argv"].index("--corpus") + 1] == row["corpus"]["dir"]
        assert row["corpus"]["train_jsonl"] == built["train_jsonl"]
        assert row["corpus"]["rl_prompts_jsonl"] == built["rl_prompts_jsonl"]
        assert row["corpus"]["train_jsonl"]["rows"] == KEPT[model][1]
        assert f"--corpus {row['corpus']['dir']}" in row["output"]
        assert "corpus shards present" in row["output"]
        assert "stage1_sft" in row["output"] and "stage2_rl" in row["output"]
        assert "--paid-fallback-usd 0" in row["output"]
        assert row["input_source"] == {
            "kind": "local-trace-harvest", "files": source["files"], "model": model,
            "rows": KEPT[model][0], "kept_rows": KEPT[model][1], "next_rsi_iteration": 2,
        }

    fireworks_rows = {row["date"]: row for row in receipt["invocations"]["fireworks_api_client"]}
    allowed = fireworks_rows["2027-01-06"]
    assert allowed["allowed"] is True
    request = allowed["request"]
    assert request["api_client"] == "fireworks.training.sdk.FiretitanServiceClient"
    assert request["kwargs"] == {"base_model": FREE_TEACHER, "rank": 16, "alpha": 32, "training_tier": "free"}
    assert request["budget"] == {
        "max_tokens": 16384, "tokens_per_step": 4096, "max_steps": 4,
        "step_timeout_seconds": 120, "sampling": False,
    }
    assert allowed["invoked"] == {
        "create_lora_training_client": request["kwargs"],
        "training_calls": ["forward_backward", "optim_step"],
    }
    dataset = allowed["request"]["dataset"]
    assert dataset["kind"] == "local-trace-harvest" and dataset["ok"] is True
    assert dataset["files"] == source["files"] and dataset["next_rsi_iteration"] == 2
    assert set(dataset["models"]) == set(rsi.MODELS)
    for model, named in dataset["models"].items():
        assert named == {"rows": KEPT[model][0], "kept_rows": KEPT[model][1],
                         "train_jsonl": source["corpus"][model]["train_jsonl"]["sha256"]}
    assert fireworks_rows["2027-01-07"]["allowed"] is False
    assert fireworks_rows["2027-01-07"]["blocked_before_network"] is True
    assert "request" not in fireworks_rows["2027-01-07"]  # blocked before any dataset is named
    assert fireworks_rows["2027-01-08"]["allowed"] is False

    route_rows = {row["date"]: row for row in receipt["route_assertions"]}
    assert route_rows["2027-01-06"]["backends"] == ["fireworks-free", "colab-g4", "local"]
    assert route_rows["2027-01-07"]["backends"] == ["colab-g4", "local"]
    assert route_rows["2027-01-08"]["backends"] == ["colab-g4", "local"]

    release_rows = {row["label"]: row for row in receipt["release_gate_assertions"]}
    assert release_rows["pre-cutoff-no-fallback"]["returncode"] == 0
    assert release_rows["cutoff-no-fallback"]["returncode"] == 2
    assert release_rows["cutoff-zero-fallback"]["returncode"] == 0
    assert release_rows["cutoff-nonzero-fallback"]["returncode"] == 2
    assert "paid fallback declared at $0" in release_rows["cutoff-zero-fallback"]["stdout"]

    assert "harvest file data/rsi_trace_harvest_sample/traces.jsonl sha256 " + SAMPLE_SHA256 in log
    assert "35B: the harvest keeps 2 of 5 rows from SelfForge-35B-Gen6 as training input" in log
    assert "next RSI iteration 2 takes the local trace harvest as input for 30B-Dense, 35B, 12B-Dense" in log
    for model in rsi.MODELS:
        assert f"Colab G4 trigger for {model} handed the notebook driver the corpus built from the local trace harvest" in log
    assert "Fireworks free-training request on 2027-01-06 names the local trace harvest as the dataset of every loop model" in log
    assert "on or after 2027-01-07, Fireworks free requests are blocked" in log
    assert "exact-$0 fallback path is confirmed" in log


def test_the_receipt_names_the_harvest_files_it_was_given(tmp_path):
    other = tmp_path / "harvest" / "traces.jsonl"
    other.parent.mkdir()
    other.write_bytes(SAMPLE.read_bytes())
    assert trigger.main(["--artifact-dir", str(tmp_path / "out"), "--harvest", str(other)]) == 0
    receipt = _receipt(tmp_path / "out")
    assert receipt["status"] == "pass"
    assert receipt["input_source"]["paths"] == [str(other)]
    assert receipt["input_source"]["files"] == [{"path": str(other), "sha256": SAMPLE_SHA256}]
    assert [row["input_source"]["files"] for row in receipt["invocations"]["colab_g4_notebook"]] == [
        receipt["input_source"]["files"]] * len(rsi.MODELS)


def test_a_harvest_without_every_model_fails_the_run_and_no_trigger_runs(tmp_path):
    one = tmp_path / "one.jsonl"
    one.write_text("".join(json.dumps(row) + "\n" for row in _sample_rows() if row["meta"]["model_slug"] == "35B"))
    assert trigger.main(["--artifact-dir", str(tmp_path / "out"), "--harvest", str(one)]) == 1
    receipt = _receipt(tmp_path / "out")
    source = receipt["input_source"]
    assert receipt["status"] == "fail"
    assert source["ok"] is False and source["error"] is None
    assert source["files"] == [{"path": str(one), "sha256": hashlib.sha256(one.read_bytes()).hexdigest()}]
    assert source["corpus"] == {} and source["next_rsi_iteration"] is None
    assert receipt["invocations"]["colab_g4_notebook"] == [
        {"backend": "colab-g4", "invoked": False, "reason": trigger.NOT_INVOKED, "input_source": source}]
    failures = "\n".join(receipt["failures"])
    assert "models without a row ['30B-Dense', '12B-Dense']" in failures
    assert trigger.NOT_INVOKED in failures
    # The promo gate does not depend on the harvest: the cutoff still holds, and no request claims the dataset.
    fireworks_rows = {row["date"]: row for row in receipt["invocations"]["fireworks_api_client"]}
    assert fireworks_rows["2027-01-07"]["allowed"] is False
    assert fireworks_rows["2027-01-06"]["request"]["dataset"]["ok"] is False
    assert fireworks_rows["2027-01-06"]["request"]["dataset"]["models"] == {}
    assert "names the local trace harvest as the dataset of every loop model" in failures


def test_a_damaged_harvest_file_is_reported_and_not_trained_on(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(_sample_rows()[0]) + '\n{"prompt": "p"\n')
    assert trigger.main(["--artifact-dir", str(tmp_path / "out"), "--harvest", str(bad)]) == 1
    receipt = _receipt(tmp_path / "out")
    assert receipt["status"] == "fail"
    assert receipt["input_source"]["error"].startswith(f"{bad}:2: not JSON")
    assert receipt["input_source"]["files"] == []
    assert receipt["invocations"]["colab_g4_notebook"][0]["invoked"] is False
    assert trigger.main(["--artifact-dir", str(tmp_path / "out"), "--harvest", str(tmp_path / "gone.jsonl")]) == 1
    assert "No such file" in _receipt(tmp_path / "out")["input_source"]["error"]


def test_a_model_whose_answers_all_ran_out_of_tokens_keeps_nothing(tmp_path):
    rows = _sample_rows()
    for row in rows:
        if row["meta"]["model_slug"] == "35B":
            row["meta"]["finish_reason"] = "length"
    cut = tmp_path / "cut.jsonl"
    cut.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert trigger.main(["--artifact-dir", str(tmp_path / "out"), "--harvest", str(cut)]) == 1
    receipt = _receipt(tmp_path / "out")
    source = receipt["input_source"]
    assert source["ok"] is False and source["without_kept_rows"] == ["35B"]
    assert source["corpus"]["35B"]["dropped"] == {"stopped by length": 5}
    assert source["corpus"]["35B"]["kept_rows"] == 0
    assert source["corpus"]["30B-Dense"]["kept_rows"] == 6 and source["corpus"]["12B-Dense"]["kept_rows"] == 4
    assert receipt["invocations"]["colab_g4_notebook"][0]["invoked"] is False
    assert "35B: the harvest keeps 0 of 5 rows" in "\n".join(receipt["failures"])
