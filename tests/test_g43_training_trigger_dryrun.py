"""G43 scheduled-trigger dry-run artifact and Colab G4 notebook wiring."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import colab_g4_notebook as colab
import g43_training_trigger_dryrun as trigger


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


def test_trigger_dry_run_writes_receipt_and_log(tmp_path):
    assert trigger.main(["--artifact-dir", str(tmp_path)]) == 0
    receipt = json.loads((tmp_path / "g43-training-trigger-dryrun.json").read_text())
    log = (tmp_path / "g43-training-trigger-dryrun.log").read_text()

    assert receipt["schema"] == "selfforge-g43-training-trigger-dryrun/1"
    assert receipt["status"] == "pass"
    assert receipt["network"] is False
    assert receipt["gpu"] is False
    assert receipt["cloud_dispatch"] is False
    assert receipt["failures"] == []

    colab_row = receipt["invocations"]["colab_g4_notebook"]
    assert colab_row["backend"] == "colab-g4"
    assert colab_row["notebook_driver"] == "scripts/colab_g4_notebook.py"
    assert colab_row["invoked"] is True
    assert colab_row["returncode"] == 0
    assert "stage1_sft" in colab_row["output"]
    assert "stage2_rl" in colab_row["output"]

    fireworks_rows = {
        row["date"]: row for row in receipt["invocations"]["fireworks_api_client"]
    }
    assert fireworks_rows["2027-01-06"]["allowed"] is True
    request = fireworks_rows["2027-01-06"]["request"]
    assert request["kwargs"] == {
        "base_model": "accounts/fireworks/models/inkling-2-small",
        "rank": 16,
        "alpha": 32,
        "training_tier": "free",
    }
    assert request["budget"] == {
        "max_tokens": 16384, "tokens_per_step": 4096, "max_steps": 4,
        "step_timeout_seconds": 120, "sampling": False,
    }
    assert fireworks_rows["2027-01-06"]["invoked"] == {
        "create_lora_training_client": request["kwargs"],
        "training_calls": ["forward_backward", "optim_step"],
    }
    assert fireworks_rows["2027-01-07"]["allowed"] is False
    assert fireworks_rows["2027-01-07"]["blocked_before_network"] is True
    assert fireworks_rows["2027-01-08"]["allowed"] is False

    route_rows = {row["date"]: row for row in receipt["route_assertions"]}
    assert route_rows["2027-01-07"]["backends"] == ["colab-g4", "local"]
    assert route_rows["2027-01-08"]["backends"] == ["colab-g4", "local"]

    release_rows = {row["label"]: row for row in receipt["release_gate_assertions"]}
    assert release_rows["cutoff-no-fallback"]["returncode"] == 2
    assert release_rows["cutoff-zero-fallback"]["returncode"] == 0
    assert "paid fallback declared at $0" in release_rows["cutoff-zero-fallback"]["stdout"]

    assert "on or after 2027-01-07, Fireworks free requests are blocked" in log
    assert "exact-$0 fallback path is confirmed" in log
    assert receipt["log"]
