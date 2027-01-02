"""Tests for the Gen-8.3 promotion pipeline (12B-Dense Forge job & artifact manifest, G54)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path

import pytest

from scripts import gen83_ci_gate as ci
from scripts import gen83_promotion_pipeline as pipeline
from tools import gen83_forge_dispatch as dispatch

ROOT = Path(__file__).resolve().parents[1]


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        capture_output=True,
        text=True,
        check=True,
    )


def _seed_manifest_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Copy the minimal Gen-8.3 configs, scripts, receipts, and manifest into a temp git repo."""
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")

    rel_paths = [
        "configs/gen83-promotion-ci.json",
        "configs/gen83-12b-dense-run.json",
        "configs/gen83-30b-dense-run.json",
        "configs/gen83-35b-a3b-run.json",
        "scripts/gen83_12b_dense_forge_train.py",
        "scripts/gen83_30b_dense_forge_train.py",
        "scripts/gen83_35b_a3b_forge_train.py",
        "data/receipts/gen83_12b_dense_forge_receipt.json",
        "data/receipts/gen83_30b_dense_forge_receipt.json",
        "data/receipts/gen83_35b_a3b_forge_receipt.json",
    ]
    for rel in rel_paths:
        dst = repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)

    manifest = pipeline.build_manifest(repo)
    (repo / pipeline.DEFAULT_MANIFEST).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    _git(repo, "tag", "base")
    return repo


# ---- 1. Scheduling the 12B-Dense Forge GPU training job ----

def test_train_command_schedules_12b_dense_forge_gpu_run(monkeypatch, capsys):
    calls: list[tuple[str, str, dict]] = []

    class FakeQueue:
        @staticmethod
        def add(provider, script, **kwargs):
            calls.append((provider, Path(script).relative_to(ROOT).as_posix(), kwargs))
            return {
                "id": "dh-" + "1" * 32,
                "state": "queued",
                "provider": provider,
                "gpu": kwargs.get("gpu"),
                "tier_policy": kwargs.get("tier_policy"),
            }

    monkeypatch.setattr(dispatch, "queue", FakeQueue)
    code = pipeline.main(["train", "--size", "12B-Dense"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["family"] == "12B-Dense"
    assert payload["generation"] == "8.3"
    assert payload["dry_run"] is False
    assert payload["provider"] == "colab"
    assert payload["gpu"] == "L4"
    assert payload["tier_policy"] == "free_only"
    assert payload["allow_paid"] is False
    assert payload["budget_usd"] == "0"
    assert payload["train_script"] == "scripts/gen83_12b_dense_forge_train.py"
    assert payload["job"]["id"] == "dh-" + "1" * 32
    assert payload["job"]["state"] == "queued"

    assert len(calls) == 1
    provider, script, kwargs = calls[0]
    assert provider == "colab"
    assert script == "scripts/gen83_12b_dense_forge_train.py"
    assert kwargs["gpu"] == "L4"
    assert kwargs["tier_policy"] == "free_only"
    assert kwargs["allow_paid"] is False
    assert kwargs["budget_usd"] == "0"
    assert kwargs["timeout"] == 7200
    assert kwargs["budget_units"] == "40"


@pytest.mark.parametrize("size", ["12B-Dense", "30B-Dense", "35B-A3B"])
def test_train_command_dry_run_validates_schedule_without_touching_queue(monkeypatch, capsys, size):
    touched = []
    monkeypatch.setattr(dispatch, "queue", lambda: touched.append(1))
    code = pipeline.main(["train", "--size", size, "--dry-run"])
    assert code == 0
    assert touched == []
    payload = json.loads(capsys.readouterr().out)
    assert payload["family"] == size
    assert payload["dry_run"] is True
    assert payload["tier_policy"] == "free_only"
    assert payload["allow_paid"] is False
    assert payload["budget_usd"] == "0"
    assert payload["job"] is None


def test_train_command_refuses_paid_policy_tampering_for_12b_dense(monkeypatch):
    cfg = json.loads((ROOT / "configs/gen83-12b-dense-run.json").read_text(encoding="utf-8"))
    cfg["forge_dispatch"]["allow_paid"] = True
    monkeypatch.setattr(dispatch, "config", lambda family="12B-Dense": cfg)
    touched = []
    monkeypatch.setattr(dispatch, "queue", lambda: touched.append(1))
    with pytest.raises(SystemExit, match="refused"):
        pipeline.schedule_training("12B-Dense", dry_run=False)
    assert touched == []


# ---- 2. Promotion artifact manifest build & verify ----

def test_committed_manifest_matches_deterministic_build_and_verifies(capsys):
    manifest_path = ROOT / pipeline.DEFAULT_MANIFEST
    assert manifest_path.is_file()
    expected = json.dumps(pipeline.build_manifest(ROOT), indent=2, sort_keys=True) + "\n"
    assert manifest_path.read_text(encoding="utf-8") == expected
    assert pipeline.main(["manifest", "verify", "--repo", str(ROOT)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert set(report["verified_families"]) == {"12B-Dense", "30B-Dense", "35B-A3B"}


def test_manifest_verify_fails_when_12b_checkpoint_is_missing(tmp_path, monkeypatch, capsys):
    repo = _seed_manifest_repo(tmp_path, monkeypatch)
    mpath = repo / pipeline.DEFAULT_MANIFEST
    doc = json.loads(mpath.read_text(encoding="utf-8"))
    doc["checkpoints"].pop("12B-Dense")
    mpath.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    code = pipeline.main(["manifest", "verify", "--repo", str(repo)])
    assert code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert any("12B-Dense" in err and "missing" in err for err in out["errors"])


def test_manifest_verify_cannot_be_weakened_by_dropping_12b_from_required_families(tmp_path, monkeypatch, capsys):
    repo = _seed_manifest_repo(tmp_path, monkeypatch)
    mpath = repo / pipeline.DEFAULT_MANIFEST
    doc = json.loads(mpath.read_text(encoding="utf-8"))
    doc["required_families"] = ["30B-Dense", "35B-A3B"]
    doc["checkpoints"].pop("12B-Dense")
    mpath.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    code = pipeline.main(["manifest", "verify", "--repo", str(repo)])
    assert code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert any("12B-Dense" in err for err in out["errors"])


@pytest.mark.parametrize("mutation", [
    "tamper_adapter_sha",
    "tamper_tar_sha",
    "failed_forge_job",
    "missing_receipt_file",
    "path_traversal",
    "noncanonical_receipt_path",
    "missing_base_model_provenance",
    "missing_training_keys",
    "config_digest_drift",
    "training_hyperparameter_drift",
    "bad_supersedes_training",
    "supersedes_training_without_config_sha",
    "loose_base_revision",
    "null_checkpoint",
])
def test_manifest_verify_rejects_broken_12b_checkpoint_evidence(tmp_path, monkeypatch, capsys, mutation):
    repo = _seed_manifest_repo(tmp_path, monkeypatch)
    mpath = repo / pipeline.DEFAULT_MANIFEST
    doc = json.loads(mpath.read_text(encoding="utf-8"))
    rpath = repo / "data/receipts/gen83_12b_dense_forge_receipt.json"
    cpath = repo / "configs/gen83-12b-dense-run.json"

    if mutation == "tamper_adapter_sha":
        doc["checkpoints"]["12B-Dense"]["adapter_model_safetensors_sha256"] = "0" * 64
    elif mutation == "tamper_tar_sha":
        doc["checkpoints"]["12B-Dense"]["checkpoint_tar_sha256"] = "f" * 64
    elif mutation == "failed_forge_job":
        receipt = json.loads(rpath.read_text(encoding="utf-8"))
        receipt["forge_job"]["state"] = "failed"
        rpath.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    elif mutation == "missing_receipt_file":
        rpath.unlink()
    elif mutation == "path_traversal":
        doc["checkpoints"]["12B-Dense"]["forge_receipt"] = "../outside.json"
    elif mutation == "noncanonical_receipt_path":
        alternate = repo / "data/receipts/copied-12b-forge-receipt.json"
        shutil.copy2(rpath, alternate)
        doc["checkpoints"]["12B-Dense"]["forge_receipt"] = alternate.relative_to(repo).as_posix()
    elif mutation == "missing_base_model_provenance":
        entry = doc["checkpoints"]["12B-Dense"]
        entry.pop("base_model_repo")
        entry.pop("base_model_revision")
        cfg = json.loads(cpath.read_text(encoding="utf-8"))
        cfg.pop("base_model")
        cpath.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        entry["run_config_sha256"] = sha256(cpath.read_bytes()).hexdigest()
        receipt = json.loads(rpath.read_text(encoding="utf-8"))
        receipt.pop("base_model")
        rpath.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    elif mutation == "missing_training_keys":
        cfg = json.loads(cpath.read_text(encoding="utf-8"))
        receipt = json.loads(rpath.read_text(encoding="utf-8"))
        for key in ("lr", "lora_r", "seed"):
            cfg["training"].pop(key)
            receipt["training"].pop(key)
        cpath.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        rpath.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        doc["checkpoints"]["12B-Dense"]["run_config_sha256"] = sha256(cpath.read_bytes()).hexdigest()
    elif mutation == "config_digest_drift":
        cfg = json.loads(cpath.read_text(encoding="utf-8"))
        cfg["notes"] = "post-manifest nontraining edit"
        cpath.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    elif mutation == "training_hyperparameter_drift":
        cfg = json.loads(cpath.read_text(encoding="utf-8"))
        cfg["training"]["lr"] = 0.00002
        cpath.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        # Even when the attacker refreshes the manifest's current-config digest,
        # the hyperparameters still must match the Forge receipt's training record.
        doc["checkpoints"]["12B-Dense"]["run_config_sha256"] = sha256(cpath.read_bytes()).hexdigest()
    elif mutation == "bad_supersedes_training":
        cfg = json.loads(cpath.read_text(encoding="utf-8"))
        cfg["supersedes_training"]["lora_r"] = 32
        cpath.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        doc["checkpoints"]["12B-Dense"]["run_config_sha256"] = sha256(cpath.read_bytes()).hexdigest()
    elif mutation == "supersedes_training_without_config_sha":
        cfg = json.loads(cpath.read_text(encoding="utf-8"))
        cfg.pop("supersedes_config_sha256", None)
        cpath.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        doc["checkpoints"]["12B-Dense"]["run_config_sha256"] = sha256(cpath.read_bytes()).hexdigest()
    elif mutation == "loose_base_revision":
        doc["checkpoints"]["12B-Dense"]["base_model_revision"] = "main"
    elif mutation == "null_checkpoint":
        doc["checkpoints"]["12B-Dense"] = None

    mpath.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    assert pipeline.main(["manifest", "verify", "--repo", str(repo)]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and any("12B-Dense" in err for err in out["errors"])


# ---- 3. CI gate integration (fails if 12B checkpoint is missing or manifest deleted) ----

def test_ci_gate_fails_when_12b_checkpoint_missing_from_manifest(tmp_path, monkeypatch, capsys):
    repo = _seed_manifest_repo(tmp_path, monkeypatch)
    mpath = repo / pipeline.DEFAULT_MANIFEST
    doc = json.loads(mpath.read_text(encoding="utf-8"))
    doc["checkpoints"].pop("12B-Dense")
    mpath.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "drop 12b")

    assert ci.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    err = capsys.readouterr().err
    assert "12B-Dense" in err and "missing" in err


def test_ci_gate_fails_when_manifest_is_deleted_in_pr(tmp_path, monkeypatch, capsys):
    repo = _seed_manifest_repo(tmp_path, monkeypatch)
    (repo / pipeline.DEFAULT_MANIFEST).unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "delete manifest")

    assert ci.main(["check", "--base", "base", "--repo", str(repo)]) == 1
    err = capsys.readouterr().err
    assert "manifest" in err.lower()


def test_ci_gate_passes_vacuously_when_manifest_is_intact_and_surface_untouched(tmp_path, monkeypatch, capsys):
    repo = _seed_manifest_repo(tmp_path, monkeypatch)
    (repo / "README.md").write_text("unrelated\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "unrelated")

    assert ci.main(["check", "--base", "base", "--repo", str(repo)]) == 0
    capsys.readouterr()


def test_negative_control_passes(capsys):
    assert pipeline.main(["negative-control"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert sum(line.startswith("ok ") for line in lines) >= 8
    assert not [line for line in lines if line.startswith("FAIL ")]


def test_workflow_wires_manifest_gate_and_12b_schedule():
    workflow = (ROOT / ".github/workflows/gen83-promotion-gate.yml").read_text(encoding="utf-8")
    assert "scripts/gen83_promotion_pipeline.py negative-control" in workflow
    assert "scripts/gen83_promotion_pipeline.py manifest build --out" in workflow
    assert "scripts/gen83_promotion_pipeline.py manifest verify" in workflow
    assert "scripts/gen83_promotion_pipeline.py train --size 12B-Dense --dry-run" in workflow
    assert "gen83-promotion-artifact-manifest" in workflow
