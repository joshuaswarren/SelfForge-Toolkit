#!/usr/bin/env python3
"""Gen-8.3 promotion pipeline: Forge GPU training dispatch and checkpoint manifest gate (G54).

Unified entrypoint for scheduling Gen-8.3 Forge GPU training runs (12B-Dense,
30B-Dense, 35B-A3B) and enforcing the promotion artifact manifest in CI.

Usage:
    python3 scripts/gen83_promotion_pipeline.py train --size 12B-Dense [--dry-run]
    python3 scripts/gen83_promotion_pipeline.py manifest build [--out data/gen83-promotion-manifest.json]
    python3 scripts/gen83_promotion_pipeline.py manifest verify [--manifest data/gen83-promotion-manifest.json]
    python3 scripts/gen83_promotion_pipeline.py promote --base origin/main
    python3 scripts/gen83_promotion_pipeline.py negative-control

Exit status: 0 on success; 1 when manifest verification or promotion fails; 2 on CLI/input error.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import gen83_compare_and_promote as promote  # noqa: E402
from tools import gen83_forge_dispatch as dispatch  # noqa: E402

SCHEMA = "gen83-promotion-artifact-manifest/1"
GENERATION = "8.3"
GOAL = "G54"
DEFAULT_MANIFEST = Path("data") / "gen83-promotion-manifest.json"
REQUIRED_FAMILIES: tuple[str, ...] = promote.FAMILIES
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
GIT_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
# Training hyperparameters present in every Forge receipt. A rebuilt manifest
# cannot silently drift these away from the artifact's recorded training run.
TRAINING_CONFIG_KEYS = (
    "seq_len",
    "epochs",
    "lr",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "batch",
    "grad_accum",
    "seed",
)

PIPELINE_FAMILIES: dict[str, dict[str, str]] = {
    "12B-Dense": {
        "run_config": "configs/gen83-12b-dense-run.json",
        "train_script": "scripts/gen83_12b_dense_forge_train.py",
        "forge_receipt": "data/receipts/gen83_12b_dense_forge_receipt.json",
    },
    "30B-Dense": {
        "run_config": "configs/gen83-30b-dense-run.json",
        "train_script": "scripts/gen83_30b_dense_forge_train.py",
        "forge_receipt": "data/receipts/gen83_30b_dense_forge_receipt.json",
    },
    "35B-A3B": {
        "run_config": "configs/gen83-35b-a3b-run.json",
        "train_script": "scripts/gen83_35b_a3b_forge_train.py",
        "forge_receipt": "data/receipts/gen83_35b_a3b_forge_receipt.json",
    },
}


def _repo_rel(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a repo-relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{label} must stay inside the repository: {value!r}")
    return path.as_posix()


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise ValueError(f"{label} must be a 64-hex lowercase SHA-256 digest")
    return value


def _sha256_file(path: Path, label: str) -> str:
    if not path.is_file():
        raise ValueError(f"{label} missing at {path}")
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise ValueError(f"cannot read {label}: {exc}") from exc


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"{label} missing at {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read {label}: {exc}") from exc
    return promote._object(text)


def schedule_training(
    family: str,
    *,
    dry_run: bool = False,
    promo_expires: str = "",
    allow_paid: bool = False,
) -> dict[str, Any]:
    """Schedule (or dry-run validate) a Gen-8.3 Forge GPU training run for ``family``."""
    if family not in PIPELINE_FAMILIES:
        raise ValueError(f"unknown Gen-8.3 size {family!r}; expected one of {', '.join(REQUIRED_FAMILIES)}")
    spec = dispatch.plan(family, promo_expires=promo_expires, allow_paid=allow_paid)
    kwargs = spec["kwargs"]
    job: dict[str, Any] | None = None
    if not dry_run:
        dispatch.apply_provider_env(family)
        job = dispatch.add(family, promo_expires=promo_expires, allow_paid=allow_paid)
    return {
        "schema": "gen83-forge-schedule/1",
        "goal": spec["goal"] or GOAL,
        "generation": GENERATION,
        "family": family,
        "dry_run": dry_run,
        "provider": spec["provider"],
        "gpu": kwargs.get("gpu"),
        "tier_policy": kwargs.get("tier_policy"),
        "allow_paid": kwargs.get("allow_paid"),
        "budget_usd": kwargs.get("budget_usd"),
        "timeout_s": kwargs.get("timeout"),
        "run_config": spec["config"].relative_to(dispatch.REPO).as_posix(),
        "train_script": spec["script"].relative_to(dispatch.REPO).as_posix(),
        "job": job,
    }


def _entry_from_repo(repo: Path, family: str) -> dict[str, Any]:
    pinned = PIPELINE_FAMILIES[family]
    cfg = _load_json(repo / pinned["run_config"], f"{family} run config")
    receipt = _load_json(repo / pinned["forge_receipt"], f"{family} Forge receipt")
    if not (repo / pinned["train_script"]).is_file():
        raise ValueError(f"{family}: training script missing at {pinned['train_script']}")
    if cfg.get("family") != family or cfg.get("generation") != GENERATION:
        raise ValueError(f"{family}: run config does not match {family} Gen-{GENERATION}")
    if receipt.get("family") != family or receipt.get("generation") != GENERATION:
        raise ValueError(f"{family}: Forge receipt does not match {family} Gen-{GENERATION}")
    forge_job = receipt.get("forge_job") or {}
    if forge_job.get("state") != "succeeded":
        raise ValueError(f"{family}: Forge job state is {forge_job.get('state')!r}, expected 'succeeded'")
    job_id = receipt.get("forge_job_id")
    if not isinstance(job_id, str) or not job_id or job_id != forge_job.get("id"):
        raise ValueError(f"{family}: inconsistent forge_job_id in Forge receipt")
    receipt_config = receipt.get("config") or {}
    if receipt_config.get("path") != pinned["run_config"]:
        raise ValueError(f"{family}: Forge receipt config path does not match {pinned['run_config']}")
    training_config_sha = _sha256(receipt_config.get("sha256"), f"{family} receipt config.sha256")
    current_config_sha = _sha256_file(repo / pinned["run_config"], f"{family} run config")
    _training_consistent(family, cfg, receipt)
    checkpoint = receipt.get("checkpoint") or {}
    adapter_sha = _sha256(
        checkpoint.get("adapter_model_safetensors_sha256"),
        f"{family} adapter_model_safetensors_sha256",
    )
    files_sha = (checkpoint.get("files_sha256") or {}).get("adapter/adapter_model.safetensors")
    if files_sha != adapter_sha:
        raise ValueError(f"{family}: checkpoint files_sha256 disagrees with adapter_model_safetensors_sha256")
    tar_sha = _sha256(receipt.get("checkpoint_tar_sha256"), f"{family} checkpoint_tar_sha256")
    dataset_sha = _sha256((receipt.get("dataset") or {}).get("sha256"), f"{family} dataset_sha256")
    base = receipt.get("base_model") or {}
    cfg_base = cfg.get("base_model") or {}
    for source, record in (("Forge receipt", base), ("run config", cfg_base)):
        if not isinstance(record, dict) or not isinstance(record.get("repo"), str) or not record["repo"].strip():
            raise ValueError(f"{family}: {source} base_model.repo missing")
        revision = record.get("revision")
        if not isinstance(revision, str) or not GIT_REVISION_RE.fullmatch(revision):
            raise ValueError(
                f"{family}: {source} base_model.revision must be a pinned 40-hex git revision, got {revision!r}"
            )
    return {
        "family": family,
        "generation": GENERATION,
        "run_config": pinned["run_config"],
        "run_config_sha256": current_config_sha,
        "training_run_config_sha256": training_config_sha,
        "train_script": pinned["train_script"],
        "forge_receipt": pinned["forge_receipt"],
        "forge_job_id": job_id,
        "forge_job_state": "succeeded",
        "base_model_repo": base["repo"],
        "base_model_revision": base["revision"],
        "dataset_sha256": dataset_sha,
        "adapter_model_safetensors_sha256": adapter_sha,
        "checkpoint_tar_sha256": tar_sha,
    }


def _training_consistent(family: str, cfg: dict[str, Any], receipt: dict[str, Any]) -> None:
    """Every pinned training hyperparameter must exist in both records and agree.

    An explicit config supersession (``supersedes_config_sha256`` plus a
    ``supersedes_training`` map whose values match the historical Forge receipt)
    may intentionally update named hyperparameters ahead of a retrain without
    weakening detection of unannounced drift.
    """
    cfg_training = cfg.get("training") or {}
    receipt_training = receipt.get("training") or {}
    if not isinstance(cfg_training, dict) or not isinstance(receipt_training, dict):
        raise ValueError(f"{family}: training metadata must be an object in run_config and Forge receipt")

    supersedes_sha = cfg.get("supersedes_config_sha256")
    supersedes_training = cfg.get("supersedes_training")
    has_valid_supersession = (
        isinstance(supersedes_sha, str)
        and bool(SHA256_RE.fullmatch(supersedes_sha))
        and isinstance(supersedes_training, dict)
    )
    if supersedes_training is not None and not has_valid_supersession:
        raise ValueError(
            f"{family}: supersedes_training requires a valid 64-hex supersedes_config_sha256 and dict value"
        )

    for key in TRAINING_CONFIG_KEYS:
        if key not in cfg_training or key not in receipt_training:
            raise ValueError(f"{family}: training.{key} missing from run_config or Forge receipt")
        if (
            isinstance(cfg_training[key], bool) == isinstance(receipt_training[key], bool)
            and cfg_training[key] == receipt_training[key]
        ):
            continue
        if (
            has_valid_supersession
            and key in supersedes_training
            and isinstance(supersedes_training[key], bool) == isinstance(receipt_training[key], bool)
            and supersedes_training[key] == receipt_training[key]
        ):
            continue
        raise ValueError(f"{family}: training.{key} drifted between run_config and Forge receipt")


def build_manifest(repo: Path) -> dict[str, Any]:
    """Deterministically assemble the Gen-8.3 promotion artifact manifest from committed evidence."""
    return {
        "schema": SCHEMA,
        "generation": GENERATION,
        "goal": GOAL,
        "required_families": list(REQUIRED_FAMILIES),
        "checkpoints": {family: _entry_from_repo(repo, family) for family in REQUIRED_FAMILIES},
    }


def _verify_entry(repo: Path, family: str, entry: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(entry, dict):
        return [f"{family}: checkpoint entry missing or not an object in promotion artifact manifest"]
    pinned = PIPELINE_FAMILIES[family]
    try:
        run_config_rel = _repo_rel(entry.get("run_config"), f"{family}.run_config")
        train_script_rel = _repo_rel(entry.get("train_script"), f"{family}.train_script")
        forge_receipt_rel = _repo_rel(entry.get("forge_receipt"), f"{family}.forge_receipt")
    except ValueError as exc:
        return [f"{family}: {exc}"]

    if run_config_rel != pinned["run_config"]:
        errors.append(f"{family}: run_config {run_config_rel!r} != pinned {pinned['run_config']!r}")
    if train_script_rel != pinned["train_script"]:
        errors.append(f"{family}: train_script {train_script_rel!r} != pinned {pinned['train_script']!r}")
    if forge_receipt_rel != pinned["forge_receipt"]:
        errors.append(f"{family}: forge_receipt {forge_receipt_rel!r} != pinned {pinned['forge_receipt']!r}")
    if not (repo / train_script_rel).is_file():
        errors.append(f"{family}: train_script missing at {train_script_rel}")

    try:
        cfg = _load_json(repo / run_config_rel, f"{family} run_config")
    except ValueError as exc:
        errors.append(f"{family}: {exc}")
        cfg = None
    try:
        receipt = _load_json(repo / forge_receipt_rel, f"{family} forge_receipt")
    except ValueError as exc:
        errors.append(f"{family}: {exc}")
        receipt = None
    if cfg is None or receipt is None:
        return errors

    if cfg.get("family") != family or cfg.get("generation") != GENERATION:
        errors.append(f"{family}: run_config family/generation mismatch")
    if (cfg.get("forge_dispatch") or {}).get("script") != train_script_rel:
        errors.append(f"{family}: run_config forge_dispatch.script != {train_script_rel!r}")

    try:
        current_config_sha = _sha256_file(repo / run_config_rel, f"{family} run_config")
        if entry.get("run_config_sha256") != current_config_sha:
            errors.append(f"{family}: run_config_sha256 is stale; rebuild the manifest after validating config drift")
    except ValueError as exc:
        errors.append(f"{family}: {exc}")
    receipt_config = receipt.get("config") or {}
    try:
        training_config_sha = _sha256(
            entry.get("training_run_config_sha256"), f"{family}.training_run_config_sha256"
        )
        if receipt_config.get("path") != run_config_rel:
            errors.append(f"{family}: Forge receipt config.path != {run_config_rel!r}")
        if training_config_sha != receipt_config.get("sha256"):
            errors.append(f"{family}: training_run_config_sha256 mismatch with Forge receipt")
    except ValueError as exc:
        errors.append(f"{family}: {exc}")

    try:
        _training_consistent(family, cfg, receipt)
    except ValueError as exc:
        errors.append(str(exc))
    if entry.get("family") != family or entry.get("generation") != GENERATION:
        errors.append(f"{family}: manifest entry family/generation mismatch")
    if receipt.get("family") != family or receipt.get("generation") != GENERATION:
        errors.append(f"{family}: forge_receipt family/generation mismatch")

    forge_job = receipt.get("forge_job") or {}
    if entry.get("forge_job_state") != "succeeded" or forge_job.get("state") != "succeeded":
        errors.append(f"{family}: Forge job state must be 'succeeded' (got {forge_job.get('state')!r})")
    job_id = entry.get("forge_job_id")
    if not isinstance(job_id, str) or not job_id or job_id != receipt.get("forge_job_id") or job_id != forge_job.get("id"):
        errors.append(f"{family}: forge_job_id mismatch between manifest and Forge receipt")

    checkpoint = receipt.get("checkpoint") or {}
    files_sha = (checkpoint.get("files_sha256") or {}).get("adapter/adapter_model.safetensors")
    try:
        adapter_sha = _sha256(entry.get("adapter_model_safetensors_sha256"), f"{family}.adapter_model_safetensors_sha256")
        if adapter_sha != checkpoint.get("adapter_model_safetensors_sha256") or adapter_sha != files_sha:
            errors.append(f"{family}: adapter_model_safetensors_sha256 mismatch with Forge receipt")
    except ValueError as exc:
        errors.append(f"{family}: {exc}")

    try:
        tar_sha = _sha256(entry.get("checkpoint_tar_sha256"), f"{family}.checkpoint_tar_sha256")
        if tar_sha != receipt.get("checkpoint_tar_sha256"):
            errors.append(f"{family}: checkpoint_tar_sha256 mismatch with Forge receipt")
    except ValueError as exc:
        errors.append(f"{family}: {exc}")

    cfg_base = cfg.get("base_model") or {}
    rec_base = receipt.get("base_model") or {}
    for key, manifest_value, config_value, receipt_value in (
        ("base_model_repo", entry.get("base_model_repo"), cfg_base.get("repo"), rec_base.get("repo")),
        ("base_model_revision", entry.get("base_model_revision"), cfg_base.get("revision"), rec_base.get("revision")),
    ):
        for source, value in (("manifest", manifest_value), ("run_config", config_value), ("forge_receipt", receipt_value)):
            if not isinstance(value, str) or not value.strip():
                errors.append(f"{family}: {source} missing required {key}")
            elif key == "base_model_revision" and not GIT_REVISION_RE.fullmatch(value):
                errors.append(f"{family}: {source} {key} must be a pinned 40-hex git revision, got {value!r}")
    if entry.get("base_model_repo") != cfg_base.get("repo") or entry.get("base_model_repo") != rec_base.get("repo"):
        errors.append(f"{family}: base_model_repo mismatch across manifest/config/receipt")
    if (
        entry.get("base_model_revision") != cfg_base.get("revision")
        or entry.get("base_model_revision") != rec_base.get("revision")
    ):
        errors.append(f"{family}: base_model_revision mismatch across manifest/config/receipt")

    allowed_datasets = {
        (cfg.get("dataset") or {}).get("sha256"),
        (cfg.get("dataset") or {}).get("supersedes_sha256"),
    } - {None}
    try:
        ds_sha = _sha256(entry.get("dataset_sha256"), f"{family}.dataset_sha256")
        if ds_sha != (receipt.get("dataset") or {}).get("sha256") or ds_sha not in allowed_datasets:
            errors.append(f"{family}: dataset_sha256 does not match Forge receipt or pinned run_config corpus")
    except ValueError as exc:
        errors.append(f"{family}: {exc}")

    return errors


def verify_manifest(repo: Path, manifest_path: Path | None = None) -> tuple[bool, dict[str, Any]]:
    """Verify the promotion artifact manifest fails closed whenever a required checkpoint is missing or invalid."""
    target = manifest_path if manifest_path is not None else repo / DEFAULT_MANIFEST
    if not target.is_absolute():
        target = repo / target
    errors: list[str] = []
    verified: list[str] = []
    try:
        doc = _load_json(target, "promotion artifact manifest")
    except ValueError as exc:
        return False, {"schema": SCHEMA, "ok": False, "manifest": str(target),
                       "verified_families": [], "errors": [str(exc)]}

    if doc.get("schema") != SCHEMA:
        errors.append(f"manifest schema must be {SCHEMA!r}, got {doc.get('schema')!r}")
    if doc.get("generation") != GENERATION:
        errors.append(f"manifest generation must be {GENERATION!r}, got {doc.get('generation')!r}")

    declared_required = doc.get("required_families")
    if not isinstance(declared_required, list) or not set(REQUIRED_FAMILIES).issubset(set(declared_required)):
        missing_req = sorted(set(REQUIRED_FAMILIES) - (set(declared_required) if isinstance(declared_required, list) else set()))
        errors.append(f"required_families missing pinned Gen-8.3 size(s): {', '.join(missing_req)}")

    checkpoints = doc.get("checkpoints")
    if not isinstance(checkpoints, dict):
        errors.append("manifest checkpoints must be a JSON object")
        checkpoints = {}

    for family in REQUIRED_FAMILIES:
        if family not in checkpoints:
            errors.append(f"{family}: checkpoint missing from promotion artifact manifest")
            continue
        fam_errors = _verify_entry(repo, family, checkpoints[family])
        if fam_errors:
            errors.extend(fam_errors)
        else:
            verified.append(family)

    return not errors, {
        "schema": SCHEMA,
        "ok": not errors,
        "manifest": target.relative_to(repo).as_posix() if target.is_relative_to(repo) else str(target),
        "required_families": list(REQUIRED_FAMILIES),
        "verified_families": verified,
        "errors": errors,
    }


def negative_control() -> int:
    """Plant broken manifests and verify 12B-Dense scheduling + fail-closed manifest checks."""
    failures: list[str] = []

    def check_case(name: str, ok: bool, detail: str = "") -> None:
        if ok:
            print(f"ok {name}" + (f": {detail}" if detail else ""))
        else:
            failures.append(f"{name}: {detail}")
            print(f"FAIL {name}: {detail}")

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for family, paths in PIPELINE_FAMILIES.items():
            for rel in paths.values():
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / rel, dst)

        manifest = build_manifest(root)
        mpath = root / DEFAULT_MANIFEST
        mpath.parent.mkdir(parents=True, exist_ok=True)

        def write_manifest(doc: dict[str, Any]) -> None:
            mpath.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        write_manifest(manifest)
        ok, rep = verify_manifest(root, mpath)
        check_case("honest-manifest", ok and rep["verified_families"] == list(REQUIRED_FAMILIES), "3/3 verified")

        dropped = json.loads(json.dumps(manifest))
        dropped["checkpoints"].pop("12B-Dense")
        write_manifest(dropped)
        ok, rep = verify_manifest(root, mpath)
        check_case("missing-12b-checkpoint", (not ok) and any("12B-Dense" in e and "missing" in e for e in rep["errors"]),
                   "; ".join(rep["errors"]))

        weakened = json.loads(json.dumps(dropped))
        weakened["required_families"] = [f for f in REQUIRED_FAMILIES if f != "12B-Dense"]
        write_manifest(weakened)
        ok, rep = verify_manifest(root, mpath)
        check_case("cannot-drop-12b-from-required", (not ok) and any("12B-Dense" in e for e in rep["errors"]),
                   "; ".join(rep["errors"]))

        tampered = json.loads(json.dumps(manifest))
        tampered["checkpoints"]["12B-Dense"]["adapter_model_safetensors_sha256"] = "0" * 64
        write_manifest(tampered)
        ok, rep = verify_manifest(root, mpath)
        check_case("12b-tampered-adapter-sha", (not ok) and any("adapter_model_safetensors_sha256" in e for e in rep["errors"]),
                   "; ".join(rep["errors"]))

        write_manifest(manifest)
        rpath = root / PIPELINE_FAMILIES["12B-Dense"]["forge_receipt"]
        orig_receipt = rpath.read_text(encoding="utf-8")
        failed_rec = json.loads(orig_receipt)
        failed_rec["forge_job"]["state"] = "failed"
        rpath.write_text(json.dumps(failed_rec, indent=2) + "\n", encoding="utf-8")
        ok, rep = verify_manifest(root, mpath)
        check_case("12b-failed-forge-job", (not ok) and any("succeeded" in e for e in rep["errors"]),
                   "; ".join(rep["errors"]))

        rpath.unlink()
        ok, rep = verify_manifest(root, mpath)
        check_case("12b-missing-forge-receipt", (not ok) and any("12B-Dense" in e for e in rep["errors"]),
                   "; ".join(rep["errors"]))
        rpath.write_text(orig_receipt, encoding="utf-8")

        # Verify 12B-Dense Forge schedule via dry-run and paid-policy refusal.
        scheduled = schedule_training("12B-Dense", dry_run=True)
        check_case(
            "12b-train-schedule",
            scheduled["provider"] == "colab"
            and scheduled["gpu"] == "L4"
            and scheduled["tier_policy"] == "free_only"
            and scheduled["allow_paid"] is False
            and scheduled["budget_usd"] == "0"
            and scheduled["train_script"] == "scripts/gen83_12b_dense_forge_train.py",
            f"provider={scheduled['provider']} gpu={scheduled['gpu']}",
        )

        refused = False
        try:
            dispatch.enqueue_kwargs({**dispatch.config("12B-Dense")["forge_dispatch"], "allow_paid": True})
        except SystemExit as exc:
            refused = "refused" in str(exc)
        check_case("12b-paid-policy-refused", refused, "allow_paid=True refused")

    if failures:
        print(f"gen83_promotion_pipeline: negative-control found {len(failures)} failure(s)", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="schedule a Gen-8.3 Forge GPU training run")
    train_p.add_argument("--size", "--family", dest="size", choices=REQUIRED_FAMILIES, required=True,
                         help="Gen-8.3 model size to schedule on Forge (e.g. 12B-Dense)")
    train_p.add_argument("--dry-run", action="store_true",
                         help="validate and print the Forge dispatch plan without enqueueing")
    train_p.add_argument("--promo-expires", default="",
                         help="optional ISO 8601 UTC expiry for config-declared promo_credit_fallback")
    train_p.add_argument("--allow-paid", action="store_true",
                         help="optional config-declared budgeted_fallback (requires budgeted_fallback in run config)")

    manifest_p = sub.add_parser("manifest", help="build or verify the Gen-8.3 promotion artifact manifest")
    manifest_sub = manifest_p.add_subparsers(dest="manifest_cmd", required=True)
    build_p = manifest_sub.add_parser("build", help="build and self-verify the promotion artifact manifest")
    build_p.add_argument("--repo", type=Path, default=ROOT, help="repository checkout (default: repo root)")
    build_p.add_argument("--out", type=Path, default=None, help="manifest path (default: <repo>/data/gen83-promotion-manifest.json)")
    verify_p = manifest_sub.add_parser("verify", help="verify the promotion artifact manifest (fails if 12B is missing)")
    verify_p.add_argument("--repo", type=Path, default=ROOT, help="repository checkout (default: repo root)")
    verify_p.add_argument("--manifest", type=Path, default=None, help="manifest path (default: <repo>/data/gen83-promotion-manifest.json)")

    promote_p = sub.add_parser("promote", help="verify the promotion artifact manifest and run the Gen-8.3 CI gate")
    promote_p.add_argument("--base", default="", help="base git ref for diff-scoped promotion check")
    promote_p.add_argument("--repo", type=Path, default=ROOT, help="repository checkout")
    promote_p.add_argument("--manifest", type=Path, default=None, help="manifest path")

    sub.add_parser("negative-control", help="verify planted-broken manifests fail and 12B scheduling validates")
    args = parser.parse_args(argv)

    if args.command == "negative-control":
        return negative_control()

    if args.command == "train":
        try:
            result = schedule_training(
                args.size,
                dry_run=args.dry_run,
                promo_expires=args.promo_expires,
                allow_paid=args.allow_paid,
            )
        except ValueError as exc:
            print(f"gen83_promotion_pipeline: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0

    if args.command == "manifest":
        if args.manifest_cmd == "build":
            target = args.out if args.out is not None else args.repo / DEFAULT_MANIFEST
            if not target.is_absolute():
                target = args.repo / target
            try:
                doc = build_manifest(args.repo)
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(target.suffix + ".tmp")
                tmp.write_text(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
                tmp.replace(target)
                ok, report = verify_manifest(args.repo, target)
            except (OSError, ValueError) as exc:
                print(f"gen83_promotion_pipeline: {exc}", file=sys.stderr)
                return 2
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
            return 0 if ok else 1

        ok, report = verify_manifest(args.repo, args.manifest)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        for err in report["errors"]:
            print(f"gen83_promotion_pipeline: {err}", file=sys.stderr)
        return 0 if ok else 1

    # promote: verify manifest first, then run the existing Gen-8.3 CI gate.
    ok, report = verify_manifest(args.repo, args.manifest)
    if not ok:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        for err in report["errors"]:
            print(f"gen83_promotion_pipeline: {err}", file=sys.stderr)
        return 1
    from scripts import gen83_ci_gate as ci_gate  # noqa: PLC0415
    try:
        return ci_gate.run_check(args.repo, args.base)
    except ci_gate.GateError as exc:
        print(f"gen83_promotion_pipeline: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
