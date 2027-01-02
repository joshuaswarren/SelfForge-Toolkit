#!/usr/bin/env python3
"""Build and verify checksummed, checkpoint-tagged manifests for Gen-8.3 35B-A3B quants."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

if __package__:
    from .gen83_35b_a3b_merge import (
        SHA256_RE,
        sha256,
        verify_checkpoint_files,
        verify_forge_receipt,
    )
else:
    from gen83_35b_a3b_merge import SHA256_RE, sha256, verify_checkpoint_files, verify_forge_receipt

SCHEMA = "selfforge-gen83-35b-a3b-quant-smoke/1"
TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
QUANT_RECIPES = {
    "mlx": ("4-bit affine, group size 64", "mlx-4bit-g64"),
    "gguf": ("BF16 to Q4_K_M (text)", "gguf-q4_k_m"),
}


def _load_json_object(path: Path) -> dict[str, Any]:
    def no_dupes(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate JSON key in {path}: {key}")
            out[key] = value
        return out

    def no_nonfinite(token: str) -> Any:
        raise ValueError(f"non-finite JSON constant in {path}: {token}")

    def finite_float(token: str) -> float:
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f"non-finite JSON float in {path}: {token}")
        return value

    try:
        data = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=no_dupes,
            parse_constant=no_nonfinite,
            parse_float=finite_float,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object in {path}")
    return data


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _check_relpath(raw: Any) -> str:
    if (
        not isinstance(raw, str)
        or not raw
        or any(ch in raw for ch in ("\n", "\r", "\x00", "\\"))
    ):
        raise ValueError(f"unsafe artifact path: {raw!r}")
    rel = Path(raw)
    if (
        rel.is_absolute()
        or ".." in rel.parts
        or not rel.parts
        or rel.as_posix() != raw
    ):
        raise ValueError(f"unsafe artifact path: {raw!r}")
    return raw


def _normalize_root(path: Path) -> Path:
    if ".." in path.parts:
        raise ValueError(f"unsafe artifact root: {path}")
    abs_path = Path(os.path.abspath(path))
    parent = abs_path.parent.resolve()
    return parent / abs_path.name


def _reject_symlinks(path: Path, root_abs: Path) -> Path:
    if root_abs.is_symlink():
        raise ValueError(f"symlinked artifact root is not allowed: {root_abs}")
    if ".." in path.parts:
        raise ValueError(f"unsafe artifact path: {path}")
    path_abs = _normalize_root(path) if path.is_absolute() else root_abs / path
    try:
        rel_parts = path_abs.relative_to(root_abs).parts
    except ValueError as exc:
        raise ValueError(f"artifact escapes work root: {path}") from exc
    current = root_abs
    for part in rel_parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"symlinked artifact path is not allowed: {path}")
    return current


def _check_llama_commit(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError(f"invalid llama_cpp_commit: {value!r}")
    return value


def checkpoint_version_tag(forge_receipt: dict[str, Any], fmt: str | None = None) -> str:
    """Derive a deterministic git-tag-safe version tag bound to the trained checkpoint."""
    adapter_sha = verify_forge_receipt(forge_receipt)
    base_tag = f"gen{forge_receipt['generation']}-{forge_receipt['family'].lower()}-ckpt-{adapter_sha[:12]}"
    if fmt is not None:
        if fmt not in QUANT_RECIPES:
            raise ValueError(f"unknown quant format: {fmt!r}")
        tag = f"{base_tag}-{QUANT_RECIPES[fmt][1]}"
    else:
        tag = base_tag
    if ".." in tag or not TAG_RE.fullmatch(tag):
        raise ValueError(f"invalid version tag: {tag!r}")
    return tag


def validate_inference_record(record: dict[str, Any], backend: str) -> None:
    """Fail closed unless a smoke inference record proves clean Metal generation."""
    if not isinstance(record, dict):
        raise ValueError(f"{backend}: smoke record must be a JSON object")
    if record.get("backend") != backend:
        raise ValueError(f"{backend}: smoke record backend mismatch ({record.get('backend')!r})")
    if record.get("device") != "Metal":
        raise ValueError(f"{backend}: smoke record device must be 'Metal'")
    crashes = record.get("crashes")
    if type(crashes) is not int or crashes != 0:
        raise ValueError(f"{backend}: smoke record crashes must be 0")
    completion = record.get("completion")
    if not isinstance(completion, str) or not completion.strip():
        raise ValueError(f"{backend}: smoke record completion must be non-empty")
    tokens = record.get("completion_tokens")
    if type(tokens) is not int or tokens <= 0:
        raise ValueError(f"{backend}: smoke record completion_tokens must be a positive int")
    if "coherence" in record:
        coherence = record["coherence"]
        if not isinstance(coherence, dict) or coherence.get("passed") is not True:
            raise ValueError(f"{backend}: smoke record coherence.passed must be true")


def _file_entries(paths: list[Path], work_root: Path) -> list[dict[str, Any]]:
    root_abs = _normalize_root(work_root)
    if root_abs.is_symlink():
        raise ValueError(f"symlinked artifact root is not allowed: {work_root}")
    root = root_abs.resolve()
    entries = []
    for path in paths:
        checked = _reject_symlinks(path, root_abs)
        resolved = checked.resolve()
        if not resolved.is_file():
            raise ValueError(f"missing quant artifact file: {path}")
        rel = _check_relpath(resolved.relative_to(root).as_posix())
        size = resolved.stat().st_size
        if size <= 0:
            raise ValueError(f"empty quant artifact file: {rel}")
        entries.append({"path": rel, "bytes": size, "sha256": sha256(resolved)})
    return entries


def format_sha256sums(receipt: dict[str, Any]) -> str:
    """Render deterministic sha256sum -c output covering every quant artifact file."""
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for backend in ("mlx", "gguf"):
        for item in receipt["quants"][backend]["files"]:
            rel = _check_relpath(item["path"])
            digest = item["sha256"]
            if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
                raise ValueError(f"invalid sha256 for {rel}")
            if rel in seen:
                raise ValueError(f"duplicate artifact path: {rel}")
            seen.add(rel)
            pairs.append((rel, digest))
    pairs.sort(key=lambda pair: pair[0])
    return "".join(f"{digest}  {rel}\n" for rel, digest in pairs)


def parse_sha256sums(text: str) -> list[tuple[str, str]]:
    """Parse sha256sum -c lines strictly as sorted (path, sha256) pairs."""
    if not text:
        raise ValueError("SHA256SUMS is empty")
    if "\r" in text:
        raise ValueError("SHA256SUMS must use LF line endings")
    if not text.endswith("\n"):
        raise ValueError("SHA256SUMS must end with a trailing newline")
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for line in text[:-1].split("\n"):
        if not line:
            raise ValueError("SHA256SUMS contains a blank line")
        parts = line.split("  ", 1)
        if len(parts) != 2:
            raise ValueError(f"malformed SHA256SUMS line: {line!r}")
        digest, raw_path = parts
        if not SHA256_RE.fullmatch(digest):
            raise ValueError(f"invalid digest in SHA256SUMS: {digest!r}")
        rel = _check_relpath(raw_path)
        if rel in seen:
            raise ValueError(f"duplicate path in SHA256SUMS: {rel}")
        seen.add(rel)
        pairs.append((rel, digest))
    if pairs != sorted(pairs, key=lambda pair: pair[0]):
        raise ValueError("SHA256SUMS must be sorted by path")
    return pairs


def build_manifest(
    *,
    forge_receipt_path: Path,
    mlx_dir: Path,
    gguf_file: Path,
    mlx_inference_path: Path,
    gguf_inference_path: Path,
    evidence_dir: Path,
    llama_commit: str,
    work_root: Path | None = None,
    toolkit_commit: str | None = None,
    actions_run: str | None = None,
    actions_repository: str | None = None,
) -> dict[str, Any]:
    """Hash smoke-tested MLX and GGUF artifacts, bind version tags, and write evidence files."""
    forge = _load_json_object(forge_receipt_path)
    adapter_sha = verify_forge_receipt(forge)
    llama_commit = _check_llama_commit(llama_commit)
    raw_root = work_root or Path.cwd()
    work_base = _normalize_root(raw_root)
    if work_base.is_symlink():
        raise ValueError(f"symlinked artifact root is not allowed: {raw_root}")
    root = work_base.resolve()

    mlx_checked = _reject_symlinks(mlx_dir, work_base)
    if not mlx_checked.is_dir():
        raise ValueError(f"missing MLX artifact directory: {mlx_dir}")
    mlx_paths = sorted(
        p for p in mlx_checked.iterdir() if p.name != "README.md" and (p.is_symlink() or p.is_file())
    )
    if not mlx_paths:
        raise ValueError(f"no MLX artifact files found in {mlx_dir}")
    gguf_checked = _reject_symlinks(gguf_file, work_base)
    if not gguf_checked.is_file():
        raise ValueError(f"missing GGUF artifact file: {gguf_file}")

    mlx_inference = _load_json_object(mlx_inference_path)
    gguf_inference = _load_json_object(gguf_inference_path)
    validate_inference_record(mlx_inference, "mlx")
    validate_inference_record(gguf_inference, "gguf")

    version_tag = checkpoint_version_tag(forge)
    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "version_tag": version_tag,
        "forge_job_id": forge["forge_job_id"],
        "adapter_sha256": adapter_sha,
        "base_model": forge["base_model"],
        "forge_receipt_sha256": sha256(forge_receipt_path),
        "toolkit_commit": toolkit_commit,
        "llama_cpp_commit": llama_commit,
        "actions_run": actions_run,
        "actions_repository": actions_repository,
        "checksums_file": "SHA256SUMS",
        "quants": {
            "mlx": {
                "version_tag": checkpoint_version_tag(forge, "mlx"),
                "recipe": QUANT_RECIPES["mlx"][0],
                "files": _file_entries(mlx_paths, work_base),
                "inference": mlx_inference,
                "build_exit_code": 0,
            },
            "gguf": {
                "version_tag": checkpoint_version_tag(forge, "gguf"),
                "recipe": QUANT_RECIPES["gguf"][0],
                "files": _file_entries([gguf_checked], work_base),
                "inference": gguf_inference,
                "build_exit_code": 0,
            },
        },
    }

    receipt_json = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    sums_text = format_sha256sums(receipt)
    tag_text = f"{version_tag}\n"

    receipt_path = evidence_dir / "receipt.json"
    sums_path = evidence_dir / "SHA256SUMS"
    tag_path = evidence_dir / "VERSION_TAG"
    _atomic_write_text(receipt_path, receipt_json)
    _atomic_write_text(sums_path, sums_text)
    _atomic_write_text(tag_path, tag_text)

    verify_manifest(
        forge_receipt_path,
        receipt_path,
        artifacts_root=root,
        checksums_path=sums_path,
        version_tag_path=tag_path,
        require_version_tag=True,
    )
    return receipt


def _verify_quant_section(
    backend: str,
    quant: Any,
    expected_tag: str,
    require_version_tag: bool,
    artifacts_root: Path | None,
) -> list[tuple[str, str]]:
    if not isinstance(quant, dict):
        raise ValueError(f"{backend}: quant section must be a JSON object")
    if type(quant.get("build_exit_code")) is not int or quant["build_exit_code"] != 0:
        raise ValueError(f"{backend}: build_exit_code must be 0")
    validate_inference_record(quant.get("inference"), backend)
    if require_version_tag or "version_tag" in quant:
        if quant.get("version_tag") != expected_tag:
            raise ValueError(
                f"{backend}: version_tag mismatch (expected {expected_tag!r}, got {quant.get('version_tag')!r})"
            )
    files = quant.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError(f"{backend}: files manifest must be non-empty")

    entries: list[tuple[str, str]] = []
    if artifacts_root is not None:
        root_abs = _normalize_root(artifacts_root)
        if root_abs.is_symlink():
            raise ValueError(f"{backend}: symlinked artifact root is not allowed: {artifacts_root}")
        root = root_abs.resolve()
    else:
        root_abs = None
        root = None
    for item in files:
        if not isinstance(item, dict):
            raise ValueError(f"{backend}: file entry must be an object")
        rel = _check_relpath(item.get("path"))
        size = item.get("bytes")
        digest = item.get("sha256")
        if type(size) is not int or size <= 0:
            raise ValueError(f"{backend}: invalid byte size for {rel}")
        if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
            raise ValueError(f"{backend}: invalid sha256 for {rel}")
        if root is not None and root_abs is not None:
            checked = _reject_symlinks(root_abs / rel, root_abs)
            target = checked.resolve()
            if root not in target.parents or not target.is_file():
                raise ValueError(f"{backend}: missing artifact on disk: {rel}")
            if target.stat().st_size != size:
                raise ValueError(f"{backend}: artifact size mismatch for {rel}")
            if sha256(target) != digest:
                raise ValueError(f"{backend}: artifact digest mismatch for {rel}")
        entries.append((rel, digest))
    return entries


def verify_manifest(
    forge_receipt_path: Path,
    quant_receipt_path: Path,
    *,
    artifacts_root: Path | None = None,
    checksums_path: Path | None = None,
    version_tag_path: Path | None = None,
    require_version_tag: bool = False,
) -> dict[str, Any]:
    """Verify a quant receipt against its Forge checkpoint, checksums, and optional files on disk."""
    forge = _load_json_object(forge_receipt_path)
    adapter_sha = verify_forge_receipt(forge)
    receipt = _load_json_object(quant_receipt_path)

    if receipt.get("schema") != SCHEMA:
        raise ValueError(f"unexpected quant receipt schema: {receipt.get('schema')!r}")
    if receipt.get("forge_receipt_sha256") != sha256(forge_receipt_path):
        raise ValueError("forge_receipt_sha256 does not match Forge receipt")
    if receipt.get("forge_job_id") != forge["forge_job_id"]:
        raise ValueError("forge_job_id does not match Forge receipt")
    if receipt.get("adapter_sha256") != adapter_sha:
        raise ValueError("adapter_sha256 does not match Forge receipt")
    if receipt.get("base_model") != forge["base_model"]:
        raise ValueError("base_model does not match Forge receipt")
    if "llama_cpp_commit" in receipt:
        _check_llama_commit(receipt["llama_cpp_commit"])

    expected_tag = checkpoint_version_tag(forge)
    if require_version_tag or "version_tag" in receipt:
        if receipt.get("version_tag") != expected_tag:
            raise ValueError(
                f"version_tag mismatch (expected {expected_tag!r}, got {receipt.get('version_tag')!r})"
            )
    if version_tag_path is not None:
        recorded_tag = version_tag_path.read_text(encoding="utf-8").strip()
        if recorded_tag != expected_tag:
            raise ValueError(
                f"VERSION_TAG mismatch (expected {expected_tag!r}, got {recorded_tag!r})"
            )

    quants = receipt.get("quants")
    if not isinstance(quants, dict) or set(quants) != {"mlx", "gguf"}:
        raise ValueError("quant receipt must cover exactly 'mlx' and 'gguf'")

    all_entries: list[tuple[str, str]] = []
    for backend in ("mlx", "gguf"):
        all_entries.extend(
            _verify_quant_section(
                backend,
                quants[backend],
                checkpoint_version_tag(forge, backend),
                require_version_tag,
                artifacts_root,
            )
        )
    if len({path for path, _ in all_entries}) != len(all_entries):
        raise ValueError("duplicate artifact paths across quant formats")

    if checksums_path is not None:
        try:
            checksums_text = checksums_path.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"SHA256SUMS is not valid UTF-8: {exc}") from exc
        actual = parse_sha256sums(checksums_text)
        expected = sorted(all_entries, key=lambda pair: pair[0])
        if actual != expected:
            raise ValueError("SHA256SUMS mismatch against quant receipt")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_tag = sub.add_parser("version-tag", help="print deterministic checkpoint-bound version tag")
    p_tag.add_argument("--forge-receipt", required=True, type=Path)
    p_tag.add_argument("--format", choices=("mlx", "gguf"), default=None)

    p_preflight = sub.add_parser("preflight", help="verify the expected tag and adapter before quantizing")
    p_preflight.add_argument("--forge-receipt", required=True, type=Path)
    p_preflight.add_argument("--expected-tag", required=True)
    p_preflight.add_argument("--adapter-dir", required=True, type=Path)

    p_build = sub.add_parser("build", help="emit receipt.json, SHA256SUMS and VERSION_TAG")
    p_build.add_argument("--forge-receipt", required=True, type=Path)
    p_build.add_argument("--mlx-dir", required=True, type=Path)
    p_build.add_argument("--gguf-file", required=True, type=Path)
    p_build.add_argument("--mlx-inference", required=True, type=Path)
    p_build.add_argument("--gguf-inference", required=True, type=Path)
    p_build.add_argument("--evidence-dir", required=True, type=Path)
    p_build.add_argument("--llama-commit", required=True)
    p_build.add_argument("--work-root", type=Path, default=None)
    p_build.add_argument("--toolkit-commit", default=os.getenv("TOOLKIT_REF"))
    p_build.add_argument("--actions-run", default=os.getenv("GITHUB_RUN_ID"))
    p_build.add_argument("--actions-repository", default=os.getenv("GITHUB_REPOSITORY"))

    p_verify = sub.add_parser("verify", help="verify quant receipt, checksums and version tag")
    p_verify.add_argument("--forge-receipt", required=True, type=Path)
    p_verify.add_argument("--quant-receipt", required=True, type=Path)
    p_verify.add_argument("--artifacts-root", type=Path, default=None)
    p_verify.add_argument("--checksums", type=Path, default=None)
    p_verify.add_argument("--version-tag-file", type=Path, default=None)
    p_verify.add_argument("--require-version-tag", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "version-tag":
            forge = _load_json_object(args.forge_receipt)
            print(checkpoint_version_tag(forge, args.format))
            return 0
        if args.command == "preflight":
            forge = _load_json_object(args.forge_receipt)
            tag = checkpoint_version_tag(forge)
            if args.expected_tag != tag:
                raise ValueError(
                    f"checkpoint version tag mismatch (expected {args.expected_tag!r}, derived {tag!r})"
                )
            verify_checkpoint_files(forge, args.adapter_dir)
            print(tag)
            return 0
        if args.command == "build":
            receipt = build_manifest(
                forge_receipt_path=args.forge_receipt,
                mlx_dir=args.mlx_dir,
                gguf_file=args.gguf_file,
                mlx_inference_path=args.mlx_inference,
                gguf_inference_path=args.gguf_inference,
                evidence_dir=args.evidence_dir,
                llama_commit=args.llama_commit,
                work_root=args.work_root,
                toolkit_commit=args.toolkit_commit,
                actions_run=args.actions_run,
                actions_repository=args.actions_repository,
            )
            print(json.dumps(receipt, indent=2))
            return 0
        verified = verify_manifest(
            args.forge_receipt,
            args.quant_receipt,
            artifacts_root=args.artifacts_root,
            checksums_path=args.checksums,
            version_tag_path=args.version_tag_file,
            require_version_tag=args.require_version_tag,
        )
        print(json.dumps({"verified": True, "forge_job_id": verified["forge_job_id"]}))
        return 0
    except (OSError, ValueError) as exc:
        print(f"gen83_35b_a3b_manifest: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
