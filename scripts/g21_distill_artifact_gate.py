#!/usr/bin/env python3
"""G21 CI gate: assert the four-oracle 12B/35B distill artifact is checksummed and source-bound.

    python3 scripts/g21_distill_artifact_gate.py check --artifact-dir data/distill_export_sample
    python3 scripts/g21_distill_artifact_gate.py negative-control --artifact-dir data/distill_export_sample

Independently verifies that a four-oracle distillation artifact directory holds:
  1. Both SelfForge-12B (``distill-sft-12b.jsonl``) and SelfForge-35B (``distill-sft-35b.jsonl``)
     SFT files, ``receipt.json``, and a strict ``SHA256SUMS`` covering all three with matching
     SHA-256 digests.
  2. A ``selfforge-distill-export/1`` receipt proving four-oracle admission
     (``kernel``, ``inference``, ``rsi``, ``remnic``; ``prescreened`` must be ``null``) and
     matching per-family SHA-256 checksums and row counts.
  3. Valid 64-hex ``input_sha256`` and ``trace_sha256`` source-rollout-hash bindings plus four
     oracle passes on every 12B and 35B SFT row, each resolving to an exact verified line in the
     source rollout batch and a passing ``selfforge-594b-rollout-receipt/2`` oracle receipt.
  4. Byte-exact reproducibility from the source batch and four-oracle receipts.

Exit 0 on pass, 44 on refusal.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfforge import distill_export  # noqa: E402
from selfforge.teacher_rollout_verifier import verify_teacher_rollout  # noqa: E402

SCHEMA = "selfforge-g21-distill-artifact-gate/1"
REFUSE = distill_export.REFUSE
REQUIRED_FAMILIES = ("SelfForge-12B", "SelfForge-35B")
EXPECTED_FILES = {
    "SelfForge-12B": "distill-sft-12b.jsonl",
    "SelfForge-35B": "distill-sft-35b.jsonl",
}
ARTIFACT_FILES = ("distill-sft-12b.jsonl", "distill-sft-35b.jsonl", "receipt.json")
ORACLES = distill_export.ORACLES
EXPECTED_ORACLES = {name: "pass" for name in ORACLES}
DEFAULT_ARTIFACT_DIR = Path("data") / "distill_export_sample"

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_SUM_LINE_RE = re.compile(r"^([0-9a-f]{64})  ([^\r\n]+)$")


class GateError(ValueError):
    """Raised when a four-oracle distill artifact fails checksum or source-binding checks."""


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _reject_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant {token!r}")


def _strict_json_loads(text: str, label: str) -> Any:
    try:
        return json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise GateError(f"{label}: invalid strict JSON: {exc}") from exc


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_sha256sums(artifact_dir: Path) -> dict[str, str]:
    sums_path = artifact_dir / "SHA256SUMS"
    if not sums_path.is_file():
        raise GateError(f"missing SHA256SUMS in {artifact_dir}")
    raw_lines = sums_path.read_text(encoding="utf-8").splitlines()
    if not raw_lines:
        raise GateError("SHA256SUMS is empty")

    listed: dict[str, str] = {}
    for number, line in enumerate(raw_lines, start=1):
        match = _SUM_LINE_RE.match(line)
        if match is None:
            raise GateError(f"SHA256SUMS line {number}: malformed checksum line")
        digest, name = match.groups()
        if "/" in name or "\\" in name or ".." in Path(name).parts:
            raise GateError(f"SHA256SUMS line {number}: unsafe file name {name!r}")
        if name in listed:
            raise GateError(f"SHA256SUMS line {number}: duplicate entry for {name}")
        listed[name] = digest

    expected = set(ARTIFACT_FILES)
    missing = sorted(expected - set(listed))
    if missing:
        raise GateError(f"SHA256SUMS missing required entries: {', '.join(missing)}")
    extra = sorted(set(listed) - expected)
    if extra:
        raise GateError(f"SHA256SUMS has unexpected entries: {', '.join(extra)}")

    for name in sorted(ARTIFACT_FILES):
        target = artifact_dir / name
        if not target.is_file():
            raise GateError(f"artifact is missing required file {name}")
        actual = _file_sha256(target)
        if actual != listed[name]:
            raise GateError(
                f"SHA256SUMS mismatch for {name}: expected {listed[name]}, got {actual}"
            )
    return listed


def _verify_receipt(artifact_dir: Path, sums: dict[str, str]) -> dict[str, Any]:
    receipt_path = artifact_dir / "receipt.json"
    receipt = _strict_json_loads(receipt_path.read_text(encoding="utf-8"), "receipt.json")
    if not isinstance(receipt, dict):
        raise GateError("receipt.json must be a JSON object")
    if receipt.get("schema") != distill_export.SCHEMA:
        raise GateError(f"receipt.json schema must be {distill_export.SCHEMA!r}")
    if receipt.get("ok") is not True:
        raise GateError("receipt.json must record ok=true")

    oracle = receipt.get("oracle")
    if not isinstance(oracle, dict):
        raise GateError("receipt.json missing oracle metadata")
    if oracle.get("schema") != distill_export.RECEIPT_SCHEMA:
        raise GateError(f"receipt.json oracle.schema must be {distill_export.RECEIPT_SCHEMA!r}")
    if oracle.get("prescreened") is not None:
        raise GateError(
            f"receipt.json uses prescreened={oracle.get('prescreened')!r}; four-oracle gate required"
        )
    if oracle.get("oracles") != list(ORACLES):
        raise GateError(f"receipt.json oracle.oracles must be {list(ORACLES)!r}")
    admitted = oracle.get("admitted")
    if type(admitted) is not int or admitted < 1:
        raise GateError("receipt.json oracle.admitted must be a positive integer")

    families = receipt.get("families")
    if not isinstance(families, dict) or set(families) != set(REQUIRED_FAMILIES):
        raise GateError(f"receipt.json families must be exactly {list(REQUIRED_FAMILIES)!r}")

    for family in REQUIRED_FAMILIES:
        entry = families[family]
        if not isinstance(entry, dict):
            raise GateError(f"receipt.json families[{family!r}] must be an object")
        expected_file = EXPECTED_FILES[family]
        if entry.get("file") != expected_file:
            raise GateError(f"receipt.json {family} file must be {expected_file!r}")
        digest = entry.get("sha256")
        if not _is_sha256(digest):
            raise GateError(f"receipt.json {family} missing or invalid sha256 checksum")
        if digest != sums[expected_file]:
            raise GateError(
                f"receipt.json {family} sha256 {digest} disagrees with SHA256SUMS {sums[expected_file]}"
            )
        rows = entry.get("rows")
        if type(rows) is not int or rows < 1:
            raise GateError(f"receipt.json {family} rows must be a positive integer")
    return receipt


def _load_verified_sources(
    batch_path: Path, oracle_receipts_path: Path
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    if not batch_path.is_file():
        raise GateError(f"missing source rollout batch: {batch_path}")
    if not oracle_receipts_path.is_file():
        raise GateError(f"missing four-oracle receipts: {oracle_receipts_path}")

    verified_sources: dict[tuple[str, str], dict[str, Any]] = {}
    for line_no, raw_line in enumerate(batch_path.read_bytes().splitlines(), start=1):
        if not raw_line.strip():
            continue
        line_sha = hashlib.sha256(raw_line.rstrip(b"\r\n")).hexdigest()
        trace = _strict_json_loads(raw_line.decode("utf-8"), f"{batch_path.name}:{line_no}")
        if not isinstance(trace, dict):
            raise GateError(f"{batch_path.name}:{line_no}: rollout row must be a JSON object")
        if not verify_teacher_rollout(trace).accepted:
            continue
        trace_sha = trace.get("trace_sha256")
        if not _is_sha256(trace_sha):
            raise GateError(f"{batch_path.name}:{line_no}: verified rollout missing trace_sha256")
        verified_sources[(line_sha, trace_sha)] = trace

    passing_receipts: dict[tuple[str, str], dict[str, Any]] = {}
    seen_trace_shas: set[str] = set()
    for line_no, line in enumerate(oracle_receipts_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = _strict_json_loads(line, f"{oracle_receipts_path.name}:{line_no}")
        if not isinstance(row, dict):
            raise GateError(f"{oracle_receipts_path.name}:{line_no}: receipt must be a JSON object")
        trace_sha = row.get("trace_sha256")
        if isinstance(trace_sha, str):
            if trace_sha in seen_trace_shas:
                raise GateError(f"duplicate oracle receipt for trace_sha256 {trace_sha}")
            seen_trace_shas.add(trace_sha)
        input_sha = row.get("input_sha256")
        if not (_is_sha256(input_sha) and _is_sha256(trace_sha)):
            continue
        if distill_export.four_pass_oracles(row) is None:
            continue
        if (input_sha, trace_sha) in verified_sources:
            passing_receipts[(input_sha, trace_sha)] = row

    if not passing_receipts:
        raise GateError("no verified source rollouts with passing four-oracle receipts")
    return verified_sources, passing_receipts


def _verify_family_rows(
    artifact_dir: Path,
    family: str,
    expected_rows: int,
    verified_sources: dict[tuple[str, str], dict[str, Any]],
    passing_receipts: dict[tuple[str, str], dict[str, Any]],
) -> int:
    sft_path = artifact_dir / EXPECTED_FILES[family]
    raw_lines = [line for line in sft_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not raw_lines:
        raise GateError(f"{family}: {sft_path.name} is empty")
    if len(raw_lines) != expected_rows:
        raise GateError(
            f"{family}: row count {len(raw_lines)} does not match receipt.json rows={expected_rows}"
        )

    seen_ids: set[str] = set()
    seen_bindings: set[tuple[str, str]] = set()
    for idx, line in enumerate(raw_lines, start=1):
        row = _strict_json_loads(line, f"{sft_path.name}:{idx}")
        if not isinstance(row, dict):
            raise GateError(f"{family} row {idx}: must be a JSON object")
        if row.get("family") != family:
            raise GateError(f"{family} row {idx}: family field mismatch {row.get('family')!r}")
        input_sha = row.get("input_sha256")
        if not _is_sha256(input_sha):
            raise GateError(f"{family} row {idx}: missing or invalid input_sha256")
        trace_sha = row.get("trace_sha256")
        if not _is_sha256(trace_sha):
            raise GateError(f"{family} row {idx}: missing or invalid trace_sha256")
        trace_id = row.get("trace_id")
        if not isinstance(trace_id, str) or not trace_id.strip():
            raise GateError(f"{family} row {idx}: missing trace_id")
        if trace_id in seen_ids:
            raise GateError(f"{family} row {idx}: duplicate trace_id {trace_id!r}")
        seen_ids.add(trace_id)

        binding = (input_sha, trace_sha)
        if binding in seen_bindings:
            raise GateError(f"{family} row {idx}: duplicate source rollout hash binding")
        seen_bindings.add(binding)

        if row.get("oracles") != EXPECTED_ORACLES:
            raise GateError(f"{family} row {idx}: missing required four-oracle passes")
        prompt, completion, text = row.get("prompt"), row.get("completion"), row.get("text")
        if not all(isinstance(v, str) and v for v in (prompt, completion, text)):
            raise GateError(f"{family} row {idx}: prompt, completion and text must be non-empty strings")
        if text != prompt + completion:
            raise GateError(f"{family} row {idx}: text != prompt + completion")

        source_trace = verified_sources.get(binding)
        if source_trace is None:
            raise GateError(
                f"{family} row {idx}: (input_sha256, trace_sha256) does not bind to any verified source rollout line"
            )
        if source_trace.get("trace_id") != trace_id:
            raise GateError(
                f"{family} row {idx}: trace_id {trace_id!r} disagrees with source rollout {source_trace.get('trace_id')!r}"
            )
        if binding not in passing_receipts:
            raise GateError(
                f"{family} row {idx}: source rollout binding has no passing four-oracle receipt"
            )
    return len(raw_lines)


def _verify_reproducible_rebuild(
    artifact_dir: Path, batch_path: Path, oracle_receipts_path: Path
) -> None:
    try:
        traces = distill_export.load_batch(batch_path)
        receipts = distill_export.load_receipts(oracle_receipts_path)
        rebuilt = distill_export.export_batch(
            traces,
            REQUIRED_FAMILIES,
            oracle_receipts=receipts,
            source_digests=distill_export.source_digests(batch_path),
        )
        with TemporaryDirectory() as tmp:
            stage = Path(tmp) / "rebuilt"
            distill_export.write_outputs(rebuilt, REQUIRED_FAMILIES, stage)
            distill_export.compare_artifact(stage, artifact_dir, REQUIRED_FAMILIES)
    except (OSError, ValueError) as exc:
        raise GateError(f"rebuild verification failed: {exc}") from exc


def check_artifact(
    artifact_dir: Path,
    *,
    batch: Path | None = None,
    oracle_receipts: Path | None = None,
) -> dict[str, Any]:
    """Assert ``artifact_dir`` is checksummed, four-oracle admitted, and source-bound."""
    if not artifact_dir.is_dir():
        raise GateError(f"artifact directory does not exist: {artifact_dir}")
    batch_path = batch if batch is not None else artifact_dir / "verified-rollout-batch.jsonl"
    receipts_path = (
        oracle_receipts if oracle_receipts is not None else artifact_dir / "oracle-receipts.jsonl"
    )

    sums = _verify_sha256sums(artifact_dir)
    receipt = _verify_receipt(artifact_dir, sums)
    verified_sources, passing_receipts = _load_verified_sources(batch_path, receipts_path)

    if receipt["oracle"]["admitted"] != len(passing_receipts):
        raise GateError(
            f"receipt.json oracle.admitted={receipt['oracle']['admitted']} disagrees with "
            f"{len(passing_receipts)} four-pass source rollouts"
        )

    bound_rows: dict[str, int] = {}
    families_summary: dict[str, dict[str, Any]] = {}
    for family in REQUIRED_FAMILIES:
        entry = receipt["families"][family]
        count = _verify_family_rows(
            artifact_dir, family, entry["rows"], verified_sources, passing_receipts
        )
        bound_rows[family] = count
        families_summary[family] = {
            "file": entry["file"],
            "sha256": entry["sha256"],
            "rows": count,
        }

    _verify_reproducible_rebuild(artifact_dir, batch_path, receipts_path)
    return {
        "schema": SCHEMA,
        "ok": True,
        "artifact_dir": artifact_dir.as_posix(),
        "checksums_verified": True,
        "four_oracle_admitted": receipt["oracle"]["admitted"],
        "families": families_summary,
        "source_bound_rows": bound_rows,
    }


def _recompute_artifact_sums(artifact_dir: Path, *, family: str | None = None) -> None:
    if family is not None:
        receipt_path = artifact_dir / "receipt.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        receipt["families"][family]["sha256"] = _file_sha256(artifact_dir / EXPECTED_FILES[family])
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [f"{_file_sha256(artifact_dir / name)}  {name}\n" for name in sorted(ARTIFACT_FILES)]
    (artifact_dir / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")


def _mutate_row(artifact_dir: Path, family: str, mutator: Callable[[dict[str, Any]], None]) -> None:
    sft_path = artifact_dir / EXPECTED_FILES[family]
    rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines()]
    mutator(rows[0])
    sft_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    _recompute_artifact_sums(artifact_dir, family=family)


def _negative_control_cases() -> list[tuple[str, str, Callable[[Path], None]]]:
    def drop_sums(d: Path) -> None:
        (d / "SHA256SUMS").unlink()

    def drop_sum_line(filename: str) -> Callable[[Path], None]:
        def mutate(d: Path) -> None:
            kept = [
                line for line in (d / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
                if not line.endswith(f"  {filename}")
            ]
            (d / "SHA256SUMS").write_text("\n".join(kept) + "\n", encoding="utf-8")
        return mutate

    def flip_sum(filename: str) -> Callable[[Path], None]:
        def mutate(d: Path) -> None:
            out = []
            for line in (d / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
                if line.endswith(f"  {filename}"):
                    digest, rest = line.split("  ", 1)
                    out.append(f"{('0' if digest[0] != '0' else '1') + digest[1:]}  {rest}")
                else:
                    out.append(line)
            (d / "SHA256SUMS").write_text("\n".join(out) + "\n", encoding="utf-8")
        return mutate

    def drop_receipt_sha(family: str) -> Callable[[Path], None]:
        def mutate(d: Path) -> None:
            path = d / "receipt.json"
            receipt = json.loads(path.read_text(encoding="utf-8"))
            del receipt["families"][family]["sha256"]
            path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _recompute_artifact_sums(d)
        return mutate

    def drop_row_field(family: str, field: str) -> Callable[[Path], None]:
        return lambda d: _mutate_row(d, family, lambda row: row.pop(field, None))

    def break_input_binding(family: str) -> Callable[[Path], None]:
        return lambda d: _mutate_row(d, family, lambda row: row.__setitem__("input_sha256", "0" * 64))

    def set_prescreened(d: Path) -> None:
        path = d / "receipt.json"
        receipt = json.loads(path.read_text(encoding="utf-8"))
        receipt["oracle"]["prescreened"] = "bypass"
        path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _recompute_artifact_sums(d)

    def drop_oracle_pass(d: Path) -> None:
        _mutate_row(d, "SelfForge-12B", lambda row: row["oracles"].pop("remnic", None))

    def drop_35b_file(d: Path) -> None:
        (d / "distill-sft-35b.jsonl").unlink()

    return [
        ("missing_sha256sums", "missing SHA256SUMS", drop_sums),
        ("missing_12b_checksum_in_sums", "distill-sft-12b.jsonl", drop_sum_line("distill-sft-12b.jsonl")),
        ("missing_35b_checksum_in_sums", "distill-sft-35b.jsonl", drop_sum_line("distill-sft-35b.jsonl")),
        ("mismatched_12b_checksum", "SHA256SUMS mismatch", flip_sum("distill-sft-12b.jsonl")),
        ("mismatched_35b_checksum", "SHA256SUMS mismatch", flip_sum("distill-sft-35b.jsonl")),
        ("missing_12b_receipt_checksum", "SelfForge-12B missing or invalid sha256", drop_receipt_sha("SelfForge-12B")),
        ("missing_35b_receipt_checksum", "SelfForge-35B missing or invalid sha256", drop_receipt_sha("SelfForge-35B")),
        ("missing_12b_input_sha256", "missing or invalid input_sha256", drop_row_field("SelfForge-12B", "input_sha256")),
        ("missing_35b_input_sha256", "missing or invalid input_sha256", drop_row_field("SelfForge-35B", "input_sha256")),
        ("missing_12b_trace_sha256", "missing or invalid trace_sha256", drop_row_field("SelfForge-12B", "trace_sha256")),
        ("missing_35b_trace_sha256", "missing or invalid trace_sha256", drop_row_field("SelfForge-35B", "trace_sha256")),
        ("unbound_12b_source_hash", "does not bind to any verified source rollout line", break_input_binding("SelfForge-12B")),
        ("unbound_35b_source_hash", "does not bind to any verified source rollout line", break_input_binding("SelfForge-35B")),
        ("prescreened_not_four_oracle", "prescreened", set_prescreened),
        ("missing_four_oracle_pass", "four-oracle passes", drop_oracle_pass),
        ("missing_35b_sft_file", "missing required file distill-sft-35b.jsonl", drop_35b_file),
    ]


def run_negative_controls(
    artifact_dir: Path,
    *,
    batch: Path | None = None,
    oracle_receipts: Path | None = None,
) -> dict[str, Any]:
    """Prove every missing checksum or source-binding defect fails the gate."""
    # Baseline must pass before mutating copies.
    check_artifact(artifact_dir, batch=batch, oracle_receipts=oracle_receipts)
    results: list[dict[str, str]] = []
    for name, expected_substring, mutate in _negative_control_cases():
        with TemporaryDirectory() as tmp:
            copy_dir = Path(tmp) / "artifact"
            shutil.copytree(artifact_dir, copy_dir)
            mutate(copy_dir)
            try:
                check_artifact(copy_dir, batch=batch, oracle_receipts=oracle_receipts)
            except GateError as exc:
                if expected_substring not in str(exc):
                    raise GateError(
                        f"negative control {name!r} failed with unexpected error: {exc} "
                        f"(expected {expected_substring!r})"
                    ) from exc
                results.append({"case": name, "refused": str(exc)})
            else:
                raise GateError(f"negative control {name!r} unexpectedly PASSED the gate")
    return {
        "schema": SCHEMA,
        "ok": True,
        "negative_controls": len(results),
        "cases": [item["case"] for item in results],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("check", "negative-control"):
        p = sub.add_parser(cmd)
        p.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
        p.add_argument("--batch", type=Path, default=None)
        p.add_argument("--oracle-receipts", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "check":
            report = check_artifact(
                args.artifact_dir, batch=args.batch, oracle_receipts=args.oracle_receipts
            )
        else:
            report = run_negative_controls(
                args.artifact_dir, batch=args.batch, oracle_receipts=args.oracle_receipts
            )
    except (OSError, GateError) as exc:
        print(f"g21_distill_artifact_gate: {exc}", file=sys.stderr)
        return REFUSE
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
