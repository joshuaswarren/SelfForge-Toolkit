#!/usr/bin/env python3
"""Local integrity verifier for RSI and Remnic traces (Goal G21).

One gate the rollout/teacher-distillation pipeline runs before it draws on
a trace: an RSI-3 attempt row or a Remnic memory export that has been
mutated after it was recorded must be refused, not silently trained on.
Shape answers "what does the row promise"; integrity answers "are those
still the recorded bytes".

RSI traces (`--rsi`, JSONL of RSI-3 attempts — the rows the replay
curator and `role_lora --rsi` read). A row passes only when:

  * it is a JSON object;
  * `prompt` and `source` are non-empty strings (a wiped field is a
    mutation, not an empty answer);
  * `verdict`, when present, is `pass` or `fail` — the two values the
    RSI-3 loop writes; anything else means the row was edited afterwards;
  * `meta`, when present, is a mapping, and `proposer_model`, when
    present, is a non-empty string;
  * a `verdict: pass` row finished with `finish_reason: stop` (top-level
    or `meta.finish_reason`): a truncated attempt is not a verified win,
    so a pass stamped `length`/`tool_calls`/absent is a mutated row. A
    `fail` row may record any finish reason — an honest failure.

Remnic traces (`--remnic`, one or more `remnic export --format json`
directories — `manifest.json` + `bundle.json`). Every record is checked
against the SHA-256 and byte size its own manifest lists, the bundle's
embedded manifest must be the manifest beside it, and every listed file
must have exactly one record — the contract `selfforge/upgrade_pack.py`
enforces. On top of it: at least one record, and no empty path or
content (a wiped memory record survives its own hash only if the manifest
was rewritten with it; both halves must agree, so an empty record is
refused either way).

    python3 scripts/trace_verifier.py --rsi attempts.jsonl --remnic memory/
    python3 scripts/clean_trace_loader.py --rsi attempts.jsonl \\
        --remnic memory/ --train corpus/          # runs this gate first

Exit 0 every trace verifies, 1 some trace is mutated or mis-shaped, 2
refused input (unreadable file, no manifest, non-JSON). One JSON object
on stdout. Stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfforge import upgrade_pack as up  # noqa: E402

SCHEMA = "selfforge-trace-verifier/1"
RSI_VERDICTS = ("pass", "fail")
STOP = "stop"  # replay_curator keeps only finish_reason == "stop"


class Refused(ValueError):
    """The input cannot be verified at all: unreadable, missing, not JSON."""


# ---- RSI attempt rows ---------------------------------------------------------------


def _finish_reason(row: Mapping[str, Any]) -> Any:
    """The row's finish reason; the top-level field wins, the way replay_curator reads it."""
    finish = row.get("finish_reason")
    if finish is not None:
        return finish
    meta = row.get("meta")
    if isinstance(meta, Mapping):
        return meta.get("finish_reason")
    return None


def rsi_findings(row: Mapping[str, Any], where: str) -> list[dict[str, str]]:
    """Every mutation or mis-shape of one RSI-3 attempt row, or []."""
    findings: list[dict[str, str]] = []

    def finding(code: str, detail: str) -> None:
        findings.append({"kind": "rsi", "where": where, "code": code, "detail": detail})

    for field in ("prompt", "source"):
        value = row.get(field)
        if not isinstance(value, str):
            finding(f"{field}_type", f"{field} must be a non-empty string, not {value!r}")
        elif not value.strip():
            finding(f"empty_{field}", f"{field} was wiped to {value!r}")
    verdict = row.get("verdict")
    if verdict is not None and verdict not in RSI_VERDICTS:
        finding("verdict_value", f"verdict {verdict!r} is not one of {RSI_VERDICTS}")
    model = row.get("proposer_model")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        finding("proposer_model_type", "proposer_model must be a non-empty string when present")
    meta = row.get("meta")
    if meta is not None and not isinstance(meta, Mapping):
        finding("meta_type", f"meta is {type(meta).__name__}, not an object")
    if verdict == "pass":
        finish = _finish_reason(row)
        if finish != STOP:
            finding("truncated_pass",
                    "verdict pass but finish_reason is "
                    f"{finish!r}: a truncated attempt is not a verified win")
    return findings


def jsonl_rows(data: bytes, where: str) -> Iterable[tuple[int, Mapping[str, Any]]]:
    """(line, object) of every JSON object in one JSONL file; anything else refuses."""
    for line, raw in enumerate(data.decode("utf-8").split("\n"), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as error:
            raise Refused(f"{where}:{line}: not JSON: {error}") from None
        if not isinstance(row, dict):
            raise Refused(f"{where}:{line}: not a JSON object")
        yield line, row


def verify_rsi_jsonl(path: Path) -> tuple[int, list[dict[str, str]], str]:
    """(rows, findings, sha256) of one RSI-3 attempt JSONL file."""
    where = str(path)
    data = path.read_bytes()
    rows, findings = 0, []
    for line, row in jsonl_rows(data, where):
        rows += 1
        findings.extend(rsi_findings(row, f"{where}:{line}"))
    return rows, findings, hashlib.sha256(data).hexdigest()


# ---- Remnic exports -----------------------------------------------------------------


def verify_remnic_export(root: Path, *, bundle: bytes | None = None) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """(records, findings) of one Remnic `export --format json` directory; ``records`` is the
    [{path, content}, ...] list of the bundle, in file order, empty when findings exist.

    `upgrade_pack._parse_remnic` is the authority on the manifest/bundle
    contract; its refusals are carried over verbatim as findings. The
    extra strictness here — at least one record, no empty path or
    content — is what a store wiped after signing would otherwise pass.
    ``bundle`` may carry the bytes a caller already read (the loader
    hashes them), so the export is never read twice.
    """
    where = f"{root}/"
    findings: list[dict[str, str]] = []
    manifest_path, bundle_path = root / "manifest.json", root / "bundle.json"
    if not manifest_path.is_file():
        raise Refused(f"{where}manifest.json: missing — not a Remnic json export")
    if bundle is None:
        if not bundle_path.is_file():
            raise Refused(f"{where}bundle.json: missing — not a Remnic json export")
        bundle = bundle_path.read_bytes()
    try:
        up._parse_remnic(manifest_path.read_bytes(), bundle, where)
    except up.PackError as error:
        findings.append({"kind": "remnic", "where": where,
                         "code": "manifest_mismatch", "detail": str(error)})
        return [], findings
    records = json.loads(bundle).get("records")
    if not isinstance(records, list) or not records:
        findings.append({"kind": "remnic", "where": where, "code": "no_records",
                         "detail": "the export lists no records"})
        return [], findings
    for i, record in enumerate(records, 1):
        entry_where = f"{where}records[{i}]"
        path = record.get("path") if isinstance(record, dict) else None
        content = record.get("content") if isinstance(record, dict) else None
        if not isinstance(path, str) or not path:
            findings.append({"kind": "remnic", "where": entry_where,
                             "code": "empty_path", "detail": f"path is {path!r}"})
        if not isinstance(content, str) or not content.strip():
            findings.append({"kind": "remnic", "where": entry_where,
                             "code": "empty_content", "detail": f"content is {content!r}"})
    if findings:
        return [], findings
    return records, findings


# ---- the receipt --------------------------------------------------------------------


def verify(rsi: Sequence[str | Path] = (), remnic: Sequence[str | Path] = ()) -> dict[str, Any]:
    """Verify every RSI JSONL and Remnic export; the receipt tells which refused."""
    receipt: dict[str, Any] = {"schema": SCHEMA, "ok": True,
                               "rsi": {"files": {}, "rows": 0, "findings": []},
                               "remnic": {"files": {}, "records": 0, "findings": []}}
    findings: list[dict[str, str]] = []
    for raw in rsi:
        path = Path(raw)
        rows, row_findings, digest = verify_rsi_jsonl(path)
        receipt["rsi"]["files"][str(path)] = digest
        receipt["rsi"]["rows"] += rows
        findings.extend(row_findings)
    for raw in remnic:
        path = Path(raw)
        records, record_findings = verify_remnic_export(path)
        receipt["remnic"]["files"][str(path)] = hashlib.sha256(
            (path / "bundle.json").read_bytes()).hexdigest()
        receipt["remnic"]["records"] += len(records)
        findings.extend(record_findings)
    receipt["rsi"]["findings"] = [f for f in findings if f["kind"] == "rsi"]
    receipt["remnic"]["findings"] = [f for f in findings if f["kind"] == "remnic"]
    receipt["findings"] = findings
    receipt["ok"] = not findings
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Verify RSI and Remnic traces locally; refuse a mutated trace, never train on one")
    ap.add_argument("--rsi", nargs="*", default=[], metavar="PATH",
                    help="RSI-3 attempt JSONL files")
    ap.add_argument("--remnic", nargs="*", default=[], metavar="DIR",
                    help="Remnic `export --format json` directories")
    args = ap.parse_args(argv)
    if not args.rsi and not args.remnic:
        ap.error("give at least one --rsi or --remnic input")
    try:
        receipt = verify(args.rsi, args.remnic)
    except (OSError, ValueError) as error:  # Refused, and a file that is not UTF-8
        print(json.dumps({"schema": SCHEMA, "ok": False, "refused": str(error)}))
        return 2
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
