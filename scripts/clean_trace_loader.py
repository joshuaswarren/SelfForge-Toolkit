#!/usr/bin/env python3
"""Zero-contamination trace loader: kernel, inference, RSI and Remnic traces against a training set.

For Inkling 2 Small: load the traces a run will draw on, and refuse the set when any trace also
appears in the training set. Four kinds, each with its own flag, so every row is checked against
the shape its kind promises:

  --kernel      verified kernel traces, JSONL: selfforge-rsi3-verified-trace/* with ``verified``
                true, or selfforge-apple-rsi3-trace/1 with ``verdict`` pass
  --inference   inference pairs, JSONL: ``prompt`` and ``response`` (lxe-inference-technique-pair/1)
  --rsi         RSI-3 attempts, JSONL: ``prompt`` and ``source``
  --remnic      a Remnic ``export --format json`` directory (manifest.json + bundle.json); every
                record must match the SHA-256 and size its manifest lists, or the export is refused

The check. The training set (``--train``, JSONL files or directories) and every trace are hashed
the same way. Each text field of a row (``gen8_dataset_hygiene.row_docs``: messages, the named
text fields, else the whole row) is normalized (lowercase, whitespace collapsed) and hashed whole
and in every 13-word window, the hygiene gate's n-gram; a row id (``task_id``, ``task``, ``id``)
is hashed too. A hash on both sides is overlap: the same document, a shared window of 13 words or
more, or a shared id. Nothing is redacted or dropped; the run fails.

    python3 scripts/clean_trace_loader.py --kernel wins.jsonl --inference pairs.jsonl \\
        --rsi attempts.jsonl --remnic memory/ --train corpus/

Exit 0 when every trace is clean, 1 when some overlap the training set, 2 on bad input. One JSON
object on stdout. Stdlib only.

Limit: a training document shorter than 13 words is matched only whole, so those few words inside a
longer trace are not seen. Use ``gen8_dataset_hygiene.py`` for substring checks on short documents.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gen8_dataset_hygiene as hygiene  # noqa: E402
import prepare_corpus as pc  # noqa: E402
from selfforge import upgrade_pack as up  # noqa: E402

SCHEMA = "selfforge-clean-trace-loader/1"
HELP = {
    "kernel": "JSONL of verified kernel traces: verified true, or verdict pass",
    "inference": "JSONL of inference pairs: prompt and response",
    "rsi": "JSONL of RSI-3 attempts: prompt and source",
    "remnic": "a Remnic `export --format json` directory: manifest.json and bundle.json",
}
KINDS = tuple(HELP)
REQUIRED = {"inference": ("prompt", "response"), "rsi": ("prompt", "source")}


class Refused(ValueError):
    """The input is not what the flags say it is, or there is nothing to check."""


# ---- hashes ------------------------------------------------------------------------


def _sha(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()


def doc_hashes(text: str) -> set[bytes]:
    """The normalized document whole, and each of its 13-word windows (a shorter one is a single window)."""
    norm = pc.norm_text(text)
    if not norm:
        return set()
    return {_sha(norm), *(_sha(" ".join(window)) for window in pc.word_ngrams(norm, hygiene.DEFAULT_NGRAM))}


def row_hashes(row: Mapping[str, Any]) -> set[bytes]:
    hashes = {_sha(i) for i in hygiene.row_ids(row)}
    for doc in hygiene.row_docs(row):
        hashes |= doc_hashes(doc)
    return hashes


def set_sha256(hashes: set[bytes]) -> str:
    return hashlib.sha256(b"".join(sorted(hashes))).hexdigest()


# ---- inputs -------------------------------------------------------------------------


def jsonl_rows(path: Path) -> Iterator[tuple[int, Mapping[str, Any]]]:
    """(line, object) of every JSON object in a JSONL file; anything else refuses the file."""
    for line, raw in enumerate(path.read_text().splitlines(), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except ValueError as error:
            raise Refused(f"{path}:{line}: not JSON: {error}") from None
        if not isinstance(row, dict):
            raise Refused(f"{path}:{line}: not a JSON object")
        yield line, row


def remnic_rows(root: Path) -> Iterator[tuple[int, dict[str, str]]]:
    """(record, {id: path, text: content}) of a Remnic json export, once upgrade_pack has checked every
    record against the manifest."""
    bundle = (root / "bundle.json").read_bytes()
    try:
        up._parse_remnic((root / "manifest.json").read_bytes(), bundle, f"{root}/")
    except up.PackError as error:
        raise Refused(str(error)) from None
    for i, record in enumerate(json.loads(bundle)["records"], 1):
        yield i, {"id": record["path"], "text": record["content"]}


ROWS = {"kernel": jsonl_rows, "inference": jsonl_rows, "rsi": jsonl_rows, "remnic": remnic_rows}


def _files(paths: Sequence[str], *, remnic: bool = False) -> list[Path]:
    """Globs to files. A directory is its *.jsonl files, except a Remnic export, which is the directory itself."""
    out: list[Path] = []
    for path in hygiene._expand(paths):
        if not path.is_dir() or remnic:
            out.append(path)
        else:
            out.extend(sorted(path.glob("*.jsonl")))
    return out


def kind_problem(kind: str, row: Mapping[str, Any]) -> str | None:
    """Why a row does not have the shape its kind promises, or None. Remnic rows are shaped by their manifest."""
    if kind == "kernel":
        return None if row.get("verified") is True or row.get("verdict") == "pass" else "kernel trace is not verified"
    missing = [key for key in REQUIRED.get(kind, ()) if not isinstance(row.get(key), str)]
    return f"{kind} trace has no {missing[0]}" if missing else None


# ---- the gate -----------------------------------------------------------------------


def check(rows: Iterable[tuple[int, Mapping[str, Any]]], where: str, kind: str,
          train: set[bytes]) -> tuple[int, list[dict[str, Any]]]:
    """(rows read, overlaps) of one input against the training hashes."""
    read, overlaps = 0, []
    for line, row in rows:
        problem = kind_problem(kind, row)
        if problem:
            raise Refused(f"{where}:{line}: {problem}")
        read += 1
        shared = row_hashes(row) & train
        if shared:
            overlaps.append({"line": line, "ids": sorted(hygiene.row_ids(row)),
                             "shared": len(shared), "sample": shared.pop().hex()})
    return read, overlaps


def train_hashes(paths: Sequence[str]) -> tuple[set[bytes], dict[str, Any]]:
    """The hashes of a training set and its receipt. An empty set would pass every trace, so it refuses."""
    hashes: set[bytes] = set()
    files, rows = {}, 0
    for path in _files(paths):
        files[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        for _, row in jsonl_rows(path):
            rows += 1
            hashes |= row_hashes(row)
    if not hashes:
        raise Refused(f"the training set {sorted(files)} holds no text: it would pass every trace")
    return hashes, {"files": files, "rows": rows, "hashes": len(hashes), "sha256": set_sha256(hashes)}


def load(inputs: Mapping[str, Sequence[str]], train_paths: Sequence[str]) -> dict[str, Any]:
    """The receipt of one run. ``inputs`` maps each kind to the paths given for it."""
    train, receipt = train_hashes(train_paths)
    kinds: dict[str, Any] = {}
    for kind, paths in inputs.items():
        files, read, overlaps = {}, 0, []
        for path in _files(paths, remnic=kind == "remnic"):
            files[str(path)] = hashlib.sha256((path / "bundle.json" if kind == "remnic" else path).read_bytes()).hexdigest()
            n, hits = check(ROWS[kind](path), str(path), kind, train)
            read, overlaps = read + n, overlaps + hits
        if not read:
            raise Refused(f"no {kind} traces in {sorted(files)}")
        kinds[kind] = {"files": files, "rows": read, "overlaps": overlaps}
    overlapping = sum(len(k["overlaps"]) for k in kinds.values())
    return {"schema": SCHEMA, "ok": not overlapping, "train": receipt, "kinds": kinds,
            "read": sum(k["rows"] for k in kinds.values()), "overlapping": overlapping}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Load kernel, inference, RSI and Remnic traces; refuse any that the training set also holds")
    for kind in KINDS:
        ap.add_argument(f"--{kind}", nargs="*", default=[], metavar="PATH", help=HELP[kind])
    ap.add_argument("--train", nargs="+", required=True, metavar="PATH",
                    help="the training set: JSONL files or directories")
    args = ap.parse_args(argv)
    inputs = {kind: getattr(args, kind) for kind in KINDS if getattr(args, kind)}
    if not inputs:
        ap.error("give at least one trace kind")
    try:
        report = load(inputs, args.train)
    except (OSError, ValueError) as error:  # Refused, and a file that is not UTF-8
        print(json.dumps({"schema": SCHEMA, "ok": False, "refused": str(error)}))
        return 2
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
