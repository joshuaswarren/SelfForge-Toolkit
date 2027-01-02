#!/usr/bin/env python3
"""Zero-contamination trace loader: kernel, inference, RSI and Remnic traces against a training set.

For Inkling 2 Small: load the traces a run will draw on, and refuse the set when any trace also
appears in the training set. Four kinds, each with its own flag, so every row is checked against
the shape its kind promises:

  --kernel      verified kernel traces, JSONL: schema selfforge-rsi3-verified-trace/* with
                ``verified`` true, or selfforge-apple-rsi3-trace/* with ``verdict`` pass
  --inference   inference pairs, JSONL: ``prompt`` and ``response`` (lxe-inference-technique-pair/1)
  --rsi         RSI-3 attempts, JSONL: every row must clear the local trace verifier
                (``trace_verifier.rsi_findings``): non-empty ``prompt``/``source``, a verdict the
                loop writes, and a pass that finished with ``finish_reason: stop`` — a mutated row
                refuses the load
  --remnic      a Remnic ``export --format json`` directory (manifest.json + bundle.json); every
                record must match the SHA-256 and size its manifest lists, or the export is refused
                (verified through ``trace_verifier.verify_remnic_export``)

The check. The training set (``--train``, JSONL files or directories, read recursively) and every
trace are hashed the same way. Each text of a row is normalized (Unicode NFKC, lowercase,
whitespace collapsed) and hashed in every 13-word window, the hygiene gate's n-gram. The texts are
the fields ``gen8_dataset_hygiene.row_docs`` names (messages, the named text fields) and any other
string value of 13 words or more, so a leak in a field the hygiene gate does not name is still a
leak. A text under 13 words has no window and is not hashed: such values (``ref_impl``, a one-word
answer) are labels that unrelated rows share. A row id (``task_id``, ``task``, ``id``) is compared
as it is. Nothing is redacted or dropped. A trace is contamination on any of these:

- a shared id, never excused: an id that many rows share is a task with many attempts, not boilerplate;
- a shared window that is rare, carried by fewer than BOILERPLATE_ROWS (10) distinct training rows.
  A window that the training set repeats across many distinct rows is boilerplate, a prompt
  contract that every attempt carries; a row that shares only such windows is counted apart
  (``boilerplate_rows``) and passes. Training rows with the same windows count once, so exact
  copies cannot hide an answer (``distinct_texts`` in the receipt). A contract that fewer than ten
  such training rows carry is reported: from the hashes alone it is the same shape as an answer
  that ten traces repeat;
- containment: MIN_CONTAINMENT (0.5) or more of the trace's windows are in the training set.
  Carrier count alone cannot tell a contract from a family of near-identical kernels, whose common
  windows many rows carry; the share of the trace can. On this repository's data, every kernel
  trace whose code is embedded in a training row shows 1.00 against that corpus, and the traces of
  a family the corpus leaves out show 0.00.

    python3 scripts/clean_trace_loader.py --kernel wins.jsonl --inference pairs.jsonl \\
        --rsi attempts.jsonl --remnic memory/ --train corpus/

Exit 0 when every trace is clean, 1 when some overlap the training set, 2 on bad input. One JSON
object on stdout. Stdlib only.

Limits
- Punctuation is significant, and a paraphrase is a different text. Folding punctuation was
  measured and rejected: on the 894-row inference corpus it raises the rows that share a window
  with an unrelated row from 29 to 256, because prompt templates collapse onto each other.
- A text under 13 words is not hashed. A trace made only of such texts is counted under
  ``unscreened``, and nothing about its text is asserted. ``gen8_dataset_hygiene.py`` has the
  near-duplicate search for finer matching.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gen8_dataset_hygiene as hygiene  # noqa: E402
import prepare_corpus as pc  # noqa: E402
import trace_verifier as tv  # noqa: E402

SCHEMA = "selfforge-clean-trace-loader/1"
KERNEL_SCHEMAS = ("selfforge-rsi3-verified-trace/", "selfforge-apple-rsi3-trace/")
BOILERPLATE_ROWS = 10  # a window this many distinct training rows carry is boilerplate, not a leak
MIN_CONTAINMENT = 0.5  # this share of a trace's windows in the training set is contamination, common or not
HELP = {
    "kernel": "JSONL of verified kernel traces: verified true, or verdict pass",
    "inference": "JSONL of inference pairs: prompt and response",
    "rsi": "JSONL of RSI-3 attempts: prompt and source",
    "remnic": "a Remnic `export --format json` directory: manifest.json and bundle.json",
}
KINDS = tuple(HELP)
REQUIRED = {"inference": ("prompt", "response")}
TRACE_ID_KEYS = ("trace_id", "id", "task_id", "task")
_REMNIC_RECORD_RE = re.compile(r"(?:the record |bundle\.json: )'([^']+)'")


class Refused(ValueError):
    """The input is not what the flags say it is, or there is nothing to check."""

    def __init__(self, message: str, *, offending_trace_ids: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.offending_trace_ids: tuple[str, ...] = tuple(dict.fromkeys(offending_trace_ids))


def trace_id_for_row(row: Mapping[str, Any], where: str, line: int) -> str:
    """Stable identifier naming an offending trace row, falling back to ``where:line``."""
    for key in TRACE_ID_KEYS:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, int) and not isinstance(val, bool):
            return str(val)
    return f"{where}:{line}"


def _remnic_finding_ids(findings: Sequence[Mapping[str, str]]) -> list[str]:
    ids: list[str] = []
    for finding in findings:
        detail = finding.get("detail", "")
        match = _REMNIC_RECORD_RE.search(detail)
        if match:
            ids.append(match.group(1))
        elif finding.get("where"):
            ids.append(finding["where"])
    return ids


# ---- hashes ------------------------------------------------------------------------


def _sha(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()


def normalize(text: str) -> str:
    """NFKC, then the hygiene gate's normalization, so a fullwidth or ligature copy of a text hashes as the text."""
    return pc.norm_text(unicodedata.normalize("NFKC", text))


def doc_hashes(text: str) -> set[bytes]:
    """Each 13-word window of the normalized text. ``word_ngrams`` yields a shorter text as one window;
    that is left out."""
    norm = normalize(text)
    return {_sha(" ".join(window)) for window in pc.word_ngrams(norm, hygiene.DEFAULT_NGRAM)
            if len(window) == hygiene.DEFAULT_NGRAM}


class Training(NamedTuple):
    """What a training set leaves for the check."""
    carried: Counter[bytes]  # how many training rows of distinct text carry each window; an exact copy counts once
    ids: frozenset[str]      # every id of every training row
    receipt: dict[str, Any]


def row_hashes(row: Mapping[str, Any]) -> set[bytes]:
    """The named text fields, and every other string value long enough to hold a window. A shorter
    unlisted value is a label, shared by unrelated rows, and is not hashed."""
    hashes: set[bytes] = set()
    docs = hygiene.row_docs(row)
    listed = set(docs)
    docs += [leaf for leaf in hygiene._leaves(row)
             if len(leaf.split()) >= hygiene.DEFAULT_NGRAM and leaf not in listed]
    for doc in docs:
        hashes |= doc_hashes(doc)
    return hashes


def set_sha256(hashes: Collection[bytes]) -> str:
    return hashlib.sha256(b"".join(sorted(hashes))).hexdigest()


# ---- inputs -------------------------------------------------------------------------


def jsonl_rows(data: bytes, where: str) -> Iterator[tuple[int, Mapping[str, Any]]]:
    """(line, object) of every JSON object in the bytes of a JSONL file; anything else refuses the file.
    Lines split on ``\\n`` alone: a JSON string may hold a raw U+2028, which ``str.splitlines`` cuts."""
    for line, raw in enumerate(data.decode("utf-8").split("\n"), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except ValueError as error:
            raise Refused(f"{where}:{line}: not JSON: {error}") from None
        if not isinstance(row, dict):
            raise Refused(f"{where}:{line}: not a JSON object")
        yield line, row


def remnic_rows(root: Path, bundle: bytes) -> Iterator[tuple[int, dict[str, str]]]:
    """(record, {id: path, text: content}) of a Remnic json export, once the local verifier has checked
    every record against the manifest's SHA-256 and size."""
    try:
        records, findings = tv.verify_remnic_export(root, bundle=bundle)
    except tv.Refused as error:
        raise Refused(str(error)) from None
    if findings:
        raise Refused(
            f"{root}/: {findings[0]['code']}: {findings[0]['detail']}",
            offending_trace_ids=_remnic_finding_ids(findings),
        )
    for i, record in enumerate(records, 1):
        yield i, {"id": record["path"], "text": record["content"]}


def source(path: Path, kind: str) -> tuple[bytes, Iterable[tuple[int, Mapping[str, Any]]]]:
    """The bytes of one input, to hash for the receipt, and its rows. Each file is read once: on a busy
    host the reads cost more than the hashing."""
    if kind == "remnic":
        bundle = (path / "bundle.json").read_bytes()
        return bundle, remnic_rows(path, bundle)
    data = path.read_bytes()
    return data, jsonl_rows(data, str(path))


def _files(paths: Sequence[str], *, remnic: bool = False) -> list[Path]:
    """Globs to files. A directory is its *.jsonl files at any depth, except a Remnic export, which is the
    directory itself."""
    out: list[Path] = []
    for path in hygiene._expand(paths):
        if not path.is_dir() or remnic:
            out.append(path)
        else:
            out.extend(sorted(path.rglob("*.jsonl")))
    return out


def kind_problem(kind: str, row: Mapping[str, Any], where: str = "") -> str | None:
    """Why a row does not have the shape its kind promises, or None. Remnic rows are shaped by their manifest."""
    if kind == "kernel":
        schema = row.get("schema")
        if not isinstance(schema, str) or not schema.startswith(KERNEL_SCHEMAS):
            return "kernel trace is not a verified trace schema"
        return None if row.get("verified") is True or row.get("verdict") == "pass" else "kernel trace is not verified"
    if kind == "rsi":
        findings = tv.rsi_findings(row, where)
        return f"rsi trace fails the local verifier: {findings[0]['code']}: {findings[0]['detail']}" \
            if findings else None
    missing = [key for key in REQUIRED.get(kind, ()) if not isinstance(row.get(key), str)]
    return f"{kind} trace has no {missing[0]}" if missing else None


# ---- the gate -----------------------------------------------------------------------


class Checked(NamedTuple):
    """What one input left after the check."""
    rows: int
    unscreened: int
    overlaps: list[dict[str, Any]]
    boilerplate: int
    offending_ids: list[str] = []


def check(rows: Iterable[tuple[int, Mapping[str, Any]]], where: str, kind: str, train: Training,
          *, clean: list[Mapping[str, Any]] | None = None) -> Checked:
    """Optionally retain screened, non-overlapping rows from the exact bytes audited."""
    read, unscreened, overlaps, boilerplate, offending_ids = 0, 0, [], 0, []
    for line, row in rows:
        problem = kind_problem(kind, row, f"{where}:{line}")
        if problem:
            raise Refused(
                f"{where}:{line}: {problem}",
                offending_trace_ids=(trace_id_for_row(row, where, line),),
            )
        read += 1
        ids = sorted(hygiene.row_ids(row) & train.ids)
        windows = row_hashes(row)
        if not windows:
            unscreened += 1
        common = windows & train.carried.keys()
        rare = {h for h in common if train.carried[h] < BOILERPLATE_ROWS}
        containment = len(common) / len(windows) if windows else 0.0
        if ids or rare or containment >= MIN_CONTAINMENT:
            offending_ids.append(trace_id_for_row(row, where, line))
            overlaps.append({"file": where, "line": line, "ids": ids, "shared": len(rare),
                             "containment": round(containment, 4), "sample": min(rare).hex() if rare else None})
            continue
        if common:
            boilerplate += 1
        if windows and clean is not None:
            clean.append(row)
    return Checked(read, unscreened, overlaps, boilerplate, offending_ids)


def train_hashes(paths: Sequence[str]) -> Training:
    """The training set's ids and per-window counts over its rows of distinct text, and its receipt. No text
    would pass every trace, so it refuses."""
    carried: Counter[bytes] = Counter()
    seen: set[str] = set()  # the digest of each row counted so far
    ids: set[str] = set()
    files, rows = {}, 0
    for path in _files(paths):
        data = path.read_bytes()
        files[str(path)] = hashlib.sha256(data).hexdigest()
        for _, row in jsonl_rows(data, str(path)):
            rows += 1
            ids |= hygiene.row_ids(row)
            windows = row_hashes(row)
            digest = set_sha256(windows)
            if digest not in seen:  # the same windows as a row already counted
                seen.add(digest)
                carried.update(windows)
    if not carried:
        raise Refused(f"the training set {sorted(files)} holds no text: it would pass every trace")
    return Training(carried, frozenset(ids),
                    {"files": files, "rows": rows, "distinct_texts": len(seen),
                     "hashes": len(carried), "sha256": set_sha256(carried)})


def load(inputs: Mapping[str, Sequence[str]], train_paths: Sequence[str]) -> dict[str, Any]:
    """The receipt of one run. ``inputs`` maps each kind to the paths given for it."""
    return screen(inputs, train_hashes(train_paths))


def screen(inputs: Mapping[str, Sequence[str]], train: Training, *,
           clean: list[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Audit against one training snapshot. Only use the collected rows after the full scan succeeds."""
    kinds: dict[str, Any] = {}
    all_offending: set[str] = set()
    for kind, paths in inputs.items():
        files, total = {}, Checked(0, 0, [], 0, [])
        for path in _files(paths, remnic=kind == "remnic"):
            data, rows = source(path, kind)
            files[str(path)] = hashlib.sha256(data).hexdigest()
            found = check(rows, str(path), kind, train, clean=clean)
            total = Checked(
                total.rows + found.rows,
                total.unscreened + found.unscreened,
                total.overlaps + found.overlaps,
                total.boilerplate + found.boilerplate,
                total.offending_ids + found.offending_ids,
            )
        if not total.rows:
            raise Refused(f"no {kind} traces in {sorted(files)}")
        offending = sorted(set(total.offending_ids))
        all_offending.update(offending)
        kinds[kind] = {"files": files, "rows": total.rows, "unscreened": total.unscreened,
                       "overlaps": total.overlaps, "offending_trace_ids": offending,
                       "boilerplate_rows": total.boilerplate}
    overlapping = sum(len(k["overlaps"]) for k in kinds.values())
    if not overlapping and all(k["rows"] == k["unscreened"] for k in kinds.values()):
        raise Refused("no trace has a text of 13 words or more: there is nothing to check")
    return {"schema": SCHEMA, "ok": not overlapping, "boilerplate_min_rows": BOILERPLATE_ROWS,
            "min_containment": MIN_CONTAINMENT, "train": train.receipt, "kinds": kinds,
            "read": sum(k["rows"] for k in kinds.values()), "overlapping": overlapping,
            "offending_trace_ids": sorted(all_offending)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Load kernel, inference, RSI and Remnic traces; refuse any that the training set also holds")
    for kind in KINDS:
        ap.add_argument(f"--{kind}", nargs="*", default=[], metavar="PATH", help=HELP[kind])
    ap.add_argument("--train", nargs="+", required=True, metavar="PATH",
                    help="the training set: JSONL files or directories, read recursively")
    args = ap.parse_args(argv)
    inputs = {kind: getattr(args, kind) for kind in KINDS if getattr(args, kind)}
    if not inputs:
        ap.error("give at least one trace kind")
    try:
        report = load(inputs, args.train)
    except (OSError, ValueError) as error:  # Refused, and a file that is not UTF-8
        offending = list(error.offending_trace_ids) if isinstance(error, Refused) else []
        print(json.dumps({"schema": SCHEMA, "ok": False, "refused": str(error), "offending_trace_ids": offending}))
        return 2
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
