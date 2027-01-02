#!/usr/bin/env python3
"""G21: validate the 594B Inkling 2 Small attention-only LoRA training config.

Three layers, each refusing on its own:

1. Schema. ``configs/inkling2-small-594b-attn-lora.yaml`` must satisfy
   ``specs/inkling2_small_594b_attn_lora_train_config.schema.json`` (Draft
   2020-12): all four trace sources named, attention-only LoRA scope, a
   lowercase SHA-256 per pinned file, no unknown key.
2. Agreement. The model, tier, sampling flag, budget and LoRA rank/alpha must
   equal the merged Fireworks preset (``configs/fireworks-594b-lora.toml``
   through ``selfforge.fireworks_594b``), so the two configs cannot drift
   apart, and every target module must classify as a text-attention projection
   under the release auditor (``selfforge.lora_scope``).
3. Bytes. Every pinned file hashes to its pin; every cross-receipt still names
   the SHA-256 of a file it shipped; every row of every source clears its
   kind's verifier (``scripts/clean_trace_loader.py``); the row counts, the
   13-gram split fingerprint and the zero overlap with the held-out oracle
   sets (``scripts/gen8_dataset_hygiene.py``) recompute from the checkout.
   Two planted controls must trip the oracle gate, so the zero is proven, not
   asserted.

An oracle hit is a shared 13-gram window, a task id (declared or
reserved-prefix), a short doc or code identity. The bare split-marker word
(e.g. "heldout" in an inference technique about held-out calibration) is not
leaked content: such rows are counted in the receipt as
``split_marker_only_rows`` and never refused on that signal alone, so a
reader sees them.

Exit 0 with a passing receipt, 1 otherwise. Offline; stdlib + pyyaml +
jsonschema; about a second on the committed split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import clean_trace_loader as loader  # noqa: E402
import gen8_dataset_hygiene as hygiene  # noqa: E402
import heldout_math as hmath  # noqa: E402
import jsonschema  # noqa: E402
import yaml  # noqa: E402
from selfforge import fireworks_594b  # noqa: E402
from selfforge import lora_scope  # noqa: E402

CONFIG = ROOT / "configs/inkling2-small-594b-attn-lora.yaml"
SCHEMA = ROOT / "specs/inkling2_small_594b_attn_lora_train_config.schema.json"
RECEIPT_SCHEMA = "selfforge-g21-train-config-validation/1"
TRACE_KINDS = tuple(loader.KINDS)  # kernel, inference, rsi, remnic
PRESET = "configs/fireworks-594b-lora.toml"
_CONTENT_SIGNALS = ("matched_grams", "task_id_hit", "short_doc_hit", "code_match")


class Refused(loader.Refused):
    """A G21 gate failed: the config must not be used."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_file(root: Path, rel: str) -> Path:
    """Resolve a repo-relative pin under ``root``. The schema already refused an
    absolute path or whitespace; this also refuses a ``..`` segment."""
    path = Path(rel)
    if path.is_absolute() or ".." in path.parts:
        raise Refused(f"pin must stay inside the repository: {rel}")
    return root / path


# ---- 1. the schema --------------------------------------------------------------------


def schema_errors(config: Any, schema: Mapping[str, Any]) -> list[str]:
    """Every schema violation, most specific path first, as one line each."""
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(config), key=lambda e: list(map(str, e.path)))
    return [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors]


def check_schema(config: Any, schema: Mapping[str, Any]) -> dict[str, Any]:
    jsonschema.Draft202012Validator.check_schema(schema)
    errors = schema_errors(config, schema)
    if errors:
        raise Refused("schema violations: " + "; ".join(errors[:5]))
    if tuple(config["dataset"]["sources"]) != TRACE_KINDS:
        # The schema already requires exactly these keys; this also pins their
        # order to the loader's, so the manifest reads kernel, inference, RSI, Remnic.
        raise Refused(f"dataset.sources must be exactly {TRACE_KINDS}")
    return {"schema": config["schema"], "sources": list(config["dataset"]["sources"])}


# ---- 2. agreement with the merged preset and the release auditor ----------------------


def check_preset(config: Mapping[str, Any]) -> dict[str, Any]:
    """The YAML and the TOML preset are one recipe in two files. The preset
    validates itself on load, so loading it is part of the check."""
    preset = fireworks_594b.load_config()
    lora, budget = config["lora"], config["budget"]
    pairs = (
        ("base_model", config["base_model"], preset.base_model),
        ("training_tier", config["training_tier"], preset.training_tier),
        ("sampling", config["sampling"], preset.sampling),
        ("lora.rank", lora["rank"], preset.lora_rank),
        ("lora.alpha", lora["alpha"], preset.lora_alpha),
        ("budget.max_tokens", budget["max_tokens"], preset.max_tokens),
        ("budget.tokens_per_step", budget["tokens_per_step"], preset.tokens_per_step),
        ("budget.step_timeout_seconds", budget["step_timeout_seconds"], preset.step_timeout_seconds),
    )
    for name, mine, theirs in pairs:
        # Type-strict: the schema counts 16.0 as an integer and Python counts it
        # equal to 16, but the preset refuses a float rank and so does this gate.
        if mine != theirs or type(mine) is not type(theirs):
            raise Refused(f"{name} disagrees with {PRESET}: {mine!r} here, {theirs!r} there")
    targets = list(lora["target_modules"])
    for module in targets:
        is_attention, _layer = lora_scope.classify_lora_module(f"model.layers.0.self_attn.{module}")
        if not is_attention:
            raise Refused(f"lora.target_modules {module!r} is not a text-attention projection "
                          "(selfforge.lora_scope); the scope is attention-only")
    return {"preset": PRESET, "lora": {"scope": lora["scope"], "rank": lora["rank"],
                                       "alpha": lora["alpha"], "dropout": lora["dropout"],
                                       "target_modules": targets},
            "budget": dict(budget), "sampling": config["sampling"]}


# ---- 3a. the pins and the cross-receipts ----------------------------------------------


def check_pins(config: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Every pinned file hashes to its pin, and every cross-receipt still names
    the SHA-256 of a file it shipped. Their agreement is what makes the split
    verified, not merely hashed."""
    out: dict[str, Any] = {}
    for kind, source in config["dataset"]["sources"].items():
        pinned = []
        for entry in source["files"]:
            path = repo_file(root, entry["path"])
            if not path.is_file():
                raise Refused(f"{kind}: pinned file is missing from the checkout: {entry['path']}")
            got = sha256_file(path)
            if got != entry["sha256"]:
                raise Refused(f"{kind}: {entry['path']} hashes to {got}; the config pins {entry['sha256']}")
            pinned.append(entry["sha256"])
        receipts = []
        for receipt in source.get("cross_receipts", ()):
            path = repo_file(root, receipt["path"])
            if not path.is_file():
                raise Refused(f"{kind}: cross-receipt is missing from the checkout: {receipt['path']}")
            if "sha256" in receipt and sha256_file(path) != receipt["sha256"]:
                raise Refused(f"{kind}: cross-receipt {receipt['path']} hashes to {sha256_file(path)}; "
                              f"the config pins {receipt['sha256']}")
            text = path.read_text(encoding="utf-8", errors="replace")
            if not any(digest in text for digest in pinned):
                raise Refused(f"{kind}: cross-receipt {receipt['path']} no longer names the SHA-256 "
                              "of any pinned file")
            receipts.append(receipt["path"])
        out[kind] = {"format": source["format"], "rows_pinned": source["rows"],
                     "files": [entry["path"] for entry in source["files"]],
                     "cross_receipts": receipts}
    return out


# ---- 3b. the verified split -----------------------------------------------------------


def source_dir(config: Mapping[str, Any], root: Path, kind: str) -> Path:
    """Where the loader reads a kind from. A Remnic export is its directory;
    every other kind is read file by file."""
    files = [repo_file(root, entry["path"]) for entry in config["dataset"]["sources"][kind]["files"]]
    parents = {path.parent for path in files}
    if len(parents) != 1:
        raise Refused(f"{kind}: pinned files span more than one directory")
    return parents.pop()


def load_split(config: Mapping[str, Any], root: Path) -> dict[str, list[tuple[str, dict]]]:
    """Every row of the pinned split is what its kind promises: a verified
    kernel trace, a prompt/response pair, an RSI row the local trace verifier
    clears, a Remnic record that matches its manifest. The verifier's count is
    the row count the config pins."""
    split: dict[str, list[tuple[str, dict]]] = {}
    for kind, source in config["dataset"]["sources"].items():
        rows: list[tuple[str, dict]] = []
        places = [(entry["path"], repo_file(root, entry["path"])) for entry in source["files"]] \
            if kind != "remnic" else [(str(source_dir(config, root, kind).relative_to(root)),
                                       source_dir(config, root, kind))]
        for where, path in places:
            try:
                _bytes, rows_iter = loader.source(path, kind)
                for line, row in rows_iter:
                    problem = loader.kind_problem(kind, row, f"{where}:{line}")
                    if problem:
                        raise Refused(f"{where}:{line}: {problem}")
                    rows.append((f"{where}:{line}", dict(row)))
            except loader.Refused as error:
                raise Refused(f"{where}: {error}") from None
        if len(rows) != source["rows"]:
            raise Refused(f"{kind}: the verifier counts {len(rows)} rows; the config pins {source['rows']}")
        split[kind] = rows
    return split


def split_fingerprint(split: Mapping[str, Sequence]) -> dict[str, Any]:
    """The identity of the whole split: SHA-256 over the sorted 13-gram window
    set every distinct row text carries (loader semantics, Remnic records
    included)."""
    carried: set[bytes] = set()
    seen: set[str] = set()
    rows = 0
    for kind_rows in split.values():
        for _where, row in kind_rows:
            rows += 1
            windows = loader.row_hashes(row)
            digest = loader.set_sha256(windows)
            if digest not in seen:  # the same windows as a row already counted
                seen.add(digest)
                carried |= windows
    return {"rows": rows, "distinct_texts": len(seen), "window_hashes": len(carried),
            "sha256": loader.set_sha256(carried)}


def check_split(config: Mapping[str, Any], split: Mapping[str, Sequence]) -> dict[str, Any]:
    declared = config["dataset"]["split"]
    if declared["window_ngram"] != hygiene.DEFAULT_NGRAM:
        raise Refused(f"dataset.split.window_ngram must be {hygiene.DEFAULT_NGRAM}: the fingerprint "
                      "and the oracle screen both use the hygiene gate's window")
    got = split_fingerprint(split)
    if got["rows"] != declared["total_rows"]:
        raise Refused(f"dataset.split.total_rows is {declared['total_rows']}; the split has {got['rows']}")
    if got["sha256"] != declared["fingerprint_sha256"]:
        raise Refused(f"dataset.split.fingerprint_sha256 is {declared['fingerprint_sha256']}; the split "
                      f"hashes to {got['sha256']}")
    return dict(got)


# ---- 3c. zero overlap with the held-out oracle sets -----------------------------------


def classify_hits(row: Mapping[str, Any], benches: Mapping[str, Any]) -> tuple[list[dict], list[dict]]:
    """(content hits, split-marker-only hits) for one row, by the hygiene gate's
    public ``contamination_hits``. A content hit shares a window, a task id, a
    short doc or code identity with an oracle set; a marker-only hit carries the
    bare split word and nothing else."""
    content, marker_only = [], []
    for hit in hygiene.contamination_hits(row, benches):
        if any(hit.get(signal) for signal in _CONTENT_SIGNALS):
            content.append({key: (bool(value) if key == "code_match" else value)
                            for key, value in hit.items()})
        else:
            marker_only.append({"bench": hit["bench"], "split": hit.get("split")})
    return content, marker_only


def check_zero_overlap(config: Mapping[str, Any], split: Mapping[str, Sequence]) -> dict[str, Any]:
    """Zero content overlap on every row, and two planted controls that must
    trip the same gate: a restated oracle statement shares its windows, a reused
    oracle task id shares its id."""
    audit = config["dataset"]["contamination_audit"]
    if audit["window_ngram"] != hygiene.DEFAULT_NGRAM:
        raise Refused(f"dataset.contamination_audit.window_ngram must be {hygiene.DEFAULT_NGRAM}")
    benches = hygiene.heldout_benches()
    if set(audit["oracle_sets"]) != set(benches):
        raise Refused(f"contamination_audit.oracle_sets {sorted(audit['oracle_sets'])} are not the "
                      f"held-out oracle sets the hygiene gate holds out: {sorted(benches)}")
    content: list[dict[str, Any]] = []
    marker_only: list[dict[str, Any]] = []
    for kind, rows in split.items():
        for where, row in rows:
            hits, markers = classify_hits(row, benches)
            content += [{"kind": kind, "where": where, **hit} for hit in hits]
            marker_only += [{"kind": kind, "where": where, **mark} for mark in markers]
    if content:
        first = content[0]
        raise Refused(f"{len(content)} row(s) of the trace split overlap a held-out oracle set; "
                      f"first: {first['kind']} {first['where']} -> {first['bench']} "
                      f"({first['matched_grams']} windows, ids {first['task_id_hit']})")
    controls = planted_controls(benches)
    for control in controls:
        if not control["tripped"]:
            raise Refused(f"planted control did not trip the oracle gate: {control['control']}")
    return {
        "method": audit["method"], "window_ngram": audit["window_ngram"],
        "oracle_sets": {name: {"task_ids": len(bench["ids"]), "docs": bench["docs"]}
                        for name, bench in sorted(benches.items())},
        "screened_rows": sum(len(rows) for rows in split.values()),
        "overlap_rows": 0,
        "split_marker_only_rows": len(marker_only),
        "split_marker_only": marker_only,
        "controls": controls,
    }


def planted_controls(benches: Mapping[str, Any]) -> list[dict[str, Any]]:
    suite = hmath.load_heldout_math()
    statement = next(task for task in suite if len(task.statement.split()) >= hygiene.DEFAULT_NGRAM)
    id_task = next(task for task in suite if task.task_id == "hm-001")
    cases = (
        ("restated oracle statement", {"id": "g21-control", "prompt": statement.statement,
                                       "response": statement.expected}),
        ("reused oracle task id", {"id": id_task.task_id, "prompt": "unrelated text",
                                   "response": "unrelated text"}),
    )
    controls = []
    for name, row in cases:
        hits, _markers = classify_hits(row, benches)
        controls.append({"control": name, "tripped": bool(hits),
                         "benches": sorted({hit["bench"] for hit in hits})})
    return controls


# ---- the receipt ----------------------------------------------------------------------


def validate(config: Mapping[str, Any], schema: Mapping[str, Any], root: Path,
             config_path: Path) -> dict[str, Any]:
    """Run every gate. Fail-fast: the receipt names the gate that refused."""
    receipt: dict[str, Any] = {"schema": RECEIPT_SCHEMA, "goal": "G21",
                               "config": str(config_path), "status": "fail",
                               "checks": [], "gates": {}}

    state: dict[str, Any] = {}

    def verified_rows() -> dict[str, int]:
        state["split"] = load_split(config, root)
        return {kind: len(rows) for kind, rows in state["split"].items()}

    gates = (
        ("schema", lambda: check_schema(config, schema)),
        ("preset", lambda: check_preset(config)),
        ("pins", lambda: check_pins(config, root)),
        ("verified_rows", verified_rows),
        ("split", lambda: check_split(config, state["split"])),
        ("contamination_audit", lambda: check_zero_overlap(config, state["split"])),
    )
    try:
        for name, gate in gates:
            receipt["gates"][name] = gate()
            receipt["checks"].append({"check": name, "pass": True})
    except Refused as error:
        receipt["checks"].append({"check": name, "pass": False, "detail": str(error)})
        receipt["refused"] = str(error)
        return receipt
    receipt["status"] = "pass"
    return receipt


def load_yaml(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise Refused(f"{path}: not a mapping")
    return config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--schema", type=Path, default=SCHEMA)
    ap.add_argument("--root", type=Path, default=ROOT,
                    help="repository root the pins resolve under (default: this checkout)")
    ap.add_argument("--receipt", type=Path, help="also write the JSON receipt here")
    args = ap.parse_args(argv)
    try:
        schema = json.loads(args.schema.read_text(encoding="utf-8"))
        config = load_yaml(args.config)
        receipt = validate(config, schema, args.root.resolve(), args.config)
    except (Refused, OSError, ValueError) as error:  # a missing or unreadable file refuses too
        receipt = {"schema": RECEIPT_SCHEMA, "goal": "G21", "config": str(args.config),
                   "status": "fail", "refused": str(error), "checks": []}
    text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.receipt:
        try:
            args.receipt.parent.mkdir(parents=True, exist_ok=True)
            args.receipt.write_text(text, encoding="utf-8")
        except OSError as error:  # the step promised a receipt; not writing one is a failure
            print(text, end="")
            print(f"g21-train-config: cannot write the receipt: {error}", file=sys.stderr)
            return 1
    print(text, end="")
    if receipt["status"] != "pass":
        print(f"g21-train-config: REFUSED: {receipt['refused']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
