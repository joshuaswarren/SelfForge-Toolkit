#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["tokenizers==0.23.3"]
# ///
"""The whole swap replay, one swap per entry of data/base-model-manifest.json, in one command (G07).

    uv run scripts/swap_replay_gate.py --out parity.json

Exports the frozen reference to a pack, fetches each manifest model's pinned tokenizer (kept in
--tokenizer-dir, checked by SHA-256 on every run), replays the pack under all of them with
selfforge/swap_replay.py and writes that receipt with a `gate` block added. The block names the commit
under test and gives each swap's passed and total counts for workflow evals, failure datasets and Remnic
memory recall. `aggregate.suites` has one verdict per suite over all swaps.

`python3 -m selfforge.swap_replay` exits 0 on parity, which a reproduced frozen failure satisfies. This
command also needs every eval, failure record and recall probe to pass on every swap, every suite to
have the inputs and counts frozen in data/swap-replay-gate/baseline.json, and every swap frozen there to run.

No model is run. The `gate` reference is curated, with three verdicts corrected; `original` is the
same suite before that correction and must fail at 155/158. The models' own answers are measured by
.github/workflows/swap-live-replay.yml.

Exit 0: 100% on every swap, as frozen. 1: refused, reason on stderr, no receipt. 2: wrong arguments. 4: the replay
ran and something is missing, below 100% or not what the baseline froze; the receipt is still written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from selfforge import swap_replay as sr  # noqa: E402
from selfforge import swap_tokens  # noqa: E402
from selfforge import upgrade_pack as up  # noqa: E402

DATA = ROOT / "data"
PROBES = DATA / "swap-replay" / "recall-probes.jsonl"
# name -> (request, the directory its paths start from)
REFERENCES = {
    "gate": (DATA / "swap-replay-gate" / "request-workflows.json", DATA),
    "original": (DATA / "swap-replay" / "request.json", DATA / "swap-replay"),
}
# The swaps, in order: a base-model drop is a new entry in the manifest.
MANIFEST = DATA / "base-model-manifest.json"
MANIFEST_SCHEMA = "selfforge/base-model-manifest/v1"
# When frozen: the swaps that ran, how many texts each tokenized, what every suite of the gate reference gave,
# and the digests of what it was given.
BASELINE = DATA / "swap-replay-gate" / "baseline.json"
BASELINE_SCHEMA = "selfforge/swap-replay-baseline/v1"
COUNTS = ("passed", "failed", "total")
# What every swap has to replay: receipt key -> (suite kind, the replay's parity for it, label on stderr).
SUITES = {
    "workflow_evals": ("workflow_eval", "evals_parity", "workflow evals"),
    "failure_datasets": ("failure_dataset", "failures_parity", "failure records"),
    "memory_recall": ("memory_recall", "memory_parity", "recall probes"),
}
KINDS = {kind for kind, _, _ in SUITES.values()}


def tested_commit(root: Path = ROOT) -> tuple[str, list[str]]:
    """The commit checked out at `root`, and the tracked files that differ from it."""
    def git(*arguments: str) -> str:
        return subprocess.run(["git", "-C", str(root), *arguments], capture_output=True, text=True, check=True).stdout
    try:
        # An export unpacked inside another repository must not be given that repository's commit.
        if Path(git("rev-parse", "--show-toplevel").rstrip("\n")).resolve() != root.resolve():
            raise up.PackError(f"{root} is not the top of a git checkout, so the receipt cannot name the commit under test")
        commit = git("rev-parse", "--verify", "HEAD^{commit}").strip()
        return commit, [name for name in git("diff", "--name-only", "-z", "HEAD").split("\0") if name]
    except subprocess.CalledProcessError as error:
        raise up.PackError(f"the receipt cannot name the commit under test: {error.stderr.strip()}") from error


def load_models(path: Path) -> dict[str, tuple[str, str, str]]:
    """model -> (tokenizer file name, URL, SHA-256) of each manifest entry; refuses one the replay cannot check."""
    manifest = up._loads(path.read_bytes(), str(path))  # strict: a second `models` key would hide the first
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise up.PackError(f"{path}: schema is {manifest.get('schema')!r}, not {MANIFEST_SCHEMA!r}")
    models: dict[str, tuple[str, str, str]] = {}
    for entry in manifest["models"]:
        model, pin = entry["id"], entry["tokenizer"]
        name, url, digest = pin["file"], pin["url"], pin["sha256"]
        known = swap_tokens.canonical(model)
        if known not in swap_tokens.MODELS:
            raise up.PackError(f"{path}: {model!r} has no token layout in selfforge/swap_tokens.py, so its replay "
                               "would pass without tokenizing anything; add the layout with the manifest entry")
        if known in map(swap_tokens.canonical, models):
            raise up.PackError(f"{path}: {model!r} is listed twice")
        if Path(name).name != name or name in [other for other, _, _ in models.values()]:
            raise up.PackError(f"{path}: {model!r}: tokenizer file {name!r} is not a file name of its own")
        models[model] = (name, url, digest)
    if len(models) < 2:
        raise up.PackError(f"{path}: {len(models)} base model(s), a swap replay needs at least 2")
    return models


def suite_inputs(manifest: dict[str, Any], probes: bytes) -> dict[tuple[str, str], dict[str, str]]:
    """(kind, suite) -> the digests of everything that decides its result, from a verified pack's manifest."""
    inputs: dict[tuple[str, str], dict[str, str]] = {}
    for suite in manifest["eval_suites"]:
        inputs["workflow_eval", suite["id"]] = {"suite": suite["content_sha256"]}
    for reference in manifest["baselines"]:
        inputs["workflow_eval", reference["suite"]][f"reference {reference['id']}"] = reference["content_sha256"]
    for dataset in manifest["failure_datasets"]:
        inputs["failure_dataset", dataset["id"]] = {"records": dataset["content_sha256"]}
    for snapshot in manifest["memory_snapshots"]:
        # The probes are not in the pack, so its own digest does not cover them.
        inputs["memory_recall", snapshot["id"]] = {"snapshot": snapshot["content_sha256"],
                                                   "probes": hashlib.sha256(probes).hexdigest()}
    return inputs


def deviations(receipt: dict[str, Any], inputs: dict[tuple[str, str], dict[str, str]],
               baseline: dict[str, Any]) -> list[str]:
    """One line per swap or suite and cause that is not what the baseline froze. More passes is a deviation too."""
    if baseline.get("schema") != BASELINE_SCHEMA or not baseline["suites"] or not baseline["swaps"]:
        raise up.PackError(f"{BASELINE}: not a {BASELINE_SCHEMA} baseline with suites and swaps")
    # A suite taken out of both the request and the baseline would leave nothing to compare.
    if missing := KINDS - {suite["kind"] for suite in baseline["suites"]}:
        raise up.PackError(f"{BASELINE}: freezes no {' or '.join(sorted(missing))} suite; every kind is required")
    frozen = {(suite["kind"], suite["suite"]): suite for suite in baseline["suites"]}
    # A new swap is welcome; one that is gone took all its suites with it.
    replayed = {entry["model"] for entry in receipt["swaps"]}
    found = [f"{model}: no suite was replayed, the frozen baseline has this swap"
             for model in baseline["swaps"] if model not in replayed]
    for kind, suite in sorted(frozen.keys() | inputs.keys()):
        now = inputs.get((kind, suite), {})
        then = frozen.get((kind, suite), {}).get("inputs", {})
        found += [f"{kind} suite {suite}: {part} SHA-256 is {now.get(part)}, the frozen baseline has {then.get(part)}"
                  for part in sorted(now.keys() | then.keys()) if now.get(part) != then.get(part)]
    for entry in receipt["swaps"]:
        # A suite replayed without the swap's tokenizer has the right counts, but too few texts.
        if (texts := entry["tokenization"]["texts"]) != baseline["texts"]:
            found.append(f"{entry['model']}: {texts} texts went through its tokenizer, "
                         f"the frozen baseline has {baseline['texts']}")
        ran = {(suite["kind"], suite["suite"]): suite for suite in entry["suites"]}
        for kind, suite in sorted(frozen.keys() | ran.keys()):
            now, then = ([counts[key] for key in COUNTS] if counts else None
                         for counts in (ran.get((kind, suite)), frozen.get((kind, suite))))
            if now != then:
                found.append(f"{entry['model']} {kind} suite {suite}: passed/failed/total is {now}, "
                             f"the frozen baseline has {then}")
    return found


def fetch_tokenizers(folder: Path, models: dict[str, tuple[str, str, str]]) -> dict[str, str]:
    """Each swap model's tokenizer.json in `folder`, downloaded when absent, refused on another digest."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for model, (name, url, want) in models.items():
        path = folder / name
        present = path.exists()
        if present:
            data = path.read_bytes()
        else:
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            raise up.PackError(f"{path if present else url}: SHA-256 is {got}, the pinned tokenizer is {want}")
        if not present:
            partial = path.with_name(f"{name}.{os.getpid()}.part")
            partial.write_bytes(data)
            partial.replace(path)
        paths[model] = str(path)
    return paths


def replayed_suites(swaps: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """(kind, suite) of every suite with at least one case on some swap in `swaps`."""
    return {(suite["kind"], suite["suite"]) for entry in swaps for suite in entry["suites"] if suite["total"] > 0}


def swap_counts(receipt: dict[str, Any], required: Iterable[str]) -> list[dict[str, Any]]:
    """Passed, total and parity per swap in `required` and entry of SUITES; None where a suite was not replayed."""
    ran = {entry["model"]: entry for entry in receipt["swaps"]}
    every = replayed_suites(receipt["swaps"])
    table = []
    for model in required:
        entry = ran.get(model, {"suites": [], "pass": False})
        row: dict[str, Any] = {}
        # The sum over a kind would hide that one of its suites did not run on this swap.
        absent = {kind for kind, _ in every - replayed_suites([entry])}
        for key, (kind, parity, _) in SUITES.items():
            suites = [suite for suite in entry["suites"] if suite["kind"] == kind]
            total = sum(suite["total"] for suite in suites)
            row[key] = {"passed": sum(suite["passed"] for suite in suites), "total": total,
                        "parity": entry[parity]} if total and kind not in absent else None
        complete = all(counts and counts["passed"] == counts["total"] and counts["parity"] == 1.0
                       for counts in row.values())
        table.append({"model": model, **row, "pass": entry["pass"] and complete})
    return table


def verified_swaps(receipt: dict[str, Any]) -> list[str]:
    """The swaps at parity on which every eval, failure record and recall probe also passed."""
    cases, every = receipt["evals"]["cases"], replayed_suites(receipt["swaps"])
    return [entry["model"] for entry in receipt["swaps"]
            if entry["pass"] and entry["tokenization"]["evals"] and entry["tokenization"]["evals"]["passed"] == cases
            == entry["tokenization"]["evals"]["cases"] > 0
            and replayed_suites([entry]) == every and {kind for kind, _ in every} >= KINDS
            and all(suite["failed"] == 0 and suite["passed"] == suite["total"] > 0 for suite in entry["suites"])]


def full_pass(receipt: dict[str, Any], models: Iterable[str]) -> bool:
    """Exactly the swaps in `models` ran, and every one is verified."""
    return ([entry["model"] for entry in receipt["swaps"]] == verified_swaps(receipt) == list(models)
            and receipt["aggregate"]["passed"] == receipt["aggregate"]["total"])


def run_gate(reference: str, tokenizer_dir: Path, created_at: str | None = None) -> dict[str, Any]:
    """The swap-replay receipt for `reference` under every swap in MANIFEST, with a `gate` block."""
    request_path, base = REFERENCES[reference]
    request = json.loads(request_path.read_text(encoding="utf-8"))
    commit, changed = tested_commit()
    models = load_models(MANIFEST)
    baseline = up._loads(BASELINE.read_bytes(), str(BASELINE))
    required = list(dict.fromkeys([*models, *baseline["swaps"]]))
    probes = PROBES.read_bytes()
    tokenizers = fetch_tokenizers(tokenizer_dir, models)
    with tempfile.TemporaryDirectory(prefix="swap-replay-gate-") as scratch:
        pack = Path(scratch) / "g07.tar"
        up.export_pack(request, pack, base=base)
        receipt = sr.replay_pack(pack, list(models), PROBES, created_at, True, tokenizers)
        inputs = suite_inputs(up.verify_pack(pack).manifest, probes)
    receipt["pack"]["path"] = pack.name  # the scratch directory is gone
    # The original reference is the pass-rate control: it has to fail on its 155/158 alone.
    found = deviations(receipt, inputs, baseline) if reference == "gate" else None
    swaps = swap_counts(receipt, required)
    receipt["gate"] = {
        "commit": commit,
        "uncommitted_changes": changed,
        "reference": reference,
        "request": request_path.relative_to(ROOT).as_posix(),
        "reference_descriptions": [entry["description"] for entry in request["baselines"]],
        "models_run": False,
        "required_pass_rate": 1.0,
        "required_swaps": len(required),
        "verified_swaps": len(verified_swaps(receipt)),
        "swaps": swaps,
        "baseline_deviations": found,
        "pass": (full_pass(receipt, required) and all(swap["pass"] for swap in swaps)
                 and all(suite["pass"] for suite in receipt["aggregate"]["suites"]) and not found),
    }
    return receipt


def main(argv: list[str] | None = None) -> int:
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "selfforge" / "swap-tokenizers"
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--out", type=Path, help="write the receipt here instead of to stdout")
    parser.add_argument("--reference", choices=REFERENCES, default="gate",
                        help="gate (default) must pass; original is the negative control, 155/158")
    parser.add_argument("--tokenizer-dir", type=Path, default=cache,
                        help="holds the tokenizer files the base-model manifest names; absent files are "
                             "downloaded (default: %(default)s)")
    parser.add_argument("--created-at", help="UTC, as 2026-12-24T20:00:00Z; pins the receipt (default: now)")
    arguments = parser.parse_args(argv)
    try:
        if arguments.out:
            arguments.out.unlink(missing_ok=True)  # a refused run must not leave an earlier receipt behind
        receipt = run_gate(arguments.reference, arguments.tokenizer_dir, arguments.created_at)
        text = json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
        if arguments.out:
            arguments.out.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    except Exception as error:  # noqa: BLE001 - an unforeseen error must not read as a pass
        print(f"REFUSED: {type(error).__name__}: {error}", file=sys.stderr)
        return sr.EXIT_REFUSED
    for swap in receipt["gate"]["swaps"]:
        print(f"{swap['model']}: " + ", ".join(
            f"{label} {swap[key]['passed']}/{swap[key]['total']} (parity {swap[key]['parity']:.4f})"
            if swap[key] else f"{label} NOT REPLAYED" for key, (_, _, label) in SUITES.items()), file=sys.stderr)
    for suite in receipt["aggregate"]["suites"]:
        print(f"{suite['kind']} suite {suite['suite']} over {suite['swaps']} swaps: {suite['passed']}/{suite['total']} "
              f"passed, parity {suite['parity']:.4f}"
              + (f", BELOW 100% ON {', '.join(suite['below_parity'])}" if suite["below_parity"] else ""), file=sys.stderr)
    for line in receipt["gate"]["baseline_deviations"] or []:
        print(f"DEVIATION: {line}", file=sys.stderr)
    passed = receipt["gate"]["pass"]
    verified = receipt["gate"]["verified_swaps"]
    changed = receipt["gate"]["uncommitted_changes"]
    print(f"{'PASS' if passed else 'FAIL'}: {arguments.reference} reference, {verified}/{receipt['gate']['required_swaps']} swaps verified, "
          f"100% required on each; curated verdicts, no model was run; commit {receipt['gate']['commit']}"
          + (f" with {len(changed)} uncommitted change(s)" if changed else ""), file=sys.stderr)
    return sr.EXIT_OK if passed else sr.EXIT_PARITY_MISSED


if __name__ == "__main__":
    raise SystemExit(main())
