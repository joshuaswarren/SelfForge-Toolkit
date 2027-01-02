"""Swap replay: replay a BaseModelUpgradePack under swapped base-model identities and report parity.

A pack (selfforge/upgrade_pack.py) freezes what a team carries from one base model to the next: eval
suites with recorded baseline outcomes, curated failures and regressions, and memory snapshots. A
swap replay re-derives every frozen verdict from the pack's own bytes and reports whether the
re-derivation matches what was frozen — once per swap model, in a single invocation:

    python3 -m selfforge.swap_replay pack.tar \
        --swap "meta-llama/Meta-Llama-3-8B" --swap "Qwen/Qwen2-7B" --probes recall-probes.jsonl \
        --tokenizer meta-llama/Meta-Llama-3-8B=llama3.json --tokenizer Qwen/Qwen2-7B=qwen2.json --run-graders

Exit 0: 100% parity on every swap. 1: refused (the pack, the probes or the replay evidence cannot
be read; the reason is on stderr, stdout stays empty). 2: wrong arguments. 4: the replay ran and
parity is below 1.0 on some swap — a checked failure, printed in the receipt on stdout.

What parity means here: the replay re-grades the recorded outputs the pack freezes and re-checks
the frozen failures and memory records. It runs offline against frozen bytes; it does not run any
swap model. 100% parity on every swap proves the pack's frozen evidence is self-consistent and its
replay is independent of the base-model identity — that the pack survives the swap. It is not a
claim that the models behave alike. The receipt says so ("swap_scope").

What the replay re-derives, per component kind:

- frozen workflow evals — for every baseline, the suite directory must carry exactly one grader
  module at evals/<suite>/graders/<name>.py defining `grade(output, case) -> bool`; the grader is
  code shipped by the pack and runs in this process, which only happens behind the explicit
  `--run-graders` flag: without it the replay refuses, because importing a pack's Python runs
  whatever the tar carries with the caller's rights. Every frozen result row must carry a string
  `output`; the grader's verdict on it, given the suite's case, must equal the frozen `passed`.
  A case without a recorded output, or a suite without exactly one grader, refuses the run.
- failure datasets — every record re-digests to what the manifest froze; in-pack provenance
  re-verifies against the re-read file bytes; a record naming a suite case still resolves, and that
  case must re-grade to its frozen verdict. Each swap replays the records itself: under a tokenizer a
  record also has to come back unchanged, and its case is graded on what that tokenizer returns.
- memory recall — for every Remnic snapshot (format remnic-export-json/1), every record re-verifies
  against the snapshot's own manifest, and every recall probe re-runs: a record is recalled when
  every token of the query is a substring of its path or content; the recalled paths must equal
  the probe's `expect`. A snapshot without probes is a vacuous pass, so it is refused. Each swap
  replays recall itself: under a tokenizer the query searches the store as that tokenizer returns it,
  and every record it recalls has to come back from the tokenizer unchanged.

Tokenization: a swap onto a model in swap_tokens.MODELS carries every frozen string through that model's
tokenizer (selfforge/swap_tokens.py) and grades what comes back, so its entry can miss where the
others pass. It needs `--tokenizer MODEL=tokenizer.json` and is refused without one. Any other swap model
is an input to no check: it re-derives the same frozen bytes, and its entry says
`"tokenization": null`. Swapping onto the pack's own frozen source model is refused; that is not a
swap.

Probes: JSON Lines, one object per line, exactly {"id": ..., "snapshot": ..., "query": ...,
"expect": [record paths]}. Required when the pack holds a Remnic snapshot. Opaque snapshots are not
probed — their bytes are carried, not recallable — and are named in the receipt as not replayed.
"""
from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Callable

from . import swap_tokens
from . import upgrade_pack as up

SCHEMA = "selfforge/swap-replay/v1"
EXIT_OK, EXIT_REFUSED, EXIT_PARITY_MISSED = 0, 1, 4
SWAP_SCOPE = ("pipeline replay parity: frozen evidence re-derives under each swapped base-model identity; "
              "not a claim about how any model behaves")


class SwapError(up.PackError):
    """Why a swap replay is refused."""


def _pack_members(pack: Path, listed: dict[str, dict[str, Any]]) -> dict[str, bytes]:
    """The small files the re-read pack does not keep (suite graders), each re-checked against the
    digest the manifest lists: a file whose SHA-256 is not its listed one refuses the replay."""
    root = Path(pack)
    raw: dict[str, bytes] = {}
    if root.is_dir():
        for folder, _folders, names in os.walk(root, followlinks=False):
            for name in names:
                path = (Path(folder) / name).relative_to(root).as_posix()
                if "/graders/" in "/" + path and path.endswith(".py"):
                    raw[path] = (root / path).read_bytes()
    else:
        with tarfile.open(root) as archive:
            for member in archive:
                if member.isfile() and "/graders/" in "/" + member.name and member.name.endswith(".py"):
                    stream = archive.extractfile(member)
                    if stream is not None:
                        raw[member.name] = stream.read()
    for path, data in raw.items():
        if path not in listed or up._sha(data) != listed[path]["sha256"]:
            raise SwapError(f"{pack}: {path!r} does not match its SHA-256 in the manifest")
    return raw


def _load_grader(raw: bytes, where: str) -> Callable[..., Any]:
    """Import the grader module the pack ships. It is pack code and runs in this process."""
    with tempfile.NamedTemporaryFile(suffix=".py", delete=False) as file:
        file.write(raw)
        name = file.name
    try:
        spec = importlib.util.spec_from_file_location("selfforge_swap_grader", name)
        if spec is None or spec.loader is None:
            raise SwapError(f"{where}: cannot be loaded")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except SwapError:
        raise
    except Exception as error:  # noqa: BLE001 - a grader that crashes at import refuses the replay
        raise SwapError(f"{where}: does not load ({error})") from None
    finally:
        Path(name).unlink(missing_ok=True)
    grade = getattr(module, "grade", None)
    if not callable(grade):
        raise SwapError(f"{where}: needs grade(output, case) -> bool")
    return grade


def _grader_bytes(tree: dict[str, bytes], extra: dict[str, bytes], files: dict[str, str], suite: str) -> tuple[str, bytes]:
    graders = sorted(name for name in files if name.startswith("graders/") and name.endswith(".py")
                     and "/" not in name[len("graders/"):])
    if len(graders) != 1:
        raise SwapError(f"evals/{suite}/: needs exactly one grader module under graders/, "
                        f"{'none' if not graders else str(len(graders))} shipped")
    path = f"evals/{suite}/{graders[0]}"
    raw = tree.get(path, extra.get(path))
    if raw is None:
        raise SwapError(f"{path}: is in the manifest but cannot be read")
    return path, raw


def replay_evals(report: up.Report, tree: dict[str, bytes], extra: dict[str, bytes],
                 run_graders: bool, held: dict[tuple[str, str], bool],
                 tokens: swap_tokens.SwapTokens | None = None) -> dict[str, Any]:
    """Re-grade every frozen recorded output and compare with the frozen verdict, per baseline.
    With `tokens`, the grader sees the output and the case as that tokenizer returns them.
    Fills `held`: (suite, case) -> whether every baseline's verdict on that case re-derived."""
    if not run_graders:
        raise SwapError("re-grading imports the grader modules the pack ships, which runs pack code "
                        "with the caller's rights; pass --run-graders to allow it")
    baselines_out: dict[str, Any] = {}
    cases_total = matched_total = passed_total = 0
    for entry in sorted(report.manifest["baselines"], key=lambda entry: entry["id"]):
        baseline, suite = entry["id"], entry["suite"]
        grader_path, grader_raw = _grader_bytes(tree, extra, report.files["eval_suites"][suite], suite)
        grade = _load_grader(grader_raw, grader_path)
        cases_path = next(suite_entry["cases_path"] for suite_entry in report.manifest["eval_suites"]
                          if suite_entry["id"] == suite)
        cases = {row["id"]: row for row in up._lines(tree[f"evals/{suite}/{cases_path}"], f"evals/{suite}/{cases_path}")}
        body = up._loads(tree[f"baselines/{baseline}/results.json"], f"baselines/{baseline}/results.json")
        cases_checked = cases_matched = cases_passed = 0
        mismatches = []
        for row in body["cases"]:
            case = row["id"]
            output = row.get("output")
            if not isinstance(output, str):
                raise SwapError(f"baselines/{baseline}/results.json: case {case!r} has no recorded output; "
                                "a replay cannot re-grade it")
            row_case = cases[case]
            if tokens is not None:
                output = tokens.carry(output, f"baselines/{baseline}:{case}.output")
                row_case = tokens.carry(row_case, f"evals/{suite}:{case}")
            verdict = grade(output, row_case)
            if not isinstance(verdict, bool):
                raise SwapError(f"{grader_path}: grade() returned {type(verdict).__name__}, not bool")
            cases_checked += 1
            cases_passed += verdict  # A reproduced failure is a match, not a pass.
            held[suite, case] = held.get((suite, case), True) and verdict == row["passed"]
            if verdict == row["passed"]:
                cases_matched += 1
            else:
                mismatches.append({"case": case, "frozen": row["passed"], "regraded": verdict})
        cases_total += cases_checked
        matched_total += cases_matched
        passed_total += cases_passed
        baselines_out[baseline] = {"suite": suite, "cases": cases_checked, "matched": cases_matched,
                                   "passed": cases_passed,
                                   **({"mismatches": mismatches[:20]} if mismatches else {})}
    return {"baselines": len(baselines_out), "cases": cases_total, "matched": matched_total,
            "passed": passed_total, "pass_rate": passed_total / cases_total if cases_total else None,
            "parity": matched_total / cases_total if cases_total else None, "detail": baselines_out}


def replay_failures(report: up.Report, tree: dict[str, bytes], held: dict[tuple[str, str], bool],
                    tokens: swap_tokens.SwapTokens | None = None) -> dict[str, Any]:
    """Re-derive every frozen failure record: digest, in-pack provenance, suite case resolution, and the
    verdict on the case it names (`held`, from replay_evals). With `tokens`, its text must survive too."""
    datasets_out: dict[str, Any] = {}
    records_total = passed_total = regraded = 0
    external = 0
    for dataset in sorted(report.manifest["failure_datasets"], key=lambda entry: entry["id"]):
        root = f"failures/{dataset['id']}/"
        records = up._parse_failures(tree[f"{root}records.jsonl"], f"{root}records.jsonl")
        frozen = report.failures[dataset["id"]]
        checked = passed = 0
        failing = []
        for name in sorted(records):
            record, reasons = records[name], []
            checked += 1
            if not record["provenance"]["source"].startswith("pack:"):
                external += 1
            if up._digest(record) != frozen[name]:
                reasons.append("the record no longer digests to what the manifest froze")
            provenance = record["provenance"]
            if provenance["source"].startswith("pack:"):
                file_bytes = tree.get(provenance["source"][5:])
                if file_bytes is None or up._sha(file_bytes) != provenance["sha256"]:
                    reasons.append(f"provenance SHA-256 is not that of {provenance['source']!r}")
            if "suite" in record and record["case_id"] not in report.suites.get(record["suite"], {}):
                reasons.append("names a suite or case the pack does not hold")
            elif "suite" in record and (record["suite"], record["case_id"]) in held:
                regraded += 1
                if not held[record["suite"], record["case_id"]]:
                    reasons.append(f"case {record['case_id']!r} no longer re-grades to its frozen verdict")
            if tokens is not None:
                before = len(tokens.mismatches)
                tokens.carry(record, f"failures/{dataset['id']}:{name}")
                if len(tokens.mismatches) > before:
                    reasons.append("its text does not survive the swap model's tokenizer")
            if reasons:
                failing.append({"record": name, "reasons": reasons})
            else:
                passed += 1
        records_total += checked
        passed_total += passed
        datasets_out[dataset["id"]] = {"records": checked, "passed": passed,
                                       **({"failing": failing[:20]} if failing else {})}
    return {"datasets": len(datasets_out), "records": records_total, "passed": passed_total, "regraded": regraded,
            "parity": passed_total / records_total if records_total else None, "detail": datasets_out,
            "provenance_outside_the_pack": external}


def _recall(contents: dict[str, str], query: str) -> list[str]:
    tokens = query.lower().split()  # a tokenizer can leave none; that recalls nothing, not everything
    return sorted(path for path, content in contents.items()
                  if tokens and all(token in path.lower() or token in content.lower() for token in tokens))


def parse_probes(data: bytes, where: str) -> list[dict[str, Any]]:
    """Strict probe rows: exactly {id, snapshot, query, expect}, no repeats."""
    seen, probes = set(), []
    for number, row in enumerate(up._lines(data, where), 1):
        here = f"{where} line {number}"
        if set(row) != {"id", "snapshot", "query", "expect"}:
            raise SwapError(f"{here}: a probe is exactly id, snapshot, query, expect")
        if not isinstance(row["id"], str) or not row["id"] or row["id"] in seen:
            raise SwapError(f"{here}: a probe needs an id of its own")
        if not isinstance(row["snapshot"], str) or not row["snapshot"]:
            raise SwapError(f"{here}: snapshot is not a string")
        if not isinstance(row["query"], str) or not row["query"].strip():
            raise SwapError(f"{here}: query is empty")
        if not isinstance(row["expect"], list) or not all(isinstance(path, str) and path for path in row["expect"]):
            raise SwapError(f"{here}: expect is not a list of paths")
        expect = sorted(set(row["expect"]))
        if len(expect) != len(row["expect"]):
            raise SwapError(f"{here}: expect lists a path twice")
        row["expect"] = expect
        seen.add(row["id"])
        probes.append(row)
    if not probes:
        raise SwapError(f"{where}: no probe")
    return probes


def replay_memory(report: up.Report, tree: dict[str, bytes], probes: list[dict[str, Any]] | None,
                  tokens: swap_tokens.SwapTokens | None = None) -> dict[str, Any]:
    """Re-verify Remnic snapshot records and re-run recall probes against them. With `tokens`, a probe
    searches the frozen store with its query as that tokenizer returns it, and what it recalls must survive."""
    def carry(text: str, where: str) -> tuple[str, bool]:
        if tokens is None:
            return text, True
        before = len(tokens.mismatches)
        back = tokens.carry(text, where)
        return back, len(tokens.mismatches) == before

    remnic = [snapshot for snapshot in report.manifest["memory_snapshots"] if snapshot["format"] == up.REMNIC_FORMAT]
    opaque = [snapshot["id"] for snapshot in report.manifest["memory_snapshots"] if snapshot["format"] != up.REMNIC_FORMAT]
    if remnic and probes is None:
        raise SwapError("the pack holds a Remnic snapshot; --probes is required, or the memory recall "
                        "replay would pass vacuously")
    snapshots_out: dict[str, Any] = {}
    probes_total = passed_total = 0
    for snapshot in sorted(remnic, key=lambda entry: entry["id"]):
        root = f"memory/{snapshot['id']}/"
        digest_map = up._parse_remnic(tree[f"{root}manifest.json"], tree[f"{root}bundle.json"], root)
        bundle = json.loads(tree[f"{root}bundle.json"].decode("utf-8"))
        contents = {record["path"]: record["content"] for record in bundle["records"]}
        verified = 0
        for path, content in contents.items():
            if up._sha(content.encode("utf-8")) == digest_map.get(path):
                verified += 1
        lost = {path for path, content in contents.items() if not carry(content, f"memory/{snapshot['id']}:{path}")[1]}
        mine = [probe for probe in (probes or []) if probe["snapshot"] == snapshot["id"]]
        if not mine:
            raise SwapError(f"memory/{snapshot['id']}/: no probe covers this snapshot; "
                            "a recall replay without probes would pass vacuously")
        checked = passed = 0
        failing = []
        for probe in mine:
            checked += 1
            recalled = _recall(contents, carry(probe["query"], f"probes:{probe['id']}.query")[0])
            changed = sorted(lost.intersection(recalled))
            if recalled == probe["expect"] and not changed:
                passed += 1
            else:
                failing.append({"probe": probe["id"], "expect": probe["expect"], "recalled": recalled,
                                **({"changed_by_tokenizer": changed} if changed else {})})
        probes_total += checked
        passed_total += passed
        snapshots_out[snapshot["id"]] = {"records": len(digest_map), "records_verified": verified,
                                         "probes": checked, "passed": passed,
                                         **({"failing": failing[:20]} if failing else {})}
    for probe in probes or []:
        if probe["snapshot"] not in {snapshot["id"] for snapshot in remnic}:
            raise SwapError(f"probe {probe['id']!r} names the snapshot {probe['snapshot']!r}, "
                            "which the pack does not hold as a Remnic export")
    return {"snapshots": len(snapshots_out), "probes": probes_total, "passed": passed_total,
            "parity": passed_total / probes_total if probes_total else None,
            "detail": snapshots_out, "not_replayed": {"opaque_snapshots": opaque}}


def replay_tokens(report: up.Report, tree: dict[str, bytes], extra: dict[str, bytes],
                  probes: list[dict[str, Any]] | None, tokens: swap_tokens.SwapTokens) -> dict[str, Any]:
    """Replay evals, failure records and memory recall through the swap model's tokenizer."""
    held: dict[tuple[str, str], bool] = {}
    evals = replay_evals(report, tree, extra, True, held, tokens) if report.manifest["baselines"] else None
    failures = replay_failures(report, tree, held, tokens) if report.manifest["failure_datasets"] else None
    memory = replay_memory(report, tree, probes, tokens)
    return {**tokens.report(), "evals": evals, "failures": failures, "memory": memory}


def suite_counts(evals: dict[str, Any], failures: dict[str, Any], memory: dict[str, Any]) -> list[dict[str, Any]]:
    """Pass and fail counts and parity of one swap per eval suite, failure dataset and memory snapshot.
    Baselines of the same eval suite are summed. A reproduced frozen eval failure counts as failed, at parity."""
    counts: dict[tuple[str, str], list[int]] = {}
    for kind, part, total_key in (("workflow_eval", evals, "cases"), ("failure_dataset", failures, "records"),
                                  ("memory_recall", memory, "probes")):
        for name, detail in part["detail"].items():
            count = counts.setdefault((kind, detail.get("suite", name)), [0, 0, 0])
            count[0] += detail["passed"]
            count[1] += detail[total_key]
            count[2] += detail.get("matched", detail["passed"])
    return [{"kind": kind, "suite": suite, "passed": passed, "failed": total - passed, "total": total,
             "parity": matched / total if total else None}
            for (kind, suite), (passed, total, matched) in counts.items()]


def aggregate_suites(swaps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One verdict per suite over all swaps. Like a swap's, `pass` means parity 1.0, here on every swap;
    `below_parity` names the swaps that missed it, or replayed no case of the suite. `swaps` counts those that ran it."""
    verdicts = []
    for kind, name in dict.fromkeys((suite["kind"], suite["suite"]) for swap in swaps for suite in swap["suites"]):
        ran = [next((suite for suite in swap["suites"] if (suite["kind"], suite["suite"]) == (kind, name)), None)
               for swap in swaps]
        parities = [suite["parity"] or 0.0 if suite else 0.0 for suite in ran]
        below = [swap["model"] for swap, parity in zip(swaps, parities, strict=True) if parity != 1.0]
        verdicts.append({"kind": kind, "suite": name, "swaps": sum(suite is not None for suite in ran),
                         **{key: sum(suite[key] for suite in ran if suite) for key in ("passed", "failed", "total")},
                         "parity": min(parities), "below_parity": below, "pass": not below})
    return verdicts


def replay_pack(pack: Path | str, swaps: list[str], probes_path: Path | str | None = None,
                created_at: str | None = None, run_graders: bool = False,
                tokenizers: dict[str, str] | None = None) -> dict[str, Any]:
    """The replay receipt for the verified pack at `pack`, one entry per swap model."""
    tokenizers = tokenizers or {}
    for model in tokenizers:
        if model not in swaps or swap_tokens.canonical(model) not in swap_tokens.MODELS:
            raise SwapError(f"--tokenizer {model!r}: must name a --swap that is one of {', '.join(swap_tokens.MODELS)}")
    for model in swaps:
        if swap_tokens.canonical(model) in swap_tokens.MODELS and model not in tokenizers:
            raise SwapError(f"a swap onto {model!r} needs --tokenizer {model}=tokenizer.json (that model's own); "
                            "without it the replay would pass without tokenizing anything")
    report = up.verify_pack(pack)
    source = report.manifest["source_model"]["id"]
    if swap_tokens.canonical(source) in map(swap_tokens.canonical, swaps):
        raise SwapError(f"{report.manifest['source_model']['id']!r} is the pack's frozen source model; "
                        "replaying onto it is not a swap")
    _, tree = up._read_pack(Path(pack))
    probes = parse_probes(Path(probes_path).read_bytes(), str(probes_path)) if probes_path else None
    listed = {entry["path"]: entry for entry in report.manifest["files"]}
    extra = _pack_members(Path(pack), listed) if report.manifest["baselines"] and run_graders else {}
    held: dict[tuple[str, str], bool] = {}
    evals = replay_evals(report, tree, extra, run_graders, held) if report.manifest["baselines"] else {
        "baselines": 0, "cases": 0, "matched": 0, "passed": 0, "pass_rate": None, "parity": None, "detail": {}}
    failures = replay_failures(report, tree, held) if report.manifest["failure_datasets"] else {
        "datasets": 0, "records": 0, "passed": 0, "regraded": 0, "parity": None, "detail": {}}
    memory = replay_memory(report, tree, probes)
    if not any(part["parity"] is not None for part in (evals, failures, memory)):
        raise SwapError("the pack holds nothing the replay can check")

    def swap(model: str) -> dict[str, Any]:
        tokenization, swap_evals, swap_failures, swap_memory = None, evals, failures, memory
        if model in tokenizers:
            tokenization = replay_tokens(report, tree, extra, probes, swap_tokens.SwapTokens(model, tokenizers[model]))
            # Without this a part skipped here would report the results that no tokenizer touched.
            for name, part in (("evals", evals), ("failures", failures), ("memory", memory)):
                if part["parity"] is not None and tokenization[name] is None:
                    raise SwapError(f"{model}: the {name} were not replayed through its tokenizer")
            # Only None, so the pack has no such part. Any other result stands for itself, an empty one too.
            swap_evals = evals if tokenization["evals"] is None else tokenization["evals"]
            tokenized_failures = tokenization.pop("failures")
            swap_failures = failures if tokenized_failures is None else tokenized_failures
            swap_memory = tokenization.pop("memory")
        parity = min(part["parity"] for part in (swap_evals, swap_failures, swap_memory, tokenization)
                     if part is not None and part["parity"] is not None)
        return {"model": model, "evals_parity": swap_evals["parity"], "failures_parity": swap_failures["parity"],
                "memory_parity": swap_memory["parity"], "failures": swap_failures, "memory": swap_memory,
                "tokenization": tokenization, "suites": suite_counts(swap_evals, swap_failures, swap_memory),
                "parity": parity, "pass": parity == 1.0}

    outcomes = [swap(model) for model in swaps]
    parity = min(entry["parity"] for entry in outcomes)

    def _swap_evals(entry: dict[str, Any]) -> dict[str, Any]:
        tok = entry["tokenization"]
        return tok["evals"] if tok is not None and tok["evals"] is not None else evals

    evals_passed = sum(_swap_evals(entry)["passed"] for entry in outcomes)
    evals_cases = sum(_swap_evals(entry)["cases"] for entry in outcomes)
    failures_passed = sum(entry["failures"]["passed"] for entry in outcomes)
    failures_records = sum(entry["failures"]["records"] for entry in outcomes)
    memory_passed = sum(entry["memory"]["passed"] for entry in outcomes)
    memory_probes = sum(entry["memory"]["probes"] for entry in outcomes)
    total_passed = evals_passed + failures_passed + memory_passed
    total_checks = evals_cases + failures_records + memory_probes
    aggregate = {
        "swaps": len(outcomes),
        "passed": total_passed,
        "total": total_checks,
        "pass_rate": total_passed / total_checks if total_checks else None,
        "evals": {"passed": evals_passed, "cases": evals_cases,
                  "pass_rate": evals_passed / evals_cases if evals_cases else None},
        "failures": {"passed": failures_passed, "records": failures_records,
                     "pass_rate": failures_passed / failures_records if failures_records else None},
        "memory": {"passed": memory_passed, "probes": memory_probes,
                   "pass_rate": memory_passed / memory_probes if memory_probes else None},
        "suites": aggregate_suites(outcomes),
    }
    stamp = created_at
    if stamp is not None:
        up._timestamp(stamp, "created_at")
    stamp = stamp or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    receipt = {
        "schema": SCHEMA, "created_at": stamp, "swap_scope": SWAP_SCOPE,
        "pack": {"path": str(pack), "manifest_sha256": report.manifest["manifest_sha256"],
                 "source_model": report.manifest["source_model"],
                 "target_model": report.manifest.get("target_model")},
        "evals": evals, "failures": failures, "memory": memory,
        "swaps": outcomes, "aggregate": aggregate, "parity": parity, "pass": parity == 1.0,
    }
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="selfforge.swap_replay", description=__doc__.split("\n")[0])
    parser.add_argument("pack", help="a BaseModelUpgradePack: a directory, or a .tar")
    parser.add_argument("--swap", action="append", required=True, dest="swaps",
                        help="the base-model identity this replay runs as; repeat for several swaps")
    parser.add_argument("--tokenizer", action="append", default=[], dest="tokenizers", metavar="MODEL=PATH",
                        help=f"the tokenizer.json of a --swap model; required for {' and '.join(swap_tokens.MODELS)}, "
                             "the models whose tokenization the replay checks")
    parser.add_argument("--probes", help="JSONL recall probes; required when the pack holds a Remnic snapshot")
    parser.add_argument("--created-at", help="UTC, as 2026-12-24T20:00:00Z; pins the receipt (default: now)")
    parser.add_argument("--run-graders", action="store_true", dest="run_graders",
                        help="import and run the grader modules the pack ships; they are pack code "
                             "and run in this process with the caller's rights. Without this flag the "
                             "replay refuses")
    arguments = parser.parse_args(argv)
    try:
        swaps = []
        for model in arguments.swaps:
            if not model.strip():
                raise SwapError("--swap: empty model id")
            if swap_tokens.canonical(model) in map(swap_tokens.canonical, swaps):
                raise SwapError(f"--swap {model!r} is given twice")
            swaps.append(model)
        tokenizers: dict[str, str] = {}
        for value in arguments.tokenizers:
            model, _, path = value.partition("=")
            if not model or not path or model in tokenizers:
                raise SwapError(f"--tokenizer {value!r}: needs MODEL=PATH, once per model")
            tokenizers[model] = path
        receipt = replay_pack(arguments.pack, swaps, arguments.probes, arguments.created_at, arguments.run_graders,
                              tokenizers)
    except up.PackError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return EXIT_REFUSED
    except Exception as error:  # noqa: BLE001 - an unforeseen error must not read as a pass
        print(f"REFUSED: {type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
    return EXIT_OK if receipt["pass"] else EXIT_PARITY_MISSED


if __name__ == "__main__":
    raise SystemExit(main())
