#!/usr/bin/env python3
"""Stream negative observations from local exports or KernelBench manifests to JSONL.

The source and license describe a caller-verified export. Only original
observations carry the named license, not third-party code or excerpts.
No network requests, repository checkout or program execution.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

LXE = "lxe/inference-optimization"
OKC = "ethduke/okc-gpu-kernel-sglang-agent-traces"
TRITON = "makora-ai/triton-gpu-latency"
KB = "Infatoshi/kernelbench-traces"
OB5 = "joshuaswarren/OptBench-v5"
LOCAL = "local/falsified"
HF = "https://huggingface.co/datasets/"


def _text(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected nonempty {key}")
    return value


def _check_source(row, source, license_id):
    if not isinstance(row, dict):
        raise ValueError("expected an object")
    # OKC uses "source" for the judge's result file.
    keys = ("dataset",) if source == OKC else ("dataset", "source")
    if row.get("license", license_id) != license_id or any(row.get(k, source) != source for k in keys):
        raise ValueError("conflicting dataset or license")


def _observations(row):
    if "projects" not in row:
        yield _text(row, "technique_id"), row
        return
    technique = _text(row, "id")
    if not isinstance(row["projects"], list):
        raise ValueError("expected a projects array")
    for project in row["projects"]:
        _check_source(project, LXE, SOURCES[LXE][0])
        yield technique, project


def _flags(row):
    flags = [row[key] for key in ("passed", "success", "label_passed") if row.get(key) is not None]
    if any(type(flag) is not bool for flag in flags):
        raise ValueError("expected boolean result")
    return flags


def _judgment(row):
    flags = _flags(row)
    outcome = "failed"
    for key in ("status", "verdict"):
        if row.get(key) is None:
            continue
        label = _text(row, key).lower()
        if label in ("failed", "fail", "error", "timeout", "crash", "compile_error", "incorrect"):
            flags.append(False)
        elif label in ("rejected", "rejected_under_tested_conditions", "falsified", "failed_to_run"):
            flags.append(False)
            outcome = label
        elif label in ("pass", "passed", "success", "ok", "target_accepted"):
            flags.append(True)
        elif label != "done":
            return None
    if not flags or len(set(flags)) != 1:
        raise ValueError("missing or contradictory judgment")
    return None if flags[0] else outcome


def _lxe(row):
    for technique, project in _observations(row):
        status = _text(project, "status")
        if status in ("rejected", "reverted", "failed"):
            if any(_flags(project)):
                raise ValueError("conflicting project result")
            identity = {"technique_id": technique, "project": _text(project, "project")}
            yield identity, status, {"result": _text(project, "result")}


def _triton(row):
    program = _text(row, "x")
    if "y" not in row:
        raise ValueError("missing latency y")
    latency = row["y"]
    if latency is None:
        if any(_flags(row)):
            raise ValueError("conflicting latency result")
        yield {"sha256": hashlib.sha256(program.encode()).hexdigest()}, "failed", {"program": program}
    elif type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
        raise ValueError("expected nonnegative latency or explicit null")


def _local(row):
    status = _text(row, "status" if "status" in row else "verdict").split(":", 1)[0].lower()
    if status != "falsified":
        return
    if any(_flags(row)):
        raise ValueError("conflicting falsification result")
    part = _text(row, "part" if "part" in row else "device")
    measurements = row.get("measurements")
    if not isinstance(measurements, dict) or not measurements:
        raise ValueError("expected measurements")
    json.dumps(measurements, allow_nan=False)
    identity = {"fingerprint": _text(row, "fingerprint"), "part": part}
    evidence = {"claim": _text(row, "claim"), "measurements": measurements}
    if "verdict" in row:
        verdict = _text(row, "verdict")
        if verdict.split(":", 1)[0].lower() != status:
            raise ValueError("conflicting verdict")
        evidence["verdict"] = verdict
    yield identity, status, evidence


def _okc(row):
    if "lever_id" in row and row.get("verdict") is None:
        return
    outcome = _judgment(row)
    if outcome is None:
        return
    key = "lever_id" if "lever_id" in row else "job_id"
    identity = {key: _text(row, key), "task": _text(row, "task")}
    if "case_index" in row:
        if type(row["case_index"]) is not int or row["case_index"] < 0:
            raise ValueError("invalid case_index")
        identity["case_index"] = row["case_index"]
    fields = ("source", "status", "diagnostic", "result_note", "verdict_reason", "hypothesis", "reopen_condition")
    yield identity, outcome, {key: _text(row, key) for key in fields if row.get(key) not in (None, "")}


def _kernelbench(row):
    outcome = _judgment(row)
    if outcome is not None:
        key = "run_id" if "run_id" in row else "trace_id"
        evidence = {"error": _text(row, "error")} if "error" in row else {}
        yield {key: _text(row, key)}, outcome, evidence


def _optbench_v5_eval(row):
    """OptBench-v5 solver receipts -> negative observations on failed attempts.

    Receipt rows are emitted by optbench_v5_eval.py carrying the #15615
    accounting fields (solved/verdict, token counts, gen_s, wall_s); the
    harvest keeps those cost fields in the evidence so Gen-8 ERL can weigh
    failures by their solve spend."""
    solved = row.get("solved")
    if solved is not None and type(solved) is not bool:
        raise ValueError("expected boolean solved")
    if "verdict" not in row:
        if solved is None:
            raise ValueError("missing judgment")
        ok = solved
    else:
        label = _text(row, "verdict").lower()
        if label == "skip":
            return
        if label not in ("pass", "fail"):
            raise ValueError("unexpected verdict")
        ok = label == "pass"
        if solved is not None and solved != ok:
            raise ValueError("conflicting solved/verdict")
    if ok:
        return
    identity = {"task_id": _text(row, "task_id"),
                "family": _text(row, "family"), "tier": _text(row, "tier")}
    if "variant" in row:
        if type(row["variant"]) is not int or row["variant"] < 0:
            raise ValueError("invalid variant")
        identity["variant"] = row["variant"]
    fields = ("reason", "speedup", "gen_s", "wall_s", "turns",
              "prompt_tokens", "completion_tokens", "reasoning_tokens",
              "total_tokens", "tokens_estimated")
    yield identity, "failed", {k: row[k] for k in fields if row.get(k) not in (None, "")}


def _manifest(row):
    run_id = _text(row, "run_id")
    verdict = _text(row, "verdict")
    rejected = _text(row, "rejected").lower()
    if rejected not in ("true", "false"):
        raise ValueError("invalid rejected flag")
    correct = row.get("correct", "")
    if not isinstance(correct, str) or correct.lower() not in ("true", "false", ""):
        raise ValueError("invalid correct flag")
    if rejected == "true":
        return
    failed = verdict in ("fail", "genuine_check_failure")
    if failed and correct.lower() == "true":
        raise ValueError("conflicting manifest result")
    if failed or correct.lower() == "false":
        evidence = {"path": _text(row, "path"), "board": _text(row, "board"), "verdict": verdict}
        if correct:
            evidence["correct"] = False
        yield {"run_id": run_id}, "failed", evidence


SOURCES = {
    LXE: ("CC0-1.0", "https://github.com/" + LXE, _lxe),
    OKC: ("CC-BY-4.0", HF + OKC, _okc),
    TRITON: ("Apache-2.0", HF + TRITON, _triton),
    KB: ("MIT", None, _kernelbench),
    OB5: ("Apache-2.0", HF + OB5, _optbench_v5_eval),
    LOCAL: ("LicenseRef-Internal", None, _local),
}
for board in ("cuda", "mega", "hard"):
    dataset = f"Infatoshi/kernelbench-{board}-traces"
    SOURCES[dataset] = ("MIT", HF + dataset, _manifest)


def _rows(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        with pq.ParquetFile(path) as file:
            rows = (row for batch in file.iter_batches(batch_size=64) for row in batch.to_pylist())
            yield from enumerate(rows, 1)
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as file:
            for number, line in enumerate(file, 1):
                if line.strip():
                    try:
                        yield number, json.loads(line)
                    except ValueError as exc:
                        raise ValueError(f"{path}:{number}: {exc}") from exc
    elif path.suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as file:
            yield from enumerate(csv.DictReader(file), 1)
    else:
        raise ValueError("expected .jsonl, .parquet or a KernelBench manifest .csv")


def load_traces(path: Path, source: str, license_id: str):
    """Yield negative-kernel-trace/1 records. Row numbers are one-based."""
    if source not in SOURCES or SOURCES[source][0] != license_id:
        raise ValueError("unknown source or wrong license")
    _, upstream, normalize = SOURCES[source]
    if (path.suffix == ".csv") != (normalize is _manifest):
        raise ValueError("use CSV only for a KernelBench board manifest")
    for number, row in _rows(path):
        try:
            _check_source(row, source, license_id)
            for identity, outcome, evidence in normalize(row):
                yield {"schema": "negative-kernel-trace/1", "source": source, "license": license_id,
                       "upstream": upstream, "row": number, "identity": identity,
                       "outcome": outcome, "evidence": evidence}
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--source", required=True, choices=SOURCES)
    parser.add_argument("--license", required=True)
    args = parser.parse_args(argv)
    try:
        for record in load_traces(args.path, args.source, args.license):
            print(json.dumps(record, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
