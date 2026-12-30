#!/usr/bin/env python3
"""Score captured Inkling 2 Small (594B) rollouts against four local oracles, one receipt per rollout.

    python3 scripts/verify_594b_rollouts.py --inference pairs.jsonl --rsi attempts.jsonl \\
        --remnic memory/ --probes probes.jsonl samples.jsonl > receipts.jsonl
    python3 scripts/verify_594b_rollouts.py --kernel-traces wins.jsonl --allow-kernel-execution < samples.jsonl

Input is tools/fireworks_sampler.py stdout: one sealed selfforge-teacher-rollout/1 per line,
including messages and response. Every readable rollout gets a pass/fail line from each of the
four oracles of the zero-contamination trace loader (scripts/clean_trace_loader.py), and passes
only when at least one local reference owns its prompt and all four oracles pass. Only the local
references supply answers, tests and thresholds; a sampler-supplied grade is never trusted.

kernel     owns: an OptBench-v5 (CUDA), OptBench-Apple (Metal) or bugfix-gauntlet (unit) prompt, or
           the canonical prompt of a verified kernel trace (--kernel-traces: selfforge-rsi3-verified-
           trace/* with ``verified`` true, or selfforge-apple-rsi3-trace/* with ``verdict`` pass).
           A task is executed: the gauntlet always in its sandbox, CUDA and Metal only with
           --allow-kernel-execution on a disposable, network-isolated worker (OptBench runs
           generated Python in a fresh process, NOT a security sandbox). A verified trace is matched:
           the reply must carry the verified kernel byte for byte, and the receipt cites the trace's
           own measurement instead of a new one. For a prompt no kernel reference owns, every
           ```python block must parse; a reply with no program passes with that basis.
inference  owns: a prompt of an inference pair (--inference: ``prompt`` and ``response``). The reply
           must carry every measurement the reference carries (numbers, commas dropped); a missing
           one fails. Numbers the reference does not carry cannot be checked. For an unowned prompt,
           every citation of the lxe corpus must name a pair.
rsi        shapes the rollout as an RSI-3 attempt row (prompt, source=response, verdict, finish
           reason) and runs the local trace verifier (trace_verifier.rsi_findings): a verdict the loop
           does not write, or a ``pass`` that finished on ``length``, fails. A ``pass`` stamped on a
           kernel task must agree with what the kernel oracle measured.
remnic     owns: the query of a recall probe over the verified store (--remnic DIR, --probes FILE).
           The store must verify against its manifest; the reply must carry every expected record
           verbatim and no other. For an unowned prompt, every cited memory path must be in the
           store. Without a store nothing can pass.

No provider requests, CPU fallback, or credit for skipped tests. Exit 0 for all pass, 1 for any
failure, 2 for empty or unreadable input.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bugfix_gauntlet as gauntlet  # noqa: E402
import clean_trace_loader as loader  # noqa: E402
import optbench_apple as apple  # noqa: E402
import optbench_apple_eval as apple_eval  # noqa: E402
import optbench_v5 as v5  # noqa: E402
import optbench_v5_eval as v5_eval  # noqa: E402
import trace_verifier as tv  # noqa: E402
from selfforge import swap_replay  # noqa: E402
from selfforge import teacher_rollout_verifier as teacher  # noqa: E402
from selfforge.distill_export import ORACLES, RECEIPT_SCHEMA  # noqa: E402

SCHEMA = RECEIPT_SCHEMA
Task = v5.TaskV5 | apple.TaskApple | gauntlet.Task
PYTHON_FENCE = re.compile(r"```(?:python|py|python3)[ \t]*\r?\n(.*?)```", re.S)
MEMORY_PATH = re.compile(r"(?<![\w./-])((?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.md)(?![\w.])")
CITATION = re.compile(r"lxe/inference-optimization:techniques/([^\s)\"'`]+)|(?<![\w/])techniques/([\w-]+/[\w.-]+?)(?:\.md)?(?![\w.])")
_MEASUREMENT = re.compile(r"\d+(?:,\d{3})+(?:\.\d+)*|\d+(?:\.\d+)*")


def _fail(reason: str) -> dict[str, Any]:
    return {"verdict": "fail", "reason": reason}


# ---- references -------------------------------------------------------------------


@dataclass(frozen=True)
class KernelTrace:
    """A verified kernel trace and the prompt any sampler of it must ask, built from the row alone."""

    trace_id: str
    task_id: str
    schema: str
    code: str
    prompt: str
    speedup: dict[str, Any]

    def reference(self) -> dict[str, Any]:
        return {"verifier": "verified-trace", "trace_id": self.trace_id, "task_id": self.task_id,
                "schema": self.schema, **self.speedup}


@dataclass(frozen=True)
class Pair:
    id: str
    response: str


@dataclass(frozen=True)
class Store:
    contents: dict[str, str]
    probes: dict[str, list[str]]  # query -> expected record paths

    def recall(self, query: str) -> list[str]:
        return swap_replay._recall(self.contents, query)


@dataclass(frozen=True)
class References:
    tasks: dict[str, Task]
    traces: dict[str, KernelTrace]
    pairs: dict[str, Pair]
    rsi: dict[str, list[str]]  # prompt -> attempt row ids that own it
    store: Store | None

    def owner(self, oracle: str, question: Any) -> str | None:
        """The id of the reference of ``oracle`` that owns ``question``, if any."""
        if not isinstance(question, str):
            return None
        if oracle == "kernel":
            task = self.tasks.get(question)
            if task is not None:
                return task.id if isinstance(task, gauntlet.Task) else task.task_id
            trace = self.traces.get(question)
            return trace.trace_id if trace is not None else None
        if oracle == "inference":
            pair = self.pairs.get(question)
            return pair.id if pair is not None else None
        if oracle == "rsi":
            return ",".join(self.rsi[question]) if question in self.rsi else None
        probe = self.store.probes.get(question) if self.store else None
        return "recall" if probe else None


def task_catalog() -> dict[str, Task]:
    """Bind the actual question, not a sampler-supplied grader name, to its oracle."""
    tasks: dict[str, Task] = {}
    for cases, prompt in (
        (v5.load_tasks_v5(), v5.task_prompt_v5),
        (apple.load_tasks_apple(), apple.task_prompt_apple),
        (gauntlet.load_tasks(gauntlet.DEFAULT_TASKS), gauntlet.build_prompt),
    ):
        for task in cases:
            question = prompt(task)
            if question in tasks:
                raise ValueError("ambiguous local task prompt")
            tasks[question] = task
    return tasks


def kernel_trace_prompt(row: Mapping[str, Any]) -> str:
    """The one prompt a sampler of a verified kernel trace asks, built from the row alone."""
    apple_row = str(row["schema"]).startswith("selfforge-apple-rsi3-trace/")
    baseline = row["baseline_source" if apple_row else "baseline_code"]
    shapes = json.dumps(row["shapes"] if apple_row else row["shape"], sort_keys=True)
    language = "glsl" if apple_row else "python"
    return (
        f"Write a kernel for `{row['op']}` on shapes {shapes} that matches this baseline "
        f"numerically and runs faster than it.\n\n"
        f"```{language}\n{baseline}\n```\n\n"
        f"Reply with only the kernel source in a ```{language} block."
    )


def kernel_trace(row: Mapping[str, Any]) -> KernelTrace:
    """The reference one verified kernel trace yields; its measurement is copied, never re-measured."""
    return KernelTrace(
        trace_id=str(row["trace_id"]), task_id=str(row.get("task_id", row["trace_id"])),
        schema=str(row["schema"]),
        code=str(row.get("optimized_code") or row.get("candidate_source")).strip(),
        prompt=kernel_trace_prompt(row),
        speedup={key: row[key] for key in ("speedup_vs_ref_impl", "speedup_vs_prod", "max_abs_err")
                 if type(row.get(key)) in (int, float)},
    )


def load_kernel_traces(path: Path) -> dict[str, KernelTrace]:
    """Verified kernel traces keyed by their canonical prompt; an unverified row refuses the file."""
    traces: dict[str, KernelTrace] = {}
    ids: set[str] = set()
    for line, row in loader.jsonl_rows(path.read_bytes(), str(path)):
        problem = loader.kind_problem("kernel", row, f"{path}:{line}")
        if problem:
            raise ValueError(f"{path}:{line}: {problem}")
        trace = kernel_trace(row)
        if trace.trace_id in ids:
            raise ValueError(f"{path}:{line}: duplicate kernel trace_id {trace.trace_id}")
        if trace.prompt in traces:
            raise ValueError(f"{path}:{line}: ambiguous kernel trace prompt")
        ids.add(trace.trace_id)
        traces[trace.prompt] = trace
    if not traces:
        raise ValueError(f"{path}: no verified kernel traces")
    return traces


def load_pairs(path: Path) -> dict[str, Pair]:
    """Inference pairs keyed by prompt; a row without prompt and response refuses the file."""
    pairs: dict[str, Pair] = {}
    for line, row in loader.jsonl_rows(path.read_bytes(), str(path)):
        problem = loader.kind_problem("inference", row, f"{path}:{line}")
        if problem:
            raise ValueError(f"{path}:{line}: {problem}")
        if row["prompt"] in pairs:
            raise ValueError(f"{path}:{line}: ambiguous inference prompt")
        pairs[row["prompt"]] = Pair(str(row.get("id", row.get("trace_id", f"{path.name}:{line}"))),
                                    row["response"])
    if not pairs:
        raise ValueError(f"{path}: no inference pairs")
    return pairs


def load_rsi(path: Path) -> dict[str, list[str]]:
    """RSI-3 attempt rows keyed by prompt; a row the local trace verifier refuses refuses the file."""
    owned: dict[str, list[str]] = {}
    for line, row in loader.jsonl_rows(path.read_bytes(), str(path)):
        findings = tv.rsi_findings(row, f"{path}:{line}")
        if findings:
            raise ValueError(f"{path}:{line}: rsi trace fails the local verifier: "
                             f"{findings[0]['code']}: {findings[0]['detail']}")
        owned.setdefault(row["prompt"], []).append(str(row.get("trace_id", f"{path.name}:{line}")))
    if not owned:
        raise ValueError(f"{path}: no RSI-3 attempt rows")
    return owned


def load_store(root: Path, probes: Path) -> Store:
    """A Remnic export that verifies against its manifest, with the recall probes that cover it."""
    bundle = (root / "bundle.json").read_bytes()
    records, findings = tv.verify_remnic_export(root, bundle=bundle)
    if findings:
        raise ValueError(f"{root}/: {findings[0]['code']}: {findings[0]['detail']}")
    contents = {record["path"]: record["content"] for record in records}
    store = Store(contents, {})
    covered: dict[str, list[str]] = {}
    for probe in swap_replay.parse_probes(probes.read_bytes(), str(probes)):
        expected = probe["expect"]
        if not set(expected) <= contents.keys():
            raise ValueError(f"{probes}: probe {probe['id']!r} expects a record the store does not hold")
        if store.recall(probe["query"]) != expected:
            raise ValueError(f"{probes}: probe {probe['id']!r} does not recall the records it expects")
        if probe["query"] in covered:
            raise ValueError(f"{probes}: ambiguous probe query")
        covered[probe["query"]] = expected
    if not covered:
        raise ValueError(f"{probes}: no probe covers {root}/")
    return Store(contents, covered)


def load_references(*, kernel_traces: Sequence[Path] = (), inference: Sequence[Path] = (),
                    rsi: Sequence[Path] = (), remnic: Path | None = None,
                    probes: Path | None = None) -> References:
    """Every local reference the oracles may draw on. Each file is read once and refused whole."""
    traces: dict[str, KernelTrace] = {}
    for path in kernel_traces:
        for prompt, trace in load_kernel_traces(Path(path)).items():
            if prompt in traces:
                raise ValueError(f"{path}: ambiguous kernel trace prompt")
            traces[prompt] = trace
    pairs: dict[str, Pair] = {}
    for path in inference:
        for prompt, pair in load_pairs(Path(path)).items():
            if prompt in pairs:
                raise ValueError(f"{path}: ambiguous inference prompt")
            pairs[prompt] = pair
    owned: dict[str, list[str]] = {}
    for path in rsi:
        for prompt, ids in load_rsi(Path(path)).items():
            owned.setdefault(prompt, []).extend(ids)
    if (remnic is None) != (probes is None):
        raise ValueError("--remnic and --probes go together")
    store = load_store(Path(remnic), Path(probes)) if remnic is not None and probes is not None else None
    return References(task_catalog(), traces, pairs, owned, store)


# ---- oracles -----------------------------------------------------------------------


def _unit(task: gauntlet.Task, response: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as scratch:
        result = gauntlet.run_task(
            task, lambda prompt, max_tokens: (response, None), Path(scratch),
            max_tokens=8192, allow_unsafe=False,
        )
    if result.skipped or not result.passed:
        return _fail(result.skip_reason or "unit tests failed")
    return {"verdict": "pass", "basis": "unit tests pass"}


def _kernel(task: v5.TaskV5 | apple.TaskApple, response: str) -> dict[str, Any]:
    if isinstance(task, v5.TaskV5):
        source = v5_eval.extract_candidate_source(response)
        verify, device = v5.verify_v5_pair, "cuda"
    else:
        # PyTorch's MPSFallback.mm enables fallback for any value except unset or "0".
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            return _fail("disable MPS CPU fallback for Metal verification")
        source = apple_eval.extract_candidate_source(response)
        verify, device = apple.verify_apple_pair_isolated, "mps"
    if not source:
        return _fail("no kernel source")
    return kernel_evidence(task, verify(source, task, device=device, timing_iters=16,
                                        min_speedup=task.min_speedup))


def kernel_evidence(task: v5.TaskV5 | apple.TaskApple, result: dict) -> dict[str, Any]:
    """Apply the same measurement requirements when issuing and checking receipts."""
    if result.get("verdict") != "pass":
        return _fail(result.get("reason") or "kernel verification failed")
    speedup = result.get("speedup")
    if type(speedup) not in (int, float) or not task.min_speedup <= speedup < math.inf:
        return _fail("missing or insufficient measured speedup")
    error = result.get("max_abs_err")
    if type(error) not in (int, float) or not 0 <= error < math.inf:
        return _fail("missing or invalid parity measurement")
    return {"verdict": "pass", "speedup": speedup, "max_abs_err": error}


def fenced(response: str, language: str) -> list[str]:
    """Every ```<language> block of the reply."""
    return re.findall(r"```" + re.escape(language) + r"[ \t]*\r?\n(.*?)```", response, re.S)


def python_blocks(response: str) -> list[str]:
    """Every ```python block, or the whole reply when it is bare code."""
    blocks = [m.group(1) for m in PYTHON_FENCE.finditer(response)]
    if blocks:
        return blocks
    stripped = response.strip()
    return [stripped] if stripped.startswith(("def ", "import ", "from ", "@", "class ")) else []


def kernel_oracle(question: Any, response: str, trace: Mapping[str, Any], refs: References,
                  target: str | None, allow_kernel_execution: bool) -> dict[str, Any]:
    task = refs.tasks.get(question) if isinstance(question, str) else None
    if task is not None:
        task_id = task.id if isinstance(task, gauntlet.Task) else task.task_id
        if trace.get("task_id", task_id) != task_id:
            return _fail("task_id does not match prompt")
        if isinstance(task, gauntlet.Task):
            return {"verifier": "unit", "task_id": task_id, **_unit(task, response)}
        backend = "cuda" if isinstance(task, v5.TaskV5) else "metal"
        if target != backend:
            return _fail("kernel target does not match task")
        if not allow_kernel_execution:
            return _fail("kernel execution requires --allow-kernel-execution")
        return {"verifier": backend, "task_id": task_id,
                **_kernel(task, response)}
    verified = refs.traces.get(question) if isinstance(question, str) else None
    if verified is not None:
        if trace.get("task_id", verified.task_id) != verified.task_id:
            return _fail("task_id does not match prompt")
        language = "glsl" if verified.schema.startswith("selfforge-apple-rsi3-trace/") else "python"
        blocks = fenced(response, language) + python_blocks(response)
        if any(block.strip() == verified.code for block in blocks) or response.strip() == verified.code:
            return {"verdict": "pass", "basis": "byte-identical to the verified kernel",
                    **verified.reference()}
        return {**verified.reference(),
                **_fail("reply is not the verified kernel; no local harness executes it")}
    blocks = python_blocks(response)
    for number, block in enumerate(blocks, 1):
        try:
            ast.parse(block)
        except SyntaxError as exc:
            return {"verifier": "parse", "programs": len(blocks),
                    **_fail(f"program {number} does not parse: line {exc.lineno}: {exc.msg}")}
    basis = (f"{len(blocks)} program(s) parse; no kernel reference owns this prompt" if blocks
             else "no program in answer; no kernel reference owns this prompt")
    return {"verifier": "parse", "programs": len(blocks), "verdict": "pass", "basis": basis}


def measurements(text: str) -> set[str]:
    """Every number the text carries, commas dropped, as one token per number."""
    return {token.replace(",", "") for token in _MEASUREMENT.findall(text)}


def citations(response: str) -> set[str]:
    """Every lxe technique a reply cites, as ``category/id``."""
    return {re.sub(r"\.md$", "", a or b) for a, b in CITATION.findall(response)}


def inference_oracle(question: Any, response: str, refs: References) -> dict[str, Any]:
    cited = citations(response)
    unknown = sorted(cited - {pair.id for pair in refs.pairs.values()})
    if unknown:
        return {"citations": len(cited), **_fail(f"cites a technique the corpus does not hold: {unknown[0]}")}
    pair = refs.pairs.get(question) if isinstance(question, str) else None
    if pair is not None:
        expected = measurements(pair.response)
        missing = sorted(expected - measurements(response))
        if missing:
            return {"reference": pair.id, "measurements": len(expected),
                    **_fail(f"missing {len(missing)} of {len(expected)} reference measurements: "
                            f"{', '.join(missing[:5])}")}
        return {"verdict": "pass", "reference": pair.id, "measurements": len(expected), "citations": len(cited),
                "basis": f"carries all {len(expected)} reference measurements"}
    return {"verdict": "pass", "citations": len(cited),
            "basis": "citations resolve" if cited
            else "no corpus citation in answer; no pair owns this prompt"}


def rsi_oracle(question: Any, response: str, trace: Mapping[str, Any], refs: References,
               kernel: Mapping[str, Any]) -> dict[str, Any]:
    # The attempt row the loop would write from this rollout: its verdict, its proposer, and its
    # finish reason, a top-level finish_reason winning the way replay_curator reads a row.
    meta = trace.get("meta") if "meta" in trace else {}
    if isinstance(meta, Mapping) and trace.get("finish_reason") is not None:
        meta = {**meta, "finish_reason": trace["finish_reason"]}
    elif "meta" not in trace:
        meta = {"finish_reason": trace.get("finish_reason")}
    row = {"trace_id": trace.get("trace_id"), "prompt": question, "source": response, "response": response,
           "verdict": trace.get("verdict"), "proposer_model": trace.get("proposer_model"), "meta": meta}
    findings = tv.rsi_findings(row, f"rollout {trace.get('trace_id')!r}")
    if findings:
        return {"findings": [f["code"] for f in findings],
                **_fail(f"attempt row fails the local verifier: {findings[0]['code']}: {findings[0]['detail']}")}
    executed = isinstance(question, str) and refs.tasks.get(question) is not None
    if row["verdict"] == "pass" and executed and kernel["verdict"] != "pass":
        return {"findings": ["self_reported_pass"],
                **_fail("self-reported pass contradicts what the kernel oracle measured")}
    return {"verdict": "pass", "basis": "attempt row clear"
            + ("; self-reported pass agrees with execution" if row["verdict"] == "pass" and executed else "")}


def remnic_oracle(question: Any, response: str, refs: References) -> dict[str, Any]:
    if refs.store is None:
        return _fail("no verified Remnic store")
    store = refs.store
    expected = store.probes.get(question) if isinstance(question, str) else None
    if expected is not None:
        missing = [path for path in expected if store.contents[path] not in response]
        foreign = sorted(path for path, content in store.contents.items()
                         if path not in expected and content in response)
        if missing or foreign:
            return _fail("recall is not the expected memory: "
                         + (f"missing {missing}" if missing else "") + (f", carries {foreign}" if foreign else ""))
        return {"verdict": "pass", "basis": f"carries the {len(expected)} record(s) the probe expects"}
    tops = {path.split("/", 1)[0] for path in store.contents if "/" in path}
    cited = sorted({m.group(1) for m in MEMORY_PATH.finditer(response) if m.group(1).split("/", 1)[0] in tops})
    unknown = [path for path in cited if path not in store.contents]
    if unknown:
        return _fail(f"cites a memory path the store does not hold: {unknown[0]}")
    return {"verdict": "pass", "basis": "cited memory paths resolve" if cited
            else "no memory path cited; no probe owns this prompt"}


# ---- receipts ----------------------------------------------------------------------


def _rejected(receipt: dict[str, Any], reason: str) -> dict[str, Any]:
    return {**receipt, **_fail(reason), "oracles": {o: _fail(f"rollout rejected: {reason}") for o in ORACLES}}


class Rejected(ValueError):
    """A rollout the teacher verifier refuses, a repeat trace_id, or a payload no oracle can read."""

    def __init__(self, reason: str, findings: Sequence[str] = ()):
        super().__init__(reason)
        self.findings = tuple(findings)


def bind(trace: Mapping[str, Any], refs: References, seen: set[str]) -> tuple[Any, Any, str, dict[str, str]]:
    """(teacher report, question, response, owners) of one sealed rollout; no oracle runs.

    Raises :class:`Rejected` for a trace the teacher verifier refuses (its finding codes ride
    along), a ``trace_id`` already seen, or a missing response. ``seen`` is updated in place.
    """
    report = teacher.verify_teacher_rollout(trace)
    if not report.accepted:
        raise Rejected("teacher verification failed", [f.code for f in report.findings])
    if report.trace_id in seen:
        raise Rejected("duplicate trace_id")
    seen.add(report.trace_id)
    messages = trace.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise Rejected("invalid messages")
    question = next((m.get("content") for m in messages if m.get("role") == "user"), None)
    response = trace.get("response")
    if not isinstance(response, str) or not response.strip():
        raise Rejected("missing response")
    owners = {o: owner for o in ORACLES if (owner := refs.owner(o, question)) is not None}
    return report, question, response, owners


def score(trace: Mapping[str, Any], number: int, digest: str, refs: References, seen: set[str],
          allow_kernel_execution: bool) -> dict[str, Any]:
    receipt: dict[str, Any] = {"schema": SCHEMA, "line": number, "input_sha256": digest}
    try:
        report, question, response, owners = bind(trace, refs, seen)
        receipt.update(trace_id=report.trace_id, target=report.target, trace_sha256=trace["trace_sha256"])
    except Rejected as exc:
        report = teacher.verify_teacher_rollout(trace)  # the ids a refused rollout still carries
        receipt.update(trace_id=report.trace_id, target=report.target)
        if exc.findings:
            receipt["findings"] = list(exc.findings)
        return _rejected(receipt, str(exc))
    except Exception as exc:  # one broken verifier must not lose the rest of the stream
        return _rejected(receipt, f"verifier error: {type(exc).__name__}")
    try:
        kernel = kernel_oracle(question, response, trace, refs, receipt["target"], allow_kernel_execution)
        oracles = {"kernel": kernel, "inference": inference_oracle(question, response, refs),
                   "rsi": rsi_oracle(question, response, trace, refs, kernel),
                   "remnic": remnic_oracle(question, response, refs)}
    except Exception as exc:
        return _rejected(receipt, f"oracle error: {type(exc).__name__}")
    failing = [o for o in ORACLES if oracles[o]["verdict"] != "pass"]
    receipt["owners"] = owners
    receipt["oracles"] = oracles
    if failing:
        receipt.update(_fail("; ".join(f"{o}: {oracles[o]['reason']}" for o in failing)))
    elif not owners:
        receipt.update(_fail("no verified reference owns this prompt"))
    else:
        receipt.update(verdict="pass")
    return receipt


def receipts(lines: Iterable[bytes], refs: References | None = None, *,
             allow_kernel_execution: bool = False) -> Iterator[dict]:
    refs = refs if refs is not None else References(task_catalog(), {}, {}, {}, None)
    seen: set[str] = set()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        head = {"schema": SCHEMA, "line": number,
                "input_sha256": hashlib.sha256(line.rstrip(b"\r\n")).hexdigest()}
        try:
            trace = json.loads(line.decode("utf-8"), object_pairs_hook=teacher._object_without_duplicate_keys)
            if not isinstance(trace, dict):
                raise ValueError("not a JSON object")
        except (ValueError, RecursionError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) and "duplicate" in str(exc) else "invalid JSON"
            yield _rejected(head, reason)
            continue
        yield score(trace, number, head["input_sha256"], refs, seen, allow_kernel_execution)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("samples", nargs="?", type=argparse.FileType("rb"), default="-")
    parser.add_argument("--allow-kernel-execution", action="store_true",
                        help="execute generated Python on an isolated CUDA or Metal host")
    parser.add_argument("--kernel-traces", type=Path, nargs="*", default=[],
                        help="JSONL of verified kernel traces (verified true, or verdict pass)")
    parser.add_argument("--inference", type=Path, nargs="*", default=[], help="JSONL of inference pairs")
    parser.add_argument("--rsi", type=Path, nargs="*", default=[], help="JSONL of RSI-3 attempt rows")
    parser.add_argument("--remnic", type=Path, help="a Remnic `export --format json` directory")
    parser.add_argument("--probes", type=Path, help="recall probes over --remnic")
    args = parser.parse_args(argv)
    try:
        refs = load_references(kernel_traces=args.kernel_traces, inference=args.inference, rsi=args.rsi,
                               remnic=args.remnic, probes=args.probes)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    count = failed = 0
    try:
        for row in receipts(args.samples, refs, allow_kernel_execution=args.allow_kernel_execution):
            print(json.dumps(row, sort_keys=True, allow_nan=False), flush=True)
            count += 1
            failed += row["verdict"] != "pass"
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not count:
        parser.error("no sampled rollouts")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
