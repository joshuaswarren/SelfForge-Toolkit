#!/usr/bin/env python3
"""G21 oracle receipt: score a 300+ batch of 594B rollouts against the kernel, inference, RSI and Remnic oracles.

    python3 scripts/g21_rollout_batch.py --artifact-dir out                       # the committed control batch
    python3 scripts/g21_rollout_batch.py --samples captured.jsonl --artifact-dir out   # a Fireworks capture
    python3 scripts/g21_rollout_batch.py --artifact-dir out --check data/receipts/g21_oracle_receipt.json

1. References. The committed verified kernel traces, harvest rows and Remnic snapshot that the
   local trace verifier accepts, screened by the zero-contamination loader against the committed
   training corpora. Only the clean rows become references; the receipt counts rows read,
   verified, clean and overlapping per kind.
2. The batch. --samples is tools/fireworks_sampler.py stdout. Without it a deterministic control
   batch is built over the clean references: sealed selfforge-teacher-rollout/1 rows with origin
   "synthetic-control" and the control each one is. A positive control (the reference's own answer)
   must pass all four oracles and be exported; a negative control (a mutated kernel, a program that
   does not parse, an answer without the reference's measurements or with a bogus citation, a
   truncated pass, the wrong memory, a prompt no reference owns) must fail the oracle it targets and
   stay out of SFT. The control batch is not Fireworks output, and it never executes the gauntlet:
   hosted runners cannot create user namespaces, so there the unit oracle fails closed
   (tests/test_verify_594b_rollouts.py runs it where they exist).
3. Scoring. scripts/verify_594b_rollouts.py: one receipt per rollout with a pass/fail line per
   oracle.
4. Export. distill_export with those receipts: only four-pass rollouts reach SFT. The receipt
   cross-checks the written SFT files against the per-rollout verdicts.

Outputs under --artifact-dir: receipt.json (one object), receipts.jsonl (one per rollout),
samples.jsonl and sft/ (the control batch only; a capture stays private). One markdown summary on
stdout. --check also requires this run's receipt to equal the committed one. Exit 0 when every
invariant holds, 1 when one fails or the committed receipt is stale, 2 on bad input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import clean_trace_loader as loader  # noqa: E402
import trace_verifier as tv  # noqa: E402
import verify_594b_rollouts as local  # noqa: E402
from selfforge import distill_export  # noqa: E402
from selfforge import teacher_rollout_verifier as teacher  # noqa: E402

SCHEMA = "selfforge-g21-rollout-batch/1"
MIN_ROLLOUTS = 300  # tools/fireworks_sampler.py budgets at most 300 requests per session
CONTROL = "synthetic-control"
FAMILIES = ("SelfForge-12B", "SelfForge-35B")
# The committed verified traces and the training corpora they are screened against.
KERNEL_TRACES = ROOT / "data/receipts/g08_harvest_inputs.jsonl"
HARVEST = ROOT / "data/rsi_trace_harvest_sample/traces.jsonl"
REMNIC = ROOT / "data/swap-replay/memory"
PROBES = ROOT / "data/swap-replay/recall-probes.jsonl"
TRAIN = (ROOT / "data/lxe_inference_techniques_pairs.jsonl",
         ROOT / "data/applesilicon_m5m6_specialist_pairs.jsonl",
         ROOT / "data/kernelbench_cuda_corpus.jsonl")
# Control sizes. The control batch never executes the gauntlet: GitHub-hosted runners cannot
# create user namespaces, so the unit oracle fails closed there (tests/test_verify_594b_rollouts.py
# runs it where they exist). The kernel oracle's execution-free lines are exercised instead.
TRACE_NEGATIVE_EVERY = 2                        # every second verified kernel trace also gets a mutated reply
PAIR = (20, 6, 6)                               # per harvest prompt: pass, inference-negative, rsi-negative
PROBE = (8, 2)                                  # per recall probe: pass, negative
UNOWNED = 2                                     # prompts no reference owns, answered without a program
BARE_CODE = "Write a Python function that adds two numbers."


class Refused(ValueError):
    """The references or the batch are not what this receipt is about."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _question(trace: Mapping[str, Any]) -> Any:
    messages = trace.get("messages")
    return next((m.get("content") for m in messages if isinstance(m, dict) and m.get("role") == "user"), None) \
        if isinstance(messages, list) else None


# ---- references --------------------------------------------------------------------


def _stopped(row: Mapping[str, Any]) -> bool:
    return (row.get("meta") or {}).get("finish_reason") == "stop"


def harvest_pairs(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One inference pair per distinct harvest prompt: the answer that finished on ``stop`` where there is one."""
    chosen: dict[str, Mapping[str, Any]] = {}
    for row in sorted(rows, key=lambda r: str(r.get("trace_id", ""))):
        current = chosen.get(row["prompt"])
        if current is None or (_stopped(row) and not _stopped(current)):
            chosen[row["prompt"]] = row
    return [{"id": str(row.get("trace_id")), "prompt": row["prompt"], "response": row["response"]}
            for _, row in sorted(chosen.items())]


def _speedup(row: Mapping[str, Any]) -> float:
    """The row's own measured speedup: the first of the harvest's speedup fields it carries."""
    for key in ("speedup_vs_prod", "speedup_vs_ref_impl", "speedup_vs_eager"):
        value = row.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return 0.0


def kernel_references(rows: Sequence[Mapping[str, Any]]) -> dict[str, local.KernelTrace]:
    """One verified kernel trace per canonical prompt, the fastest measured candidate owning it.

    The harvest keeps every verified tuning candidate of a task, and the candidates of one task share
    their canonical prompt (op, shapes and baseline). The prompt's reference is the candidate with the
    highest measured speedup; its timestamp and then trace_id break ties.
    """
    best: dict[str, tuple[tuple[float, str, str], local.KernelTrace]] = {}
    for row in rows:
        trace = local.kernel_trace(row)
        rank = (_speedup(row), str(row.get("ts") or row.get("timestamp_utc") or ""), trace.trace_id)
        if trace.prompt not in best or rank > best[trace.prompt][0]:
            best[trace.prompt] = (rank, trace)
    return {prompt: trace for prompt, (_, trace) in best.items()}


def references(*, kernel_traces: Path = KERNEL_TRACES, harvest: Path = HARVEST, remnic: Path = REMNIC,
               probes: Path = PROBES, train: Sequence[Path] = TRAIN) -> tuple[local.References, dict[str, Any]]:
    """Load, verify and screen every reference; only clean rows become references."""
    # Integrity first: a mutated RSI row or Remnic export refuses before anything is screened.
    verified = tv.verify([harvest], [remnic])
    if not verified["ok"]:
        raise Refused(f"references fail the local trace verifier: {verified['findings'][0]}")
    parsed = local.load_store(remnic, probes)
    corpus = loader.train_hashes([str(path) for path in train])

    def counts(path: Path, checked: loader.Checked, read: int, clean: Sequence[Any], **more: Any) -> dict[str, Any]:
        return {"file": str(path.relative_to(ROOT)), "sha256": _sha(path.read_bytes()), "rows": read,
                "clean": len(clean), "overlapping": len(checked.overlaps), "unscreened": checked.unscreened,
                "boilerplate_rows": checked.boilerplate, **more}

    rows = [row for _, row in loader.jsonl_rows(kernel_traces.read_bytes(), str(kernel_traces))]
    kernel_rows = [row for row in rows if loader.kind_problem("kernel", row) is None]
    clean_kernel: list[dict[str, Any]] = []
    kernel = loader.check(iter(enumerate(kernel_rows, 1)), str(kernel_traces), "kernel", corpus, clean=clean_kernel)

    attempts = [row for _, row in loader.jsonl_rows(harvest.read_bytes(), str(harvest))]
    pairs = harvest_pairs(attempts)
    clean_pairs: list[dict[str, Any]] = []
    inference = loader.check(iter(enumerate(pairs, 1)), str(harvest), "inference", corpus, clean=clean_pairs)
    clean_rsi: list[dict[str, Any]] = []
    rsi = loader.check(iter(enumerate(attempts, 1)), str(harvest), "rsi", corpus, clean=clean_rsi)

    bundle = (remnic / "bundle.json").read_bytes()
    clean_memory: list[dict[str, Any]] = []
    memory = loader.check(loader.remnic_rows(remnic, bundle), str(remnic), "remnic", corpus, clean=clean_memory)

    traces = kernel_references(clean_kernel)
    kept = {query: expect for query, expect in parsed.probes.items()
            if set(expect) <= {record["id"] for record in clean_memory}}
    refs = local.References(
        tasks=local.task_catalog(), traces=traces,
        pairs={row["prompt"]: local.Pair(row["id"], row["response"]) for row in clean_pairs},
        rsi={prompt: [str(row.get("trace_id")) for row in clean_rsi if row["prompt"] == prompt]
             for prompt in sorted({row["prompt"] for row in clean_rsi})},
        store=local.Store({record["id"]: record["text"] for record in clean_memory}, kept),
    )
    for name, count in (("kernel trace", len(traces)), ("inference pair", len(refs.pairs)),
                        ("RSI-3 prompt", len(refs.rsi)), ("recall probe", len(kept))):
        if not count:
            raise Refused(f"no clean {name} remains after the zero-contamination screen")
    report = {
        "train": {**corpus.receipt, "files": {str(Path(path).relative_to(ROOT)): digest
                                             for path, digest in corpus.receipt["files"].items()}},
        "kernel_traces": counts(kernel_traces, kernel, len(rows), clean_kernel, verified=len(kernel_rows),
                                prompts=len(traces)),
        "inference": counts(harvest, inference, len(pairs), clean_pairs),
        "rsi": counts(harvest, rsi, len(attempts), clean_rsi),
        "remnic": {"dir": str(remnic.relative_to(ROOT)), "sha256": _sha(bundle), "records": memory.rows,
                   "clean": len(clean_memory), "probes": len(kept), "overlapping": len(memory.overlaps),
                   "unscreened": memory.unscreened, "boilerplate_rows": memory.boilerplate},
        "trace_verifier": {"ok": True, "rsi_rows": verified["rsi"]["rows"],
                           "remnic_records": verified["remnic"]["records"]},
    }
    return refs, report


# ---- the control batch ---------------------------------------------------------------


def sealed(question: str, response: str, number: int, control: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """A deterministic synthetic rollout in the sealed teacher contract; the control is sealed with it."""
    tokens = list(response.encode("utf-8"))[:64]
    backend = "cuda" if number % 2 else "metal"
    return teacher.seal_teacher_rollout({
        "schema": teacher.SCHEMA, "trace_id": f"control-{number:04d}",
        "teacher": {"model": teacher.INKLING_2_SMALL_594B_MODEL,
                    "parameter_count": teacher.TEACHER_PARAMETER_COUNT},
        "target": {"backend": backend, "arch": "sm_89" if backend == "cuda" else "apple-m4"},
        "vocab_size": 262_144, "tokens": tokens,
        "logits": [{"indices": [token], "values": [1.0]} for token in tokens],
        "messages": [{"role": "user", "content": question}], "response": response,
        "origin": CONTROL, "control": control, **extra,
    })


def _pos(source: str) -> dict[str, Any]:
    return {"expect": "pass", "source": source}


def _neg(source: str, oracle: str) -> dict[str, Any]:
    return {"expect": "fail", "source": source, "oracle": oracle}


def mutate_kernel(code: str) -> str:
    """The verified kernel with one token changed, so the reply is a different program."""
    for old, new in (("float32", "float16"), ("f32", "i32"), ("1", "2")):
        if old in code:
            return code.replace(old, new, 1)
    return "\n".join(code.splitlines()[:-1]) + "\n"


def control_batch(refs: local.References) -> Iterator[dict[str, Any]]:
    """Positive and negative controls over every clean reference, in a fixed order."""
    number = 0

    def emit(question: str, response: str, control: dict[str, Any], **extra: Any) -> dict[str, Any]:
        nonlocal number
        number += 1
        return sealed(question, response, number, control, **extra)

    for index, trace in enumerate(sorted(refs.traces.values(), key=lambda t: t.trace_id)):
        language = "glsl" if trace.schema.startswith("selfforge-apple") else "python"
        reply = f"```{language}\n{trace.code}\n```\n"
        yield emit(trace.prompt, reply, _pos(f"kernel-trace:{trace.trace_id}"), task_id=trace.task_id,
                   finish_reason="stop")
        if index % TRACE_NEGATIVE_EVERY == 0:
            yield emit(trace.prompt, reply.replace(trace.code, mutate_kernel(trace.code)),
                       _neg(f"kernel-trace:{trace.trace_id}", "kernel"), task_id=trace.task_id, finish_reason="stop")
    for prompt in sorted(refs.pairs):
        pair = refs.pairs[prompt]
        source = f"harvest:{pair.id}"
        for _ in range(PAIR[0]):
            yield emit(prompt, pair.response, _pos(source), finish_reason="stop")
        for _ in range(PAIR[1]):
            answer = (local._MEASUREMENT.sub("none", pair.response) if local.measurements(pair.response)
                      else pair.response + "\n\nSource: lxe/inference-optimization:techniques/methodology/no-such.md")
            yield emit(prompt, answer, _neg(source, "inference"), finish_reason="stop")
        for _ in range(PAIR[2]):
            yield emit(prompt, pair.response, _neg(source, "rsi"), verdict="pass", finish_reason="length")
    memory = refs.store.contents
    for query in sorted(refs.store.probes):
        expect = refs.store.probes[query]
        answer = "\n\n".join(memory[path] for path in expect)
        for _ in range(PROBE[0]):
            yield emit(query, answer, _pos(f"probe:{query}"), finish_reason="stop")
        foreign = next((path for path in sorted(memory) if path not in expect), None)
        wrong = [memory[path] for path in expect[1:]] + ([memory[foreign]] if foreign else [])
        for _ in range(PROBE[1]):
            yield emit(query, "\n\n".join(wrong), _neg(f"probe:{query}", "remnic"), finish_reason="stop")
    for index in range(UNOWNED):
        yield emit(f"What is the capital of the country number {index}?", "Paris.", _neg("unowned", "none"),
                   finish_reason="stop")
    yield emit(BARE_CODE, "```python\ndef add(a, b):\n    return a +\n```\n", _neg("unowned", "kernel"),
               finish_reason="stop")  # a program that does not parse is never right, whoever owns the prompt
    yield emit(BARE_CODE, "```python\ndef add(a, b):\n    return a + b\n```\n", _neg("unowned", "none"),
               finish_reason="stop")  # parses, but no reference owns the prompt


# ---- scoring, export, receipt ---------------------------------------------------------


def encode(trace: Mapping[str, Any]) -> bytes:
    return json.dumps(trace, sort_keys=True).encode("utf-8") + b"\n"


def _trace_id(trace: Mapping[str, Any], receipt: Mapping[str, Any]) -> str:
    return str(trace.get("trace_id") or receipt.get("trace_id") or f"line-{receipt['line']}")


def run(refs: local.References, report: Mapping[str, Any], samples: bytes, *, source: str, sft_dir: Path,
        min_rollouts: int = MIN_ROLLOUTS) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score one batch, export under the oracle gate, and prove the two agree rollout by rollout."""
    lines = samples.splitlines(keepends=True)
    traces = [row for _, row in loader.jsonl_rows(samples, "samples")]
    receipts = list(local.receipts(iter(lines), refs))
    if len(receipts) != len(traces):
        raise Refused("every sample line must get a receipt")

    sft_dir.mkdir(parents=True, exist_ok=True)
    export = distill_export.write_outputs(
        distill_export.export_batch(traces, FAMILIES, oracle_receipts=receipts), FAMILIES, sft_dir)
    families: dict[str, Any] = {}
    exported: set[str] = set()
    four = {o: "pass" for o in local.ORACLES}
    for family in FAMILIES:
        entry = export["families"][family]
        data = Path(entry["out"]).read_bytes()
        rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
        if len(rows) != entry["rows"] or _sha(data) != entry["sha256"]:
            raise Refused(f"{family}: written SFT rows do not match the export receipt")
        if any(row["oracles"] != four for row in rows):
            raise Refused(f"{family}: an exported row does not carry four oracle passes")
        exported |= {row["trace_id"] for row in rows}
        families[family] = {"rows": entry["rows"], "sha256": entry["sha256"]}

    problems: list[str] = []
    passed: set[str] = set()
    controls: Counter[str] = Counter()
    questions = set()
    for trace, receipt in zip(traces, receipts, strict=True):
        trace_id = _trace_id(trace, receipt)
        oracles_pass = all(receipt["oracles"][o]["verdict"] == "pass" for o in local.ORACLES)
        if (receipt["verdict"] == "pass") != (oracles_pass and bool(receipt.get("owners"))):
            problems.append(f"{trace_id}: verdict {receipt['verdict']} but oracle passes {oracles_pass}")
        if receipt["verdict"] == "pass":
            passed.add(trace_id)
        questions.add(_question(trace))
        control = trace.get("control") if isinstance(trace, dict) else None
        if not isinstance(control, dict):
            continue
        expect, target = control.get("expect"), control.get("oracle")
        controls[expect] += 1
        if expect == "pass" and (receipt["verdict"] != "pass" or trace_id not in exported):
            problems.append(f"{trace_id}: positive control from {control.get('source')} did not pass and export")
        if expect == "fail":
            failed = [o for o in local.ORACLES if receipt["oracles"][o]["verdict"] != "pass"]
            if receipt["verdict"] != "fail" or trace_id in exported:
                problems.append(f"{trace_id}: negative control from {control.get('source')} was exported")
            if target in local.ORACLES and target not in failed:
                problems.append(f"{trace_id}: negative control did not fail its target oracle {target}")
    if passed != exported:
        problems.append(f"exported {len(exported)} rollouts but {len(passed)} passed all four oracles")
    if export["oracle"]["admitted"] != len(passed):
        problems.append("export receipt admitted count differs from the four-pass rollouts")
    if len(receipts) < min_rollouts:
        problems.append(f"{len(receipts)} rollouts scored; need at least {min_rollouts}")

    marks = []
    for trace, receipt in zip(traces, receipts, strict=True):
        trace_id = _trace_id(trace, receipt)
        oracles = " ".join(f"{o}={receipt['oracles'][o]['verdict']}" for o in local.ORACLES)
        marks.append(f"{trace_id} {oracles} verdict={receipt['verdict']} exported={'yes' if trace_id in exported else 'no'}")
    return {
        "schema": SCHEMA,
        "ok": not problems,
        "problems": problems,
        "batch": {"source": source, "rollouts": len(receipts), "distinct_prompts": len(questions),
                  "min_rollouts": min_rollouts, "controls": {"pass": controls["pass"], "fail": controls["fail"]}},
        "references": report,
        "oracles": {o: {"owned": sum(1 for r in receipts if o in r.get("owners", {})),
                        "pass": sum(1 for r in receipts if r["oracles"][o]["verdict"] == "pass"),
                        "fail": sum(1 for r in receipts if r["oracles"][o]["verdict"] != "pass")}
                    for o in local.ORACLES},
        "verdicts": {"pass": len(passed), "fail": len(receipts) - len(passed)},
        "export": {"families": families, "admitted": export["oracle"]["admitted"],
                   "excluded": export["oracle"]["excluded"], "failing": export["oracle"]["failing"],
                   "rejected_verifier": export["batch"]["rejected_verifier"]},
        "lines": marks,
    }, receipts


def markdown(receipt: Mapping[str, Any]) -> str:
    batch, refs = receipt["batch"], receipt["references"]
    k, i, r, m = refs["kernel_traces"], refs["inference"], refs["rsi"], refs["remnic"]
    families = ", ".join(f"{name}: {entry['rows']} rows" for name, entry in receipt["export"]["families"].items())
    excluded = json.dumps(receipt["export"]["excluded"], sort_keys=True)
    controls = batch["controls"]
    out = [
        f"### G21: {batch['rollouts']} 594B rollouts against the kernel, inference, RSI and Remnic oracles "
        f"({'ok' if receipt['ok'] else 'FAILED'}; batch source: {batch['source']})", "",
        "| oracle | owned | pass | fail |", "|---|---|---|---|",
        *(f"| {o} | {v['owned']} | {v['pass']} | {v['fail']} |" for o, v in receipt["oracles"].items()),
        "",
        f"References, verified by the local trace verifier and screened for zero contamination against "
        f"{refs['train']['rows']} training rows: {k['rows']} kernel traces read, {k['verified']} verified, "
        f"{k['clean']} clean; {i['rows']} inference pairs, {i['clean']} clean; {r['rows']} RSI-3 rows, "
        f"{r['clean']} clean; {m['records']} memory records, {m['clean']} clean, {m['probes']} probes.", "",
        f"Rollouts: {receipt['verdicts']['pass']} pass all four oracles, {receipt['verdicts']['fail']} fail. "
        f"{receipt['export']['admitted']} exported to SFT ({families}); excluded {excluded}. "
        f"Controls: {controls['pass']} positive, {controls['fail']} negative.", "",
    ]
    if receipt["problems"]:
        out += ["Problems:", *(f"- {p}" for p in receipt["problems"]), ""]
    out += ["<details><summary>Per-rollout oracle lines</summary>", "", "```", *receipt["lines"], "```", "",
            "</details>", ""]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=Path, help="a captured batch (tools/fireworks_sampler.py stdout)")
    parser.add_argument("--artifact-dir", type=Path, required=True,
                        help="where receipt.json, receipts.jsonl and, for a control batch, samples.jsonl and sft/ go")
    parser.add_argument("--check", type=Path,
                        help="also require the receipt of this run to equal this committed one")
    parser.add_argument("--min-rollouts", type=int, default=MIN_ROLLOUTS)
    args = parser.parse_args(argv)
    try:
        refs, report = references()
        if args.samples is not None:
            samples, source = args.samples.read_bytes(), "samples"
        else:
            samples, source = b"".join(encode(t) for t in control_batch(refs)), CONTROL
        if source != CONTROL:
            # A capture's SFT text is private: it is rendered to prove the gate, then discarded.
            with tempfile.TemporaryDirectory() as scratch:
                receipt, receipts = run(refs, report, samples, source=source, sft_dir=Path(scratch),
                                        min_rollouts=args.min_rollouts)
        else:
            receipt, receipts = run(refs, report, samples, source=source, sft_dir=args.artifact_dir / "sft",
                                    min_rollouts=args.min_rollouts)
    except (OSError, ValueError) as exc:
        print(json.dumps({"schema": SCHEMA, "ok": False, "refused": str(exc)}))
        return 2
    out = args.artifact_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (out / "receipts.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in receipts),
                                        encoding="utf-8")
    if source == CONTROL:
        (out / "samples.jsonl").write_bytes(samples)
    print(markdown(receipt))
    if args.check is not None:
        committed = json.loads(args.check.read_text(encoding="utf-8"))
        if committed != receipt:
            differing = sorted(k for k in set(committed) | set(receipt) if committed.get(k) != receipt.get(k))
            print(f"{args.check}: stale; this run's receipt differs in {differing}", file=sys.stderr)
            return 1
        print(f"{args.check}: reproduces from this run ({receipt['batch']['rollouts']} rollouts, "
              f"{receipt['export']['admitted']} exported)")
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
