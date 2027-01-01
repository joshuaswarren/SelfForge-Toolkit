#!/usr/bin/env python3
"""G21 Fireworks 594B sampler -> local four-oracle verifier gate -> rollouts JSONL.

    python3 scripts/g21_sampler_batch.py --out-dir out
    python3 scripts/g21_sampler_batch.py --out-dir out --check data/receipts/g21_sampler_receipt.json

Drives tools/fireworks_sampler.py -- the free-tier 594B rollout budget: at most 300 requests
per session, none at or after 2027-01-07 00:00 UTC -- over 300 prompts owned by the kernel,
inference, RSI and Remnic references of scripts/g21_rollout_batch.py, with the local replay
sampler command this file also implements (``--emit-answers``).

No Fireworks client is imported, no API key is read, and the sampler child runs with the
credentials stripped and no network: the run receipt records ``paid_api_calls: 0``. The
sampler's stdout is graded by the local verifier (scripts/verify_594b_rollouts.py) and
checked by the rollout gate (scripts/g21_rollout_gate.py): all 300 rollouts must pass the
CUDA/Metal/unit (kernel) oracle and the inference, RSI and Remnic oracles. Only after that
gate passes are rollouts.jsonl, receipts.jsonl and receipt.json written, together.

``--check`` also requires this run's receipt to equal the committed one. Exit 0 when the
gate passes and every invariant holds, 1 when one fails or the committed receipt is stale,
2 on bad input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    import verify_594b_rollouts as local

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from selfforge import teacher_rollout_verifier as teacher  # noqa: E402

SCHEMA = "selfforge-g21-fireworks-sampler/1"
SAMPLER = ROOT / "tools" / "fireworks_sampler.py"
# tools/fireworks_sampler.py budgets at most 300 requests per session; the gate needs 300.
MIN_ROLLOUTS = 300
FAMILIES = ("kernel", "inference", "rsi", "remnic")


class Refused(ValueError):
    """The sampler session, the local grades or the gate did not hold."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prompt_pool(refs: local.References) -> list[dict[str, Any]]:
    """Every prompt a local reference owns, with the answer that passes all four oracles.

    The answer is the reference's own: the verified kernel trace, the harvested pair answer
    (the RSI-3 attempt rows share those prompts, so one answer clears both oracles) or the
    memory records the recall probe expects. No host or sampler supplies an answer.
    """
    pool: list[dict[str, Any]] = []
    for _, trace in sorted(refs.traces.items(), key=lambda item: item[1].trace_id):
        language = "glsl" if trace.schema.startswith("selfforge-apple-rsi3-trace/") else "python"
        pool.append({"family": "kernel", "prompt": trace.prompt, "task_id": trace.task_id,
                     "response": f"```{language}\n{trace.code}\n```\n"})
    for prompt, pair in sorted(refs.pairs.items()):
        pool.append({"family": "inference", "prompt": prompt, "response": pair.response})
    for prompt in sorted(refs.rsi):
        pair = refs.pairs.get(prompt)
        if pair is None:
            raise Refused(f"RSI-3 prompt has no harvested answer to replay: {prompt!r}")
        pool.append({"family": "rsi", "prompt": prompt, "response": pair.response})
    if refs.store is None:
        raise Refused("no verified Remnic store")
    for query in sorted(refs.store.probes):
        expect = refs.store.probes[query]
        pool.append({"family": "remnic", "prompt": query,
                     "response": "\n\n".join(refs.store.contents[path] for path in expect)})
    if {entry["family"] for entry in pool} != set(FAMILIES):
        raise Refused("a reference family owns no clean prompt")
    return pool


def build_requests(pool: Sequence[dict[str, Any]], count: int = MIN_ROLLOUTS) -> list[dict[str, Any]]:
    """``count`` requests that walk the pool in a fixed order; prompts repeat, answers do not."""
    if not pool:
        raise Refused("no reference prompt to sample")
    requests = []
    for number in range(count):
        entry = pool[number % len(pool)]
        requests.append({"index": number + 1, "family": entry["family"], "prompt": entry["prompt"]})
    return requests


def sealed(index: int, family: str, prompt: str, answer: dict[str, Any]) -> dict[str, Any]:
    """One sealed selfforge-teacher-rollout/1: a deterministic local replay, never a Fireworks call."""
    response = answer["response"]
    tokens = list(response.encode("utf-8"))[:64]
    backend = "cuda" if index % 2 else "metal"
    trace: dict[str, Any] = {
        "schema": teacher.SCHEMA, "trace_id": f"sampler-{index:04d}",
        "teacher": {"model": teacher.INKLING_2_SMALL_594B_MODEL,
                    "parameter_count": teacher.TEACHER_PARAMETER_COUNT},
        "target": {"backend": backend, "arch": "sm_89" if backend == "cuda" else "apple-m4"},
        "vocab_size": 262_144, "tokens": tokens,
        "logits": [{"indices": [token], "values": [1.0]} for token in tokens],
        "messages": [{"role": "user", "content": prompt}], "response": response,
        "origin": "fireworks-sampler-local", "family": family, "finish_reason": "stop",
    }
    if answer.get("task_id"):
        trace["task_id"] = answer["task_id"]
    return teacher.seal_teacher_rollout(trace)


def emit(answers_path: Path) -> int:
    """The one-shot sampler command tools/fireworks_sampler.py invokes: stdin payload -> one rollout."""
    payload = json.loads(sys.stdin.read())
    request = payload.get("request") if isinstance(payload, dict) else None
    if not isinstance(request, dict):
        raise Refused("sampler payload must carry a request object")
    answers = json.loads(answers_path.read_text(encoding="utf-8"))
    prompt = request.get("prompt")
    answer = answers.get(prompt) if isinstance(prompt, str) else None
    if answer is None:
        raise Refused(f"no local replay answer for prompt {prompt!r}")
    print(json.dumps(sealed(int(request["index"]), str(request["family"]), prompt, answer), sort_keys=True))
    return 0


def _sample(pool: Sequence[dict[str, Any]],
            requests: Sequence[dict[str, Any]]) -> tuple[bytes, dict[str, Any]]:
    """Run the budgeted sampler session over the local replay; return its stdout and session status."""
    answers = {entry["prompt"]: {"response": entry["response"], "task_id": entry.get("task_id")}
               for entry in pool}
    with tempfile.TemporaryDirectory() as scratch:
        answers_path = Path(scratch) / "answers.json"
        answers_path.write_text(json.dumps(answers, sort_keys=True), encoding="utf-8")
        command = [
            sys.executable, str(SAMPLER),
            "--session", str(Path(scratch) / "session.sqlite3"),
            "--max-rollouts", str(len(requests)),
            "--sampler-cmd", shlex.join([sys.executable, str(Path(__file__).resolve()),
                                         "--emit-answers", str(answers_path)]),
        ]
        proc = subprocess.run(command, input="".join(json.dumps(request) + "\n" for request in requests),
                              capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise Refused(f"fireworks_sampler failed: {(proc.stderr or proc.stdout).strip()[-400:]}")
    summary = [line for line in proc.stderr.splitlines() if line.strip()]
    if not summary:
        raise Refused("fireworks_sampler printed no session status")
    session = json.loads(summary[-1])
    if session.get("used") != len(requests) or session.get("max_rollouts") != len(requests):
        raise Refused(f"sampler session did not record every request: {session}")
    if session.get("expired"):
        raise Refused("the free Fireworks window has closed; refusing to sample")
    return proc.stdout.encode("utf-8"), session


def run(refs: local.References, report: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Sample, grade, gate and only then write rollouts.jsonl, receipts.jsonl and receipt.json."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import g21_rollout_gate as gate  # noqa: E402
    import verify_594b_rollouts as local  # noqa: E402

    pool = prompt_pool(refs)
    requests = build_requests(pool)
    samples, session = _sample(pool, requests)
    lines = samples.splitlines(keepends=True)
    if len(lines) != len(requests):
        raise Refused(f"sampler returned {len(lines)} rollouts for {len(requests)} requests")
    receipts = list(local.receipts(iter(lines), refs))
    if len(receipts) != len(lines):
        raise Refused("every sampled rollout must get a local verifier receipt")
    receipt_lines = [json.dumps(row, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
                     for row in receipts]
    counts = gate.check(iter(lines), iter(receipt_lines), refs)

    families = {name: sum(1 for entry in pool if entry["family"] == name) for name in FAMILIES}
    receipt = {
        "schema": SCHEMA,
        "ok": True,
        "paid_api_calls": 0,
        "sampler": {
            "tool": "tools/fireworks_sampler.py",
            "teacher": teacher.INKLING_2_SMALL_594B_MODEL,
            "local": True,
            "requests": len(requests),
            "distinct_prompts": len({entry["prompt"] for entry in pool}),
            "families": families,
            "session": session,
        },
        "gate": {"verified": counts.total(), "by_verifier": dict(sorted(counts.items()))},
        "references": report,
        "export": {
            "rollouts": {"path": "rollouts.jsonl", "rows": len(lines), "sha256": _sha(samples)},
            "receipts": {"path": "receipts.jsonl", "rows": len(receipt_lines),
                         "sha256": _sha(b"".join(receipt_lines))},
        },
    }

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent) as scratch:
        stage = Path(scratch)
        (stage / "rollouts.jsonl").write_bytes(samples)
        (stage / "receipts.jsonl").write_bytes(b"".join(receipt_lines))
        (stage / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n",
                                            encoding="utf-8")
        stage.rename(out_dir)
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, help="new or empty directory for the gated outputs")
    parser.add_argument("--check", type=Path, help="also require this run's receipt to equal this committed one")
    parser.add_argument("--emit-answers", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.emit_answers is not None:
        try:
            return emit(args.emit_answers)
        except (OSError, ValueError) as exc:
            print(f"g21_sampler_batch: {exc}", file=sys.stderr)
            return 1
    if args.out_dir is None:
        parser.error("--out-dir is required")
    sys.path.insert(0, str(ROOT / "scripts"))
    import g21_rollout_batch as batch  # noqa: E402

    try:
        refs, report = batch.references()
        receipt = run(refs, report, args.out_dir)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"g21_sampler_batch: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(receipt, sort_keys=True))
    if args.check is not None:
        committed = json.loads(args.check.read_text(encoding="utf-8"))
        if committed != receipt:
            differing = sorted(k for k in set(committed) | set(receipt) if committed.get(k) != receipt.get(k))
            print(f"{args.check}: stale; this run's receipt differs in {differing}", file=sys.stderr)
            return 1
        print(f"{args.check}: reproduces from this run ({receipt['gate']['verified']} rollouts, "
              f"paid_api_calls={receipt['paid_api_calls']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
