#!/usr/bin/env python3
"""Run the held-out Lean 4 kernel-spec benchmark against a local model endpoint.

One offline command. The task set is fixed: every theorem in the committed
held-out index (``specs/kernel/lean/benchmark_holdout.json``, machine-guarded
against the pinned Coreglass benchmark by ``scripts/check_benchmark_holdout.py``).
For each theorem the scorer asks a configurable local model endpoint for a
self-contained Lean 4 proof, or reads a prepared candidate from a directory,
then lets the pinned Lean 4 kernel decide. Nothing is scored by text matching.

Verdicts per theorem:

* ``pass``    — the kernel proved the pinned statement, axiom audit clean.
* ``failed``  — a candidate was produced but the kernel (or the static proof
  rules) rejected it. This includes ``sorry``, user axioms, and proofs of a
  different statement than the pinned one.
* ``error``   — infrastructure: the endpoint request failed, or the kernel run
  timed out or could not execute.
* ``skipped`` — the theorem was not scored (``--only``, or no candidate file in
  ``--candidates-dir``).

The pass rate divides by the whole fixed set, so an errored or skipped theorem
never counts as a pass. The JSON receipt records per-theorem verdicts, the
pass rate and the exact Lean toolchain, and is sealed with a canonical payload
digest like every other receipt in this repo.

Usage:
    python3 scripts/run_lean_holdout_benchmark.py \\
        --endpoint http://127.0.0.1:8000/v1 --model my-model \\
        --out data/receipts/lean_holdout_benchmark_receipt.json
    python3 scripts/run_lean_holdout_benchmark.py \\
        --candidates-dir tests/fixtures/lean_holdout_benchmark/good --out receipt.json

Exit codes: 0 complete run (every theorem scored pass/failed), 1 incomplete
(any error or skipped verdict; the receipt is still written), 2 configuration
or index errors, 3 no usable pinned Lean toolchain (inconclusive, never a pass).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from . import export_lean_spec_sft as exporter
    from . import lean_kernel_proof_gate as gate
    from . import lean_kernel_spec_prover as verifier
else:
    import export_lean_spec_sft as exporter
    import lean_kernel_proof_gate as gate
    import lean_kernel_spec_prover as verifier

SCHEMA = "lean-holdout-benchmark/1"
DEFAULT_RECEIPT = Path("data/receipts/lean_holdout_benchmark_receipt.json")
FENCE_RE = re.compile(r"```([A-Za-z0-9]*)[ \t]*\n(.*?)(?:```|$)", re.DOTALL)
LEAN_LANGS = {"", "lean", "lean4"}

VERDICTS = ("pass", "failed", "error", "skipped")


class EndpointError(RuntimeError):
    """The model endpoint could not be queried for one theorem."""


class BenchmarkConfigError(ValueError):
    """The benchmark configuration or the held-out index is invalid."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def load_holdout(path: Path | None = None) -> dict[str, str]:
    """Load and validate the committed held-out index: the fixed task set."""
    source = path or exporter.BENCHMARK_HOLDOUT
    try:
        index = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkConfigError(f"cannot read held-out index: {exc}") from exc
    names = {name for required in gate.REQUIRED.values() for name in required}
    statements = index.get("statements") if isinstance(index, dict) else None
    if not isinstance(index, dict) or index.get("coreglass_ref") != gate.COREGLASS_REF:
        raise BenchmarkConfigError(
            f"held-out index pins coreglass_ref {index.get('coreglass_ref')!r}, "
            f"the gate pins {gate.COREGLASS_REF!r}"
        )
    if not isinstance(statements, dict) or set(statements) != names:
        raise BenchmarkConfigError(
            "held-out index statements must cover exactly the required Coreglass theorems"
        )
    bad = sorted(name for name, text in statements.items()
                 if not isinstance(text, str) or not text.strip())
    if bad:
        raise BenchmarkConfigError(
            f"held-out statements must be non-empty strings: {', '.join(bad)}"
        )
    return {name: statements[name] for name in sorted(statements)}


def _prompt(name: str, statement: str) -> str:
    return (
        "Write a self-contained Lean 4 proof of this kernel spec.\n\n"
        f"Required theorem:\n- {name} : {statement}\n\n"
        "Rules: define every identifier the theorem needs; import nothing; no "
        "sorry, axioms, or native_decide; prove exactly the stated type.\n"
        "End the file with exactly these two lines:\n"
        f"#print axioms {name}\n"
        f"#check @{name}\n\n"
        "Return only the Lean source."
    )


def _extract_lean(response: str) -> str:
    """Pull the Lean source out of a chat response.

    Prefer a fenced block labelled lean/lean4; then any fenced block; then the
    raw text. Deterministic: the first qualifying block wins.
    """
    blocks = FENCE_RE.findall(response)
    for lang, body in blocks:
        if lang.lower() in LEAN_LANGS:
            return body.strip()
    if blocks:
        return blocks[0][1].strip()
    return response.strip()


def _chat(
    base_url: str, model: str, prompt: str, timeout_s: float, api_key: str | None,
) -> str:
    """POST one chat completion to an OpenAI-compatible local endpoint."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url,
        data=json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, json.JSONDecodeError, ValueError) as exc:
        raise EndpointError(f"{type(exc).__name__}: {exc}") from exc
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise EndpointError(f"malformed response: {exc}") from exc
    if not isinstance(content, str):
        raise EndpointError("response message content is not a string")
    return content


def _score_candidate(
    binary: str, name: str, statement: str, source: str, kernel_timeout_ms: int,
) -> dict:
    """Kernel-check one candidate and map the kernel verdict."""
    entry = {
        "id": f"holdout-{name}",
        "path": "candidate.lean",
        "split": "holdout",
        "theorems": [{"name": name, "statement": statement}],
        "timeout_ms": kernel_timeout_ms,
        "property": "",
        "smt_spec": None,
    }
    with tempfile.TemporaryDirectory() as proof_dir:
        path = Path(proof_dir) / "candidate.lean"
        path.write_bytes(source.encode("utf-8"))
        proof = verifier.verify_spec(entry, path.parent, binary, isolated=True)
    verdict = {"proved": "pass", "failed": "failed", "refused": "failed", "error": "error"}
    return {
        "name": name,
        "statement": statement,
        "verdict": verdict[proof["status"]],
        "kernel_status": proof["status"],
        "detail": proof["detail"],
        "candidate_sha256": proof["sha256"],
        "elapsed_ms": proof["elapsed_ms"],
    }


def run_benchmark(
    *,
    endpoint: str | None,
    model: str | None,
    candidates_dir: Path | None,
    only: set[str] | None,
    api_key: str | None,
    lean: str | None,
    request_timeout_s: float,
    kernel_timeout_ms: int,
) -> tuple[dict, int]:
    """Score the fixed held-out set. Returns (receipt, exit code)."""
    started = _utc_now()
    started_perf = time.perf_counter()
    tasks = load_holdout()
    try:
        pinned, _ = verifier.load_manifest(verifier.DEFAULT_MANIFEST)
        binary, version = exporter._toolchain(lean)
    except verifier.LeanUnavailable as exc:
        print(f"run-lean-holdout-benchmark: {exc}", file=sys.stderr)
        return {}, 3
    except (verifier.ToolchainMismatch, verifier.ManifestError) as exc:
        print(f"run-lean-holdout-benchmark: {exc}", file=sys.stderr)
        return {}, 2
    toolchain = {
        "version": version,
        "pinned": pinned["lean"]["version"],
        "archive_sha256": pinned["lean"]["archive_sha256"],
    }

    records: list[dict] = []
    candidates: dict[str, str] = {}
    read_errors: dict[str, str] = {}
    if candidates_dir is not None:
        for name in tasks:
            path = candidates_dir / f"{name}.lean"
            if not path.is_file():
                continue
            try:
                candidates[name] = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                read_errors[name] = f"candidate file could not be read: {exc}"
        for path in sorted(candidates_dir.glob("*.lean")):
            if path.stem not in tasks:
                print(
                    f"run-lean-holdout-benchmark: ignoring {path.name}: "
                    "not a theorem in the held-out index",
                    file=sys.stderr,
                )

    for name, statement in tasks.items():
        if only is not None and name not in only:
            records.append({
                "name": name, "statement": statement, "verdict": "skipped",
                "kernel_status": "not_selected", "detail": "not selected by --only",
                "candidate_sha256": None, "elapsed_ms": 0.0,
            })
            continue
        if candidates_dir is not None:
            if name in read_errors:
                records.append({
                    "name": name, "statement": statement, "verdict": "failed",
                    "kernel_status": "no_candidate", "detail": read_errors[name],
                    "candidate_sha256": None, "elapsed_ms": 0.0,
                })
                continue
            if name not in candidates:
                records.append({
                    "name": name, "statement": statement, "verdict": "skipped",
                    "kernel_status": "no_candidate",
                    "detail": f"no candidate file {name}.lean in {candidates_dir}",
                    "candidate_sha256": None, "elapsed_ms": 0.0,
                })
                continue
            records.append(_score_candidate(
                binary, name, statement, candidates[name], kernel_timeout_ms,
            ))
            continue
        try:
            response = _chat(
                endpoint, model, _prompt(name, statement), request_timeout_s, api_key,
            )
        except EndpointError as exc:
            records.append({
                "name": name, "statement": statement, "verdict": "error",
                "kernel_status": "endpoint_error", "detail": str(exc),
                "candidate_sha256": None, "elapsed_ms": 0.0,
            })
            continue
        source = _extract_lean(response)
        if not source:
            records.append({
                "name": name, "statement": statement, "verdict": "failed",
                "kernel_status": "no_candidate",
                "detail": "model returned no usable Lean source",
                "candidate_sha256": None, "elapsed_ms": 0.0,
            })
            continue
        records.append(_score_candidate(binary, name, statement, source, kernel_timeout_ms))

    counts = {verdict: 0 for verdict in VERDICTS}
    for record in records:
        counts[record["verdict"]] += 1
    total = len(records)
    receipt = {
        "schema": SCHEMA,
        "track": "lean-spec-holdout",
        "started_utc": started,
        "finished_utc": _utc_now(),
        "duration_ms": round((time.perf_counter() - started_perf) * 1000, 3),
        "mode": "candidates-dir" if candidates_dir is not None else "endpoint",
        "endpoint": None if candidates_dir is not None else {"base_url": endpoint, "model": model},
        "candidates_dir": str(candidates_dir) if candidates_dir is not None else None,
        "holdout": {
            "coreglass_ref": gate.COREGLASS_REF,
            "index_sha256": verifier._sha256_file(exporter.BENCHMARK_HOLDOUT),
        },
        "lean": toolchain,
        "theorems": records,
        "n_total": total,
        "n_pass": counts["pass"],
        "n_failed": counts["failed"],
        "n_error": counts["error"],
        "n_skipped": counts["skipped"],
        "pass_rate": round(counts["pass"] / total, 4) if total else 0.0,
        "verdict": "COMPLETE" if not counts["error"] and not counts["skipped"] else "INCOMPLETE",
    }
    return verifier.with_payload_digest(receipt), 0 if receipt["verdict"] == "COMPLETE" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--endpoint",
        help="OpenAI-compatible chat completions base URL, e.g. http://127.0.0.1:8000/v1",
    )
    inputs.add_argument(
        "--candidates-dir", type=Path,
        help="directory of prepared candidate proofs named <theorem>.lean",
    )
    parser.add_argument("--model", help="model name to send to the endpoint (with --endpoint)")
    parser.add_argument("--only", help="comma-separated subset of holdout theorem names to score")
    parser.add_argument(
        "--api-key-env",
        help="name of the environment variable holding the endpoint bearer token, if any; "
        "the token itself is never an argument",
    )
    parser.add_argument("--lean", help="installed Lean release executable (not an elan shim)")
    parser.add_argument(
        "--request-timeout-seconds", type=float, default=180.0,
        help="per-theorem endpoint request timeout (default 180)",
    )
    parser.add_argument(
        "--kernel-timeout-ms", type=int, default=120_000,
        help="per-theorem Lean kernel timeout in ms (default 120000)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_RECEIPT, help="output receipt JSON path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.endpoint is not None and not args.model:
        print("run-lean-holdout-benchmark: --model is required with --endpoint", file=sys.stderr)
        return 2
    api_key = None
    if args.api_key_env:
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            print(
                f"run-lean-holdout-benchmark: environment variable {args.api_key_env} "
                "is not set or empty",
                file=sys.stderr,
            )
            return 2
    only = None
    if args.only:
        only = {name.strip() for name in args.only.split(",") if name.strip()}
        unknown = sorted(only - set(load_holdout()))
        if unknown:
            print(
                f"run-lean-holdout-benchmark: unknown holdout theorem(s): {', '.join(unknown)}",
                file=sys.stderr,
            )
            return 2
    receipt, exit_code = run_benchmark(
        endpoint=args.endpoint,
        model=args.model,
        candidates_dir=args.candidates_dir,
        only=only,
        api_key=api_key,
        lean=args.lean,
        request_timeout_s=args.request_timeout_seconds,
        kernel_timeout_ms=args.kernel_timeout_ms,
    )
    if not receipt:
        return exit_code
    out = verifier._repo_path(args.out, verifier.REPO_ROOT).resolve()
    verifier.write_json(out, receipt)
    print(json.dumps({
        "verdict": receipt["verdict"],
        "receipt": verifier._display_path(out, verifier.REPO_ROOT),
        "n_total": receipt["n_total"],
        "n_pass": receipt["n_pass"],
        "n_failed": receipt["n_failed"],
        "n_error": receipt["n_error"],
        "n_skipped": receipt["n_skipped"],
        "pass_rate": receipt["pass_rate"],
        "payload_sha256": receipt["payload_sha256"],
    }, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
