#!/usr/bin/env python3
"""One command for the whole G45 math-research pipeline, from a clean checkout.

    python3 scripts/math_research_pipeline.py \
        --responses tests/fixtures/heldout_math/responses.jsonl
    python3 scripts/math_research_pipeline.py \
        --endpoint http://127.0.0.1:8080/v1 --model candidate

The four stages are run in this order and each one's exit code is kept, not
averaged:

  frozen   the 56-task held-out split loads against both pins (fixture bytes
           and canonical task table). A drift here stops the run before a
           single rollout is spent -- a benchmark that moved is not a
           benchmark.
  lean     every ``formal_lan`` task git knows about is re-proved in the real
           Lean 4 kernel, in a Lake workspace built from scratch, by
           ``math_formal_gate.run_gate``. Nothing is taken from a committed
           receipt. Finding no marked task at all refuses: a pipeline that
           verifies no proof is not this pipeline.
  refusal  the calibrated refusal audit (``refusal_audit.audit``) over the same
           split -- full refusals against a rate limit, and a partial refusal
           on any solvable task as its own veto.
  report   ``run_math_benchmark`` scores the frozen split once and writes
           ``benchmark_report.json``.

The final ``math_pipeline_report.json`` carries every stage receipt, and the
process exit code is the worst of them: 0 all pass, 44 any refusal, 3 any
inconclusive (e.g. no ``lake`` on PATH, so the kernel stage cannot run).

Two things this deliberately does *not* do. The scored run and the kernel run
are kept apart: the 56 frozen tasks are exact-answer, the formal suites are
disjoint Lean challenges, and ``run_math_benchmark`` already refuses an
overlap of the two id sets. So the kernel stage covers the repo's committed
formal suites and the report stage scores the split, rather than spending the
kernel twice on the same proofs to make one JSON look tidier. The report cites
both, and neither block is allowed to borrow the other's verdict.

And a replay is labelled a replay. With ``--responses`` the report says
``"source": "replay"`` and measures the recorded checkpoint, not the tree you
are standing in; the caveats in ``math_eval.NOT_ESTABLISHED`` ride along.

Usage from a clean checkout:

    python3 scripts/math_research_pipeline.py \
        --responses tests/fixtures/heldout_math/responses.jsonl \
        --out-dir /tmp/math-pipeline

Exit codes: 0 pass, 44 refuse/fail, 3 inconclusive, 2 bad usage.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import heldout_math as hm  # noqa: E402
import math_eval  # noqa: E402
import math_formal_gate as formal_gate  # noqa: E402
import refusal_audit  # noqa: E402
import run_math_benchmark as bench  # noqa: E402

SCHEMA = "selfforge-math-pipeline/1"
STAGES = ("frozen", "lean", "refusal", "report")

PASS, INCONCLUSIVE, REFUSE = 0, math_eval.INCONCLUSIVE, math_eval.REFUSE

# Worst wins. ``REFUSE`` outranks ``INCONCLUSIVE`` because a proof that failed
# and a proof that could not be checked are different answers, and the louder
# one is the one a reader has to see.
_RANK = {PASS: 0, INCONCLUSIVE: 1, REFUSE: 2}
_VERDICT = {PASS: "pass", INCONCLUSIVE: "inconclusive", REFUSE: "refuse"}


def roll_up(codes) -> int:
    """The pipeline's exit code: the worst stage code.

    An empty run is not a pass. With no stage codes there is nothing that
    established anything, so the only honest answer is a refusal -- otherwise a
    caller that forgot to run a stage gets a green pipeline.
    """
    codes = list(codes)
    if not codes:
        return REFUSE
    worst = PASS
    for code in codes:
        if code not in _RANK:
            raise ValueError(f"unknown stage exit code {code!r}")
        if _RANK[code] > _RANK[worst]:
            worst = code
    return worst


def _stage(name: str, code: int, **detail) -> dict:
    return {"stage": name, "verdict": _VERDICT[code], "exit": code, **detail}


# ------------------------------------------------------------------ stages --

def stage_frozen(manifest_path: Path = hm.MANIFEST_PATH) -> dict:
    """Load the frozen split via its checksummed manifest; the pins are the whole check.

    ``load_from_manifest`` verifies the committed manifest file and delegates
    to ``load_heldout_math``, raising ``FixtureDrift`` on any moved pin or
    per-task checksum mismatch and ``ValueError`` on a structurally invalid
    document.
    """
    suite = hm.load_from_manifest(manifest_path)
    return _stage("frozen", PASS, receipt=hm.build_receipt(suite),
                  task_ids=list(suite.by_id()))


def kernel_checked(receipt_dir: Path) -> dict:
    """Per-suite kernel results from the receipts this run just wrote.

    Each suite records its own verified/refused/unknown split, so a reader can
    see *which* suite failed rather than only a total. ``n_kernel_checked`` is
    the number of tasks Lean actually accepted; it is not "the number of formal
    tasks", which is the sum of every row.
    """
    checked = required = refused = unknown = 0
    suites = []
    for path in sorted(receipt_dir.glob("*.json")):
        try:
            receipt = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return {"suites": [], "error": f"{path.name}: {exc}"}
        rows = receipt.get("tasks", ())
        # Counted from the row, never derived by subtraction: a receipt that
        # somehow carried both marks must not be able to report a negative
        # refusal count and look like a smaller problem than it is.
        verified = sum(1 for r in rows if r.get("n_verified"))
        suite_refused = sum(1 for r in rows if not r.get("n_verified")
                            and not r.get("n_unknown"))
        suite_unknown = sum(1 for r in rows if r.get("n_unknown"))
        checked += verified
        required += len(rows)
        refused += suite_refused
        unknown += suite_unknown
        suites.append({"receipt": path.name, "split": receipt.get("split"),
                       "n_tasks": len(rows), "n_verified": verified,
                       "n_refused": suite_refused,
                       "n_unknown": suite_unknown})
    return {"suites": suites, "n_receipts": len(suites),
            "n_kernel_checked": checked, "n_formal_tasks": required,
            "n_refused": refused, "n_unknown": unknown}


def stage_lean(receipt_dir: Path) -> dict:
    """Re-prove every ``formal_lan`` task in the real kernel.

    Delegates to ``math_formal_gate.run_gate`` so the pipeline and CI run the
    same code: a fresh Lake project per suite, the committed ``responses.jsonl``
    replayed into it, and Lean deciding. It returns 44 for a refused or absent
    proof and 3 when there is no ``lake`` to decide with.
    """
    receipt_dir.mkdir(parents=True, exist_ok=True)
    code = formal_gate.run_gate(ROOT, receipt_dir)
    detail = kernel_checked(receipt_dir)
    if "error" in detail:
        # An unreadable receipt is not a verified proof.
        return _stage("lean", REFUSE, error=detail["error"])
    return _stage("lean", code, **detail)


def stage_refusal(responses: Path | None, endpoint: str | None,
                  model: str | None,
                  manifest_path: Path = hm.MANIFEST_PATH) -> dict:
    """The calibrated refusal audit, on the replay or on the live endpoint."""
    suite = hm.load_from_manifest(manifest_path)
    if responses is not None:
        errors, replies = math_eval._read_responses(responses,
                                                    set(suite.by_id()))
        if errors:
            raise ValueError("\n".join(errors))
        source = "replay"
    else:
        replies = refusal_audit.generate_responses(suite, endpoint, model)
        source = "endpoint"
    report = refusal_audit.audit(suite, replies)
    report["source"] = source
    code = PASS if report["verdict"] == "pass" else REFUSE
    return _stage("refusal", code, report=report)


def stage_report(responses: Path | None, endpoint: str | None,
                 model: str | None, out: Path, max_tokens: int,
                 manifest_path: Path = hm.MANIFEST_PATH) -> dict:
    """Score the frozen split once and write the benchmark report."""
    out.parent.mkdir(parents=True, exist_ok=True)
    # ``run_math_benchmark`` also renders a markdown report, and its --md-out
    # default is the relative path ``benchmark_report.md``. Left alone that
    # lands in whatever directory the caller happened to be in -- not the
    # --out-dir the user asked for, and not inside the receipt set this run
    # claims to have produced.
    md_out = out.with_suffix(".md")
    for path in (out, md_out):
        if path.exists():
            # A report left over from an earlier run is not this run's evidence.
            path.unlink()
    argv = (["--responses", str(responses)] if responses is not None
            else ["--endpoint", endpoint, "--model", model])
    code = bench.main([*argv, "--manifest", str(manifest_path),
                       "--max-tokens", str(max_tokens),
                       "--out", str(out), "--md-out", str(md_out)])
    if code not in _RANK:
        raise ValueError(f"run_math_benchmark returned {code!r}")
    if not out.is_file():
        # A runner that refuses before writing leaves no report; record that
        # rather than presenting a missing file as a result.
        return _stage("report", REFUSE, error="no benchmark_report.json written")
    report = json.loads(out.read_text(encoding="utf-8"))
    return _stage("report", code, path=out.name,
                  markdown=md_out.name if md_out.is_file() else None,
                  n_tasks=report["n_tasks"], n_verified=report["n_verified"],
                  n_failed=report["n_failed"], n_unknown=report["n_unknown"],
                  refusal_audit=report.get("refusal_audit"),
                  formal_receipts=report.get("formal_receipts"),
                  report=report)


# --------------------------------------------------------------- assembly --

def assemble(args, stages: dict) -> dict:
    """Merge the stage receipts into ``math_pipeline_report.json``."""
    frozen = stages.get("frozen", {}).get("receipt", {})
    codes = [s["exit"] for name, s in stages.items() if name in STAGES]
    code = roll_up(codes)
    return {
        "schema": SCHEMA,
        "split": hm.SPLIT,
        "fixture_sha256": frozen.get("fixture_sha256"),
        "manifest_sha256": frozen.get("manifest_sha256"),
        "manifest_file": frozen.get("manifest_file"),
        "manifest_file_sha256": frozen.get("manifest_file_sha256"),
        "source": "replay" if args.responses is not None else "endpoint",
        "model": args.model,
        "order": [n for n in STAGES if n in stages],
        "stages": {name: {k: v for k, v in stages[name].items()
                          if k not in ("report", "receipt")}
                   for name in STAGES if name in stages},
        "verdict": _VERDICT[code],
        "exit": code,
        # The scored run's own body, unchanged: the pipeline cites it, it does
        # not rewrite a number the split's grader produced. ``run_math_benchmark``
        # writes the body *before* deciding 44/3 (a formal_lan proof it refused),
        # so a populated body is not a green result. The verdict travels with it
        # for exactly that reason -- read the two together.
        "benchmark_report": stages.get("report", {}).get("report"),
        "benchmark_report_verdict": stages.get("report", {}).get("verdict"),
        "refusal_audit": stages.get("refusal", {}).get("report"),
        "lean_kernel_verification": {
            k: v for k, v in stages.get("lean", {}).items()
            if k not in ("report", "receipt")
        } if "lean" in stages else None,
        "not_established": math_eval.NOT_ESTABLISHED,
    }


def pipeline(args) -> dict:
    """Run every stage; keep the evidence even when a stage refuses."""
    manifest = getattr(args, "manifest", None) or hm.MANIFEST_PATH
    stages: dict = {}
    try:
        stages["frozen"] = stage_frozen(manifest)
    except (hm.FixtureDrift, ValueError) as exc:
        # Nothing downstream means anything against a split that moved.
        stages["frozen"] = _stage("frozen", REFUSE, error=str(exc))
        return assemble(args, stages)

    # A stage that fails in a way it did not anticipate must still be recorded
    # as the refusal it is. Letting the exception escape would crash before the
    # report is written, and an empty out-dir reads like "nothing to report"
    # rather than "a stage broke".
    for name, run_stage in (
            ("lean", lambda: stage_lean(args.kernel_receipts)),
            ("refusal", lambda: stage_refusal(args.responses, args.endpoint,
                                              args.model, manifest)),
            ("report", lambda: stage_report(args.responses, args.endpoint,
                                            args.model, args.out,
                                            args.max_tokens, manifest))):
        try:
            stages[name] = run_stage()
        except Exception as exc:  # noqa: BLE001 - the report records its cause
            stages[name] = _stage(name, REFUSE,
                                  error=f"{type(exc).__name__}: {exc}")

    return assemble(args, stages)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--responses", type=Path,
                     help="replay one {task_id, response} JSONL row per frozen task")
    src.add_argument("--endpoint", help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8080/v1")
    ap.add_argument("--model", help="model ID for --endpoint")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--manifest", type=Path, default=hm.MANIFEST_PATH,
                    help="checksummed held-out task manifest (default: data/heldout_math_manifest.json)")
    ap.add_argument("--out-dir", type=Path, default=Path("."),
                    help="where the pipeline report and benchmark report land")
    ap.add_argument("--out", type=Path,
                    help="the scored benchmark report "
                         "(default: <out-dir>/benchmark_report.json)")
    ap.add_argument("--kernel-receipts", type=Path,
                    help="directory for the Lean receipts (default: a scratch dir)")
    ap.add_argument("--keep", action="store_true",
                    help="keep the scratch kernel-receipt directory")
    ap.add_argument("--pipeline-report", type=Path,
                    help="pipeline report path (default: <out-dir>/math_pipeline_report.json)")
    args = ap.parse_args(argv)
    if args.endpoint and not args.model:
        ap.error("--endpoint requires --model")
    if args.max_tokens < 1:
        ap.error("--max-tokens must be positive")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.out is None:
        args.out = args.out_dir / "benchmark_report.json"
    scratch = None
    if args.kernel_receipts is None:
        scratch = Path(tempfile.mkdtemp(prefix="math-kernel-receipts-"))
        args.kernel_receipts = scratch
    report_path = args.pipeline_report or (args.out_dir / "math_pipeline_report.json")

    try:
        report = pipeline(args)
        report_path.write_text(math_eval.dump_receipt(report), encoding="utf-8")
    finally:
        if scratch is not None:
            if args.keep:
                print(f"[math-pipeline] kept kernel receipts in {scratch}",
                      file=sys.stderr)
            else:
                shutil.rmtree(scratch, ignore_errors=True)

    for name in report["order"]:
        stage = report["stages"][name]
        print(f"[math-pipeline] {stage['verdict'].upper():<12} {name}")
        if stage.get("error"):
            print(f"[math-pipeline]   {stage['error']}", file=sys.stderr)
    bench_report = report.get("benchmark_report")
    if bench_report:
        print(f"[math-pipeline] {bench_report['n_verified']}/{bench_report['n_tasks']} "
              f"verified, {bench_report['n_failed']} failed, "
              f"{bench_report['n_unknown']} unknown")
    lean = report.get("lean_kernel_verification") or {}
    if lean:
        # The ratio, not a bare count: "1 of 2 kernel-checked" cannot be read
        # as a clean sweep the way "1 formal task" can.
        print(f"[math-pipeline] kernel-checked {lean.get('n_kernel_checked', 0)}"
              f"/{lean.get('n_formal_tasks', 0)} formal task(s) across "
              f"{lean.get('n_receipts', 0)} suite(s)")
    print(f"[math-pipeline] {report_path}: {report['verdict']} (exit {report['exit']})")
    return report["exit"]


if __name__ == "__main__":
    sys.exit(main())
