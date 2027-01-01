#!/usr/bin/env python3
"""CI control: the 56-task pipeline must go red when a ``formal_lan`` task
has no passing Lean 4 kernel receipt.

``scripts/run_math_benchmark.py`` refuses (exit 44) for a marked task whose
proof was graded and did not pass, and reports inconclusive (exit 3) for one
it could not grade. This script proves that wiring on the real frozen split,
twice, with the real Lean kernel:

* **negative** -- the dummy proof in ``responses_missing_receipt.jsonl`` is
  all ``sorry``. The 56 exact-answer tasks are still all correct in that
  replay, so a pipeline that only added up scores would pass; it must exit 44.
* **positive** -- the same suite with the real dummy proof must exit 0, or the
  negative control proves nothing (a pipeline that always fails is not a gate).

Both replays answer the frozen split from its own answer key. That is a
wiring control for the gate, **not** a measurement: it says nothing about any
model, and the report it writes is thrown away.

Exit codes: 0 both controls behave, 44 a control failed, 3 inconclusive (no
``lake`` on PATH, so the kernel stage cannot run).

Usage:
    python3 scripts/math_formal_receipt_gate.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heldout_math as hm  # noqa: E402
import math_eval  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FORMAL = ROOT / "tests" / "fixtures" / "math_suite_formal"
PIPELINE = ROOT / "scripts" / "run_math_benchmark.py"


def replay(target: Path, formal_responses: Path) -> Path:
    """One reply per frozen task (from the answer key) plus the Lean rows."""
    rows = [{"task_id": t.task_id, "response": t.expected}
            for t in hm.load_heldout_math()]
    lines = [json.dumps(r) for r in rows]
    lines.append(formal_responses.read_text(encoding="utf-8").strip())
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def run_once(workspace: Path, responses: Path, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(PIPELINE), "--responses", str(responses),
         "--lean-suite", str(FORMAL / "suite.json"),
         "--workspace", str(workspace), "--require-formal", "--out", str(out)],
        capture_output=True, text=True, cwd=str(workspace.parent))


def control(name: str, workspace: Path, formal: Path, want: int,
            work: Path) -> list[str]:
    """Run one control; return the failure text, [] when it behaved."""
    out = work / f"{name}.json"
    proc = run_once(workspace, replay(work / f"{name}.jsonl", formal), out)
    print(f"[formal-receipt-gate] {name}: exit {proc.returncode} "
          f"(want {want})")
    if proc.returncode == want:
        return []
    return [f"{name} control exited {proc.returncode}, want {want}\n"
            f"--- stderr ---\n{proc.stderr.strip()}"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--keep", action="store_true",
                    help="keep the scratch workspace and reports for triage")
    args = ap.parse_args(argv)
    if shutil.which("lake") is None:
        print("[formal-receipt-gate] INCONCLUSIVE: `lake` is not on PATH, so "
              "no receipt can be produced or refused", file=sys.stderr)
        return math_eval.INCONCLUSIVE

    scratch = Path(tempfile.mkdtemp(prefix="math-formal-receipts-"))
    try:
        workspace = scratch / "ws"
        workspace.mkdir()
        (workspace / "lakefile.lean").write_text(
            "import Lake\nopen Lake DSL\npackage selfforge_math_benchmark\n"
            "lean_lib Submission\n", encoding="utf-8")
        failures = []
        failures += control("negative-missing-receipt", workspace,
                            FORMAL / "responses_missing_receipt.jsonl",
                            math_eval.REFUSE, scratch)
        failures += control("positive-real-proof", workspace,
                            FORMAL / "responses.jsonl", 0, scratch)
        if failures:
            for f in failures:
                print(f"[formal-receipt-gate] FAIL {f}", file=sys.stderr)
            return math_eval.REFUSE
        print("[formal-receipt-gate] PASS: the pipeline refuses a formal_lan "
              "task with no passing kernel receipt and passes the real proof")
        return 0
    finally:
        if args.keep:
            print(f"[formal-receipt-gate] kept {scratch}", file=sys.stderr)
        else:
            shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
