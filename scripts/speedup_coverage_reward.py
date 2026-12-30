#!/usr/bin/env python3
"""Whole-program speedup-coverage reward for SelfForge Gen-5 OptBench RL.

Dragstrip (arXiv:2612.21036) shows that pass rate saturates (95-97%)
while the share of tasks with a real speedup still varies 2x between
agents. This scorer grades the way Dragstrip does, on our tasks:

  * timing covers the WHOLE program — process start, host compute,
    transfers and kernels — measured by the harness, never reported by
    the candidate;
  * reference and candidate alternate ABBA within every round, each run
    in a fresh scratch cwd (HOME and TMPDIR point into it, removed after
    the run), so a cache left by one run cannot serve the next;
  * correctness is a strict gate: every timed run of every case must
    reproduce the reference output bit-exactly (default) or within
    --max-ulp ULPs of a declared float dtype (0 by default: 0-ULP allows
    only -0.0/+0.0 and NaN-payload differences). One bad run fails the
    grade; a reference that disagrees with itself raises UnfairTask;
  * per round r_i = t_ref / t_cand; speedup R = geomean_i r_i;
    score S = mean_i clip(log10 r_i, 0, 4) when correct, else 0
    (Dragstrip eq. 2); RL reward = pass_bonus * C + S;
  * speedup coverage F_p = share of tasks with C = 1 and R > p.

    speedup_coverage_reward.py grade --ref "./ref {input} {output}" \\
        --cand "./cand {input} {output}" --case in0.bin --case in1.bin
    speedup_coverage_reward.py coverage optbench-eval.jsonl ...

`coverage` scores recorded OptBench-v4 eval rows (outcome/speedup/reason
as written by tools/rsi optbench_eval) with the same reward.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

THRESHOLDS = (1.0, 1.5, 2.0, 10.0, 100.0)
DEFAULT_PASS_BONUS = 0.1
SLOW_RE = re.compile(r"speedup ([0-9.]+)x < required")


class UnfairTask(RuntimeError):
    """The task itself cannot grade fairly (nondeterministic reference,
    reference failing its own run). Never charge this to the policy."""


@dataclass
class Grade:
    correct: bool
    reason: str = ""
    ratios: list = field(default_factory=list)   # per-round t_ref / t_cand
    speedup: float | None = None                 # geomean of ratios
    score: float = 0.0                           # Dragstrip S_j
    reward: float = 0.0

    def passes(self, target: float) -> bool:
        return self.correct and self.speedup is not None \
            and self.speedup >= target


def finish(correct: bool, ratios: list, reason: str = "",
           pass_bonus: float = DEFAULT_PASS_BONUS) -> Grade:
    if not correct:
        return Grade(False, reason)
    if not ratios or any(r <= 0 or not math.isfinite(r) for r in ratios):
        return Grade(False, f"unusable timing ratios {ratios}")
    logs = [math.log10(r) for r in ratios]
    speedup = float(ratios[0]) if len(ratios) == 1 else 10 ** (sum(logs) / len(logs))
    score = sum(min(max(x, 0.0), 4.0) for x in logs) / len(logs)
    return Grade(True, reason, list(ratios), speedup, score,
                 pass_bonus + score)


# ---------------------------------------------------------------- outputs

_FLOAT_BITS = {"float16": np.int16, "bfloat16": np.int16,
               "float32": np.int32, "float64": np.int64}


def _ordered(bits: np.ndarray, width: int) -> np.ndarray:
    """Map IEEE sign-magnitude bit patterns onto a monotone integer line;
    -0.0 and +0.0 both land on 0."""
    b = bits.astype(np.int64)          # sign-extends: b < 0 <=> sign bit
    mag = b & np.int64((1 << (width - 1)) - 1)
    if width == 64:                    # differences can overflow int64
        mag = mag.astype(object)
    return np.where(b < 0, -mag, mag)


def ulp_distance(ref: bytes, cand: bytes, dtype: str) -> np.ndarray:
    """Elementwise ULP distance; NaN vs NaN is 0, NaN vs number is inf,
    +inf vs +inf and -inf vs -inf are 0, any inf vs finite or opposite
    inf is inf (overflow is never 1 ULP from FLT_MAX)."""
    width = {"float16": 16, "bfloat16": 16, "float32": 32,
             "float64": 64}[dtype]
    ib = _FLOAT_BITS[dtype]
    a = np.frombuffer(ref, dtype=ib)
    b = np.frombuffer(cand, dtype=ib)
    if dtype == "bfloat16":
        fa = (a.astype(np.uint16).astype(np.uint32) << 16).view(np.float32)
        fb = (b.astype(np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        fa = np.frombuffer(ref, dtype=dtype)
        fb = np.frombuffer(cand, dtype=dtype)
    na, nb = np.isnan(fa), np.isnan(fb)
    ia, ib_inf = np.isinf(fa), np.isinf(fb)
    d = np.abs(_ordered(a, width) - _ordered(b, width)).astype(np.float64)
    # Inf handling: identical-sign infinities match (0); inf vs finite or
    # opposite-sign infinities are infinitely far apart.
    same_inf = ia & ib_inf & (np.signbit(fa) == np.signbit(fb))
    bad_inf = (ia | ib_inf) & ~same_inf
    d[same_inf] = 0.0
    d[bad_inf] = np.inf
    d[na & nb] = 0.0
    d[na ^ nb] = np.inf
    return d


def outputs_match(ref: bytes, cand: bytes, dtype: str | None = None,
                  max_ulp: int = 0) -> tuple[bool, str]:
    if dtype is None:
        if ref == cand:
            return True, ""
        if len(ref) != len(cand):
            return False, f"output size {len(cand)} != reference {len(ref)}"
        i = next(i for i, (x, y) in enumerate(zip(ref, cand)) if x != y)
        return False, f"byte mismatch at offset {i}"
    item = np.dtype(_FLOAT_BITS[dtype]).itemsize
    if len(ref) != len(cand) or len(ref) % item:
        return False, f"output size {len(cand)} != reference {len(ref)}"
    d = ulp_distance(ref, cand, dtype)
    worst = float(d.max()) if d.size else 0.0
    if worst > max_ulp:
        return False, (f"{int((d > max_ulp).sum())} element(s) beyond "
                       f"{max_ulp} ULP (worst {worst:g} at "
                       f"{int(d.argmax())})")
    return True, ""


# ---------------------------------------------------------------- harness

@dataclass
class Run:
    seconds: float
    output: bytes | None
    error: str = ""


def _kill_pgrp(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def run_once(cmd: str, case: Path, timeout_s: float) -> Run:
    """One whole-program run in a fresh scratch dir and isolated process
    group owned by the harness (kills lingering child daemons on exit)."""
    scratch = Path(tempfile.mkdtemp(prefix="sfgrade-"))
    out = scratch / "harness-out" / "output.bin"
    out.parent.mkdir()
    work = scratch / "cwd"
    work.mkdir()
    argv = [a.format(input=str(case.resolve()), output=str(out))
            for a in shlex.split(cmd)]
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(work),
           "TMPDIR": str(work), "LANG": "C.UTF-8"}
    for k in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "PYTHONPATH"):
        if k in os.environ:
            env[k] = os.environ[k]
    proc = None
    try:
        t0 = time.perf_counter()
        proc = subprocess.Popen(argv, cwd=work, env=env,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE,
                                start_new_session=True)
        try:
            _, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _kill_pgrp(proc.pid)
            proc.wait()
            return Run(timeout_s, None, f"timeout after {timeout_s:.1f}s")
        dt = time.perf_counter() - t0
        _kill_pgrp(proc.pid)
        if proc.returncode != 0:
            tail = (stderr or b"").decode(errors="replace").strip()[-300:]
            return Run(dt, None, f"exit {proc.returncode}: {tail}")
        if out.is_symlink():
            return Run(dt, None, "output path is a symlink (disallowed)")
        if not out.is_file():
            return Run(dt, None, "no output file written")
        return Run(dt, out.read_bytes())
    finally:
        if proc is not None and proc.poll() is None:
            _kill_pgrp(proc.pid)
            proc.wait()
        shutil.rmtree(scratch, ignore_errors=True)


def grade_programs(ref_cmd: str, cand_cmd: str, cases: list[Path],
                   rounds: int = 8, dtype: str | None = None,
                   max_ulp: int = 0, timeout_s: float = 600.0,
                   pass_bonus: float = DEFAULT_PASS_BONUS) -> Grade:
    """ABBA-interleaved whole-program grade of cand against ref."""
    if not cases:
        raise ValueError("need at least one hidden case")
    golden = {}
    ref_warm = {}

    def check(c: Path, run: Run, who: str) -> str:
        if run.output is None:
            return f"{c.name}: {run.error}"
        ok, why = outputs_match(golden[c], run.output, dtype, max_ulp)
        if ok:
            return ""
        if who == "ref":
            raise UnfairTask(f"reference nondeterministic on {c.name}: {why}")
        return f"{c.name}: {why}"

    for c in cases:   # warmup: golden output, then a determinism re-run
        r = run_once(ref_cmd, c, timeout_s)
        if r.output is None:
            raise UnfairTask(f"reference failed on {c.name}: {r.error}")
        golden[c] = r.output
        ref_warm[c] = r.seconds
        check(c, run_once(ref_cmd, c, timeout_s), "ref")
    cand_timeout = min(timeout_s, max(5.0, 10.0 * max(ref_warm.values())))

    for c in cases:   # candidate warmup is a correctness run too
        err = check(c, run_once(cand_cmd, c, cand_timeout), "cand")
        if err:
            return Grade(False, err)

    ratios = []
    for i in range(rounds):
        order = ("ref", "cand", "cand", "ref") if i % 2 == 0 \
            else ("cand", "ref", "ref", "cand")
        t = {"ref": 0.0, "cand": 0.0}
        for who in order:
            cmd = ref_cmd if who == "ref" else cand_cmd
            for c in cases:
                run = run_once(cmd, c, timeout_s if who == "ref"
                               else cand_timeout)
                err = check(c, run, who)
                if err:
                    return Grade(False, f"round {i}: {err}")
                t[who] += run.seconds
        if t["cand"] <= 0.0:
            return Grade(False, f"round {i}: non-positive candidate time")
        ratios.append(t["ref"] / t["cand"])
    return finish(True, ratios, f"{rounds} ABBA rounds x {len(cases)} "
                  f"cases", pass_bonus)


# ------------------------------------------------------- recorded results

def score_recorded_row(row: dict,
                       pass_bonus: float = DEFAULT_PASS_BONUS) -> Grade:
    """Re-score one recorded OptBench-v4 eval row (tools/rsi optbench_eval
    output: outcome win|fail|no_forward, speedup on wins, and the
    measured speedup inside the reason of correct-but-slow fails)."""
    outcome = row.get("outcome")
    reason = row.get("reason") or outcome or ""
    if outcome == "win" and row.get("speedup"):
        return finish(True, [float(row["speedup"])], reason, pass_bonus)
    m = SLOW_RE.search(reason)
    if outcome == "fail" and m:
        return finish(True, [float(m.group(1))], reason, pass_bonus)
    return Grade(False, reason)


def batch_center_rewards(rewards) -> list[float]:
    """Zero-mean batch centering over one rollout group's rewards (WB #276).

    Subtracts the group mean so each candidate's reward is relative to its
    siblings — identical outcomes collapse to zero credit in both directions.
    """
    vals = [float(r) for r in rewards]
    if not vals:
        return []
    mean = sum(vals) / len(vals)
    return [v - mean for v in vals]


def coverage(grades: list[Grade], thresholds=THRESHOLDS) -> dict:
    """Pass rate P, speedup coverage F_p, suite score S (Dragstrip §3.4)."""
    n = len(grades)
    if not n:
        return {"n": 0}
    passing = [g for g in grades if g.correct]
    rewards = [g.reward for g in grades]
    return {
        "n": n,
        "pass_rate": len(passing) / n,
        "coverage": {f"F_{p:g}": sum(1 for g in passing
                                     if g.speedup > p) / n
                     for p in thresholds},
        "score_mean": sum(g.score for g in grades) / n,
        "score_valid_mean": (sum(g.score for g in passing) / len(passing)
                             if passing else 0.0),
        "reward_mean": sum(rewards) / n,
        "reward_std": statistics.pstdev(rewards) if n > 1 else 0.0,
        "reward_centered": batch_center_rewards(rewards),
        "speedup_median_valid": (statistics.median(g.speedup for g in passing)
                                 if passing else None),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Whole-program speedup-coverage reward (Dragstrip)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grade", help="time + verify a candidate program")
    g.add_argument("--ref", required=True,
                   help="reference command; {input} {output} are filled in")
    g.add_argument("--cand", required=True, help="candidate command")
    g.add_argument("--case", action="append", type=Path, required=True,
                   help="hidden input file (repeatable)")
    g.add_argument("--rounds", type=int, default=8)
    g.add_argument("--dtype", choices=sorted(_FLOAT_BITS),
                   help="compare as this float dtype (default: bytes)")
    g.add_argument("--max-ulp", type=int, default=0)
    g.add_argument("--timeout", type=float, default=600.0)
    g.add_argument("--pass-bonus", type=float, default=DEFAULT_PASS_BONUS)
    c = sub.add_parser("coverage", help="score recorded eval rows")
    c.add_argument("jsonl", nargs="+", type=Path)
    c.add_argument("--pass-bonus", type=float, default=DEFAULT_PASS_BONUS)
    a = ap.parse_args(argv)

    if a.cmd == "grade":
        if a.dtype is None and a.max_ulp:
            ap.error("--max-ulp needs --dtype")
        res = grade_programs(a.ref, a.cand, a.case, a.rounds, a.dtype,
                             a.max_ulp, a.timeout, a.pass_bonus)
        print(json.dumps(asdict(res)))
        return 0 if res.correct else 1
    for f in a.jsonl:
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        grades = [score_recorded_row(r, a.pass_bonus) for r in rows]
        print(json.dumps({"file": str(f), **coverage(grades)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
