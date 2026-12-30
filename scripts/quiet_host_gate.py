#!/usr/bin/env python3
"""Quiet-host pre-flight gates + GPU telemetry for matched A/B benchmarks
(Workbook #225).

A matched A/B run is only as trustworthy as the host it ran on. Two
failure modes poison promotion decisions silently:

  noisy neighbor  another job holds VRAM or spins the GPU while a leg
                  measures decode tok/s or OptBench speedups — the
                  "loser" was just crowded out.
  thermal drift   clocks sag or temps climb over a long sweep so the
                  second model measured is graded against a hotter,
                  slower GPU than the first.

This module is the defense. ``preflight()`` verifies every GPU is idle
(free VRAM above a floor, utilization below a ceiling) before the first
endpoint call. ``TelemetryMonitor`` samples SM clock, temperature and
power at 1 Hz for the duration of a run; ``drift_report()`` turns the
series into honest warnings when clocks collapse or temps ramp
mid-sweep. Both are advisory surfaces: the caller decides whether to
abort or to stamp the receipt.

The GPU probe is injectable so tests need no hardware. The default
probe shells out to nvidia-smi once per sample — cheap, read-only, and
already present on every CUDA bench host.

Usage:
    python3 scripts/quiet_host_gate.py --preflight
    python3 scripts/quiet_host_gate.py --watch 30   # 30 s telemetry demo
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from typing import Callable

SCHEMA = "quiet-host-gate/1"

DEFAULT_MAX_GPU_UTIL_PCT = 10.0
DEFAULT_MIN_FREE_VRAM_GIB = 4.0
DEFAULT_TELEMETRY_HZ = 1.0

# Drift thresholds. A sustained SM-clock sag of 15% below the first
# sample is what a throttle looks like; +20 C over a sweep is a ramp
# that keeps hurting whatever runs second. Power sag of 20% tracks the
# same cap.
DRIFT_CLOCK_DROP_PCT = 15.0
DRIFT_TEMP_RISE_C = 20.0
DRIFT_POWER_DROP_PCT = 20.0

_FIELDS = ("index", "memory.used", "memory.total", "utilization.gpu",
           "clocks.sm", "temperature.gpu", "power.draw")


@dataclass
class GpuSample:
    """One point-in-time reading for one GPU. None means the driver did
    not report the field — unknown never gates, it is recorded."""
    gpu_index: int
    vram_used_bytes: float | None = None
    vram_total_bytes: float | None = None
    util_pct: float | None = None
    sm_clock_mhz: float | None = None
    temp_c: float | None = None
    power_w: float | None = None
    ts: float = 0.0

    @property
    def vram_free_bytes(self) -> float | None:
        if self.vram_total_bytes is None or self.vram_used_bytes is None:
            return None
        return self.vram_total_bytes - self.vram_used_bytes


ProbeFn = Callable[[], list[GpuSample]]


def _num(text: str, scale: float = 1.0) -> float | None:
    """Parse one nvidia-smi nounits field; N/A and junk become None."""
    try:
        return float(text.strip()) * scale
    except ValueError:
        return None


def parse_nvidia_smi_csv(text: str) -> list[GpuSample]:
    """Rows of `index, memory.used MiB, memory.total MiB, util%, clocks.sm
    MHz, temp C, power W` -> GpuSample list. Malformed rows are skipped,
    never guessed."""
    samples = []
    mib = 1024.0 * 1024.0
    now = time.time()
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < len(_FIELDS):
            continue
        idx = _num(parts[0])
        if idx is None:
            continue
        samples.append(GpuSample(
            gpu_index=int(idx),
            vram_used_bytes=_num(parts[1], mib),
            vram_total_bytes=_num(parts[2], mib),
            util_pct=_num(parts[3]),
            sm_clock_mhz=_num(parts[4]),
            temp_c=_num(parts[5]),
            power_w=_num(parts[6]),
            ts=now,
        ))
    return samples


def nvidia_smi_probe(runner=subprocess.run) -> list[GpuSample]:
    """One nvidia-smi CSV query -> samples. Raises RuntimeError when the
    driver is absent or the query fails; the caller decides policy."""
    cmd = ["nvidia-smi",
           f"--query-gpu={','.join(_FIELDS)}",
           "--format=csv,noheader,nounits"]
    try:
        p = runner(cmd, capture_output=True, text=True, timeout=10)
    except FileNotFoundError as e:
        raise RuntimeError("nvidia-smi not found on PATH") from e
    except subprocess.TimeoutExpired as e:
        raise RuntimeError("nvidia-smi query timed out") from e
    if p.returncode != 0:
        tail = (p.stderr or p.stdout or "").strip()[:200]
        raise RuntimeError(f"nvidia-smi exit {p.returncode}: {tail}")
    samples = parse_nvidia_smi_csv(p.stdout)
    if not samples:
        raise RuntimeError("nvidia-smi returned no GPU rows")
    return samples


def gpu_names(runner=subprocess.run) -> list[str]:
    """Live GPU names via nvidia-smi, 'unknown' when the driver is absent.
    Eval receipts stamp the real device — never a hardcoded model string."""
    cmd = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    try:
        p = runner(cmd, capture_output=True, text=True, timeout=10)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ["unknown"]
    if p.returncode != 0:
        return ["unknown"]
    names = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
    return names or ["unknown"]


def preflight(probe_fn: ProbeFn = nvidia_smi_probe, *,
              min_free_vram_gib: float = DEFAULT_MIN_FREE_VRAM_GIB,
              max_util_pct: float = DEFAULT_MAX_GPU_UTIL_PCT) -> dict:
    """Verify the host is quiet enough for a matched run. Returns a
    receipt dict: ok + per-GPU violations. A missing probe fails closed
    — the gate's whole purpose is certainty, so --no-quiet-gate is the
    documented bypass. A field the driver did not report only narrows
    what we verify; it is a warning, not a violation."""
    receipt = {"schema": SCHEMA, "ok": True, "violations": [],
               "warnings": [], "samples": [],
               "thresholds": {"min_free_vram_gib": min_free_vram_gib,
                              "max_util_pct": max_util_pct}}
    try:
        samples = probe_fn()
    except RuntimeError as e:
        receipt["ok"] = False
        receipt["violations"].append({"gpu": None, "check": "probe",
                                      "reason": str(e)})
        return receipt
    min_free_bytes = min_free_vram_gib * (1024.0 ** 3)
    for s in samples:
        receipt["samples"].append(asdict(s))
        free = s.vram_free_bytes
        if free is None:
            receipt["warnings"].append(
                f"gpu{s.gpu_index}: vram not reported; headroom unverified")
        elif free < min_free_bytes:
            receipt["violations"].append({
                "gpu": s.gpu_index, "check": "free_vram",
                "reason": (f"gpu{s.gpu_index} has {free / (1024.0 ** 3):.1f} GiB "
                           f"free, below {min_free_vram_gib:g} GiB floor")})
        if s.util_pct is None:
            receipt["warnings"].append(
                f"gpu{s.gpu_index}: utilization not reported; idle unverified")
        elif s.util_pct > max_util_pct:
            receipt["violations"].append({
                "gpu": s.gpu_index, "check": "gpu_util",
                "reason": (f"gpu{s.gpu_index} at {s.util_pct:.0f}% utilization, "
                           f"above {max_util_pct:g}% ceiling")})
    receipt["ok"] = not receipt["violations"]
    return receipt


def _drift_pct(first: float, worst: float, drop: bool) -> float:
    if first == 0:
        return 0.0
    delta = (first - worst) if drop else (worst - first)
    return 100.0 * delta / first


def drift_report(samples: list[GpuSample], *,
                 clock_drop_pct: float = DRIFT_CLOCK_DROP_PCT,
                 temp_rise_c: float = DRIFT_TEMP_RISE_C,
                 power_drop_pct: float = DRIFT_POWER_DROP_PCT) -> dict:
    """Thermal/clock drift over one run's telemetry. Warnings name the
    field and magnitude so a promotion review can tell 'the GPU throttled
    during MoE' from a real regression. Too few samples to compare is
    recorded, not failed."""
    by_gpu: dict[int, list[GpuSample]] = {}
    for s in samples:
        by_gpu.setdefault(s.gpu_index, []).append(s)
    out = {"schema": SCHEMA, "ok": True, "warnings": [], "gpus": {}}
    for idx in sorted(by_gpu):
        series = by_gpu[idx]
        summary = {"samples": len(series), "span_s": round(
            (series[-1].ts - series[0].ts) if len(series) > 1 else 0.0, 1)}
        for field, drop, threshold, unit in (
                ("sm_clock_mhz", True, clock_drop_pct, "%"),
                ("temp_c", False, temp_rise_c, "C"),
                ("power_w", True, power_drop_pct, "%")):
            vals = [getattr(s, field) for s in series]
            vals = [v for v in vals if v is not None]
            if len(vals) < 2:
                summary[field] = {"n": len(vals), "drift": "unverified"}
                continue
            first, last = vals[0], vals[-1]
            worst = min(vals) if drop else max(vals)
            drift = _drift_pct(first, worst, drop)
            summary[field] = {
                "first": round(first, 2), "last": round(last, 2),
                "min": round(min(vals), 2), "max": round(max(vals), 2),
                "mean": round(statistics.mean(vals), 2),
                "drift_pct": round(drift, 1),
            }
            if drop and drift >= threshold:
                out["warnings"].append(
                    f"gpu{idx}: {field} sagged {drift:.0f}% "
                    f"({first:g} -> {min(vals):g}); throttling may have "
                    "slowed the second half of the run")
                out["ok"] = False
            elif not drop and (worst - first) >= threshold:
                out["warnings"].append(
                    f"gpu{idx}: {field} rose {worst - first:g} {unit} "
                    f"({first:g} -> {worst:g}); later legs ran hotter")
                out["ok"] = False
        out["gpus"][str(idx)] = summary
    return out


class TelemetryMonitor:
    """1 Hz background sampler. start()/stop() bracket a run; samples
    are returned newest-last for drift_report. Probe failures inside the
    loop are counted, not raised — a bench must not die because
    nvidia-smi hiccuped once."""

    def __init__(self, probe_fn: ProbeFn = nvidia_smi_probe, *,
                 period_s: float = 1.0 / DEFAULT_TELEMETRY_HZ,
                 sleep_fn: Callable[[float], None] = time.sleep):
        self._probe = probe_fn
        self._period = period_s
        self._sleep = sleep_fn
        self.samples: list[GpuSample] = []
        self.probe_errors = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples.extend(self._probe())
            except Exception:  # noqa: BLE001
                self.probe_errors += 1
            self._sleep(self._period)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def report(self) -> dict:
        r = drift_report(self.samples)
        r["probe_errors"] = self.probe_errors
        return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preflight", action="store_true",
                    help="run the quiet-host gate and print the receipt")
    ap.add_argument("--watch", type=float, default=0.0,
                    help="sample telemetry for N seconds and print drift")
    ap.add_argument("--min-free-vram-gib", type=float,
                    default=DEFAULT_MIN_FREE_VRAM_GIB)
    ap.add_argument("--max-gpu-util-pct", type=float,
                    default=DEFAULT_MAX_GPU_UTIL_PCT)
    args = ap.parse_args(argv)

    if args.watch > 0:
        mon = TelemetryMonitor()
        mon.start()
        time.sleep(args.watch)
        mon.stop()
        print(json.dumps(mon.report(), indent=2))
        return 0
    rec = preflight(min_free_vram_gib=args.min_free_vram_gib,
                    max_util_pct=args.max_gpu_util_pct)
    print(json.dumps(rec, indent=2))
    if rec["ok"]:
        print(f"quiet-host gate PASS: {len(rec['samples'])} GPU(s) idle")
        return 0
    for v in rec["violations"]:
        print(f"GATE FAIL: {v['reason']}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
