#!/usr/bin/env python3
"""RSI-3 hardware thermal/power gate — qualify a measured run by GPU counters.

Wall-clock milliseconds cannot prove a benchmark ran inside the thermal and
power envelope; this gate samples the GPU's own telemetry while a run is in
flight and emits a ``selfforge-rsi3-hw-gate/1`` receipt with a pass/fail
verdict. Three backends, auto-detected:

- ``nvidia``  — ``nvidia-smi --query-gpu=power.draw,temperature.gpu,
  utilization.gpu,clocks_event_reasons.active`` (any nonzero throttle bitmask
  counts as a throttled sample).
- ``amdgpu``  — DRM hwmon sysfs (``/sys/class/drm/card*/device/hwmon/*``):
  ``power1_average`` (uW) and ``temp1_input`` (mC). The same scan covers
  amdgpu and Apple-silicon Linux DRM devices that export hwmon.
- ``apple``   — macOS ``powermetrics --samplers gpu_power`` (needs sudo;
  ``sudo -n`` is tried first). Power only; temperature stays null and the
  temperature check is skipped when no sensor reports.

Usage:
    python3 scripts/rsi3_hw_gate.py sample --seconds 30 --interval-ms 1000 \
        --max-temp-c 85 --max-power-w 700 --min-mean-power-w 50 \
        --out gate.json          # exit 0 pass, 1 breach, 3 no backend
    python3 scripts/rsi3_hw_gate.py evaluate --receipt gate.json \
        --max-temp-c 85 --max-power-w 700
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

SCHEMA_GATE = "selfforge-rsi3-hw-gate/1"

Runner = Callable[[list[str]], tuple[int, str]]


def _default_run(cmd: list[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return proc.returncode, proc.stdout
    except (OSError, subprocess.TimeoutExpired):
        return 127, ""


def _f(text: str) -> float | None:
    text = text.strip().rstrip("%")
    if not text or text.upper() in ("N/A", "NA", "[N/A]"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


# --- samplers: each returns a list of sample dicts (one shot) -------------


def sample_nvidia(run: Runner) -> list[dict[str, Any]]:
    rc, out = run(
        [
            "nvidia-smi",
            "--query-gpu=index,power.draw,temperature.gpu,utilization.gpu,clocks_event_reasons.active",
            "--format=csv,noheader,nounits",
        ]
    )
    if rc != 0 or not out.strip():
        return []
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        throttle_raw = parts[4]
        try:
            throttle = int(throttle_raw, 16) != 0
        except ValueError:
            throttle = throttle_raw not in ("", "0x0", "N/A")
        rows.append(
            {
                "device": f"gpu{parts[0]}",
                "power_w": _f(parts[1]),
                "temp_c": _f(parts[2]),
                "util_pct": _f(parts[3]),
                "throttle": throttle,
                "raw": {"clocks_event_reasons": throttle_raw},
            }
        )
    return rows


def sample_drm_hwmon(sysroot: str = "/sys") -> list[dict[str, Any]]:
    rows = []
    for hwmon in sorted(
        Path(sysroot, "class/drm").glob("card[0-9]*/device/hwmon/hwmon*")
    ):
        card = hwmon.parent.parent.parent.name
        power_w = None
        for name in ("power1_average", "power1_input", "power2_average"):
            raw = _read(hwmon / name)
            if raw is not None:
                try:
                    # uW -> W; some drivers report mW already, treat <1000 as mW
                    uw = int(raw)
                    power_w = uw / 1e6 if uw > 1000 else uw / 1e3
                    break
                except ValueError:
                    continue
        temp_c = None
        temps = []
        for tf in sorted(hwmon.glob("temp*_input")):
            raw = _read(tf)
            if raw is not None:
                try:
                    temps.append(int(raw) / 1000.0)
                except ValueError:
                    continue
        if temps:
            temp_c = max(temps)
        if power_w is None and temp_c is None:
            continue
        rows.append(
            {
                "device": card,
                "power_w": power_w,
                "temp_c": temp_c,
                "util_pct": None,
                "throttle": None,
                "raw": {"hwmon": str(hwmon)},
            }
        )
    return rows


_POWM_RE = re.compile(r"GPU Power:\s*([0-9.]+)\s*mW", re.IGNORECASE)


def sample_apple(run: Runner) -> list[dict[str, Any]]:
    # powermetrics needs root on macOS; try passwordless sudo first.
    for prefix in (["sudo", "-n"], []):
        rc, out = run(
            prefix
            + [
                "powermetrics",
                "--samplers",
                "gpu_power",
                "-n",
                "1",
                "-i",
                "1000",
            ]
        )
        if rc == 0 and out:
            break
    else:
        return []
    power_w = None
    for line in out.splitlines():
        m = _POWM_RE.search(line)
        if m:
            power_w = float(m.group(1)) / 1000.0
    if power_w is None:
        return []
    return [
        {
            "device": "gpu",
            "power_w": power_w,
            "temp_c": None,
            "util_pct": None,
            "throttle": None,
            "raw": {"sampler": "powermetrics gpu_power"},
        }
    ]


def detect_backend(run: Runner = _default_run, sysroot: str = "/sys") -> str | None:
    if sample_nvidia(run):
        return "nvidia"
    if sample_drm_hwmon(sysroot):
        return "amdgpu"
    if sys.platform == "darwin" and sample_apple(run):
        return "apple"
    return None


def _sampler_for(backend: str) -> Callable[[], list[dict[str, Any]]]:
    if backend == "nvidia":
        return lambda: sample_nvidia(_default_run)
    if backend == "amdgpu":
        return lambda: sample_drm_hwmon()
    if backend == "apple":
        return lambda: sample_apple(_default_run)
    raise ValueError(f"unknown backend: {backend}")


def collect(
    backend: str,
    seconds: float,
    interval_ms: int,
    *,
    sampler: Callable[[], list[dict[str, Any]]] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Sample the backend for ``seconds``; returns the gate receipt."""
    take = sampler or _sampler_for(backend)
    samples: list[dict[str, Any]] = []
    t0 = now()
    deadline = t0 + seconds
    while True:
        for row in take():
            row = dict(row)
            row["t_s"] = round(now() - t0, 3)
            samples.append(row)
        if now() >= deadline:
            break
        sleep(min(interval_ms / 1000.0, max(0.0, deadline - now())))
    return {
        "schema": SCHEMA_GATE,
        "backend": backend,
        "window_s": round(now() - t0, 3),
        "interval_ms": interval_ms,
        "samples": samples,
    }


def _finite(value: Any) -> bool:
    """A real measurement: a non-bool int/float that is not NaN or infinite."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def evaluate(
    receipt: dict[str, Any], thresholds: dict[str, float | None]
) -> dict[str, Any]:
    """Pass/fail verdict for a collected receipt against thresholds."""
    samples = receipt.get("samples", [])
    breaches: list[str] = []
    max_temp = None
    max_power = None
    powers = []
    throttle_samples = 0
    for s in samples:
        if s.get("temp_c") is not None:
            if not _finite(s["temp_c"]):
                # A NaN/inf or non-numeric reading cannot be compared against
                # the envelope: refusing beats passing a run the gate cannot
                # measure (nan > limit is False, so it used to slip through).
                breaches.append(f"temp_c reading is not a finite number: {s['temp_c']!r}")
            else:
                max_temp = s["temp_c"] if max_temp is None else max(max_temp, s["temp_c"])
                if (
                    thresholds.get("max_temp_c") is not None
                    and s["temp_c"] > thresholds["max_temp_c"]
                ):
                    breaches.append(f"temp {s['temp_c']}C > {thresholds['max_temp_c']}C")
        if s.get("power_w") is not None:
            if not _finite(s["power_w"]):
                breaches.append(f"power_w reading is not a finite number: {s['power_w']!r}")
            else:
                powers.append(s["power_w"])
                max_power = (
                    s["power_w"] if max_power is None else max(max_power, s["power_w"])
                )
                if (
                    thresholds.get("max_power_w") is not None
                    and s["power_w"] > thresholds["max_power_w"]
                ):
                    breaches.append(f"power {s['power_w']}W > {thresholds['max_power_w']}W")
        if s.get("throttle"):
            throttle_samples += 1
    if thresholds.get("fail_on_throttle") and throttle_samples:
        breaches.append(f"{throttle_samples} throttled sample(s)")
    mean_power = sum(powers) / len(powers) if powers else None
    if (
        thresholds.get("min_mean_power_w") is not None
        and mean_power is not None
        and mean_power < thresholds["min_mean_power_w"]
    ):
        breaches.append(
            f"mean power {mean_power:.1f}W < {thresholds['min_mean_power_w']}W (GPU may be idle)"
        )
    return {
        "verdict": "pass" if samples and not breaches else "fail",
        "breaches": sorted(set(breaches)),
        "n_samples": len(samples),
        "max_temp_c": max_temp,
        "max_power_w": max_power,
        "mean_power_w": mean_power,
        "throttle_samples": throttle_samples,
        "thresholds": {k: v for k, v in thresholds.items() if v is not None},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RSI-3 GPU thermal/power gate")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _thresh(p: argparse.ArgumentParser) -> None:
        p.add_argument("--max-temp-c", type=float, default=None)
        p.add_argument("--max-power-w", type=float, default=None)
        p.add_argument("--min-mean-power-w", type=float, default=None)
        p.add_argument("--fail-on-throttle", action="store_true", default=True)
        p.add_argument(
            "--no-fail-on-throttle", dest="fail_on_throttle", action="store_false"
        )

    p_s = sub.add_parser("sample", help="Collect a gate receipt over a window")
    p_s.add_argument(
        "--backend", default="auto", choices=["auto", "nvidia", "amdgpu", "apple"]
    )
    p_s.add_argument("--seconds", type=float, default=30.0)
    p_s.add_argument("--interval-ms", type=int, default=1000)
    p_s.add_argument("--sysroot", default="/sys")
    _thresh(p_s)
    p_s.add_argument("--out", required=True)

    p_e = sub.add_parser("evaluate", help="Score an existing receipt")
    p_e.add_argument("--receipt", required=True)
    _thresh(p_e)
    p_e.add_argument("--out", required=True)

    args = ap.parse_args(argv)

    if args.cmd == "sample":
        backend = args.backend
        if backend == "auto":
            backend = detect_backend(sysroot=args.sysroot) or ""
            if not backend:
                print("hw-gate: no supported GPU backend detected", file=sys.stderr)
                return 3
        if backend == "amdgpu":
            sampler = lambda: sample_drm_hwmon(args.sysroot)  # noqa: E731
        else:
            sampler = _sampler_for(backend)
        receipt = collect(backend, args.seconds, args.interval_ms, sampler=sampler)
        receipt["host"] = {
            "platform": sys.platform,
            "backend_requested": args.backend,
        }
        thresholds = {
            "max_temp_c": args.max_temp_c,
            "max_power_w": args.max_power_w,
            "min_mean_power_w": args.min_mean_power_w,
            "fail_on_throttle": args.fail_on_throttle,
        }
        verdict = evaluate(receipt, thresholds)
        receipt["evaluation"] = verdict
        Path(args.out).write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            f"hw-gate: {verdict['verdict']} backend={backend} "
            f"samples={verdict['n_samples']} -> {args.out}"
        )
        return 0 if verdict["verdict"] == "pass" else 1

    receipt = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
    thresholds = {
        "max_temp_c": args.max_temp_c,
        "max_power_w": args.max_power_w,
        "min_mean_power_w": args.min_mean_power_w,
        "fail_on_throttle": args.fail_on_throttle,
    }
    verdict = evaluate(receipt, thresholds)
    receipt["evaluation"] = verdict
    Path(args.out).write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"hw-gate: {verdict['verdict']} -> {args.out}")
    return 0 if verdict["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
