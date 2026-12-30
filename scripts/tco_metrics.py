#!/usr/bin/env python3
"""Throughput-per-dollar (TCO) metrics for benchmark receipts (Joshua
#15791/#15816).

SemiAnalysis-style: a decode tok/s number is only half the story — the
other half is what it costs per hour to deliver. ``tco_row`` prices a
measured rate on a device and against the H100/GB300 reference TCO,
emitting ``tokens_per_dollar`` (tok/s * 3600 / $-per-hr) and an
``effective_cluster_cost_multiplier`` per reference: the device's
tokens-per-dollar divided by the reference's — >1 means the device
delivers more tokens per dollar, it says nothing about absolute speed.

The model is declared, never implied:

    cost_per_hour = (price_usd / amortization_hours
                     + watts / 1000 * usd_per_kwh) * facility_overhead

Defaults are a 3-year 24/7 write-off at $0.15/kWh; datacenter parts
(H100, GB300) carry a higher facility overhead than desk parts. Every
emitted figure is "modeled" — only the tok/s input is measured.

Usage:
    python3 scripts/tco_metrics.py --tok-s 45 --device apple_m2
    python3 scripts/tco_metrics.py --list-devices
"""
from __future__ import annotations

import argparse
import json
import sys

SCHEMA = "tco-throughput-per-dollar/1"
AMORTIZATION_HOURS = 3 * 365 * 24
USD_PER_KWH = 0.15

# name: (price_usd, watts, facility_overhead). Street-price approximations;
# overrides belong to the caller's flags, not edits here.
DEVICES = {
    "apple_m1": (400.0, 25.0, 1.10),
    "apple_m2": (500.0, 30.0, 1.10),
    "apple_m5": (700.0, 40.0, 1.10),
    "arc_b60": (500.0, 200.0, 1.10),
    "rx_9070": (550.0, 220.0, 1.10),
    "rx_7600": (270.0, 180.0, 1.10),
    "gb10": (4000.0, 140.0, 1.10),
    "rtx_5060_ti": (430.0, 180.0, 1.10),
    "h100_sxm": (25000.0, 700.0, 1.40),
    "gb300_nvl72": (45000.0, 1400.0, 1.40),
}
DEFAULT_REFS = ("h100_sxm", "gb300_nvl72")


def device_names() -> list[str]:
    return sorted(DEVICES)


def cost_per_hour_usd(name: str, amort_hours: int = AMORTIZATION_HOURS,
                      usd_per_kwh: float = USD_PER_KWH) -> float:
    key = name.strip().lower()
    if key not in DEVICES:
        raise ValueError(
            f"unknown device {name!r}; known: {', '.join(device_names())}")
    price, watts, overhead = DEVICES[key]
    return (price / amort_hours + watts / 1000.0 * usd_per_kwh) * overhead


def tokens_per_dollar(tok_s: float, name: str, **kw) -> float:
    return tok_s * 3600.0 / cost_per_hour_usd(name, **kw)


def tco_row(tok_s: float | None, device: str,
            refs: tuple = DEFAULT_REFS, **kw) -> dict:
    """One modeled TCO row for a measured rate. tok_s <= 0 or None keeps
    the efficiency fields None — never a fabricated number."""
    cph = cost_per_hour_usd(device, **kw)
    tpd = (tokens_per_dollar(tok_s, device, **kw)
           if tok_s and tok_s > 0 else None)
    out = {
        "device": device.strip().lower(),
        "tok_s": tok_s,
        "cost_per_hour_usd": round(cph, 4),
        "tokens_per_dollar": round(tpd, 1) if tpd is not None else None,
        "prov": "modeled",
        "vs": {},
    }
    for ref in refs:
        ref_cph = cost_per_hour_usd(ref, **kw)
        ref_tpd = (tokens_per_dollar(tok_s, ref, **kw)
                   if tok_s and tok_s > 0 else None)
        out["vs"][ref] = {
            "cost_per_hour_usd": round(ref_cph, 4),
            "tokens_per_dollar": (round(ref_tpd, 1)
                                  if ref_tpd is not None else None),
            "effective_cluster_cost_multiplier": (
                round(tpd / ref_tpd, 3) if tpd and ref_tpd else None),
        }
    return out


def tco_receipt(rows: list, refs: tuple = DEFAULT_REFS,
                amort_hours: int = AMORTIZATION_HOURS,
                usd_per_kwh: float = USD_PER_KWH) -> dict:
    return {
        "schema": SCHEMA,
        "prov": "modeled",
        "assumptions": {
            "amortization_hours": amort_hours,
            "usd_per_kwh": usd_per_kwh,
            "model": ("(price_usd / amortization_hours + watts / 1000 "
                      "* usd_per_kwh) * facility_overhead"),
            "multiplier": ("tokens_per_dollar(device) / "
                           "tokens_per_dollar(ref); >1 = device cheaper "
                           "per token"),
        },
        "refs": list(refs),
        "rows": rows,
    }


def summary_line(row: dict) -> str:
    tpd = row.get("tokens_per_dollar")
    tpd_s = f"{tpd:,.0f} tok/$" if tpd is not None else "-"
    mults = ", ".join(
        f"{ref} x{m['effective_cluster_cost_multiplier']}"
        if m.get("effective_cluster_cost_multiplier") is not None
        else f"{ref} x-"
        for ref, m in (row.get("vs") or {}).items())
    label = row.get("label") or row["device"]
    return (f"{label}: {row.get('tok_s')} tok/s @ "
            f"${row['cost_per_hour_usd']}/hr -> {tpd_s} ({mults})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tok-s", type=float)
    ap.add_argument("--device", choices=device_names())
    ap.add_argument("--ref", action="append", default=None,
                    help="reference device (repeatable; default H100 + GB300)")
    ap.add_argument("--amortization-hours", type=int,
                    default=AMORTIZATION_HOURS)
    ap.add_argument("--usd-per-kwh", type=float, default=USD_PER_KWH)
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args(argv)

    if args.list_devices:
        for name in device_names():
            price, watts, overhead = DEVICES[name]
            print(f"{name:14s} ${price:>7,.0f}  {watts:g}W  "
                  f"overhead x{overhead}  "
                  f"~${cost_per_hour_usd(name):.4f}/hr")
        return 0
    if args.tok_s is None or args.device is None or args.tok_s <= 0:
        ap.error("need --tok-s RATE (positive) and --device NAME, or --list-devices")
    refs = tuple(args.ref) if args.ref else DEFAULT_REFS
    kw = {"amort_hours": args.amortization_hours,
          "usd_per_kwh": args.usd_per_kwh}
    receipt = tco_receipt(
        [tco_row(args.tok_s, args.device, refs=refs, **kw)],
        refs=refs, **kw)
    print(json.dumps(receipt, indent=2))
    print(summary_line(receipt["rows"][0]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
