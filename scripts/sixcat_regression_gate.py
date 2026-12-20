#!/usr/bin/env python3
"""SelfForge candidate regression gate on vcruz305/sixcat-eval v0.9.0 metrics (MIT).

Wires the sixcat v0.9.0 run-summary shape (category rows carry `ok`/`rtok`; category_stats
carry `score`/`rtok_p50`) into the SelfForge bake-candidate policy. A candidate is
REJECTED (exit 1) when any rule fires:

- required-tool pass < 14/16 (REQUIRED_TOOL_MIN / REQUIRED_TOOL_TOTAL)
- rtok_p50 drop > 50% vs the base candidate's rtok_p50
- mean KLD vs base > 0.05

Accepted summary shapes (each candidate/base JSON):
- SelfForge flat:    {"required_tool": {"passed": int, "total": int},
                      "rtok_p50": float, "mean_kld": float}
- sixcat run:        {"categories": {"tools": {"rows": [{"ok": bool, ...}], "stats": {...}}},
                      "category_stats": {"tools": {"rtok_p50": ...}, ...}, "mean_kld": ...}
Rows under a "tools" category are counted by their `ok` flags; an explicit
`required_tool.passed/total` always wins. `rtok_p50` falls back to any category_stats
entry, then to a top-level suite value.

Usage:
    python3 scripts/sixcat_regression_gate.py --candidate cand.json --base base.json
    python3 scripts/sixcat_regression_gate.py --candidate cand.json --base base.json --json
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Mapping

REQUIRED_TOOL_MIN = 14
REQUIRED_TOOL_TOTAL = 16
RTOK_P50_MAX_DROP = 0.50
MEAN_KLD_MAX = 0.05


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def _tool_counts(run: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """(required_tool_passed, required_tool_total) from a run summary, or (None, None)."""
    rt = run.get("required_tool")
    if isinstance(rt, Mapping):
        passed = _num(rt.get("passed"))
        total = _num(rt.get("total"))
        if passed is not None:
            return int(passed), int(total) if total is not None else REQUIRED_TOOL_TOTAL
    for key in ("categories",):
        cats = run.get(key)
        if isinstance(cats, Mapping):
            tools = cats.get("tools")
            if isinstance(tools, Mapping):
                rows = tools.get("rows")
                if isinstance(rows, list) and rows:
                    passed = sum(1 for r in rows if isinstance(r, Mapping) and r.get("ok"))
                    return passed, len(rows)
    passed = _num(run.get("required_tool_pass"))
    if passed is not None:
        return int(passed), int(_num(run.get("required_tool_total")) or REQUIRED_TOOL_TOTAL)
    return None, None


def _rtok_p50(run: Mapping[str, Any]) -> float | None:
    v = _num(run.get("rtok_p50"))
    if v is not None:
        return v
    stats = run.get("category_stats")
    if isinstance(stats, Mapping):
        for name in ("tools", "suite", "all"):
            entry = stats.get(name)
            if isinstance(entry, Mapping):
                v = _num(entry.get("rtok_p50"))
                if v is not None:
                    return v
        for entry in stats.values():
            if isinstance(entry, Mapping):
                v = _num(entry.get("rtok_p50"))
                if v is not None:
                    return v
    return None


def _mean_kld(run: Mapping[str, Any]) -> float | None:
    return _num(run.get("mean_kld"))


def check_candidate(candidate: Mapping[str, Any], base: Mapping[str, Any]) -> list[str]:
    """Policy violations for `candidate` measured against `base`. Empty list = PASS."""
    violations: list[str] = []

    passed, total = _tool_counts(candidate)
    if passed is None:
        violations.append("required-tool pass count missing from candidate summary")
    elif passed < REQUIRED_TOOL_MIN:
        violations.append(
            f"required-tool pass {passed}/{total} below {REQUIRED_TOOL_MIN}/{REQUIRED_TOOL_TOTAL}"
        )

    cand_rtok, base_rtok = _rtok_p50(candidate), _rtok_p50(base)
    if cand_rtok is None or base_rtok is None:
        violations.append("rtok_p50 missing from candidate or base summary")
    elif base_rtok > 0 and cand_rtok < base_rtok * (1.0 - RTOK_P50_MAX_DROP):
        drop = (base_rtok - cand_rtok) / base_rtok * 100.0
        violations.append(
            f"rtok_p50 {cand_rtok:.1f} vs base {base_rtok:.1f} drops {drop:.1f}% (> {RTOK_P50_MAX_DROP * 100:.0f}%)"
        )

    kld = _mean_kld(candidate)
    if kld is None:
        violations.append("mean_kld missing from candidate summary")
    elif kld > MEAN_KLD_MAX:
        violations.append(f"mean KLD {kld:.4f} over {MEAN_KLD_MAX}")

    return violations


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--candidate", required=True, type=str, help="candidate run summary JSON")
    ap.add_argument("--base", required=True, type=str, help="base run summary JSON")
    ap.add_argument("--json", action="store_true", help="print the verdict as JSON")
    args = ap.parse_args(argv)

    with open(args.candidate) as f:
        candidate = json.load(f)
    with open(args.base) as f:
        base = json.load(f)

    violations = check_candidate(candidate, base)
    verdict = {
        "decision": "reject" if violations else "accept",
        "violations": violations,
        "thresholds": {
            "required_tool_min": REQUIRED_TOOL_MIN,
            "required_tool_total": REQUIRED_TOOL_TOTAL,
            "rtok_p50_max_drop": RTOK_P50_MAX_DROP,
            "mean_kld_max": MEAN_KLD_MAX,
        },
    }
    if args.json:
        print(json.dumps(verdict, indent=2))
    else:
        for v in violations:
            print(f"REJECT: {v}")
        if not violations:
            print("ACCEPT: candidate passes all sixcat regression gates")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
