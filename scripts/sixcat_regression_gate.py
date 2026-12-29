#!/usr/bin/env python3
"""SelfForge candidate regression gate on vcruz305/sixcat-eval v0.9.0 metrics (MIT).

Wires the sixcat v0.9.0 run-summary shape (category rows carry `ok`/`rtok`; category_stats
carry `score`/`rtok_p50`/`rtok_sum`/`loop_failures`) into the SelfForge bake-candidate policy.
A candidate is REJECTED (exit 1) when any rule fires:

- required-tool pass < 14/16 (REQUIRED_TOOL_MIN / REQUIRED_TOOL_TOTAL)
- rtok_p50 drop > 50% vs the base candidate's rtok_p50
- mean KLD vs base > 0.05
- paired pass/fail delta vs base not significant: exact two-sided McNemar
  p >= MCNEMAR_ALPHA when the candidate wins more paired items than it loses
  (never overclaim noise — workbook #201)
- loop_failures regress vs base by more than LOOP_FAILURES_MAX_DELTA
  (generation-loop anti-confound — workbook #201)

WARNINGS (printed, included in --json, never flip the exit code):
- candidate rtok_sum > RTOK_SUM_MAX_RATIO x base rtok_sum (reasoning-budget
  confound: the "improvement" may just be more thinking)
- baseline has rows with rtok == 0 (reasoning tokens unreported; parity
  comparisons on those rows are confounded)
- loop_failures unmeasurable on either side (guard skipped)

Accepted summary shapes (each candidate/base JSON):
- SelfForge flat:    {"required_tool": {"passed": int, "total": int},
                      "rtok_p50": float, "mean_kld": float}
- sixcat run:        {"categories": {"tools": {"rows": [{"ok": bool, ...}], "stats": {...}}},
                      "category_stats": {"tools": {"rtok_p50": ..., "rtok_sum": ..., "loop_failures": ...}, ...},
                      "mean_kld": ...}
Rows under a "tools" category are counted by their `ok` flags; an explicit
`required_tool.passed/total` always wins. `rtok_p50` falls back to any category_stats
entry, then to a top-level suite value. The McNemar pairing needs row-level `id`
fields (sixcat run shape); flat summaries carry no rows, so the paired and
loop_failures checks skip there by design.

Usage:
    python3 scripts/sixcat_regression_gate.py --candidate cand.json --base base.json
    python3 scripts/sixcat_regression_gate.py --candidate cand.json --base base.json --json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Mapping

REQUIRED_TOOL_MIN = 14
REQUIRED_TOOL_TOTAL = 16
RTOK_P50_MAX_DROP = 0.50
MEAN_KLD_MAX = 0.05
RTOK_SUM_MAX_RATIO = 2.0
MCNEMAR_ALPHA = 0.05
LOOP_FAILURES_MAX_DELTA = 0


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:
        # a JSON integer too large for a float is not a measurement
        return None
    # nan > x and inf > x are both False: a non-finite metric compared
    # against a threshold would silently pass the gate, so it reads as
    # missing data (a named violation) instead
    return f if math.isfinite(f) else None


def _int(v: Any) -> int | None:
    if isinstance(v, bool) or not isinstance(v, int):
        return None
    return v


def _rows(run: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Every row across categories, for run summaries that carry rows."""
    cats = run.get("categories")
    if not isinstance(cats, Mapping):
        return []
    out: list[Mapping[str, Any]] = []
    for v in cats.values():
        if isinstance(v, Mapping) and isinstance(v.get("rows"), list):
            out.extend(r for r in v["rows"] if isinstance(r, Mapping))
    return out


def _stats_map(run: Mapping[str, Any]) -> Mapping[str, Any]:
    stats = run.get("category_stats")
    return stats if isinstance(stats, Mapping) else {}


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
                    passed = sum(
                        1 for r in rows if isinstance(r, Mapping) and r.get("ok")
                    )
                    return passed, len(rows)
    passed = _num(run.get("required_tool_pass"))
    if passed is not None:
        return int(passed), int(
            _num(run.get("required_tool_total")) or REQUIRED_TOOL_TOTAL
        )
    return None, None


def _rtok_p50(run: Mapping[str, Any]) -> float | None:
    v = _num(run.get("rtok_p50"))
    if v is not None:
        return v
    stats = _stats_map(run)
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


def _rtok_sum(run: Mapping[str, Any]) -> int | None:
    """Suite reasoning-token total: summed category_stats `rtok_sum`, else summed row rtok."""
    vals = [
        e["rtok_sum"]
        for e in _stats_map(run).values()
        if isinstance(e, Mapping) and _int(e.get("rtok_sum")) is not None
    ]
    if vals:
        return sum(vals)
    rtoks = [r["rtok"] for r in _rows(run) if _int(r.get("rtok")) is not None]
    return sum(rtoks) if rtoks else None


def _zero_rtok(run: Mapping[str, Any]) -> int:
    """Rows whose engine reported exactly zero reasoning tokens (None is 'unreported', not 0)."""
    return sum(1 for r in _rows(run) if _int(r.get("rtok")) == 0)


def _loop_failures(run: Mapping[str, Any]) -> int | None:
    """Generation-loop failures: summed category_stats, else rows flagged loop=True and failed."""
    vals = [
        e["loop_failures"]
        for e in _stats_map(run).values()
        if isinstance(e, Mapping) and _int(e.get("loop_failures")) is not None
    ]
    if vals:
        return sum(vals)
    rows = _rows(run)
    if not rows:
        return None
    return sum(1 for r in rows if r.get("loop") is True and not r.get("ok"))


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for b win/lose discordant pairs (stdlib, no scipy).

    Under H0 each discordant pair is a fair coin flip: X ~ Binomial(b+c, 0.5),
    p = 2 * P(X <= min(b, c)), capped at 1.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / float(2.0**n)
    return min(p, 1.0)


def _paired_counts(
    cand_rows: list[Mapping[str, Any]], base_rows: list[Mapping[str, Any]]
) -> tuple[int, int]:
    """(b, c) over rows pairable by (category, id): b = cand pass & base fail, c = cand fail & base pass."""

    def okmap(rows: list[Mapping[str, Any]]) -> dict[tuple[str, str], bool]:
        out: dict[tuple[str, str], bool] = {}
        for r in rows:
            rid = r.get("id")
            if isinstance(rid, str) and rid:
                out[(str(r.get("cat") or ""), rid)] = bool(r.get("ok"))
        return out

    cand, base = okmap(cand_rows), okmap(base_rows)
    shared = cand.keys() & base.keys()
    b = sum(1 for key in shared if cand[key] and not base[key])
    c = sum(1 for key in shared if base[key] and not cand[key])
    return b, c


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

    b, c = _paired_counts(_rows(candidate), _rows(base))
    if b + c > 0:
        p = mcnemar_exact_two_sided(b, c)
        if b > c and p >= MCNEMAR_ALPHA:
            violations.append(
                f"paired delta +{b - c} not significant (exact McNemar p={p:.4f} >= {MCNEMAR_ALPHA}; "
                f"b={b} wins / c={c} losses) — improvement is indistinguishable from noise"
            )

    cand_lf, base_lf = _loop_failures(candidate), _loop_failures(base)
    if cand_lf is not None and base_lf is not None:
        if cand_lf - base_lf > LOOP_FAILURES_MAX_DELTA:
            violations.append(
                f"loop_failures {cand_lf} vs base {base_lf} regresses by {cand_lf - base_lf} "
                f"(> {LOOP_FAILURES_MAX_DELTA})"
            )

    return violations


def warn_candidate(candidate: Mapping[str, Any], base: Mapping[str, Any]) -> list[str]:
    """Anti-confound warnings. Printed and reported, but never flip the exit code."""
    warnings: list[str] = []

    cand_r, base_r = _rtok_sum(candidate), _rtok_sum(base)
    if cand_r is not None and base_r is not None and base_r > 0:
        ratio = cand_r / base_r
        if ratio > RTOK_SUM_MAX_RATIO:
            warnings.append(
                f"rtok_sum {cand_r} vs base {base_r} is {ratio:.2f}x (> {RTOK_SUM_MAX_RATIO:.1f}x) — "
                "reasoning-budget confound: gains may come from more thinking, not the change"
            )

    base_zero = _zero_rtok(base)
    if base_zero > 0:
        warnings.append(
            f"baseline has {base_zero} rows with rtok == 0 — reasoning tokens unreported on "
            "those rows; parity comparisons are confounded"
        )

    if _loop_failures(candidate) is None or _loop_failures(base) is None:
        warnings.append(
            "loop_failures unmeasurable on candidate or base — generation-loop guard skipped"
        )

    return warnings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument(
        "--candidate", required=True, type=str, help="candidate run summary JSON"
    )
    ap.add_argument("--base", required=True, type=str, help="base run summary JSON")
    ap.add_argument("--json", action="store_true", help="print the verdict as JSON")
    args = ap.parse_args(argv)

    with open(args.candidate) as f:
        candidate = json.load(f)
    with open(args.base) as f:
        base = json.load(f)

    violations = check_candidate(candidate, base)
    warnings = warn_candidate(candidate, base)
    verdict = {
        "decision": "reject" if violations else "accept",
        "violations": violations,
        "warnings": warnings,
        "thresholds": {
            "required_tool_min": REQUIRED_TOOL_MIN,
            "required_tool_total": REQUIRED_TOOL_TOTAL,
            "rtok_p50_max_drop": RTOK_P50_MAX_DROP,
            "mean_kld_max": MEAN_KLD_MAX,
            "rtok_sum_max_ratio": RTOK_SUM_MAX_RATIO,
            "mcnemar_alpha": MCNEMAR_ALPHA,
            "loop_failures_max_delta": LOOP_FAILURES_MAX_DELTA,
        },
    }
    if args.json:
        print(json.dumps(verdict, indent=2))
    else:
        for v in violations:
            print(f"REJECT: {v}")
        for w in warnings:
            print(f"WARN: {w}")
        if not violations:
            print("ACCEPT: candidate passes all sixcat regression gates")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
