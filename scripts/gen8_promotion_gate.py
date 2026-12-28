#!/usr/bin/env python3
"""Gen-8 promotion gate: the four held-out legs, one decision (Joshua #15978).

Composes the held-out legs a Gen-8 candidate must clear before it promotes:

  optbench_v5h    42 held-out CUDA kernel tasks (``optbench_v5h``)
  coding_canary_50  50-task coding canary (``muse_glimmer_base_candidate_eval`` receipt)
  general_5       the 5-task General guardrail (``bench_gen7_dense_vs_moe.GENERAL_TASKS``)
  optbench_apple_heldout  OptBench-Apple held-out: 20 Apple Silicon tasks + 24
                  architecture items (``optbench_apple_heldout``)

Each leg is a receipt file. A leg is **ok** when its coverage is complete
(every expected id answered, nothing unknown), its floor is met, and - when a
baseline receipt is given for that leg - it passes the paired exact McNemar
decision (``optbench_v5_confirm.confirm_decision``). A requested comparison
needs per-item outcomes from both arms; aggregate counts alone cannot supply
pairs. The gate promotes only when every required leg is present and ok.

Floors (overridable per leg): v5h has no floor of its own (promotion there is
the paired comparison), canary >= 40/50 (the canary script's own rule),
general_5 = 5/5, optbench_apple_heldout >= 16/20 tasks and >= 0.8 of the knowledge
suite.

Usage:
    python3 scripts/gen8_promotion_gate.py \\
        --candidate optbench_v5h=receipts/cand-v5h.jsonl \\
        --candidate coding_canary_50=receipts/cand-eval.json \\
        --candidate general_5=receipts/cand-general.jsonl \\
        --candidate optbench_apple_heldout=receipts/cand-apple.summary.json \\
        --baseline optbench_v5h=receipts/base-v5h.jsonl \\
        --out-json gate.json --out-md gate.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optbench_apple_heldout as _appleh  # noqa: E402
import optbench_v5_confirm as _confirm  # noqa: E402

SCHEMA = "gen8-promotion-gate/1"
LEG_V5H = "optbench_v5h"
LEG_CANARY = "coding_canary_50"
LEG_GENERAL = "general_5"
LEG_APPLE = "optbench_apple_heldout"
LEGS = (LEG_V5H, LEG_CANARY, LEG_GENERAL, LEG_APPLE)
LEG_SIZES = {LEG_V5H: 42, LEG_CANARY: 50, LEG_GENERAL: 5, LEG_APPLE: 44}
LEG_LABELS = {
    LEG_V5H: "OptBench-v5h held-out (42)",
    LEG_CANARY: "Coding Canary-50",
    LEG_GENERAL: "General-5 guardrail",
    LEG_APPLE: "OptBench-Apple held-out (20 + 24 knowledge)",
}
DEFAULT_FLOORS: dict[str, dict[str, Any]] = {
    LEG_V5H: {"min_pass": None},
    LEG_CANARY: {"min_pass": 40},
    LEG_GENERAL: {"min_pass": 5},
    LEG_APPLE: {"min_pass": 16, "min_knowledge": 0.8},
}
# Pinned General-5 ids; bench_gen7_dense_vs_moe.GENERAL_TASKS is the source of truth.
GENERAL_IDS = ("arithmetic", "capital", "extract_year", "format_list", "summary_bound")
DEFAULT_ALPHA = 0.05


# ---------------------------------------------------------------------------
# Receipt loading / normalization
# ---------------------------------------------------------------------------

def _load_any(path: str | Path) -> Any:
    """A JSON document, or the non-blank lines of a JSONL file as a list."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")) and p.suffix != ".jsonl":
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            if exc.msg != "Extra data":
                raise ValueError(f"{p}: invalid JSON ({exc.msg})") from exc
            # one object per line in a .json file: fall through to line parsing
    rows = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p}:{n}: invalid JSON ({exc.msg})") from exc
    if not rows:
        raise ValueError(f"{p}: empty receipt")
    return rows


def _truthy(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("pass", "passed", "solved", "ok", "true", "yes"):
            return True
        if low in ("fail", "failed", "skip", "false", "no"):
            return False
    return None


def _row_items(data: Any, id_keys: Sequence[str], pass_keys: Sequence[str]) -> list[tuple[str, bool]]:
    """(id, pass) pairs from a row list or a {'results': [...]} / {'rows': [...]} object."""
    if isinstance(data, Mapping):
        for key in ("results", "rows", "tasks", "items"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            return []
    items: list[tuple[str, bool]] = []
    for row in data if isinstance(data, list) else []:
        if not isinstance(row, Mapping):
            continue
        rid = next((row[k] for k in id_keys if row.get(k) is not None), None)
        ok = next((_truthy(row[k]) for k in pass_keys if k in row), None)
        if rid is not None and ok is not None:
            items.append((str(rid), ok))
    return items


def _coverage(expected: Sequence[str], items: Sequence[tuple[str, bool]]) -> dict[str, Any]:
    answered = {rid for rid, _ in items}
    unknown = sorted(answered - set(expected))
    missing = sorted(set(expected) - answered)
    dupes = len(items) - len(answered)
    return {"ok": not unknown and not missing and dupes == 0, "answered": len(answered),
            "expected": len(expected), "missing": missing[:10], "unknown": unknown[:10],
            "duplicates": dupes}


def load_leg(leg: str, path: str | Path, *, paired_rows: bool = False) -> dict[str, Any]:
    """Normalize one leg receipt into ``{items, aggregate, meta, coverage}``.

    ``items`` are (id, pass) pairs when the receipt carries per-item outcomes;
    ``aggregate`` is (passed, of) when it only carries counts. Fail-closed: an
    id outside the leg's registry is an error, never a silent drop."""
    if leg not in LEGS:
        raise ValueError(f"unknown leg {leg!r}; known: {', '.join(LEGS)}")
    data = _load_any(path)
    if paired_rows:
        if not isinstance(data, list) or len(data) != LEG_SIZES[leg]:
            raise ValueError(f"{path}: need {LEG_SIZES[leg]} paired outcomes for {leg}")
        for row in data:
            if (not isinstance(row, dict) or set(row) != {"task_id", "solved"}
                    or not isinstance(row["task_id"], str) or not row["task_id"].strip()
                    or not isinstance(row["solved"], bool)):
                raise ValueError(f"{path}: expected task_id and boolean solved only")
    if leg == LEG_V5H:
        import optbench_v5h as v5h
        expected = [t.task_id for t in v5h.load_tasks_v5h()]
        items = _row_items(data, ("task_id",), ("solved", "verdict"))
        if not items:
            raise ValueError(f"{path}: no optbench_v5h rows with task_id + solved/verdict")
        return {"items": items, "aggregate": None, "expected": expected,
                "coverage": _coverage(expected, items), "meta": {}}
    if leg == LEG_CANARY:
        expected = [f"canary-{i:02d}" for i in range(1, LEG_SIZES[leg] + 1)]
        if isinstance(data, Mapping) and "canary_pass" in data:
            n, passed = int(data.get("canary_n") or 0), int(data.get("canary_pass") or 0)
            if n != LEG_SIZES[LEG_CANARY]:
                raise ValueError(f"{path}: canary_n={n} != {LEG_SIZES[LEG_CANARY]}")
            return {"items": [], "aggregate": (passed, n), "expected": expected,
                    "coverage": {"ok": True, "answered": n, "expected": n, "missing": [], "unknown": [], "duplicates": 0},
                    "meta": {"canary_suite": data.get("canary_suite")}}
        items = _row_items(data, ("id", "canary_id", "task_id"), ("pass", "passed", "solved", "score"))
        if len(items) != LEG_SIZES[LEG_CANARY]:
            raise ValueError(f"{path}: expected {LEG_SIZES[LEG_CANARY]} canary rows, got {len(items)}")
        if not paired_rows:
            expected = [rid for rid, _ in items]
        return {"items": items, "aggregate": None, "expected": expected,
                "coverage": _coverage(expected, items), "meta": {}}
    if leg == LEG_GENERAL:
        try:
            import bench_gen7_dense_vs_moe as h2h
            expected = [t["id"] for t in h2h.GENERAL_TASKS]
        except Exception:  # noqa: BLE001 - the pinned ids stand in when the bench module is absent
            expected = list(GENERAL_IDS)
        items = _row_items(data, ("id", "eval_id", "task_id"), ("pass", "passed", "solved", "ok"))
        if items:
            return {"items": items, "aggregate": None, "expected": expected,
                    "coverage": _coverage(expected, items), "meta": {}}
        if isinstance(data, Mapping) and "value" in data and "of" in data:
            n, passed = int(data["of"]), int(data["value"])
            return {"items": [], "aggregate": (passed, n), "expected": list(expected),
                    "coverage": {"ok": n == len(expected), "answered": n, "expected": len(expected),
                                 "missing": [] if n == len(expected) else ["count"], "unknown": [], "duplicates": 0},
                    "meta": {}}
        raise ValueError(f"{path}: no general_5 rows with id + pass, and no value/of aggregate")
    if leg == LEG_APPLE:
        import optbench_apple_heldout as apple
        expected = [t.task_id for t in apple.load_tasks_apple()] + apple.knowledge_ids()
        if isinstance(data, Mapping) and data.get("schema") == apple.SCHEMA_RUN:
            t, k = data["tasks"], data["knowledge"]
            know_items = [(r["id"], bool(r["pass"])) for r in data.get("knowledge_items", [])]
            return {"items": know_items, "aggregate": (int(t["passed"]) + int(k["passed"]),
                                                        int(t["n"]) + int(k["n"])),
                    "expected": expected,
                    "coverage": {"ok": int(t["n"]) == apple.N_TASKS and int(k["n"]) == apple.N_KNOWLEDGE,
                                 "answered": int(t["n"]) + int(k["n"]), "expected": len(expected),
                                 "missing": [] if int(t["n"]) == apple.N_TASKS else ["tasks"],
                                 "unknown": [], "duplicates": 0},
                    "meta": {"tasks_passed": t["passed"], "tasks_n": t["n"],
                             "knowledge_score": k.get("score"), "by_domain": t.get("by_domain")}}
        items = _row_items(data, ("task_id",), ("solved", "verdict"))
        if not items:
            raise ValueError(f"{path}: no optbench_apple_heldout rows with task_id + solved/verdict")
        task_items = [(r, ok) for r, ok in items if apple.TASK_ID_RE.match(r)]
        know_items = [ok for r, ok in items if apple.KNOWLEDGE_ID_RE.match(r)]
        return {"items": items, "aggregate": None, "expected": expected,
                "coverage": _coverage(expected, items),
                "meta": {"tasks_passed": sum(1 for _, ok in task_items if ok), "tasks_n": len(task_items),
                         "knowledge_score": (sum(know_items) / apple.N_KNOWLEDGE) if know_items else 0.0}}


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------

def _rows_for(items: Sequence[tuple[str, bool]]) -> list[dict[str, Any]]:
    return [{"task_id": rid, "solved": ok} for rid, ok in items]


def _check_alpha(alpha: Any) -> float:
    """A significance level: finite, in (0, 1). Anything else silently moves
    the McNemar decision instead of refusing it."""
    if (isinstance(alpha, bool) or not isinstance(alpha, (int, float))
            or not math.isfinite(alpha) or not 0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be a finite number in (0, 1), got {alpha!r}")
    return float(alpha)


def _check_min_knowledge(value: Any) -> float | None:
    """The knowledge-suite floor is a fraction of the 24 items."""
    if value is None:
        return None
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0.0 <= float(value) <= 1.0):
        raise ValueError(f"min_knowledge must be None or a finite number in [0, 1], got {value!r}")
    return float(value)


def decide_leg(leg: str, cand: Mapping[str, Any], base: Mapping[str, Any] | None = None, *,
               min_pass: int | None = None, min_knowledge: float | None = None,
               alpha: float = DEFAULT_ALPHA) -> dict[str, Any]:
    """Coverage + floor + (optional) paired decision for one leg."""
    alpha = _check_alpha(alpha)
    defaults = DEFAULT_FLOORS[leg]
    min_pass = defaults["min_pass"] if min_pass is None else min_pass
    if leg == LEG_APPLE:
        min_knowledge = defaults["min_knowledge"] if min_knowledge is None else min_knowledge
    passed, of = cand["aggregate"] or (sum(1 for _, ok in cand["items"] if ok), len(cand["items"]))
    if leg == LEG_APPLE:
        # the task floor is "16 of the 20 tasks"; the 24 knowledge items have their own floor
        passed = int(cand["meta"].get("tasks_passed", passed))
        of = int(cand["meta"].get("tasks_n", _appleh.N_TASKS))
    reasons: list[str] = []
    cov = cand["coverage"]
    if not cov["ok"]:
        reasons.append(f"coverage: answered {cov['answered']}/{cov['expected']}"
                       + (f", missing {cov['missing']}" if cov["missing"] else "")
                       + (f", unknown {cov['unknown']}" if cov["unknown"] else "")
                       + (f", {cov['duplicates']} duplicate id(s)" if cov["duplicates"] else ""))
    floor_ok = True
    if min_pass is not None and passed < min_pass:
        floor_ok = False
        reasons.append(f"floor: {passed}/{of} < {min_pass}")
    knowledge_ok = True
    if leg == LEG_APPLE:
        score = cand["meta"].get("knowledge_score")
        if score is None:
            # per-row knowledge outcomes when the receipt carried no summary
            kn = [ok for rid, ok in cand["items"] if rid.startswith("apl-knw-")]
            score = (sum(kn) / len(kn)) if kn else 0.0
        knowledge_ok = score >= min_knowledge
        if not knowledge_ok:
            reasons.append(f"knowledge: {score:.3f} < {min_knowledge}")
    paired = None
    pairing_required = base is not None
    if base is not None:
        missing = [side for side, arm in (("candidate", cand), ("baseline", base)) if not arm["items"]]
        if missing:
            reasons.append("paired: per-item outcomes unavailable for " + " and ".join(missing))
        else:
            paired = _confirm.confirm_decision(
                _rows_for(cand["items"]), _rows_for(base["items"]), "task_id",
                expect_n=len(cand["expected"]) if cand["coverage"]["ok"] else 0,
                min_pass=min_pass or 0, alpha=alpha)
            if not paired["ok"]:
                reasons.extend(f"paired: {r}" for r in paired["reasons"])
    pairing_ok = not pairing_required or (paired is not None and paired["ok"])
    ok = cov["ok"] and floor_ok and knowledge_ok and pairing_ok
    return {"leg": leg, "label": LEG_LABELS[leg], "passed": passed, "of": of,
            "pass_rate": round(passed / of, 4) if of else 0.0,
            "coverage_ok": cov["ok"], "floor": {"min_pass": min_pass, "ok": floor_ok},
            "knowledge": ({"score": cand["meta"].get("knowledge_score"), "min": min_knowledge,
                           "ok": knowledge_ok} if leg == LEG_APPLE else None),
            "pairing_required": pairing_required, "paired": paired,
            "ok": ok, "reasons": reasons, "meta": cand["meta"]}


def build_gate(candidate: Mapping[str, Any], baseline: Mapping[str, Any] | None = None, *,
               require: Sequence[str] = LEGS, floors: Mapping[str, int] | None = None,
               min_knowledge: float | None = None, alpha: float = DEFAULT_ALPHA) -> dict[str, Any]:
    """The full ``gen8-promotion-gate/1`` receipt from already-normalized legs.

    ``candidate`` / ``baseline`` map leg name -> ``load_leg`` output."""
    alpha = _check_alpha(alpha)
    min_knowledge = _check_min_knowledge(min_knowledge)
    require = list(require)
    unknown = sorted({str(leg) for leg in require if leg not in LEGS})
    if unknown:
        raise ValueError(f"unknown legs in require: {unknown}; known: {', '.join(LEGS)}")
    if not require:
        raise ValueError("require is empty; the gate would promote with nothing "
                         f"required (known legs: {', '.join(LEGS)})")
    floors = dict(floors or {})
    for leg, floor in floors.items():
        if leg not in LEGS:
            raise ValueError(f"unknown leg in floors: {leg!r}; known: {', '.join(LEGS)}")
        if isinstance(floor, bool) or not isinstance(floor, int) or floor < 0:
            raise ValueError(f"floors[{leg}] must be a non-negative integer, got {floor!r}")
    baseline = baseline or {}
    legs: dict[str, Any] = {}
    reasons: list[str] = []
    for leg in LEGS:
        if leg not in candidate:
            legs[leg] = {"leg": leg, "label": LEG_LABELS[leg], "present": False, "ok": leg not in require,
                         "reasons": [] if leg not in require else ["no candidate receipt"]}
            if leg in require:
                reasons.append(f"{leg}: no candidate receipt")
            continue
        decision = decide_leg(leg, candidate[leg], baseline.get(leg), min_pass=floors.get(leg),
                              min_knowledge=min_knowledge, alpha=alpha)
        decision["present"] = True
        legs[leg] = decision
        if leg in require and not decision["ok"]:
            reasons.extend(f"{leg}: {r}" for r in decision["reasons"])
    return {"schema": SCHEMA, "alpha": alpha, "require": list(require),
            "legs": {leg: legs[leg] for leg in LEGS}, "promoted": not reasons, "reasons": reasons}


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def _fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{digits}g}"
    return str(v)


def render_markdown(report: Mapping[str, Any]) -> str:
    """One table, ASCII punctuation only; every missing number renders ``n/a``."""
    lines = ["# Gen-8 promotion gate", "",
             f"**Promoted: {'YES' if report['promoted'] else 'NO'}** (alpha {report['alpha']:g}; "
             f"required legs: {', '.join(report['require'])})", ""]
    lines += ["| leg | present | passed | of | coverage | floor | knowledge | paired | verdict |",
              "|---|---|---|---|---|---|---|---|---|"]
    for leg in LEGS:
        d = report["legs"][leg]
        if not d.get("present"):
            lines.append(f"| {d['label']} | no | n/a | {LEG_SIZES[leg]} | n/a | n/a | n/a | n/a | "
                         f"{'n/a' if leg not in report['require'] else 'FAIL'} |")
            continue
        paired = d["paired"]
        if paired is None:
            ptxt = "unavailable" if d.get("pairing_required") else "n/a"
        else:
            ptxt = (f"b={paired['b_cand_only']} c={paired['c_base_only']} p={paired['mcnemar_p']:.3g}"
                    + ("" if paired["ok"] else " (loss)"))
        know = d["knowledge"]
        ktxt = "n/a" if know is None else f"{_fmt(know['score'])} >= {_fmt(know['min'])}"
        verdict = "PASS" if d["ok"] else "FAIL"
        coverage = "ok" if d["coverage_ok"] else "INCOMPLETE"
        lines.append(
            f"| {d['label']} | yes | {d['passed']} | {d['of']} | {coverage} | "
            f"{_fmt(d['floor']['min_pass'])} | {ktxt} | {ptxt} | {verdict} |")
    lines.append("")
    if report["reasons"]:
        lines += ["Reasons:", *[f"- {r}" for r in report["reasons"]], ""]
    return "\n".join(lines).rstrip("\n") + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_assignments(items: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep or not name.strip() or not value.strip():
            raise ValueError(f"expected LEG=PATH, got {item!r}")
        if name.strip() not in LEGS:
            raise ValueError(f"unknown leg {name.strip()!r}; known: {', '.join(LEGS)}")
        out[name.strip()] = value.strip()
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gen-8 promotion gate over the four held-out legs")
    ap.add_argument("--candidate", action="append", default=[], metavar="LEG=PATH",
                    help="candidate receipt for a leg (repeatable)")
    ap.add_argument("--baseline", action="append", default=[], metavar="LEG=PATH",
                    help="require a paired McNemar decision for this leg; both arms need per-item outcomes")
    ap.add_argument("--min-pass", action="append", default=[], metavar="LEG=N",
                    help="override a leg's pass floor")
    ap.add_argument("--min-knowledge", type=float, default=None,
                    help="override the optbench_apple_heldout knowledge floor")
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    ap.add_argument("--require", default=",".join(LEGS),
                    help="comma-separated legs that must be present and ok (default: all)")
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--out-md", type=Path)
    args = ap.parse_args(argv)

    try:
        cand_paths = _parse_assignments(args.candidate)
        base_paths = _parse_assignments(args.baseline)
        floors: dict[str, int] = {}
        for item in args.min_pass:
            leg, sep, n = item.partition("=")
            if not sep or leg not in LEGS or not n.strip().isdigit():
                raise ValueError(f"--min-pass expects a non-negative integer LEG=N, got {item!r}")
            floors[leg] = int(n)
        if args.min_knowledge is not None:
            _check_min_knowledge(args.min_knowledge)
        require = [r for r in args.require.split(",") if r.strip()]
        if not require:
            raise ValueError('--require names no legs; pass leg names such as '
                             f'--require "{",".join(LEGS)}"')
        unknown = [r for r in require if r not in LEGS]
        if unknown:
            raise ValueError(f"unknown legs in --require: {unknown}")
        candidate = {leg: load_leg(leg, path) for leg, path in cand_paths.items()}
        baseline = {leg: load_leg(leg, path) for leg, path in base_paths.items()}
        report = build_gate(candidate, baseline, require=require, floors=floors,
                            min_knowledge=args.min_knowledge, alpha=args.alpha)
        report["receipts"] = {"candidate": cand_paths, "baseline": base_paths}
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"gen8_promotion_gate: {exc}", file=sys.stderr)
        return 2

    markdown = render_markdown(report)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(markdown, encoding="utf-8")
    if not args.out_json and not args.out_md:
        sys.stdout.write(markdown)
    else:
        print(json.dumps({"promoted": report["promoted"],
                          "legs": {leg: report["legs"][leg].get("ok") for leg in LEGS}}))
    return 0 if report["promoted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
