#!/usr/bin/env python3
"""Cross-generation candidate Pareto report: total_tokens_to_solve x wall_s (#15594).

Gen-8 post-training decisions need one table that compares every candidate —
Gen-6 flagship, Gen-7 Dense, Gen-7 MoE, and any soup-grid survivors — on the
two costs that actually gate a flagship swap: tokens burned to solve the suite
and wall-clock seconds burned solving it. This script reads the eval receipts
those harnesses already emit and produces a Pareto-frontier report.

Receipt shapes accepted per ``--candidate name=family=path``:

* ``bench_gen7_dense_vs_moe.py`` head-to-head ``report.json`` — its
  ``metrics.<key>.<side>`` cells yield one candidate per side
  (``{side}`` in the name expands to the side key).
* A flat metrics JSON (``collect_metrics`` output or a ``soup_grid_eval``
  row) — ``total_tokens_to_solve`` is a merged summary dict.
* An ``optbench_v5_eval.py`` ``*.summary.json`` — top-level
  ``total_tokens_to_solve`` aggregate plus tier/pass fields.

A candidate's token summary may sit at ``total_tokens_to_solve`` directly
(aggregate shape: ``tasks``/``solved``/``total_tokens``/``total_wall_s``) or
inside a measured metric cell that carries the same fields merged at top
level (``{"status": "measured", "value": N, **summary}``).

Pareto rule: candidate A dominates B when A has ``solve_rate >=``,
``tokens_per_solved <=`` and ``wall_s_per_solved <=`` B with at least one
strict inequality. Candidates without a measured token summary, or with
zero solves, are listed but never dominate and never sit on the frontier.

Pure stdlib — safe for CI and receipt pipelines.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SCHEMA = "selfforge-candidate-pareto/1"

# Metric cells worth surfacing as quality annotations, in display order.
QUALITY_KEYS: tuple[str, ...] = (
    "optbench_v5",
    "optbench_v4",
    "coding_canary",
    "python_bpb",
    "prefill_tps",
    "decode_tps",
)

_FAMILY_COLORS = {
    "gen6": "#4c78a8",
    "gen7_dense": "#f58518",
    "gen7_moe": "#54a24b",
    "gen7": "#e45756",
    "soup": "#b279a2",
    "baseline": "#72b7b2",
}


def _is_summary_shape(node: Any) -> bool:
    return (
        isinstance(node, Mapping)
        and node.get("tasks") is not None
        and node.get("total_tokens") is not None
    )


def _summary_from_cell(cell: Any) -> dict[str, Any] | None:
    """Pull an aggregate token summary out of one metric cell or dict."""
    if not isinstance(cell, Mapping):
        return None
    if _is_summary_shape(cell):
        return dict(cell)
    for sub in ("summary", "aggregate", "tokens_to_solve"):
        sub_node = cell.get(sub)
        if _is_summary_shape(sub_node):
            return dict(sub_node)
    return None


def _iter_head_to_head(report: Mapping[str, Any]):
    """Yield ``(side, side_label, metrics_map)`` for head-to-head reports."""
    metrics = report.get("metrics")
    models = report.get("models") or {}
    if not isinstance(metrics, Mapping):
        return
    sides: dict[str, dict[str, Any]] = {}
    for mkey, cell in metrics.items():
        if not isinstance(cell, Mapping):
            continue
        for side, m in cell.items():
            # A side bucket must itself look like a metric cell — nested
            # payload dicts (details, breakdowns) are not candidates.
            if isinstance(m, Mapping) and (
                "status" in m or "value" in m or "of" in m
            ):
                sides.setdefault(side, {})[mkey] = m
    for side, mmap in sides.items():
        label = (
            (models.get(side) or {}).get("label")
            if isinstance(models, Mapping)
            else None
        )
        yield side, str(label or side), mmap


def _iter_grid_eval(doc: Mapping[str, Any]):
    """Yield ``(None, name, metrics_map)`` for soup_grid_eval reports."""
    rows = doc.get("candidates")
    if not isinstance(rows, list):
        return
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        metrics = row.get("metrics")
        if isinstance(metrics, Mapping):
            name = str(row.get("name") or "candidate")
            method = row.get("method")
            yield None, f"{name} ({method})" if method else name, dict(metrics)


def _iter_single(doc: Mapping[str, Any]):
    """Yield ``(None, label, metrics_map)`` for flat/summary receipts."""
    metrics = doc.get("metrics")
    if isinstance(metrics, Mapping):
        # Flat metrics map: metric key -> cell (not nested per side).
        if all(
            not isinstance(v, Mapping) or "status" in v or "value" in v
            for v in metrics.values()
        ):
            yield (
                None,
                str(doc.get("model") or doc.get("label") or "candidate"),
                dict(metrics),
            )
            return
    # optbench summary / bare doc: treat top-level as the metrics carrier.
    yield None, str(doc.get("model") or doc.get("label") or "candidate"), dict(doc)


def load_candidates(specs: Sequence[str]) -> list[dict[str, Any]]:
    """Parse ``name=family=path`` specs into normalized candidate rows."""
    candidates: list[dict[str, Any]] = []
    for spec in specs:
        parts = spec.split("=", 2)
        if len(parts) != 3 or not all(parts):
            raise ValueError(f"--candidate expects name=family=path, got {spec!r}")
        name, family, raw_path = parts
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"candidate receipt missing: {path}")
        doc = json.loads(path.read_text())
        if not isinstance(doc, Mapping):
            raise ValueError(f"candidate receipt is not a JSON object: {path}")

        found = False
        for side, side_label, mmap in _iter_head_to_head(doc):
            cand_name = (
                name.replace("{side}", side) if "{side}" in name else f"{name}:{side}"
            )
            candidates.append(
                _build_candidate(cand_name, family, str(path), side_label, mmap)
            )
            found = True
        if found:
            continue
        grid_rows = list(_iter_grid_eval(doc))
        if grid_rows:
            for _side, row_name, mmap in grid_rows:
                cand_name = (
                    name.replace("{name}", row_name)
                    if "{name}" in name
                    else f"{name}:{row_name}"
                )
                candidates.append(
                    _build_candidate(cand_name, family, str(path), row_name, mmap)
                )
            continue
        for _side, side_label, mmap in _iter_single(doc):
            candidates.append(
                _build_candidate(name, family, str(path), side_label, mmap)
            )
            break
    return candidates


def _build_candidate(
    name: str, family: str, source: str, label: str, metrics_map: Mapping[str, Any]
) -> dict[str, Any]:
    tts = _summary_from_cell(metrics_map.get("total_tokens_to_solve"))
    quality: dict[str, Any] = {}
    for key in QUALITY_KEYS:
        cell = metrics_map.get(key)
        if not isinstance(cell, Mapping) or cell.get("status") not in (
            None,
            "measured",
        ):
            continue
        entry: dict[str, Any] = {}
        if cell.get("value") is not None:
            entry["value"] = cell.get("value")
        if cell.get("of") is not None:
            entry["of"] = cell.get("of")
        if cell.get("estimated"):
            entry["estimated"] = True
        if entry:
            quality[key] = entry

    row: dict[str, Any] = {
        "name": name,
        "family": family,
        "label": label,
        "source": source,
        "quality": quality,
        "status": "no_token_data",
    }
    if tts is None:
        return row

    tasks = int(tts.get("tasks") or 0)
    solved = int(tts.get("solved") or 0)
    total_tokens = int(tts.get("total_tokens") or 0)
    wall_total = float(tts.get("total_wall_s") or tts.get("total_gen_s") or 0.0)
    tps = tts.get("tokens_per_solved_task")
    tokens_per_solved = (
        float(tps)
        if tps is not None
        else (total_tokens / solved if solved > 0 else None)
    )
    row.update(
        {
            "status": "ok" if solved > 0 else "unsolved",
            "tasks": tasks,
            "solved": solved,
            "solve_rate": round(solved / tasks, 4) if tasks > 0 else None,
            "total_tokens": total_tokens,
            "tokens_per_solved": (
                round(tokens_per_solved, 1) if tokens_per_solved is not None else None
            ),
            "total_wall_s": round(wall_total, 3),
            "wall_s_per_solved": (
                round(wall_total / solved, 3) if solved > 0 else None
            ),
            "median_tokens_solved": tts.get("median_tokens_solved"),
            "effective_solve_tps": tts.get("effective_solve_tps"),
            "estimated_tasks": int(tts.get("estimated_tasks") or 0),
            "reasoning_share": tts.get("reasoning_share"),
        }
    )
    return row


def dominates(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """True when candidate ``a`` Pareto-dominates ``b`` (costs lower, solves >=)."""
    if a.get("status") != "ok" or b.get("status") != "ok":
        return False
    a_rate, b_rate = a.get("solve_rate"), b.get("solve_rate")
    a_tok, b_tok = a.get("tokens_per_solved"), b.get("tokens_per_solved")
    a_wall, b_wall = a.get("wall_s_per_solved"), b.get("wall_s_per_solved")
    if None in (a_rate, b_rate, a_tok, b_tok, a_wall, b_wall):
        return False
    weakly = a_rate >= b_rate and a_tok <= b_tok and a_wall <= b_wall
    strict = a_rate > b_rate or a_tok < b_tok or a_wall < b_wall
    return weakly and strict


def pareto_front(candidates: Sequence[Mapping[str, Any]]) -> list[str]:
    """Names of non-dominated candidates, sorted by tokens_per_solved."""
    ok = [c for c in candidates if c.get("status") == "ok"]
    front = [
        c["name"] for c in ok if not any(dominates(o, c) for o in ok if o is not c)
    ]
    by_name = {c["name"]: c for c in ok}
    return sorted(front, key=lambda n: (by_name[n]["tokens_per_solved"], n))


def _pct_delta(new: float | None, base: float | None) -> float | None:
    if new is None or base in (None, 0):
        return None
    return round((new - base) / base * 100.0, 2)


def annotate(
    candidates: Sequence[dict[str, Any]], baseline: str | None
) -> dict[str, Any]:
    """Attach dominance/frontier/baseline/family-best fields in place."""
    ok = [c for c in candidates if c.get("status") == "ok"]
    front_names = set(pareto_front(candidates))
    for c in candidates:
        c["pareto"] = c.get("name") in front_names
        c["dominated_by"] = (
            [o["name"] for o in ok if o is not c and dominates(o, c)]
            if c.get("status") == "ok"
            else []
        )

    base = next((c for c in ok if c.get("name") == baseline), None)
    if base is None and ok:
        base = next((c for c in ok if c.get("family") == "gen6"), ok[0])
    baseline_name = base["name"] if base else None
    for c in candidates:
        c["delta_vs_baseline"] = None
        if base is None or c is base or c.get("status") != "ok":
            continue
        c["delta_vs_baseline"] = {
            "baseline": baseline_name,
            "d_solve_rate_pp": (
                round((c["solve_rate"] - base["solve_rate"]) * 100.0, 2)
                if c.get("solve_rate") is not None
                and base.get("solve_rate") is not None
                else None
            ),
            "d_tokens_per_solved_pct": _pct_delta(
                c.get("tokens_per_solved"), base.get("tokens_per_solved")
            ),
            "d_wall_s_per_solved_pct": _pct_delta(
                c.get("wall_s_per_solved"), base.get("wall_s_per_solved")
            ),
        }

    families: dict[str, list[dict[str, Any]]] = {}
    for c in ok:
        families.setdefault(str(c.get("family") or "other"), []).append(c)
    family_best: dict[str, str | None] = {}
    for fam, members in families.items():
        frontier_members = [c for c in members if c.get("pareto")]
        pool = frontier_members or members
        best = min(
            pool,
            key=lambda c: (
                c.get("tokens_per_solved")
                if c.get("tokens_per_solved") is not None
                else float("inf"),
                c.get("wall_s_per_solved")
                if c.get("wall_s_per_solved") is not None
                else float("inf"),
                c["name"],
            ),
        )
        family_best[fam] = best["name"]
    return {"baseline": baseline_name, "family_best": family_best}


def build_report(
    candidates: Sequence[dict[str, Any]], baseline: str | None = None
) -> dict[str, Any]:
    rows = [dict(c) for c in candidates]
    meta = annotate(rows, baseline)
    report = {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "baseline": meta["baseline"],
        "family_best": meta["family_best"],
        "pareto_front": pareto_front(rows),
        "candidates": rows,
    }
    return report


def _fmt_num(v: Any, digits: int = 1) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:,.{digits}f}"
    return f"{v:,}"


def _fmt_pct(v: float | None) -> str:
    return "—" if v is None else f"{v:+.1f}%"


def render_markdown(report: Mapping[str, Any]) -> str:
    cands = report.get("candidates") or []
    front = set(report.get("pareto_front") or [])
    lines = [
        "# Candidate Pareto report — total_tokens_to_solve x wall_s",
        "",
        f"Generated {report.get('generated_at', '—')} by "
        f"`scripts/gen_candidate_pareto.py` (schema `{SCHEMA}`).",
        "",
        "Axes: **tokens per solved task** (x, lower is better) and "
        "**wall-clock seconds per solved task** (y, lower is better); "
        "solve rate gates dominance (a candidate must solve at least as "
        "large a share of the suite).",
        "",
    ]
    baseline = report.get("baseline")
    if baseline:
        lines.append(f"Baseline for deltas: `{baseline}`.")
        lines.append("")

    if front:
        lines += [
            "## Pareto frontier",
            "",
            "| Candidate | Family | Solve rate | tok/solved | wall_s/solved | "
            "total tok | total wall_s | vs baseline (tok / wall) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        by_name = {c["name"]: c for c in cands}
        for name in report["pareto_front"]:
            c = by_name[name]
            d = c.get("delta_vs_baseline") or {}
            lines.append(
                f"| `{c['name']}` | {c.get('family', '—')} "
                f"| {_fmt_num(c.get('solve_rate'), 3)} "
                f"| {_fmt_num(c.get('tokens_per_solved'))} "
                f"| {_fmt_num(c.get('wall_s_per_solved'), 2)} "
                f"| {_fmt_num(c.get('total_tokens'), 0)} "
                f"| {_fmt_num(c.get('total_wall_s'), 1)} "
                f"| {_fmt_pct(d.get('d_tokens_per_solved_pct'))} / "
                f"{_fmt_pct(d.get('d_wall_s_per_solved_pct'))} |"
            )
        lines.append("")

    families: dict[str, list[Mapping[str, Any]]] = {}
    for c in cands:
        families.setdefault(str(c.get("family") or "other"), []).append(c)
    for fam in sorted(families):
        members = families[fam]
        lines += [
            f"## {fam}",
            "",
            "| Candidate | Status | Solve rate | tok/solved | wall_s/solved | "
            "Pareto | Dominated by | Quality |",
            "|---|---|---|---|---|---|---|---|",
        ]
        best = (report.get("family_best") or {}).get(fam)
        for c in sorted(
            members,
            key=lambda m: (
                m.get("tokens_per_solved")
                if m.get("tokens_per_solved") is not None
                else float("inf"),
                m["name"],
            ),
        ):
            q = c.get("quality") or {}
            qstr = (
                ", ".join(
                    f"{k}={v.get('value')}/{v.get('of')}"
                    for k, v in q.items()
                    if isinstance(v, Mapping)
                )
                or "—"
            )
            pareto_mark = (
                "frontier"
                if c["name"] in front
                else ("family-best" if c["name"] == best else "")
            )
            dom = ", ".join(c.get("dominated_by") or []) or "—"
            lines.append(
                f"| `{c['name']}` | {c.get('status', '—')} "
                f"| {_fmt_num(c.get('solve_rate'), 3)} "
                f"| {_fmt_num(c.get('tokens_per_solved'))} "
                f"| {_fmt_num(c.get('wall_s_per_solved'), 2)} "
                f"| {pareto_mark} | {dom} | {qstr} |"
            )
        lines.append("")

    skipped = [c for c in cands if c.get("status") != "ok"]
    if skipped:
        lines += ["## Excluded candidates", ""]
        for c in skipped:
            lines.append(
                f"- `{c['name']}` ({c.get('family', '—')}): "
                f"status `{c.get('status', '—')}` — no measured "
                "token summary or zero solves."
            )
        lines.append("")
    return "\n".join(lines)


def render_svg(
    report: Mapping[str, Any], *, width: int = 900, height: int = 560
) -> str:
    """Scatter of tokens/solved (x) vs wall_s/solved (y); frontier connected."""
    cands = [
        c
        for c in (report.get("candidates") or [])
        if c.get("status") == "ok"
        and c.get("tokens_per_solved") is not None
        and c.get("wall_s_per_solved") is not None
    ]
    if not cands:
        return ""
    front = set(report.get("pareto_front") or [])
    pad_l, pad_r, pad_t, pad_b = 90, 30, 30, 70
    xs = [float(c["tokens_per_solved"]) for c in cands]
    ys = [float(c["wall_s_per_solved"]) for c in cands]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if x1 == x0:
        x1 = x0 + 1.0
    if y1 == y0:
        y1 = y0 + 1.0
    span_x, span_y = x1 - x0, y1 - y0
    x0, x1 = x0 - 0.05 * span_x, x1 + 0.05 * span_x
    y0, y1 = y0 - 0.05 * span_y, y1 + 0.08 * span_y
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b

    def px(x: float) -> float:
        return pad_l + (x - x0) / (x1 - x0) * plot_w

    def py(y: float) -> float:
        return pad_t + plot_h - (y - y0) / (y1 - y0) * plot_h

    def fam_color(fam: str) -> str:
        key = str(fam).lower()
        for prefix, color in _FAMILY_COLORS.items():
            if key.startswith(prefix):
                return color
        return "#888888"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" '
        f'font-family="monospace" font-size="11">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        f'<text x="{pad_l}" y="18" font-size="14">Candidate Pareto — '
        f"tokens/solved vs wall_s/solved</text>",
    ]
    for i in range(6):
        gx = x0 + (x1 - x0) * i / 5
        parts.append(
            f'<line x1="{px(gx):.1f}" y1="{pad_t}" x2="{px(gx):.1f}" '
            f'y2="{pad_t + plot_h}" stroke="#dddddd"/>'
            f'<text x="{px(gx):.1f}" y="{pad_t + plot_h + 16}" '
            f'text-anchor="middle">{gx:,.0f}</text>'
        )
    for i in range(6):
        gy = y0 + (y1 - y0) * i / 5
        parts.append(
            f'<line x1="{pad_l}" y1="{py(gy):.1f}" x2="{pad_l + plot_w}" '
            f'y2="{py(gy):.1f}" stroke="#dddddd"/>'
            f'<text x="{pad_l - 6}" y="{py(gy) + 4:.1f}" text-anchor="end">'
            f"{gy:,.1f}</text>"
        )
    parts.append(
        f'<text x="{pad_l + plot_w / 2}" y="{height - 12}" text-anchor="middle">'
        f"tokens per solved task (lower better)</text>"
    )
    parts.append(
        f'<text x="14" y="{pad_t + plot_h / 2}" text-anchor="middle" '
        f'transform="rotate(-90 14 {pad_t + plot_h / 2})">'
        f"wall_s per solved task (lower better)</text>"
    )

    ordered = sorted(
        (c for c in cands if c["name"] in front),
        key=lambda c: float(c["tokens_per_solved"]),
    )
    if len(ordered) >= 2:
        pts = " ".join(
            f"{px(float(c['tokens_per_solved'])):.1f},"
            f"{py(float(c['wall_s_per_solved'])):.1f}"
            for c in ordered
        )
        parts.append(
            f'<polyline points="{pts}" fill="none" '
            f'stroke="#333333" stroke-width="1.5" stroke-dasharray="4 3"/>'
        )

    fams = sorted({str(c.get("family") or "other") for c in cands})
    legend_x = pad_l + plot_w - 150
    for i, fam in enumerate(fams):
        parts.append(
            f'<rect x="{legend_x}" y="{pad_t + 6 + i * 16}" width="10" '
            f'height="10" fill="{fam_color(fam)}"/>'
            f'<text x="{legend_x + 14}" y="{pad_t + 15 + i * 16}">{fam}</text>'
        )

    for c in sorted(cands, key=lambda m: m["name"]):
        x, y = float(c["tokens_per_solved"]), float(c["wall_s_per_solved"])
        color = fam_color(c.get("family"))
        r = 6 if c["name"] in front else 4
        stroke = "#111111" if c["name"] in front else color
        sw = 2 if c["name"] in front else 1
        parts.append(
            f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="{r}" '
            f'fill="{color}" fill-opacity="0.85" stroke="{stroke}" '
            f'stroke-width="{sw}"><title>{c["name"]} ({c.get("family")}) — '
            f"{x:,.1f} tok/solved, {y:,.2f} wall_s/solved</title></circle>"
        )
        parts.append(
            f'<text x="{px(x) + 8:.1f}" y="{py(y) - 6:.1f}">{c["name"]}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--candidate",
        action="append",
        required=True,
        metavar="NAME=FAMILY=PATH",
        help="Candidate receipt; repeat per candidate. "
        "NAME may contain {side} for head-to-head reports.",
    )
    ap.add_argument(
        "--baseline",
        default=None,
        help="Candidate name for delta columns "
        "(default: gen6 family, else first ok candidate).",
    )
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--out-svg", type=Path, default=None)
    args = ap.parse_args(argv)

    try:
        candidates = load_candidates(args.candidate)
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not candidates:
        print("error: no candidates extracted", file=sys.stderr)
        return 2

    report = build_report(candidates, baseline=args.baseline)
    md = render_markdown(report)
    svg = render_svg(report)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md)
    if args.out_svg and svg:
        args.out_svg.parent.mkdir(parents=True, exist_ok=True)
        args.out_svg.write_text(svg)
    print(md)
    ok = sum(1 for c in report["candidates"] if c.get("status") == "ok")
    print(
        f"\n{ok}/{len(report['candidates'])} candidates measured; "
        f"frontier: {', '.join(report['pareto_front']) or '—'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
