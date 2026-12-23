#!/usr/bin/env python3
"""Unified shootout report renderer for TIES micro-sweep / holdout and multi-model shootout receipts.

Reads one or more receipt files (JSON objects or JSONL task rows) and emits a
Markdown report plus a JSON receipt (schema ``shootout-report/1``) with:

1. **Matched accuracy** over the task ids every model with per-task outcomes
   answered (the intersection across those models).
2. **Pairwise McNemar p-values** (exact, two-sided) over each pair's paired
   task outcomes via ``winners_curse.mcnemar_exact_two_sided``.
3. **Throughput** (tok/s), **wall-clock solve seconds**, **total tokens per
   solved task**, and **VRAM footprint** tables.

Accepted receipt shapes, auto-detected per file:

* sweep receipt - ``{"candidates": [...]}`` or ``{"holdout": [...]}``
  (``adapter_soup_lab`` TIES micro-sweep, soup-grid-eval reports including
  ``incumbent_metrics``);
* shootout receipt - ``{"models": [...]}`` with optional per-task outcomes;
* long-format rows - ``{"results": [{"model": ..., "task_id": ...,
  "solved": true}]}`` or a bare JSON list of such rows;
* mapping style - ``{"candidates": {"name": {...}, ...}}``.

A model entry is any object with ``name`` (or ``model`` / ``candidate``) and
optional ``metrics`` plus per-task outcomes (``tasks`` as a mapping of task id
to bool, a list of result rows, or ``results`` / ``rows``). Metric aliases are
normalized (``tok_s`` to tok/s, ``wall_clock_seconds`` to wall-clock seconds,
``vram_mib`` to GiB, ``total_tokens_to_solve`` blocks or numbers to tokens per
solved task). Duplicate model names across receipts are merged (missing fields
are filled in, first value wins).

Every missing metric renders ``n/a``. The rendered Markdown contains no
em-dashes and no license text.

Usage:
    python3 scripts/render_shootout_report.py receipts/ties-sweep.json \\
        receipts/shootout.json --out-md shootout.md --out-json shootout.json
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
import winners_curse as wc  # noqa: E402

SCHEMA = "shootout-report/1"
DEFAULT_ALPHA = 0.05

_MODEL_KEYS = ("name", "model", "candidate", "adapter")
_TASK_ID_KEYS = ("task_id", "eval_id", "task", "id", "uid")
_SOLVED_KEYS = ("solved", "pass", "passed", "ok", "success")
_LONG_MODEL_KEYS = ("model", "model_name", "candidate", "adapter", "name")
_ACCURACY_KEYS = ("accuracy", "matched_accuracy", "pass_rate")
_PASSED_KEYS = ("passed", "n_passed", "solved", "n_solved", "pass_count")
_TOTAL_KEYS = ("total", "n", "count", "n_tasks", "matched_total")
_TOK_S_KEYS = ("tok_per_s", "tok_s", "decode_tok_per_s", "throughput_tok_s",
               "tokens_per_second", "tps", "tok/s")
_WALL_KEYS = ("wall_clock_s", "wall_clock_sec", "wall_clock_seconds",
              "wall_clock", "wall_s", "wall_seconds", "solve_seconds",
              "elapsed_s")
_TOKENS_PER_SOLVED_KEYS = ("tokens_per_solved_task", "tokens_per_solved",
                           "tok_per_solved")
_VRAM_GIB_KEYS = ("vram_gib", "vram_gb", "peak_vram_gib", "gpu_vram_gib")
_VRAM_MIB_KEYS = ("vram_mib", "peak_vram_mib", "gpu_vram_mib")
_SECTIONS = ("models", "candidates", "entries", "holdout", "rows", "results")
_MERGE_KEYS = ("tasks", "accuracy", "passed", "total", "tok_per_s",
               "wall_clock_s", "tokens_per_solved", "total_tokens", "vram_gib")


def _first_value(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _number(value: Any) -> float | None:
    """Finite float from a JSON number (or numeric string); None otherwise."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        try:
            num = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return num if math.isfinite(num) else None


def _metric_value(entry: Mapping[str, Any], keys: Sequence[str]) -> Any:
    """Look a key up in the entry's nested ``metrics`` first, then at top level."""
    metrics = entry.get("metrics")
    if isinstance(metrics, Mapping):
        value = _first_value(metrics, keys)
        if value is not None:
            return value
    return _first_value(entry, keys)


def _outcome_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "yes", "pass", "passed", "solved", "ok"):
            return True
        if low in ("false", "no", "fail", "failed", "unsolved"):
            return False
    return None


def _row_outcome(row: Any) -> tuple[str, bool] | None:
    if not isinstance(row, Mapping):
        return None
    task_id = _first_value(row, _TASK_ID_KEYS)
    if task_id is None or isinstance(task_id, (Mapping, list)):
        return None
    solved = _outcome_bool(_first_value(row, _SOLVED_KEYS))
    if solved is None:
        return None
    return str(task_id), solved


def _is_task_row(row: Mapping[str, Any]) -> bool:
    return any(k in row for k in ("task_id", "eval_id")) and any(
        k in row for k in _SOLVED_KEYS)


def _tasks_for(entry: Mapping[str, Any]) -> dict[str, bool]:
    """Per-task outcomes from ``tasks`` (mapping/list) or ``results``/``rows``."""
    out: dict[str, bool] = {}
    raw = entry.get("tasks")
    if isinstance(raw, Mapping):
        for task_id, value in raw.items():
            if isinstance(value, Mapping):
                solved = _outcome_bool(_first_value(value, _SOLVED_KEYS))
            else:
                solved = _outcome_bool(value)
            if solved is not None:
                out[str(task_id)] = solved
    elif isinstance(raw, list):
        for row in raw:
            item = _row_outcome(row)
            if item is not None:
                out[item[0]] = item[1]
    if not out:
        rows = _first_value(entry, ("results", "rows", "outcomes"))
        if isinstance(rows, list):
            for row in rows:
                item = _row_outcome(row)
                if item is not None:
                    out[item[0]] = item[1]
    return out


def _group_long_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Group ``{model, task_id, solved}`` rows into one entry per model."""
    grouped: dict[str, dict[str, bool]] = {}
    for row in rows:
        model = _first_value(row, _LONG_MODEL_KEYS)
        if not isinstance(model, str) or not model.strip():
            raise ValueError("long-format task row has no model name")
        item = _row_outcome(row)
        if item is None:
            continue
        grouped.setdefault(model.strip(), {})[item[0]] = item[1]
    return [{"name": name, "tasks": tasks} for name, tasks in grouped.items()]


def _entries_of(data: Any) -> list[Any]:
    """Pull the model/candidate entries out of one receipt payload."""
    if isinstance(data, list):
        rows = [row for row in data if isinstance(row, Mapping)]
        if rows and all(_is_task_row(row) for row in rows):
            return _group_long_rows(rows)
        return list(data)
    if not isinstance(data, Mapping):
        raise ValueError("receipt must be a JSON object or array")

    entries: list[Any] = []
    incumbent = data.get("incumbent_metrics")
    if isinstance(incumbent, Mapping):
        name = data.get("incumbent")
        if not isinstance(name, str) or not name.strip():
            name = "(incumbent)"
        entries.append({"name": name.strip(), "metrics": dict(incumbent)})

    for key in _SECTIONS:
        section = data.get(key)
        if section is None:
            continue
        if isinstance(section, Mapping):
            for name, value in section.items():
                if isinstance(value, Mapping):
                    item = dict(value)
                    item.setdefault("name", str(name))
                    entries.append(item)
                else:
                    entries.append({"name": str(name), "metrics": value})
            continue
        if isinstance(section, list):
            rows = [row for row in section if isinstance(row, Mapping)]
            if rows and all(_is_task_row(row) for row in rows):
                entries.extend(_group_long_rows(rows))
            else:
                entries.extend(section)
            continue
        raise ValueError(f"receipt section {key!r} must be an object or array")

    if not entries:
        raise ValueError("no model or candidate entries found in receipt")
    return entries


def _normalize_model(entry: Any, source: str) -> dict[str, Any]:
    """One model row with every report column normalized to a float or None."""
    if not isinstance(entry, Mapping):
        raise ValueError(f"model entry in {source} must be an object")
    name = _first_value(entry, _MODEL_KEYS)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"model entry in {source} has no name")
    name = name.strip()

    tasks = _tasks_for(entry)
    passed = _number(_metric_value(entry, _PASSED_KEYS))
    total = _number(_metric_value(entry, _TOTAL_KEYS))
    if tasks:
        passed = float(sum(1 for solved in tasks.values() if solved))
        total = float(len(tasks))

    accuracy = _number(_metric_value(entry, _ACCURACY_KEYS))
    if accuracy is not None and accuracy > 1.0:
        accuracy = accuracy / 100.0
    if accuracy is None and passed is not None and total:
        accuracy = passed / total

    tok_per_s = _number(_metric_value(entry, _TOK_S_KEYS))
    wall_clock_s = _number(_metric_value(entry, _WALL_KEYS))

    tokens_per_solved = _number(_metric_value(entry, _TOKENS_PER_SOLVED_KEYS))
    total_tokens: float | None = None
    tts = _metric_value(entry, ("total_tokens_to_solve", "token_accounting"))
    if isinstance(tts, Mapping):
        total_tokens = _number(_first_value(tts, ("total_tokens", "value")))
        solved_n = _number(_first_value(tts, ("solved",)))
        explicit = _number(_first_value(tts, _TOKENS_PER_SOLVED_KEYS))
        if tokens_per_solved is None:
            tokens_per_solved = explicit
        if tokens_per_solved is None and total_tokens is not None and solved_n:
            tokens_per_solved = round(total_tokens / solved_n, 1)
    elif tts is not None:
        total_tokens = _number(tts)
    if total_tokens is None:
        total_tokens = _number(_metric_value(entry, ("total_tokens",)))
    if tokens_per_solved is None and total_tokens is not None and passed:
        tokens_per_solved = round(total_tokens / passed, 1)

    vram_gib = _number(_metric_value(entry, _VRAM_GIB_KEYS))
    if vram_gib is None:
        vram_mib = _number(_metric_value(entry, _VRAM_MIB_KEYS))
        if vram_mib is not None:
            vram_gib = vram_mib / 1024.0
    if vram_gib is None:
        raw_vram = _metric_value(entry, ("vram", "peak_vram"))
        if isinstance(raw_vram, Mapping):
            vram_gib = _number(_first_value(raw_vram, ("gib", "gb")))
            if vram_gib is None:
                mib = _number(_first_value(raw_vram, ("mib", "mb")))
                if mib is not None:
                    vram_gib = mib / 1024.0
        else:
            vram_gib = _number(raw_vram)

    return {
        "name": name,
        "sources": [source],
        "tasks": tasks,
        "passed": passed,
        "total": total,
        "accuracy": accuracy,
        "tok_per_s": tok_per_s,
        "wall_clock_s": wall_clock_s,
        "tokens_per_solved": tokens_per_solved,
        "total_tokens": total_tokens,
        "vram_gib": vram_gib,
        "matched_passed": None,
        "matched_n": None,
        "matched_accuracy": None,
    }


def _merge_model(existing: dict[str, Any], incoming: dict[str, Any]) -> None:
    for key in _MERGE_KEYS:
        if not existing.get(key) and incoming.get(key) is not None:
            existing[key] = incoming[key]
    for source in incoming.get("sources", []):
        if source not in existing["sources"]:
            existing["sources"].append(source)


def collect_models(payloads: Sequence[Any], *, sources: Sequence[str] | None = None
                   ) -> list[dict[str, Any]]:
    """Normalize every model entry across receipts; duplicate names are merged."""
    models: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    for index, payload in enumerate(payloads):
        source = sources[index] if sources is not None else f"receipt-{index + 1}"
        for entry in _entries_of(payload):
            row = _normalize_model(entry, source)
            if row["name"] in by_name:
                _merge_model(by_name[row["name"]], row)
                continue
            by_name[row["name"]] = row
            models.append(row)
    return models


def _matched_ids(models: Sequence[Mapping[str, Any]]) -> list[str] | None:
    task_models = [m for m in models if m["tasks"]]
    if not task_models:
        return None
    common = set(task_models[0]["tasks"])
    for model in task_models[1:]:
        common &= set(model["tasks"])
    return sorted(common)


def build_report(
    payloads: Sequence[Any],
    *,
    sources: Sequence[str] | None = None,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Build the JSON receipt: normalized models, matched accuracy, pairwise McNemar."""
    models = collect_models(payloads, sources=sources)
    common_ids = _matched_ids(models)
    n_matched = None if common_ids is None else len(common_ids)

    for model in models:
        if common_ids is not None and model["tasks"]:
            solved = sum(1 for task_id in common_ids if model["tasks"].get(task_id))
            model["matched_passed"] = solved
            model["matched_n"] = len(common_ids)
            model["matched_accuracy"] = solved / len(common_ids) if common_ids else None

    pairwise: list[dict[str, Any]] = []
    for i, first in enumerate(models):
        for second in models[i + 1:]:
            if not first["tasks"] or not second["tasks"]:
                continue
            paired = sorted(set(first["tasks"]) & set(second["tasks"]))
            a_only = sum(1 for task_id in paired
                         if first["tasks"][task_id] and not second["tasks"][task_id])
            b_only = sum(1 for task_id in paired
                         if second["tasks"][task_id] and not first["tasks"][task_id])
            p_value = wc.mcnemar_exact_two_sided(a_only, b_only)
            pairwise.append({
                "a": first["name"],
                "b": second["name"],
                "n_paired": len(paired),
                "a_only": a_only,
                "b_only": b_only,
                "p_value": p_value,
                "significant": p_value <= alpha,
            })

    return {
        "schema": SCHEMA,
        "alpha": alpha,
        "matched": {"n": n_matched, "task_ids": common_ids},
        "models": models,
        "pairwise": pairwise,
    }


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def _fmt(value: Any, digits: int = 1) -> str:
    number = _number(value)
    if number is None:
        return "n/a"
    return f"{number:,.{digits}f}"


def _pct(value: Any) -> str:
    number = _number(value)
    if number is None:
        return "n/a"
    return f"{100.0 * number:.1f}%"


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(_cell(cell) for cell in row) + " |")
    lines.append("")
    return lines


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render the six publication tables. ASCII punctuation only; no license text."""
    models = report["models"]
    matched = report["matched"]
    pairwise = report["pairwise"]

    lines = ["# Shootout report", ""]
    if matched["n"] is None:
        lines.append("No shared per-task outcomes across models; accuracy is each "
                     "model's reported accuracy and pairwise McNemar is skipped.")
    else:
        lines.append(f"Matched task set: {matched['n']} task ids answered by every "
                     "model with per-task outcomes.")
    lines.append("")

    acc_rows = []
    for model in models:
        if model["matched_accuracy"] is not None:
            acc_rows.append([model["name"], str(model["matched_passed"]),
                             str(model["matched_n"]), _pct(model["matched_accuracy"])])
        else:
            passed = "n/a" if model["passed"] is None else str(int(model["passed"]))
            total = "n/a" if not model["total"] else str(int(model["total"]))
            acc_rows.append([model["name"], passed, total, _pct(model["accuracy"])])
    lines += ["## Matched accuracy", ""]
    lines += _table(["Model", "Solved", "Tasks", "Accuracy"], acc_rows)

    lines += ["## Pairwise McNemar p-values", ""]
    if pairwise:
        lines.append(f"Two-sided exact McNemar, alpha = {report['alpha']}.")
        lines.append("")
        pair_rows = [[p["a"], p["b"], str(p["n_paired"]), str(p["a_only"]),
                      str(p["b_only"]), f"{p['p_value']:.4g}"] for p in pairwise]
        lines += _table(["Model A", "Model B", "Paired N", "A only", "B only", "p"],
                        pair_rows)
    else:
        lines += ["No pairwise test available (per-task outcomes missing from at "
                  "least two models).", ""]

    lines += ["## Throughput (tok/s)", ""]
    lines += _table(["Model", "tok/s"],
                    [[m["name"], _fmt(m["tok_per_s"])] for m in models])

    lines += ["## Wall-clock solve (s)", ""]
    lines += _table(["Model", "seconds"],
                    [[m["name"], _fmt(m["wall_clock_s"])] for m in models])

    lines += ["## Total tokens per solved task", ""]
    lines += _table(["Model", "tokens / solved"],
                    [[m["name"], _fmt(m["tokens_per_solved"])] for m in models])

    lines += ["## VRAM footprint (GiB)", ""]
    lines += _table(["Model", "GiB"],
                    [[m["name"], _fmt(m["vram_gib"], digits=2)] for m in models])

    return "\n".join(lines).rstrip("\n") + "\n"


# ---------------------------------------------------------------------------
# I/O + CLI
# ---------------------------------------------------------------------------

def load_receipt(path: str | Path) -> Any:
    """Load a JSON receipt or a JSONL task-row file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    rows = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p}:{line_number}: invalid JSON ({exc})") from exc
    if not rows:
        raise ValueError(f"{p}: empty receipt")
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Render a unified TIES micro-sweep / holdout / shootout report "
                    "from JSON receipts")
    ap.add_argument("receipts", nargs="+", type=Path,
                    help="receipt JSON or JSONL files")
    ap.add_argument("--out-md", type=Path, help="write the Markdown report here")
    ap.add_argument("--out-json", type=Path, help="write the JSON report here")
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA,
                    help="significance alpha for the pairwise McNemar column")
    args = ap.parse_args(argv)

    payloads: list[Any] = []
    sources: list[str] = []
    for path in args.receipts:
        try:
            payloads.append(load_receipt(path))
        except (OSError, ValueError) as exc:
            print(f"render_shootout_report: cannot read {path}: {exc}", file=sys.stderr)
            return 2
        sources.append(str(path))

    try:
        report = build_report(payloads, sources=sources, alpha=args.alpha)
    except ValueError as exc:
        print(f"render_shootout_report: {exc}", file=sys.stderr)
        return 2

    markdown = render_markdown(report)
    if args.out_md:
        args.out_md.write_text(markdown, encoding="utf-8")
    if args.out_json:
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not args.out_md and not args.out_json:
        sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
