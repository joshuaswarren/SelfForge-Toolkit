"""Markdown + JSON rendering of a ``LabResult`` (deterministic, ASCII)."""
from __future__ import annotations

import json
from collections.abc import Sequence

from .arms import arm_specs
from .runner import LabResult

ARM_LABEL = {a.value: s.label for a, s in arm_specs().items()}


def to_json(result: LabResult) -> str:
    return json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(result: LabResult) -> str:
    key = result.metrics.get("score_key", "dev")
    budgets = [int(b) for b in result.config["budgets"]]
    arms = list(result.config["arms"])
    by = {(r.arm, r.budget): r for r in result.results}
    lines: list[str] = []
    lines.append("# Sample-Efficiency Breakthrough Lab - fixed-budget ablation")
    lines.append("")
    lines.append(f"Pool: {result.pool_size} verified traces. Budgets: {', '.join(map(str, budgets))} traces. "
                 f"Score: `{key}` (higher is better). Schema: `{result.schema}`.")
    if result.note:
        lines.append(f"**{result.note}**")
    lines.append("")
    lines.append("## Score by budget (traces consumed = budget, optimizer steps identical across arms)")
    lines.append("")
    header = "| arm | " + " | ".join(str(b) for b in budgets) + " | traces to target | AUC(log budget) | steps |"
    lines.append(header)
    lines.append("|" + "---|" * (len(budgets) + 4))
    metrics = result.metrics.get("arms", {})
    for arm in arms:
        cells = []
        for b in budgets:
            r = by.get((arm, b))
            cells.append(f"{r.holdout[key]:.4f}" if r else "n/a")
        m = metrics.get(arm, {})
        target = result.config.get("target")
        ttt = m.get("traces_to_target")
        tcell = ("-" if target is None else (str(ttt) if ttt is not None else "not reached"))
        steps = {str(b): (by[(arm, b)].steps if (arm, b) in by else None) for b in budgets}
        lines.append(f"| {ARM_LABEL.get(arm, arm)} | " + " | ".join(cells) + f" | {tcell} | "
                     f"{m.get('auc_log_budget', float('nan')):.4f} | {steps} |")
    lines.append("")
    lines.append("## Arm diagnostics")
    lines.append("")
    specs = arm_specs()
    for arm in arms:
        spec = specs[next(a for a in specs if a.value == arm)]
        lines.append(f"**{spec.label}** - {spec.mechanism}. Differs from the baseline in: "
                     f"{', '.join(spec.changes)}.")
        for b in budgets:
            r = by.get((arm, b))
            if r is None:
                continue
            bits = [f"budget {b}: train NLL {r.nll_train:.4f}, {r.tokens} tokens, {r.wall_s}s"]
            if r.nights:
                cons = sum(1 for n in r.nights if n.get("consolidated"))
                rb = sum(1 for n in r.nights if n.get("rolled_back"))
                ns = sum(1 for n in r.nights if not n.get("surprised"))
                bits.append(f"{len(r.nights)} nights: {cons} consolidated, {rb} rolled back by the holdout guard, "
                            f"{ns} not surprised")
            if r.loops_mean is not None and spec.arm.value == "looped_cluster":
                bits.append(f"mean loops {r.loops_mean:.2f}, histogram {r.loops_hist}")
            if r.clusters:
                bits.append(f"{r.clusters['k']} orthogonal clusters (max |cos| {r.clusters['max_abs_cosine']:.2e}), "
                            f"sizes {r.clusters['sizes']}, quota {r.clusters['quota']}")
            lines.append("- " + "; ".join(bits))
        lines.append("")
    lines.append("## Mechanisms under test")
    lines.append("")
    lines.append("| arm | mechanism | changes vs baseline |")
    lines.append("|---|---|---|")
    for arm in arms:
        spec = specs[next(a for a in specs if a.value == arm)]
        lines.append(f"| {spec.label} | {spec.mechanism} | {', '.join(spec.changes)} |")
    lines.append("")
    return "\n".join(lines)


def budget_table(result: LabResult) -> Sequence[tuple[str, int, int, int]]:
    """(arm, budget, traces used, steps) for every cell - the control check."""
    return [(r.arm, r.budget, len(r.traces_used), r.steps) for r in result.results]
