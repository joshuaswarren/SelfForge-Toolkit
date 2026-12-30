#!/usr/bin/env python3
"""Post-RL release gate with automatic MoE soup on regression (Joshua #15497).

After a raw GRPO RL run, the pipeline evaluates the RL checkpoint against
the Stage-1 SFT checkpoint on the release metrics (OptBench-v4 GPU wins
and Python BPB). When raw RL dips *below* Stage-1 SFT on either metric,
this gate deterministically builds the 0.80/0.20 soup — 80% SFT + 20% RL —
and fully evaluates it on the *exact same live GPU session* before the
caller tears the VM down. No 70-minute teardown/re-spin gap: the soup
evaluation reuses the session, the loaded model runtime, and the same
eval harness that just scored SFT and RL.

Design:

* ``RegressionDecision``: pure decision logic. RL regresses when it is
  strictly worse than SFT on any metric in ``REGRESSION_METRICS``
  (OptBench-v4 ``optbench_v4`` higher-is-better, Python BPB
  ``python_bpb`` lower-is-better). Ties are not regressions — RL matching
  SFT ships raw. Missing metrics fail closed (``ValueError``), never
  silently treated as "no regression".
* ``auto_soup_on_regression``: evaluates SFT and RL, soups when needed,
  evaluates the soup, and returns a ``ReleaseGateResult`` carrying the
  chosen candidate (``rl`` or ``soup``) plus every evaluation. The soup
  ratio is fixed at ``DEFAULT_W_SFT = 0.80`` (80% SFT + 20% RL) — the
  same constant the dual-branch WSD soup in ``moe_soup.py`` uses — and
  the soup state dict is built with ``moe_soup.soup_state_dicts`` so the
  same-keys/shapes/dtypes/finiteness checks apply.
* ``run_release_gate``: thin orchestration over directory checkpoints.
  It loads the two checkpoints, hands state dicts + an eval callable to
  ``auto_soup_on_regression``, saves the soup under ``soup_out`` when a
  soup is chosen, and writes a JSON receipt. Evaluation always happens
  before ``save``/receipt, in one session, so the caller can terminate
  the VM immediately after this function returns.

``eval_fn`` contract: ``eval_fn(state_dict) -> Mapping[str, float]``
returning the release metrics, e.g.
``{"optbench_v4": 42.0, "python_bpb": 1.234}``. The caller owns model
loading; this module never touches a GPU, a VM, or the network, which
is what makes the trigger unit-testable with fake state dicts.
"""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

# ``soup_state_dicts`` lives in scripts/moe_soup.py; importing by bare
# name matches how tests/ import it (scripts/ on sys.path). Fall back to
# a relative import when run as a package module.
try:
    from moe_soup import DEFAULT_W_HQ as _SOUP_W, soup_state_dicts
except ImportError:  # pragma: no cover - package import path
    from scripts.moe_soup import DEFAULT_W_HQ as _SOUP_W, soup_state_dicts  # type: ignore[no-redef]

# Fixed, deterministic soup ratio for the release gate: 80% SFT + 20% RL.
DEFAULT_W_SFT = float(_SOUP_W)

# Release metrics the gate compares. ``optbench_v4`` counts GPU wins
# (higher is better); ``python_bpb`` is bits-per-byte on the Python
# held-out split (lower is better). The directions are the whole gate:
# flipping one silently turns regressions into passes.
METRIC_DIRECTIONS: dict[str, str] = {
    "optbench_v4": "higher",
    "python_bpb": "lower",
}
REGRESSION_METRICS = tuple(METRIC_DIRECTIONS)

# OptBench-v4 with thinking disabled (WB #315). RL that only wins while it
# reasons out loud has regressed without it. BPB never uses CoT, so it has no
# counterpart here.
NO_COT_METRIC = "optbench_v4_no_cot"
METRIC_DIRECTIONS[NO_COT_METRIC] = "higher"

# Dual credit-assignment tracking (WB #276): pass@1 + pass@8 + advantage
# entropy ride alongside the regression metrics in every evaluation.
DUAL_TRACKING_METRICS = ("pass_at_1", "pass_at_8", "adv_entropy")

StateDict = Mapping[str, torch.Tensor]
MetricsFn = Callable[[Mapping[str, torch.Tensor]], Mapping[str, float]]


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k: 1 - C(n-c, k)/C(n, k) in product form.

    ``n`` rollouts, ``c`` correct. ``k > n`` degrades to pass@n — a group
    smaller than k cannot draw k samples.
    """
    if n <= 0 or not (0 <= c <= n):
        raise ValueError(f"need 0 <= c <= n, got c={c}, n={n}")
    k = min(k, n)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def advantage_entropy(solve_rates) -> float:
    """Mean binary entropy (nats) of per-task solve rates.

    Groups whose rollouts all-solve or all-fail contribute zero — the
    zero-advantage share of the batch the credit-assignment fix targets.
    """
    rates = [float(r) for r in solve_rates]
    if not rates:
        raise ValueError("solve_rates must be non-empty")
    for r in rates:
        if not math.isfinite(r) or not (0.0 <= r <= 1.0):
            raise ValueError(f"solve rates must lie in [0, 1], got {r}")

    def _h(p: float) -> float:
        if p <= 0.0 or p >= 1.0:
            return 0.0
        return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))

    return sum(_h(r) for r in rates) / len(rates)


def dual_tracking(rollout_outcomes) -> dict[str, float]:
    """pass@1 + pass@8 + advantage entropy for one eval's rollout outcomes.

    ``rollout_outcomes`` maps task -> iterable of per-rollout bools (or
    {task: (n, c)} counts). A two-int tuple is a count pair; bools are always
    outcomes, so ``(True, False)`` is one solve in two rollouts. Returns the
    three DUAL_TRACKING_METRICS.
    """
    pairs: list[tuple[int, int]] = []
    for item in rollout_outcomes.values() if isinstance(rollout_outcomes, Mapping) else rollout_outcomes:
        if (isinstance(item, tuple) and len(item) == 2
                and all(isinstance(x, int) and not isinstance(x, bool) for x in item)):
            n, c = item
        else:
            flags = [bool(x) for x in item]
            n, c = len(flags), sum(flags)
        if n <= 0 or not (0 <= c <= n):
            raise ValueError(f"invalid outcome pair n={n}, c={c}")
        pairs.append((n, c))
    if not pairs:
        raise ValueError("rollout_outcomes must be non-empty")
    return {
        "pass_at_1": sum(pass_at_k(n, c, 1) for n, c in pairs) / len(pairs),
        "pass_at_8": sum(pass_at_k(n, c, 8) for n, c in pairs) / len(pairs),
        "adv_entropy": advantage_entropy([c / n for n, c in pairs]),
    }


@dataclass(frozen=True)
class RegressionDecision:
    """Whether raw RL regressed below Stage-1 SFT and, if so, where."""

    regressed: bool
    # (metric, sft_value, rl_value) for every metric RL was worse on.
    failing_metrics: tuple[tuple[str, float, float], ...]
    # All metrics compared, in REGRESSION_METRICS order.
    compared: tuple[tuple[str, float, float, str], ...]


@dataclass(frozen=True)
class ReleaseGateResult:
    """Verdict of one release-gate run.

    ``chosen`` is ``"rl"`` when raw RL met or beat Stage-1 SFT on every
    regression metric, or ``"soup"`` when RL regressed and the 0.80/0.20
    soup was evaluated instead. ``soup_state_dict`` is present only on
    the soup path. ``evaluations`` holds the exact metric maps returned
    by ``eval_fn`` for ``sft``, ``rl``, and (when built) ``soup``.
    """

    chosen: str
    regressed: bool
    decision: RegressionDecision
    evaluations: dict[str, dict[str, float]]
    soup_state_dict: dict[str, torch.Tensor] | None = None
    # pass@1/pass@8/adv_entropy per evaluated stage (sft/rl/soup), when the
    # eval_fn reports them — informational, never part of the gate decision.
    tracking: dict[str, dict[str, float]] | None = None


def _require_finite(metrics: Mapping[str, float], label: str,
                    names: tuple[str, ...]) -> dict[str, float]:
    out: dict[str, float] = {}
    for name in names:
        if name not in metrics:
            raise ValueError(f"{label} metrics missing required metric {name!r}")
        value = metrics[name]
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{label} metric {name!r} is not a finite number: {value!r}")
        out[name] = float(value)
    return out


def decide_regression(sft_metrics: Mapping[str, float],
                      rl_metrics: Mapping[str, float], *,
                      require_no_cot: bool = False) -> RegressionDecision:
    """Pure regression decision: RL worse than SFT on any metric?

    A tie is not a regression. Non-finite or missing values fail closed
    with ``ValueError`` rather than reading as a pass. ``NO_COT_METRIC`` is
    compared when either side reports it, and must be there on both when
    ``require_no_cot`` is set.
    """
    names = REGRESSION_METRICS
    if require_no_cot or NO_COT_METRIC in sft_metrics or NO_COT_METRIC in rl_metrics:
        names += (NO_COT_METRIC,)
    sft = _require_finite(sft_metrics, "sft", names)
    rl = _require_finite(rl_metrics, "rl", names)
    compared: list[tuple[str, float, float, str]] = []
    failing: list[tuple[str, float, float]] = []
    for name in names:
        direction = METRIC_DIRECTIONS[name]
        worse = rl[name] < sft[name] if direction == "higher" else rl[name] > sft[name]
        compared.append((name, sft[name], rl[name], direction))
        if worse:
            failing.append((name, sft[name], rl[name]))
    return RegressionDecision(regressed=bool(failing),
                              failing_metrics=tuple(failing),
                              compared=tuple(compared))


def _tracking_from(evaluations: dict[str, dict[str, float]]) -> dict[str, dict[str, float]] | None:
    """Pull the DUAL_TRACKING_METRICS out of each stage's metrics, if present."""
    out = {
        stage: {k: float(m[k]) for k in DUAL_TRACKING_METRICS if k in m}
        for stage, m in evaluations.items()
    }
    out = {s: t for s, t in out.items() if t}
    return out or None


def auto_soup_on_regression(sft_sd: StateDict, rl_sd: StateDict,
                            eval_fn: MetricsFn,
                            w_sft: float = DEFAULT_W_SFT, *,
                            require_no_cot: bool = False) -> ReleaseGateResult:
    """Evaluate SFT then RL; soup 0.80 SFT + 0.20 RL on any regression.

    Evaluation order is SFT, RL, then (only on regression) the soup —
    all in the caller's live session, before any save or teardown. The
    soup is built with :func:`moe_soup.soup_state_dicts`, so key, shape,
    dtype, and finiteness mismatches between the two checkpoints raise
    instead of producing a half-merged model.
    """
    sft_metrics = dict(eval_fn(sft_sd))
    rl_metrics = dict(eval_fn(rl_sd))
    decision = decide_regression(sft_metrics, rl_metrics, require_no_cot=require_no_cot)
    evaluations = {"sft": sft_metrics, "rl": rl_metrics}
    if not decision.regressed:
        return ReleaseGateResult(chosen="rl", regressed=False,
                                 decision=decision, evaluations=evaluations,
                                 tracking=_tracking_from(evaluations))
    soup = soup_state_dicts(sft_sd, rl_sd, w_hq=w_sft)
    evaluations["soup"] = dict(eval_fn(soup))
    return ReleaseGateResult(chosen="soup", regressed=True, decision=decision,
                             evaluations=evaluations, soup_state_dict=soup,
                             tracking=_tracking_from(evaluations))


def _load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f"{path}: expected a non-empty state dict")
    return obj  # type: ignore[return-value]


def _save_state_dict(state: Mapping[str, torch.Tensor], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state), path)


def run_release_gate(sft_path: str | Path, rl_path: str | Path,
                     eval_fn: MetricsFn,
                     soup_out: str | Path | None = None,
                     receipt_out: str | Path | None = None,
                     w_sft: float = DEFAULT_W_SFT, *,
                     require_no_cot: bool = False) -> ReleaseGateResult:
    """File-based release gate: load, decide, soup-and-evaluate, persist.

    Loads both checkpoints, runs :func:`auto_soup_on_regression` in the
    caller's live session, saves the soup state dict to ``soup_out``
    when chosen (default: ``<rl_path>_soup.pt`` next to the RL file), and
    writes a JSON receipt to ``receipt_out`` when given. Returns the
    same result object; callers terminate the VM only after this returns.
    """
    sft_sd = _load_state_dict(Path(sft_path))
    rl_sd = _load_state_dict(Path(rl_path))
    result = auto_soup_on_regression(sft_sd, rl_sd, eval_fn, w_sft=w_sft,
                                     require_no_cot=require_no_cot)
    if result.chosen == "soup":
        dest = Path(soup_out) if soup_out is not None else Path(str(rl_path) + "_soup.pt")
        _save_state_dict(result.soup_state_dict or {}, dest)
        result = ReleaseGateResult(
            chosen=result.chosen, regressed=result.regressed,
            decision=result.decision, evaluations=result.evaluations,
            soup_state_dict=result.soup_state_dict, tracking=result.tracking)
    if receipt_out is not None:
        receipt = {
            "schema": "release-gate/1",
            "chosen": result.chosen,
            "regressed": result.regressed,
            "w_sft": float(w_sft),
            "evaluations": result.evaluations,
            "tracking": result.tracking,
            "failing_metrics": [list(f) for f in result.decision.failing_metrics],
            "compared": [list(c) for c in result.decision.compared],
        }
        Path(receipt_out).parent.mkdir(parents=True, exist_ok=True)
        Path(receipt_out).write_text(json.dumps(receipt, indent=2) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI smoke: decide from explicit SFT/RL metric values, no GPU work.

    The live pipeline calls :func:`run_release_gate` with a real
    ``eval_fn``; this CLI exists so the trigger can be exercised
    end-to-end (and in CI) from recorded metric pairs. It only reports
    the decision — it never loads checkpoints or evaluates weights.
    """
    ap = argparse.ArgumentParser(description="RL release gate: soup on regression")
    ap.add_argument("--optbench-v4-sft", type=float, required=True)
    ap.add_argument("--optbench-v4-rl", type=float, required=True)
    ap.add_argument("--python-bpb-sft", type=float, required=True)
    ap.add_argument("--python-bpb-rl", type=float, required=True)
    ap.add_argument("--optbench-v4-no-cot-sft", type=float)
    ap.add_argument("--optbench-v4-no-cot-rl", type=float)
    ap.add_argument("--require-no-cot", action="store_true",
                    help="refuse to decide without the thinking-disabled scores")
    ap.add_argument("--w-sft", type=float, default=DEFAULT_W_SFT)
    a = ap.parse_args(argv)

    sft = {"optbench_v4": a.optbench_v4_sft, "python_bpb": a.python_bpb_sft}
    rl = {"optbench_v4": a.optbench_v4_rl, "python_bpb": a.python_bpb_rl}
    for metrics, value in ((sft, a.optbench_v4_no_cot_sft), (rl, a.optbench_v4_no_cot_rl)):
        if value is not None:
            metrics[NO_COT_METRIC] = value
    decision = decide_regression(sft, rl, require_no_cot=a.require_no_cot)
    print(json.dumps({
        "regressed": decision.regressed,
        "failing_metrics": [list(f) for f in decision.failing_metrics],
        "compared": [list(c) for c in decision.compared],
        "would_soup": decision.regressed,
        "w_sft": a.w_sft,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
