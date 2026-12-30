#!/usr/bin/env python3
"""RSI-3 real-baseline grader — grade kernel proposals vs COMPILED engine baselines.

Sits upstream of ``rsi3_promote_wins.py``: a proposal only counts as a win when
its speedup is measured against the production engine's compiled baseline —
the omarchy-mlx benchmark probes (``overlay/benchmarks/omarchy``) or the
TensorFold contract harness (``contract.gates`` kernel suites) — never against
eager PyTorch. A "4.74x vs eager PyTorch" that merely ties the compiled CUDA
kernel is a false win; this grader either refuses that evidence or REBASES it
onto the compiled baseline so the real margin shows (~1.01x).

Baseline contract:

* ``speedup_vs_prod`` / ``abba_speedup_vs_ref_impl`` / ``speedup_vs_ref_impl``
  / ``speedup_vs_contract`` — already compiled-baseline evidence, gradeable.
* ``speedup_vs_eager`` / ``speedup_vs_pytorch`` / ``speedup_vs_naive`` /
  ``speedup_vs_python`` — eager-only evidence. Gradeable ONLY when a compiled
  baseline's own eager-relative factor is known (registry or row), in which
  case ``speedup_vs_compiled = cand_vs_eager / compiled_vs_eager``.
* A ``baseline_source`` that is Python/torch code (not a compiled shader or
  contract artifact) means the "baseline" itself is eager — ungradeable.
  One exception: the row names ``torch.compile(...)`` in ``ref_impl`` and
  timed that run apart from the eager run of the same code.

Grades: ``win`` (>= min_speedup with parity), ``tie`` (inside tie_band),
``regression`` (below), ``ungradeable`` (no compiled evidence), ``reject``
(synthetic wrapper or parity fail). Stdlib only; the probe runner is
injectable so tests need no GPU.

``python3 rsi3_real_baseline_grader.py --selftest`` runs a smoke check.
"""
from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rsi3_promote_wins as _promote  # noqa: E402 — same scripts/ dir, stdlib-only

SCHEMA_GRADE = "selfforge-rsi3-baseline-grade/1"
MIN_SPEEDUP = 1.02  # matches rsi3_promote_wins' promotion floor
TIE_BAND = 0.02  # |speedup - 1| <= band: the proposal merely ties compiled

# Evidence keys that already name a compiled production/reference baseline.
_COMPILED_SPEEDUP_KEYS = (
    "abba_speedup_vs_ref_impl",
    "speedup_vs_prod",
    "speedup_vs_ref_impl",
    "speedup_vs_contract",
    "speedup_vs_compiled_baseline",
)
# Evidence keys whose baseline is eager PyTorch/naive — never promotable alone.
_EAGER_SPEEDUP_KEYS = (
    "speedup_vs_eager",
    "speedup_vs_pytorch",
    "speedup_vs_naive",
    "speedup_vs_python",
    "speedup_vs_eager_pytorch",
)
_EAGER_BASELINE_HINTS = re.compile(
    r"eager|pytorch|\btorch\b|python|naive|reference_impl_py|eager_mode", re.I
)
# A baseline source that is Python (def/torch) is an eager baseline, even when
# the row labels it "ref_impl" — labels lie, sources don't.
_PY_SOURCE = re.compile(r"^\s*(def\s+\w+|import\s+torch|class\s+\w+\(.*nn\.Module)", re.M)


@dataclass(frozen=True)
class CompiledBaseline:
    """A compiled engine baseline a proposal must beat.

    ``harness``: which contract runner produced it —
    ``omarchy-bench-probe`` (overlay/benchmarks/omarchy JSON refs),
    ``tensorfold-contract`` (contract.gates kernel suite),
    ``trace`` (row-carried prod/ref timings).
    ``speedup_vs_eager``: the baseline's own compiled-vs-eager factor when
    measured; enables rebasing eager-only candidate evidence.
    """

    name: str
    repo: str
    artifact: str  # shader/fixture path inside repo
    harness: str
    speedup_vs_eager: float | None = None


# Compiled baselines keyed by (kernel_family, backend). Built over the
# PRODUCTION_TARGETS registry: every omarchy-mlx vulkan target runs the
# omarchy bench probe; TensorFold CUDA targets run contract.gates suites.
def default_baseline_registry() -> dict[tuple[str, str], CompiledBaseline]:
    out: dict[tuple[str, str], CompiledBaseline] = {}
    for (fam, backend), tgt in _promote.PRODUCTION_TARGETS.items():
        harness = "tensorfold-contract" if "TensorFold" in tgt["target_repo"] else "omarchy-bench-probe"
        out[(fam, backend)] = CompiledBaseline(
            name=f"{tgt['target_repo']}::{tgt['target_shader']}",
            repo=tgt["target_repo"],
            artifact=tgt["target_shader"],
            harness=harness,
        )
    return out


def _finite(v) -> bool:
    # a JSON integer too large for a float raises OverflowError, not ValueError
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def _first_number(row: dict[str, Any], keys: tuple[str, ...]) -> tuple[str | None, float | None]:
    # NaN and Infinity are not measurements (the rd_trajectory._number rule):
    # a receipt carrying the bare Infinity/NaN JSON literal — which json.loads
    # accepts — must grade as evidence-free, never as a win through
    # _bucket(inf, min_speedup) or a silently-nan rebase.
    for k in keys:
        v = row.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and _finite(v):
            return k, float(v)
    timing = row.get("timing")
    if isinstance(timing, dict):
        for k in keys:
            v = timing.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and _finite(v):
                return f"timing.{k}", float(v)
    return None, None


def baseline_kind(row: dict[str, Any]) -> str:
    """Which baseline the row's headline speedup was measured against:
    ``compiled`` | ``eager`` | ``unknown``."""
    if _first_number(row, _COMPILED_SPEEDUP_KEYS)[0]:
        return "compiled"
    if _first_number(row, _EAGER_SPEEDUP_KEYS)[0]:
        return "eager"
    declared = str(row.get("baseline") or row.get("baseline_kind") or "")
    if declared:
        return "eager" if _EAGER_BASELINE_HINTS.search(declared) else "compiled"
    return "unknown"


def python_baseline_was_compiled(row: dict[str, Any]) -> bool:
    """True when the harness ran the Python baseline through ``torch.compile``.

    The label alone is not enough. The row must also have both timings, and the
    compiled run must beat the eager one by more than the tie band, or nothing
    shows that the compiler did anything."""
    timing = row.get("timing")
    if not str(row.get("ref_impl") or "").startswith("torch.compile(") or not isinstance(timing, dict):
        return False
    eager, compiled = timing.get("do_bench_eager_ms"), timing.get("do_bench_ref_impl_ms")
    if not all(type(v) in (int, float) and 0 < v < float("inf") for v in (eager, compiled)):
        return False
    # Two runs of the same eager code differ by noise: a fallback to eager is "faster" half the time.
    return eager / compiled > 1 + TIE_BAND


def baseline_source_is_eager(row: dict[str, Any]) -> bool:
    """True when the row's baseline source is Python — an eager baseline
    regardless of how the row labels it, unless the timings show that
    ``torch.compile`` ran it."""
    src = str(row.get("baseline_source") or row.get("baseline_code") or "")
    return bool(_PY_SOURCE.search(src)) and not python_baseline_was_compiled(row)


def rebase_speedup(cand_speedup_vs_eager: float, compiled_speedup_vs_eager: float) -> float:
    """Rebase a candidate's eager-relative speedup onto the compiled baseline.

    Both factors share the eager denominator: cand_ms/eager_ms and
    compiled_ms/eager_ms, so compiled/cand = cand_vs_eager / compiled_vs_eager.
    The 4.74x false win: 4.74 vs eager / 4.70 compiled vs eager ≈ 1.009 — a tie.
    """
    if not (_finite(cand_speedup_vs_eager) and _finite(compiled_speedup_vs_eager)):
        raise ValueError("rebase refuses a non-finite speedup or factor")
    if compiled_speedup_vs_eager <= 0:
        raise ValueError("compiled_speedup_vs_eager must be > 0")
    return cand_speedup_vs_eager / compiled_speedup_vs_eager


def _compiled_factor_for(
    row: dict[str, Any], baseline: CompiledBaseline | None
) -> float | None:
    """The compiled baseline's eager-relative factor from row or registry."""
    for k in ("baseline_speedup_vs_eager", "ref_speedup_vs_eager", "compiled_speedup_vs_eager"):
        v = row.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and _finite(v) and v > 0:
            return float(v)
    timing = row.get("timing")
    if isinstance(timing, dict):
        for k in ("baseline_speedup_vs_eager", "ref_speedup_vs_eager"):
            v = timing.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and _finite(v) and v > 0:
                return float(v)
    # Raw median pair: baseline_ms vs eager_ms in the same run.
    timing_or_row = timing if isinstance(timing, dict) else row
    base_ms = timing_or_row.get("baseline_median_ms") or timing_or_row.get("compiled_median_ms")
    eager_ms = timing_or_row.get("eager_median_ms") or timing_or_row.get("eager_ms")
    if (isinstance(base_ms, (int, float)) and isinstance(eager_ms, (int, float))
            and not isinstance(base_ms, bool) and not isinstance(eager_ms, bool)
            and _finite(base_ms) and _finite(eager_ms)
            and base_ms > 0 and eager_ms > 0):
        return float(eager_ms) / float(base_ms)
    factor = baseline.speedup_vs_eager if baseline else None
    # a non-finite or nonpositive factor has no row to come from and rebase_speedup
    # refuses it with a raise — absent is the answer, so the row grades ungradeable
    if isinstance(factor, (int, float)) and _finite(factor) and factor > 0:
        return factor
    return None


def grade_proposal(
    row: dict[str, Any],
    *,
    registry: dict[tuple[str, str], CompiledBaseline] | None = None,
    min_speedup: float = MIN_SPEEDUP,
    tie_band: float = TIE_BAND,
    contract_runner: Callable[[dict, CompiledBaseline], dict] | None = None,
) -> dict[str, Any]:
    """Grade one RSI-3 proposal row against the compiled-baseline contract."""
    src = _promote.extract_candidate_source(row)
    kind = _promote.classify_kernel_kind(row, src)
    fam = _promote.normalize_family(row)
    backend = _promote.detect_backend(row, src)
    reasons: list[str] = []

    def out(grade: str, speedup: float | None, baseline_kind_str: str, evidence: str | None) -> dict:
        return {
            "schema": SCHEMA_GRADE,
            "trace_id": row.get("trace_id"),
            "kernel_family": fam,
            "backend": backend,
            "kernel_kind": kind,
            "grade": grade,
            "speedup_vs_compiled_baseline": speedup,
            "baseline_kind": baseline_kind_str,
            "evidence_key": evidence,
            "parity_pass": parity_ok,
            "reasons": reasons,
        }

    parity_ok, _ = _promote.extract_parity(row)
    if kind == "synthetic_eager_pytorch":
        reasons.append("synthetic OptBench eager-PyTorch wrapper, not a GPU kernel")
        return out("reject", None, "none", None)
    if not parity_ok:
        reasons.append("parity failed or absent — no speedup counts")
        return out("reject", None, "none", None)

    baseline = (registry or default_baseline_registry()).get((fam, backend))

    # A live contract probe beats any row-carried claim.
    if contract_runner is not None and baseline is not None:
        vres = contract_runner(row, baseline)
        if not vres.get("ok"):
            reasons.append(vres.get("reason") or "contract probe failed")
            return out("reject", None, baseline.name, "contract_probe")
        try:
            sp = float(vres["speedup_vs_compiled_baseline"])
        except (KeyError, TypeError, ValueError, OverflowError):
            sp = None
        if sp is None or not math.isfinite(sp):
            # an ok probe that reports no finite speedup is evidence-free:
            # Infinity would bucket a win and NaN a regression otherwise
            reasons.append("contract probe returned no finite speedup")
            return out("ungradeable", None, baseline.name, "contract_probe")
        return out(_bucket(sp, min_speedup, tie_band), sp, baseline.name, "contract_probe")

    bkind = baseline_kind(row)
    key, speedup = _first_number(row, _COMPILED_SPEEDUP_KEYS)
    if key is not None:
        if baseline_source_is_eager(row):
            reasons.append("claimed ref baseline's source is Python — that IS eager")
            return out("ungradeable", None, "eager", key)
        return out(_bucket(speedup, min_speedup, tie_band), speedup, bkind, key)

    ekey, esp = _first_number(row, _EAGER_SPEEDUP_KEYS)
    if ekey is None:
        reasons.append("no speedup evidence at all")
        return out("ungradeable", None, bkind, None)

    factor = _compiled_factor_for(row, baseline)
    if factor is None:
        reasons.append(
            f"{ekey}={esp:.4f}x is eager-relative only and no compiled-baseline "
            "eager factor exists to rebase it — could merely tie compiled"
        )
        return out("ungradeable", None, "eager", ekey)
    rebased = rebase_speedup(esp, factor)
    reasons.append(f"rebased eager-relative {esp:.4f}x by compiled factor {factor:.4f}x")
    return out(_bucket(rebased, min_speedup, tie_band), rebased, bkind + "+rebased", ekey)


def _bucket(speedup: float, min_speedup: float, tie_band: float) -> str:
    if not _finite(speedup):
        # a non-finite number is not a measurement: it grades evidence-free,
        # never "win" (inf >= min_speedup) and never a misleading "regression"
        # (the contract_probe path does not check finiteness on the way in).
        return "ungradeable"
    if speedup >= min_speedup:
        return "win"
    return "tie" if abs(speedup - 1.0) <= tie_band else "regression"


def grade_rows(
    rows: list[dict[str, Any]],
    *,
    registry: dict[tuple[str, str], CompiledBaseline] | None = None,
    min_speedup: float = MIN_SPEEDUP,
    tie_band: float = TIE_BAND,
    contract_runner: Callable[[dict, CompiledBaseline], dict] | None = None,
) -> list[dict[str, Any]]:
    return [
        grade_proposal(
            row,
            registry=registry,
            min_speedup=min_speedup,
            tie_band=tie_band,
            contract_runner=contract_runner,
        )
        for row in rows
    ]


def _selftest() -> int:
    assert rebase_speedup(4.74, 4.70) == 4.74 / 4.70
    row = {"trace_id": "t1", "op": "gemv", "backend": "vulkan",
           "source": "#version 450\nvoid main(){}", "parity_pass": True,
           "speedup_vs_eager": 4.74, "baseline_speedup_vs_eager": 4.70}
    g = grade_proposal(row)
    assert g["grade"] == "tie" and g["speedup_vs_compiled_baseline"] < 1.02, g
    row2 = dict(row, speedup_vs_prod=1.35)
    row2.pop("speedup_vs_eager")
    assert grade_proposal(row2)["grade"] == "win"
    row3 = dict(row)
    row3.pop("baseline_speedup_vs_eager")
    assert grade_proposal(row3)["grade"] == "ungradeable"
    print("selftest ok")
    return 0


if __name__ == "__main__":
    sys.exit(_selftest())
