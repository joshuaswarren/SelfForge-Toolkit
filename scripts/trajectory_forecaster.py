#!/usr/bin/env python3
"""Loss-trajectory forecaster: scaling collapse with a burn-in offset.

Clean-room NumPy implementation of equations in Bu et al., "Universal scaling
law" (arXiv:2611.35517v2); no code from the authors was used.

  progress   t(x) = T_off + x (T - T_off)                              (2.1)
  collapse   (L(t(x)) - L_off) / (L(T) - L_off) ~= Phi(x)              (2.2)
  forecast   L(t(x)) = (1 - Phi) L_off + Phi (L* + a C^b)              (3.1)

C is the run's compute (6 * batch * params * steps in the paper). Runs are
only comparable under one LR schedule shape, one 1/sqrt(T) LR/WD timescale
(timescale_scale) and one loop topology (loop_topology.py).

One departure from the paper: the offset objective (2.3) goes to zero as
L_off -> -inf, because every normalized curve flattens to 1. Here it is divided
by the spread of the shared curve, and both offsets are searched on bounded
grids.

  trajectory_forecaster.py collapse --run a/trainer_state.json=1e15 --run ...
  trajectory_forecaster.py forecast --run ... --compute 8e15 --max-steps 2000 --out ref.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

X = np.linspace(0.05, 1.0, 96)  # progress grid; x < 0.05 is too noisy to score
# Relative deviation above which collapse "breaks". Our choice: the paper
# reports 0.3-1.3% average deviation where collapse holds.
DEFAULT_TOL = 0.02


@dataclass
class Run:
    name: str
    steps: np.ndarray
    loss: np.ndarray
    compute: float
    weight_norm: tuple[np.ndarray, np.ndarray] | None = None  # (steps, norms)
    topology: dict | None = None


def _curves(runs, t_off):
    return np.array([np.interp(t_off + X * (r.steps[-1] - t_off), r.steps, r.loss) for r in runs])


def _normalize(curves, l_off):
    return (curves - l_off) / (curves[:, -1:] - l_off)


def fit_offsets(runs):
    """(T_off, L_off) that best collapse the runs onto one curve."""
    if len(runs) < 2:
        raise ValueError("collapse needs at least 2 runs")
    if any(r.topology != runs[0].topology for r in runs):
        raise ValueError("runs differ in loop topology; collapse is not comparable")
    for r in runs:
        if not np.interp(X[0] * r.steps[-1], r.steps, r.loss) > r.loss[-1] >= 0:
            raise ValueError(f"{r.name}: loss must be non-negative and end below where it starts")
    l_max = 0.95 * min(r.loss[-1] for r in runs)
    best = None
    for t_off in np.linspace(0.0, 0.25 * min(r.steps[-1] for r in runs), 26):
        curves = _curves(runs, t_off)
        if (curves[:, 0] <= curves[:, -1]).any():
            continue
        for l_off in np.linspace(0.0, l_max, 39):
            f = _normalize(curves, l_off)
            phi = f.mean(0)
            score = ((f - phi) ** 2).mean() / ((phi - 1.0) ** 2).mean()
            if best is None or score < best[0]:
                best = (score, float(t_off), float(l_off))
    return best[1], best[2]


def collapse_report(runs, tol: float = DEFAULT_TOL) -> dict:
    """Where collapse holds or breaks: each run is predicted from the OTHER
    runs' shared curve and its own end-point."""
    t_off, l_off = fit_offsets(runs)
    curves = _curves(runs, t_off)
    f = _normalize(curves, l_off)
    rows = []
    for i, r in enumerate(runs):
        phi = np.delete(f, i, axis=0).mean(0)
        dev = np.abs(curves[i] - (l_off + phi * (curves[i, -1] - l_off))) / curves[i]
        bad = np.flatnonzero(dev > tol)
        spans = np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1) if bad.size else []
        rows.append({"run": r.name, "mean_dev": float(dev.mean()), "max_dev": float(dev.max()),
                     "holds": bool(dev.mean() <= tol),
                     "breaks_at_x": [[round(float(X[s[0]]), 3), round(float(X[s[-1]]), 3)] for s in spans]})
    return {"t_offset": t_off, "loss_offset": l_off, "tolerance": tol,
            "holds": all(row["holds"] for row in rows), "runs": rows}


def fit(runs) -> dict:
    """Offsets, shared curve and end-point power law (paper appendix C)."""
    compute = np.array([r.compute for r in runs], float)
    if len(np.unique(compute)) < 3:
        raise ValueError("the power law needs runs at 3 or more distinct compute values")
    t_off, l_off = fit_offsets(runs)
    curves = _curves(runs, t_off)
    phi = _normalize(curves, l_off).mean(0)
    q = ((curves - (1.0 - phi) * l_off) * phi).mean(1) / (phi ** 2).mean()  # projected end-points
    c_ref = float(np.exp(np.log(compute).mean()))
    best = None
    for beta in np.linspace(-1.0, -0.005, 200):
        a = np.stack([np.ones_like(compute), (compute / c_ref) ** beta], axis=1)
        coef = np.linalg.lstsq(a, q, rcond=None)[0]
        err = float(((a @ coef - q) ** 2).sum())
        if best is None or err < best[0]:
            best = (err, float(beta), float(coef[0]), float(coef[1]))
    model = {"t_offset": t_off, "loss_offset": l_off, "phi": phi, "c_ref": c_ref,
             "beta": best[1], "l_star": best[2], "alpha": best[3], "topology": runs[0].topology}
    if all(r.weight_norm for r in runs):  # M(t)/M(first), averaged over the reference runs
        model["norm_ratio"] = np.mean(
            [np.interp(t_off + X * (r.steps[-1] - t_off), *r.weight_norm) / r.weight_norm[1][0]
             for r in runs], axis=0)
    return model


def reference(model: dict, compute: float, max_steps: int) -> dict:
    """Forecast for one target run; the file sft_overfit_guard checks against."""
    final = model["l_star"] + model["alpha"] * (compute / model["c_ref"]) ** model["beta"]
    if not final > model["loss_offset"]:
        raise ValueError(f"forecast final loss {final:.4f} is not above the loss offset; "
                         "the target is outside what these runs support")
    ref = {"schema": "selfforge-trajectory-ref/1", "max_steps": int(max_steps),
           "t_offset": model["t_offset"], "loss_offset": model["loss_offset"],
           "final_loss": float(final), "x": X.tolist(), "phi": model["phi"].tolist(),
           "topology": model["topology"]}
    if "norm_ratio" in model:
        ref["norm_ratio"] = model["norm_ratio"].tolist()
    return ref


def load_run(path: Path, compute: float) -> Run:
    """A trainer_state.json, or JSONL rows with `step` and `loss`."""
    text = Path(path).read_text()
    try:
        doc = json.loads(text)
    except ValueError:
        doc = {"log_history": [json.loads(line) for line in text.splitlines() if line.strip()]}
    rows = doc["log_history"]
    pts = [(e["step"], e["loss"]) for e in rows if "step" in e and "loss" in e]
    if len(pts) < 5:
        raise ValueError(f"{path}: fewer than 5 (step, loss) logs")
    steps, loss = (np.array(v, float) for v in zip(*pts))
    if (np.diff(steps) <= 0).any() or not np.isfinite(loss).all():
        raise ValueError(f"{path}: steps must increase and losses be finite")
    if steps[0] > 0.1 * steps[-1]:
        raise ValueError(f"{path}: log starts at step {int(steps[0])}, after 10% of the run")
    if doc.get("max_steps") and steps[-1] < doc["max_steps"] - (steps[-1] - steps[-2]):
        raise ValueError(f"{path}: run stopped at step {int(steps[-1])} of {doc['max_steps']}; "
                         "fit on completed runs only")
    norms = [(e["step"], e["weight_norm"]) for e in rows if "weight_norm" in e]
    weight_norm = tuple(np.array(v, float) for v in zip(*norms)) if len(norms) > 1 else None
    return Run(str(path), steps, loss, float(compute), weight_norm, doc.get("topology"))


def planned_steps(rows: int, epochs: float, accum: int = 8, batch: int = 1) -> int:
    """Optimizer steps a transformers Trainer will take."""
    batches = math.ceil(rows / batch)
    return math.ceil(epochs * max(math.ceil(batches / accum), 1))


def timescale_scale(lr: float, weight_decay: float, warmup: int,
                    ref_steps: int, steps: int) -> tuple[float, float, int]:
    """Carry LR/WD tuned on a `ref_steps` dry run to a `steps` run.

    Both scale by 1/sqrt(T) (paper Theorem 1), which keeps lr * wd * T fixed.
    Warmup scales with T so the schedule keeps its shape.
    """
    if ref_steps < 1 or steps < 1:
        raise ValueError("step counts must be >= 1")
    if warmup >= ref_steps:
        raise ValueError(f"the {ref_steps}-step dry run never finished its {warmup}-step "
                         "warmup, so it did not tune this schedule")
    scale = math.sqrt(ref_steps / steps)
    warm = min(steps - 1, round(warmup * steps / ref_steps))
    return lr * scale, weight_decay * scale, max(warm, 0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["collapse", "forecast"])
    ap.add_argument("--run", action="append", required=True, metavar="LOG=COMPUTE")
    ap.add_argument("--tolerance", type=float, default=DEFAULT_TOL)
    ap.add_argument("--compute", type=float, help="forecast: target run compute")
    ap.add_argument("--max-steps", type=int, help="forecast: target run optimizer steps")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "forecast" and not (a.compute and a.max_steps):
        ap.error("forecast needs --compute and --max-steps")
    try:
        runs = [load_run(Path(p), float(c)) for p, c in (spec.rsplit("=", 1) for spec in a.run)]
        out = (collapse_report(runs, a.tolerance) if a.cmd == "collapse"
               else reference(fit(runs), a.compute, a.max_steps))
    except (OSError, ValueError, KeyError) as exc:
        print(f"trajectory_forecaster: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(out, indent=2)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)
    return 0 if a.cmd == "forecast" or out["holds"] else 1


if __name__ == "__main__":
    sys.exit(main())
