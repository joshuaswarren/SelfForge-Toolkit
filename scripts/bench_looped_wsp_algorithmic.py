#!/usr/bin/env python3
"""Benchmark compiled LoopedWSP against a supervised local MLP on CPU grids.

For one-thread timings, set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
MKL_NUM_THREADS=1 before invocation. No checkpoints or accelerators needed.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

if __package__:
    from . import looped_wsp as wsp
    from .looped_wsp_workloads import TASKS, GridTask, applicability
else:
    import looped_wsp as wsp
    from looped_wsp_workloads import TASKS, GridTask, applicability

DEFAULT_WORKLOADS = (*TASKS, "dense_lm", "moe_lm")
COMPILED, TRAINED = "looped_wsp", "supervised_mlp"
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
METHOD = (
    "Both FP64 blocks read the same fixed stencil and repeat one tied update; the compiler gets the rule, "
    "while the MLP gets teacher-forced one-step grid transitions and feeds its own predictions back at eval. "
    "Compilation is useful when the exact rule is available; supervised fitting is the comparison when "
    "only labeled transitions are available. Neither result benchmarks LLM decoding. "
    "Width matches stored parameter budgets, not FLOPs. Weight bytes include stored positional Q/K tensors "
    "but exclude activations and optimizer state. Warm single-board timings include lookup planning and "
    "readout, but not board generation or the oracle. Each board runs WSP, MLP, MLP, WSP (ABBA). "
    "The paired ratio is the median over boards of total MLP time divided by total WSP time; "
    "exact-match counts each board once per method. Depth-cap rows reuse weights and stop at the ID "
    "horizon while keeping the OOD target."
)


@dataclass(frozen=True)
class Config:
    seed: int = 18156
    train_boards: int = 96
    eval_boards: int = 24
    id_size: int = 9
    ood_size: int = 19
    id_steps: int = 4
    ood_steps: int = 12
    updates: int = 600
    batch_size: int = 256
    learning_rate: float = .01

    def __post_init__(self):
        if self.seed < 0 or min(self.train_boards, self.eval_boards, self.id_size, self.id_steps,
                                self.updates, self.batch_size) < 1:
            raise ValueError("use a nonnegative seed and positive board counts, sizes, steps and training budget")
        if self.ood_size <= self.id_size or self.ood_steps <= self.id_steps:
            raise ValueError("OOD size and steps must both exceed their ID values")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be positive and finite")


def _plan(shape: tuple[int, int], task: GridTask) -> np.ndarray:
    rows, cols = shape
    r, c = np.indices(shape).reshape(2, -1)
    dr, dc = np.array(task.offsets).T[:, None, :]
    rr, cc = r[:, None] + dr, c[:, None] + dc
    valid = (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)
    return np.where(valid, rr * cols + cc, rows * cols)


def _features(state: np.ndarray, plan: np.ndarray) -> np.ndarray:
    flat = state.reshape(-1, state.shape[-1])
    return np.column_stack((flat, np.pad(flat[:, -1], (0, 1))[plan])).astype(np.float64)


@dataclass
class MLP:
    """Shared residual affine–ReLU–affine block with a binary state readout."""

    params: tuple[np.ndarray, ...]
    target_column: int

    def forward(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w1, b1, w2, b2 = self.params
        hidden = np.maximum(features @ w1 + b1, 0)
        logits = features[:, self.target_column] + hidden @ w2 + b2[0]
        return hidden, logits

    def run(self, board: np.ndarray, steps: int, task: GridTask) -> np.ndarray:
        state = board.copy()
        plan = _plan(state.shape[:2], task)
        for _ in range(steps):
            _, logits = self.forward(_features(state, plan))
            state[..., -1] = logits.reshape(state.shape[:2]) >= 0
        return state[..., -1]


def _training_data(task: GridTask, cfg: Config, rng: np.random.Generator):
    features, labels = [], []
    plan = _plan((cfg.id_size, cfg.id_size), task)
    for _ in range(cfg.train_boards):
        state = task.sample(rng, cfg.id_size)
        trace = task.trace(state, cfg.id_steps)
        # The oracle's initial state may be a view; do not mutate its input.
        next(trace)
        state = state.copy()
        for target in trace:
            features.append(_features(state, plan))
            labels.append(target.ravel())
            state[..., -1] = target
    return np.concatenate(features), np.concatenate(labels)


def _fit(features: np.ndarray, labels: np.ndarray, width: int, target_column: int,
         cfg: Config, rng: np.random.Generator) -> MLP:
    fan_in = features.shape[1]
    model = MLP((rng.normal(0, np.sqrt(2 / fan_in), (fan_in, width)), np.zeros(width),
                 rng.normal(0, 1 / np.sqrt(width), width), np.zeros(1)), target_column)
    first = [np.zeros_like(p) for p in model.params]
    second = [np.zeros_like(p) for p in model.params]
    for step in range(1, cfg.updates + 1):
        ids = rng.integers(len(labels), size=cfg.batch_size)
        x = features[ids]
        hidden, logits = model.forward(x)
        # Binary cross-entropy derivative, with stable sigmoid evaluation.
        delta = (np.exp(-np.logaddexp(0., -logits)) - labels[ids]) / len(ids)
        back = (delta[:, None] * model.params[2]) * (hidden > 0)
        grads = x.T @ back, back.sum(axis=0), hidden.T @ delta, np.array([delta.sum()])
        for p, m, v, g in zip(model.params, first, second, grads):
            m *= .9
            m += .1 * g
            v *= .999
            v += .001 * g * g
            p -= cfg.learning_rate * (m / (1 - .9 ** step)) / (np.sqrt(v / (1 - .999 ** step)) + 1e-8)
    return model


def _budget(arrays: tuple[np.ndarray, ...]) -> dict:
    return {"parameters": sum(a.size for a in arrays), "weight_bytes": sum(a.nbytes for a in arrays)}


def _timed_predict(fn, board, loops: int):
    start = perf_counter()
    result = fn(board, loops)
    return result, (perf_counter() - start) * 1000


def _evaluate(predict, boards, targets, loops: int) -> dict:
    names = (COMPILED, TRAINED)
    times = {name: [] for name in names}
    exact = dict.fromkeys(names, 0)
    ratios = []
    for name in names:
        predict[name](boards[0], loops)
    for board, target in zip(boards, targets, strict=True):
        a1, b1, b2, a2 = [_timed_predict(predict[name], board, loops) for name in (*names, *names[::-1])]
        ratios.append((b1[1] + b2[1]) / (a1[1] + a2[1]))
        for name, (output, first_ms), (repeat, second_ms) in ((COMPILED, a1, a2), (TRAINED, b1, b2)):
            np.testing.assert_array_equal(output, repeat, err_msg=f"{name} changed within an ABBA block")
            times[name].extend((first_ms, second_ms))
            exact[name] += int(np.array_equal(output, target))
    results = {name: {"exact": exact[name], "accuracy": exact[name] / len(boards),
                      "median_ms": float(np.median(times[name])), "p95_ms": float(np.percentile(times[name], 95))}
               for name in names}
    return {"results": results, "abba_mlp_over_wsp": float(np.median(ratios))}


def _compare(task: GridTask, cfg: Config, rng: np.random.SeedSequence) -> dict:
    train_rng, fit_rng, eval_rng = map(np.random.default_rng, rng.spawn(3))
    start = perf_counter()
    block = task.compile()
    compile_ms = (perf_counter() - start) * 1000
    tensors = (block.w1, block.b1, block.w2, *(a for h in block.heads for a in (h.query, h.key)))
    compiled = _budget(tensors)
    start = perf_counter()
    x, y = _training_data(task, cfg, train_rng)
    data_ms = (perf_counter() - start) * 1000
    # Each hidden unit costs fan_in input weights, one hidden bias and one output weight.
    width = max(1, round((compiled["parameters"] - 1) / (x.shape[1] + 2)))
    start = perf_counter()
    mlp = _fit(x, y, width, len(task.fields) - 1, cfg, fit_rng)
    fit_ms = (perf_counter() - start) * 1000
    models = {
        COMPILED: {**compiled, "hidden_width": block.b1.size, "compile_ms": compile_ms},
        TRAINED: {**_budget(mlp.params), "hidden_width": width, "training_data_ms": data_ms,
                  "fit_ms": fit_ms, "training_cells": len(y)},
    }
    predict = {COMPILED: lambda board, steps: wsp.run(block, board, steps, backend="sparse")[..., -1],
               TRAINED: lambda board, steps: mlp.run(board, steps, task)}
    # Use paired boards across horizons, and fresh boards at each size.
    boards = {size: [task.sample(eval_rng, size) for _ in range(cfg.eval_boards)]
              for size in (cfg.id_size, cfg.ood_size)}
    splits = []
    for name, size, steps in (("id", cfg.id_size, cfg.id_steps), ("step_ood", cfg.id_size, cfg.ood_steps),
                              ("size_ood", cfg.ood_size, cfg.id_steps), ("joint_ood", cfg.ood_size, cfg.ood_steps)):
        targets = [deque(task.trace(board, steps), maxlen=1)[0] for board in boards[size]]
        variants = [("full", steps)]
        if steps > cfg.id_steps:
            variants.append(("depth_cap", cfg.id_steps))
        for mode, loops in variants:
            splits.append({"split": name, "mode": mode, "grid_size": size, "target_steps": steps,
                           "executed_steps": loops, "samples": len(targets),
                           **_evaluate(predict, boards[size], targets, loops)})
    return {"models": models, "splits": splits}


def _hardware() -> dict:
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Linux":
        try:
            cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                        if line.startswith("model name")), cpu)
        except OSError:
            pass
    return {"device": "cpu", "cpu": cpu, "platform": platform.platform(),
            "logical_cpus_available": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
            "python": platform.python_version(), "numpy": np.__version__,
            "thread_env": {name: os.environ.get(name) for name in THREAD_VARS}}


def benchmark(cfg: Config, workloads=DEFAULT_WORKLOADS) -> dict:
    seeds = dict(zip(TASKS, np.random.SeedSequence(cfg.seed).spawn(len(TASKS))))
    results = []
    for workload in dict.fromkeys(workloads):
        eligible, reason = applicability(workload)
        entry = {"workload": workload, "status": "measured" if eligible else "skipped", "reason": reason}
        if eligible:
            entry.update(_compare(TASKS[workload], cfg, seeds[workload]))
        results.append(entry)
    return {"schema_version": 2, "config": asdict(cfg), "hardware": _hardware(),
            "method": METHOD, "workloads": results}


def markdown(receipt: dict) -> str:
    hw = receipt["hardware"]
    settings = ", ".join(f"{k}={v}" for k, v in receipt["config"].items())
    threads = ", ".join(f"{k}={v if v is not None else 'unset'}" for k, v in hw["thread_env"].items())
    lines = ["# LoopedWSP algorithmic benchmark", "", f"Config: {settings}", "",
             f"CPU: {hw['cpu']} ({hw['logical_cpus_available']} logical CPUs available); {hw['platform']}; "
             f"Python {hw['python']}; NumPy {hw['numpy']}. Thread environment: {threads}.", "", receipt["method"]]
    for entry in receipt["workloads"]:
        lines.extend(("", f"## {entry['workload']}", ""))
        if entry["status"] == "skipped":
            lines.append(f"Skipped: {entry['reason']}")
            continue
        wsp_model, mlp_model = (entry["models"][name] for name in (COMPILED, TRAINED))
        lines.extend((entry["reason"], "", "| Block | FP64 parameters | Weight bytes | Setup (ms) |",
                      "| --- | ---: | ---: | --- |",
                      f"| LoopedWSP | {wsp_model['parameters']} | {wsp_model['weight_bytes']} | "
                      f"{wsp_model['compile_ms']:.3f} compile |",
                      f"| Supervised MLP | {mlp_model['parameters']} | {mlp_model['weight_bytes']} | "
                      f"{mlp_model['fit_ms']:.3f} fit + {mlp_model['training_data_ms']:.3f} data |", "",
                      "| Split | Grid | Loops / target | WSP exact | MLP exact | WSP ms p50 / p95 | MLP ms p50 / p95 | "
                      "ABBA MLP / WSP |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"))
        for row in entry["splits"]:
            a, b = (row["results"][name] for name in (COMPILED, TRAINED))
            suffix = " (depth cap)" if row["mode"] == "depth_cap" else ""
            size, n = row["grid_size"], row["samples"]
            lines.append(f"| {row['split']}{suffix} | {size}×{size} | {row['executed_steps']}/{row['target_steps']} | "
                         f"{a['exact']}/{n} | {b['exact']}/{n} | {a['median_ms']:.3f} / {a['p95_ms']:.3f} | "
                         f"{b['median_ms']:.3f} / {b['p95_ms']:.3f} | {row['abba_mlp_over_wsp']:.2f}× |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = asdict(Config())
    for name, default in defaults.items():
        parser.add_argument("--" + name.replace("_", "-"), default=default, type=type(default))
    parser.add_argument("--workload", action="append", help="repeatable; default: " + ", ".join(DEFAULT_WORKLOADS))
    parser.add_argument("--json", type=Path, help="write a JSON receipt")
    parser.add_argument("--markdown", type=Path, help="write Markdown instead of printing it")
    args = parser.parse_args(argv)
    try:
        cfg = Config(**{name: getattr(args, name) for name in defaults})
    except ValueError as exc:
        parser.error(str(exc))
    receipt = benchmark(cfg, args.workload or DEFAULT_WORKLOADS)
    if args.json:
        args.json.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report = markdown(receipt)
    if args.markdown:
        args.markdown.write_text(report, encoding="utf-8")
    else:
        print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
