#!/usr/bin/env python3
"""Matched ABBA of Gen-8.1 window packing and capped epoch expansion."""

import argparse
import importlib.util
import json
import platform
import statistics
import sys
import tracemalloc
from pathlib import Path
from time import perf_counter_ns

import gen81_train


def baseline_module(path):
    spec = importlib.util.spec_from_file_location("gen81_train_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def corpus(rows, grouped):
    # Each attempt block has at most four candidates, interleaved as if
    # async recordings landed out of order, with plain SFT rows mixed in.
    names = [f"group-{g}" for g in range((rows + 3) // 4)]
    return [{"row": i, "group": names[i % len(names)] if grouped and i % 5 else None,
             "node_id": f"attempt-{i}", "prompt_ids": [i % 4096] * 64,
             "completion_ids": [(i + 1) % 4096] * 16} for i in range(rows)]


def abba(a, b, rounds):
    calls = (a, b)
    samples = [[], []]
    for call in calls:
        call()
    for _ in range(rounds):
        for i in (0, 1, 1, 0):
            start = perf_counter_ns()
            calls[i]()
            samples[i].append((perf_counter_ns() - start) / 1e6)
    old, new = map(statistics.median, samples)
    return {"before_ms": old, "after_ms": new, "speedup": old / new,
            "before_samples_ms": samples[0], "after_samples_ms": samples[1]}


def peak(call):
    tracemalloc.start()
    try:
        output = call()
        return len(output), tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=float, default=256.375)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()
    if min(args.rows, args.steps, args.rounds) <= 0 or args.batch < 4 or not 0 < args.epochs:
        ap.error("positive rows, steps, rounds and epochs required; batch >= 4")

    base = baseline_module(args.baseline)
    result = {}
    for layout in ("plain", "interleaved"):
        rows = corpus(args.rows, grouped=layout == "interleaved")

        def old_plan():
            return base.plan_windows(rows, args.batch)

        def new_plan():
            return gen81_train.plan_windows(rows, args.batch)

        before, after = old_plan(), new_plan()
        assert before == after and all(a is b for wa, wb in zip(before, after) for a, b in zip(wa, wb)), (
            "optimizer windows differ from baseline"
        )
        result[layout] = {"windows": len(before), "exact_order_and_references": True,
                          **abba(old_plan, new_plan, args.rounds)}

    def old_expand():
        return base.expand_windows(before, args.epochs, args.steps)

    def new_expand():
        return gen81_train.expand_windows(before, args.epochs, args.steps)

    a, b = old_expand(), new_expand()
    assert len(a) == len(b) and all(x is y for x, y in zip(a, b)), "expanded schedule differs"
    _, old_peak = peak(old_expand)
    _, new_peak = peak(new_expand)
    result["capped_interleaved_epochs"] = {
        "epochs": args.epochs, "step_cap": args.steps, "steps": len(a), "exact_references": True,
        "before_peak_bytes": old_peak, "after_peak_bytes": new_peak,
        **abba(old_expand, new_expand, args.rounds),
    }
    print(json.dumps({
        "scope": "packing already-encoded training examples; no tokenization, GPU or training",
        "platform": platform.platform(), "python": platform.python_version(),
        "rows": args.rows, "batch": args.batch, "rounds": args.rounds, "order": "ABBA",
        "cases": result,
    }, indent=2))


if __name__ == "__main__":
    main()
