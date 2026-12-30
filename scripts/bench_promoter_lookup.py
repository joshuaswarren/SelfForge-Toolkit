#!/usr/bin/env python3
"""Matched ABBA of repeated promoter lookups: linear scan vs FactIndex.

Pass --baseline /path/to/ngram_rollback_promoter.py (e.g. the PR base's file).
Both modules fold the same seeded journal; every one of the shared queries
must return identical rankings on all three paths.
"""
from __future__ import annotations

import argparse
import importlib.util
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import ngram_rollback_promoter as nrp


def load_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("nrp_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def journal(rng, subjects, words):
    vocab = [f"w{i}" for i in range(words)]
    ops = []
    for i in range(subjects):
        text = " ".join(rng.choice(vocab) for _ in range(rng.randint(8, 48)))
        ops.append({"op": "teach", "subject": f"subject-{i}", "text": text,
                    "effective_date": "2026-01-01"})
        if i % 6 == 0:
            ops.append({"op": "correct", "subject": f"subject-{i}",
                        "text": " ".join(rng.choice(vocab) for _ in range(24)),
                        "effective_date": "2026-01-02"})
        if i % 4 == 0:
            ops.append({"op": "use", "subject": f"subject-{i}"})
    return ops, vocab


def queries(rng, vocab, res, count):
    live = " ".join(v.text for v in res.live_facts.values()).split()
    qs = [" ".join(rng.choice(vocab) for _ in range(rng.randint(4, 10)))
          for _ in range(count - count // 5)]
    qs += [" ".join(rng.choice(live) for _ in range(rng.randint(4, 10)))
           for _ in range(count // 5)]
    return qs


def measure(fn, res, qs, rounds):
    times = []
    for _ in range(rounds):
        start = time.perf_counter()
        out = [fn(res, q, top=3) for q in qs]
        times.append(time.perf_counter() - start)
    return times, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True, help="PR base's ngram_rollback_promoter.py")
    ap.add_argument("--subjects", type=int, default=600)
    ap.add_argument("--queries", type=int, default=400)
    ap.add_argument("--rounds", type=int, default=5, choices=range(1, 21))
    args = ap.parse_args(argv)

    base = load_baseline(args.baseline)
    rng = random.Random(212)
    ops, vocab = journal(rng, args.subjects, 2000)
    result = nrp.Promoter(min_stable=2, min_uses=2, top_k=4).run(ops)
    qs = queries(rng, vocab, result, args.queries)

    def indexed(res, q, top):
        return res.lookup(q, top=top)

    idx = nrp.FactIndex(result)
    # Both candidate paths must equal the baseline on every query.
    for q in qs:
        want = base.lookup(result, q, top=3)
        assert nrp.lookup(result, q, top=3) == want, f"linear path diverged on {q!r}"
        assert idx.lookup(q, top=3) == want, f"FactIndex diverged on {q!r}"

    elapsed = ([], [], [])
    for _ in range(args.rounds):
        for arm in (0, 1, 2, 2, 1, 0):
            start = time.perf_counter()
            if arm == 0:
                out = [base.lookup(result, q, top=3) for q in qs]
            elif arm == 1:
                out = [nrp.lookup(result, q, top=3) for q in qs]
            else:
                out = [idx.lookup(q, top=3) for q in qs]
            if arm == 0:
                expected = out
            elif out != expected:
                raise SystemExit(f"arm {arm}: rankings diverged")
            elapsed[arm].append(time.perf_counter() - start)
    medians = [statistics.median(t) for t in elapsed]
    print(f"{len(result.live_facts)} live facts x {len(qs)} queries; "
          f"{args.rounds} ABBA blocks; every ranking identical.\n")
    print("| Path | Median s | vs baseline |")
    print("| --- | ---: | ---: |")
    print(f"| baseline linear | {medians[0]:.3f} | 1.00x |")
    print(f"| candidate linear | {medians[1]:.3f} | {medians[0] / medians[1]:.2f}x |")
    print(f"| FactIndex (index amortized) | {medians[2]:.3f} | {medians[0] / medians[2]:.2f}x |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
