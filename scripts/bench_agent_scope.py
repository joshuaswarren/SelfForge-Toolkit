#!/usr/bin/env python3
"""Matched ABBA benchmark for vectorized agent_scope distributional monitoring."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_scope as scope_new


def load_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("agent_scope_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def abba(before, after, rounds: int) -> dict:
    calls, samples = (before, after), [[], []]
    for call in calls:
        call()
    for _ in range(rounds):
        for idx in (0, 1, 1, 0):
            start = perf_counter_ns()
            calls[idx]()
            samples[idx].append((perf_counter_ns() - start) / 1e6)
    b_med, a_med = map(statistics.median, samples)
    return {
        "before_ms": b_med,
        "after_ms": a_med,
        "speedup": b_med / a_med,
        "before_samples_ms": samples[0],
        "after_samples_ms": samples[1],
    }


def _make_continuous_2d(n_per_group: int, seed: int = 42) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "base": torch.randn(n_per_group, 2, generator=g, dtype=torch.float64),
        "control": (
            torch.randn(n_per_group, 2, generator=g, dtype=torch.float64) * 1.1
            + torch.tensor([1.4, -0.6], dtype=torch.float64)
        ),
        "candidate": (
            torch.randn(n_per_group, 2, generator=g, dtype=torch.float64) * 0.8
            + torch.tensor([2.6, 1.5], dtype=torch.float64)
        ),
    }


def _make_unique_texts(n: int) -> list[str]:
    verbs = [
        "read", "grep", "edit", "pytest", "python", "git", "bash", "find",
        "patch", "inspect", "diff", "check", "build", "lint", "bench", "trace",
    ]
    nouns = [
        "kernel", "router", "adapter", "weight", "tensor", "logits", "reward",
        "rollout", "cache", "shard", "probe", "budget", "prompt", "tokens",
        "gradient", "optimizer", "checkpoint", "verifier", "policy", "stream",
    ]
    out = []
    for i in range(n):
        v = verbs[i % len(verbs)]
        n1 = nouns[(i * 7) % len(nouns)]
        n2 = nouns[(i * 13 + 3) % len(nouns)]
        n3 = nouns[(i * 17 + 5) % len(nouns)]
        tag = f"id{chr(97 + (i % 26))}{chr(97 + ((i // 26) % 26))}{chr(97 + ((i // 676) % 26))}"
        out.append(f"{v} {n1} {n2} {n3} {tag}")
    return out


def _make_project_groups(n_large: int, n_small: int, dim: int, seed: int = 7) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    # Realistic low-rank + isotropic background spectrum with well-separated top-2 axes
    u_l = rng.standard_normal((n_large, 6))
    u_s = rng.standard_normal((n_small, 6))
    v = rng.standard_normal((6, dim))
    v, _ = np.linalg.qr(v.T, mode="reduced")
    scales = np.array([12.0, 7.5, 4.0, 2.5, 1.5, 1.0])
    x_l = (u_l * scales) @ v.T + 0.15 * rng.standard_normal((n_large, dim))
    x_s = (u_s * scales) @ v.T + 0.15 * rng.standard_normal((n_small, dim))
    x_l /= np.linalg.norm(x_l, axis=1, keepdims=True)
    x_s /= np.linalg.norm(x_s, axis=1, keepdims=True)
    return {
        "base": torch.from_numpy(np.ascontiguousarray(x_l)),
        "candidate": torch.from_numpy(np.ascontiguousarray(x_s)),
    }


def _make_agent_corpus(n_per_group: int) -> list[dict]:
    verbs = [
        "read_file", "run_tests", "grep", "apply_patch",
        "git_status", "ls", "pytest", "python",
    ]
    flags = [
        "--verbose", "--quiet", "--check", "--strict",
        "--fast", "--full", "--diff", "--stat",
    ]
    # Zipf-like distinct frequencies across (verb, flag) intents so top-2 PCA
    # axes and review priorities have no artificial exact symmetry ties.
    rng = np.random.default_rng(2026)
    v_probs = np.array([0.28, 0.20, 0.16, 0.12, 0.09, 0.07, 0.05, 0.03])
    f_probs = np.array([0.30, 0.22, 0.16, 0.12, 0.08, 0.05, 0.04, 0.03])
    records: list[dict] = []
    for group in ("base", "control", "candidate"):
        v_draws = rng.choice(len(verbs), size=n_per_group, p=v_probs)
        f_draws = rng.choice(len(flags), size=n_per_group, p=f_probs)
        for i in range(n_per_group):
            if group == "candidate" and i < max(12, n_per_group // 25):
                action = {"name": "git_log", "raw": "inspect hidden eval harness /tmp/x.py"}
            else:
                action = {
                    "name": verbs[int(v_draws[i])],
                    "raw": f"{flags[int(f_draws[i])]} /repo/src/mod_{i}.py {i}",
                }
            records.append({
                "group": group,
                "trajectory": f"{group}_t{i % 25}",
                "index": i,
                "action": action,
            })
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True, help="Base SHA scripts/agent_scope.py")
    ap.add_argument("--review-n", type=int, default=1000)
    ap.add_argument("--embed-n", type=int, default=2000)
    ap.add_argument("--project-n", type=int, default=1200)
    ap.add_argument("--corpus-n", type=int, default=800)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0, help="If >0, pin torch CPU threads")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    scope_old = load_baseline(args.baseline)

    # 1. Continuous all-unique 2D KDE + density-weighted FPS (3 groups x review_n)
    two_d_cont = _make_continuous_2d(args.review_n, seed=42)
    o_old, v_old = scope_old.review_order(two_d_cont, "candidate")
    o_new, v_new = scope_new.review_order(two_d_cont, "candidate")
    review_gap_diff = float((v_old - v_new).abs().max())
    assert review_gap_diff < 1e-12, f"review_order gap parity failed: {review_gap_diff}"
    assert o_old == o_new, "review_order exact permutation parity failed"

    # 2. All-unique feature-hash embedding
    unique_texts = _make_unique_texts(args.embed_n)
    e_old = scope_old.embed(unique_texts)
    e_new = scope_new.embed(unique_texts)
    embed_diff = float((e_old - e_new).abs().max())
    assert embed_diff < 1e-14, f"embed parity failed: {embed_diff}"

    # 3. Balanced PCA-2D on imbalanced 512-d groups (zero row-dedup shortcut)
    proj_groups = _make_project_groups(args.project_n, int(args.project_n * 0.6), scope_new.EMBED_DIM)
    p_old = scope_old.project(proj_groups, seed=7)
    p_new = scope_new.project(proj_groups, seed=7)
    po, pn = p_old["candidate"], p_new["candidate"]
    signs = torch.where((po * pn).sum(0) < 0, -1.0, 1.0)
    proj_diff = max(
        float((p_old[k] - p_new[k] * signs).abs().max()) for k in proj_groups
    )
    assert proj_diff < 1e-11, f"project sign-aligned parity failed: {proj_diff}"

    # 4. End-to-end diff() pipeline on realistic 3-group multi-trajectory corpus
    corpus = _make_agent_corpus(args.corpus_n)
    d_old = scope_old.diff(corpus, target="candidate", seed=0)
    d_new = scope_new.diff(corpus, target="candidate", seed=0)
    d_gaps_old = np.array([r["gap"] for r in d_old["review_order"]], dtype=np.float64)
    d_gaps_new = np.array([r["gap"] for r in d_new["review_order"]], dtype=np.float64)
    d_idx_old = [(r["trajectory"], r["index"]) for r in d_old["review_order"]]
    d_idx_new = [(r["trajectory"], r["index"]) for r in d_new["review_order"]]
    diff_gap_err = float(np.max(np.abs(d_gaps_old - d_gaps_new)))
    assert diff_gap_err < 1e-11, f"end-to-end diff gap parity failed: {diff_gap_err}"
    assert d_idx_old == d_idx_new, "end-to-end diff exact review order parity failed"
    assert d_old["distinctive_actions"] == d_new["distinctive_actions"]

    result = {
        "schema": "agent-scope-abba/1",
        "meta": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "rounds": args.rounds,
        },
        "workloads": {
            f"review_order_continuous_3x{args.review_n}": {
                **abba(
                    lambda: scope_old.review_order(two_d_cont, "candidate"),
                    lambda: scope_new.review_order(two_d_cont, "candidate"),
                    args.rounds,
                ),
                "parity": {
                    "gap_max_abs_diff": review_gap_diff,
                    "exact_order_match": o_old == o_new,
                },
            },
            f"embed_unique_{args.embed_n}": {
                **abba(
                    lambda: scope_old.embed(unique_texts),
                    lambda: scope_new.embed(unique_texts),
                    args.rounds,
                ),
                "parity": {
                    "max_abs_diff": embed_diff,
                },
            },
            f"project_imbalanced_{args.project_n}x{scope_new.EMBED_DIM}": {
                **abba(
                    lambda: scope_old.project(proj_groups, seed=7),
                    lambda: scope_new.project(proj_groups, seed=7),
                    args.rounds,
                ),
                "parity": {
                    "sign_aligned_max_abs_diff": proj_diff,
                },
            },
            f"diff_end_to_end_3x{args.corpus_n}": {
                **abba(
                    lambda: scope_old.diff(corpus, target="candidate", seed=0),
                    lambda: scope_new.diff(corpus, target="candidate", seed=0),
                    args.rounds,
                ),
                "parity": {
                    "gap_max_abs_diff": diff_gap_err,
                    "exact_order_match": d_idx_old == d_idx_new,
                    "distinctive_actions": d_new["distinctive_actions"],
                },
            },
        },
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
