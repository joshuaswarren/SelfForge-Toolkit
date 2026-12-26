#!/usr/bin/env python3
"""Matched ABBA benchmark for vectorized MAPLE + Uni-LaDiR DAG algebra and ELBO."""

import argparse
import importlib.util
import json
import os
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import maple_ladir as ml_new


def load_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("maple_ladir_before", path)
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


def _check_tensor_parity(a: torch.Tensor, b: torch.Tensor, *, exact: bool = False, tol: float = 1e-4) -> dict:
    if exact:
        assert torch.equal(a, b), "exact tensor parity failed"
        return {"exact_match": True, "max_abs_diff": 0.0}
    diff = float((a - b).abs().max())
    assert diff < tol, f"tensor parity failed: max_abs_diff={diff} >= {tol}"
    return {"max_abs_diff": diff}


def _check_fwdbwd_parity(res_b: list[torch.Tensor], res_n: list[torch.Tensor], tol: float = 1e-5) -> dict:
    assert len(res_b) == len(res_n)
    loss_diff = float((res_b[0] - res_n[0]).abs().max())
    grad_diff = max(float((a - b).abs().max()) for a, b in zip(res_b[1:], res_n[1:]))
    assert loss_diff < tol, f"loss parity failed: {loss_diff}"
    assert grad_diff < tol, f"grad parity failed: {grad_diff}"
    return {"loss_max_abs_diff": loss_diff, "grad_max_abs_diff": grad_diff}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True,
                    help="Base SHA scripts/maple_ladir.py")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    ml_base = load_baseline(args.baseline)

    g = torch.Generator().manual_seed(20261226)

    # 1. Cyclic teacher score DAG extraction (B=16, K=48)
    scores_cyclic = torch.rand(16, 48, 48, generator=g)

    # 2. Permuted (non-triangular) acyclic DAG extraction (B=32, K=64)
    perm = torch.randperm(64, generator=g)
    scores_acyclic = torch.rand(32, 64, 64, generator=g).triu(1)[:, perm][:, :, perm]

    # 3-5. Vectorized maple_elbo, reveal_logprob, sample_reveal_order (B=32, K=64)
    dag64 = (torch.rand(32, 64, 64, generator=g) > 0.65).triu(1)
    dag64_shared = (torch.rand(64, 64, generator=g) > 0.65).triu(1).unsqueeze(0).expand(32, -1, -1)
    order64 = ml_new.sample_reveal_order(dag64, generator=torch.Generator().manual_seed(7))
    pos_logits64 = torch.randn(32, 64, 64, generator=g)
    val_lp64 = torch.randn(32, 64, 64, generator=g)
    weights64 = torch.linspace(1.0, 0.1, 64)

    # 6-7. End-to-end fused MapleLaDiR ELBO fwd+bwd & greedy order probe (B=16, K=24, D=32)
    torch.manual_seed(0)
    model = ml_new.MapleLaDiR({"text": 16}, dim=32, ctx_dim=64, layers=2, heads=4)
    dag24 = (torch.rand(16, 24, 24, generator=g) > 0.6).triu(1)
    order24 = ml_new.sample_reveal_order(dag24, generator=torch.Generator().manual_seed(5))
    x0 = torch.randn(16, 24, 32, generator=g)
    ctx = torch.randn(16, 64, generator=g)

    def _run_fwdbwd(mod):
        model.zero_grad(set_to_none=True)
        loss = mod.maple_ladir_elbo(model, dag24, order24, x0, ctx).mean()
        loss.backward()
        return [loss.detach()] + [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    cases = {}

    cases["extract_dag_cyclic"] = {
        "shape": [16, 48, 48],
        "parity": _check_tensor_parity(
            ml_base.extract_dag(scores_cyclic),
            ml_new.extract_dag(scores_cyclic),
            exact=True,
        ),
        "timing": abba(
            lambda: ml_base.extract_dag(scores_cyclic),
            lambda: ml_new.extract_dag(scores_cyclic),
            args.rounds,
        ),
    }
    cases["extract_dag_permuted_acyclic"] = {
        "shape": [32, 64, 64],
        "parity": _check_tensor_parity(
            ml_base.extract_dag(scores_acyclic),
            ml_new.extract_dag(scores_acyclic),
            exact=True,
        ),
        "timing": abba(
            lambda: ml_base.extract_dag(scores_acyclic),
            lambda: ml_new.extract_dag(scores_acyclic),
            args.rounds,
        ),
    }
    cases["maple_elbo"] = {
        "shape": [32, 64, 64],
        "parity": _check_tensor_parity(
            ml_base.maple_elbo(pos_logits64, val_lp64, dag64, order64),
            ml_new.maple_elbo(pos_logits64, val_lp64, dag64, order64),
            tol=1e-6,
        ),
        "timing": abba(
            lambda: ml_base.maple_elbo(pos_logits64, val_lp64, dag64, order64),
            lambda: ml_new.maple_elbo(pos_logits64, val_lp64, dag64, order64),
            args.rounds,
        ),
    }
    cases["reveal_logprob_uniform"] = {
        "shape": [32, 64],
        "parity": _check_tensor_parity(
            ml_base.reveal_logprob(dag64, order64),
            ml_new.reveal_logprob(dag64, order64),
            tol=1e-4,
        ),
        "timing": abba(
            lambda: ml_base.reveal_logprob(dag64, order64),
            lambda: ml_new.reveal_logprob(dag64, order64),
            args.rounds,
        ),
    }
    cases["reveal_logprob_weighted"] = {
        "shape": [32, 64],
        "parity": _check_tensor_parity(
            ml_base.reveal_logprob(dag64, order64, weights=weights64),
            ml_new.reveal_logprob(dag64, order64, weights=weights64),
            tol=1e-4,
        ),
        "timing": abba(
            lambda: ml_base.reveal_logprob(dag64, order64, weights=weights64),
            lambda: ml_new.reveal_logprob(dag64, order64, weights=weights64),
            args.rounds,
        ),
    }
    cases["sample_reveal_order_shared"] = {
        "shape": [32, 64, 64],
        "parity": _check_tensor_parity(
            ml_base.sample_reveal_order(dag64_shared, generator=torch.Generator().manual_seed(99)),
            ml_new.sample_reveal_order(dag64_shared, generator=torch.Generator().manual_seed(99)),
            exact=True,
        ),
        "timing": abba(
            lambda: ml_base.sample_reveal_order(dag64_shared, generator=torch.Generator().manual_seed(99)),
            lambda: ml_new.sample_reveal_order(dag64_shared, generator=torch.Generator().manual_seed(99)),
            args.rounds,
        ),
    }
    cases["sample_reveal_order_per_batch"] = {
        "shape": [32, 64, 64],
        "parity": _check_tensor_parity(
            ml_base.sample_reveal_order(dag64, generator=torch.Generator().manual_seed(99)),
            ml_new.sample_reveal_order(dag64, generator=torch.Generator().manual_seed(99)),
            exact=True,
        ),
        "timing": abba(
            lambda: ml_base.sample_reveal_order(dag64, generator=torch.Generator().manual_seed(99)),
            lambda: ml_new.sample_reveal_order(dag64, generator=torch.Generator().manual_seed(99)),
            args.rounds,
        ),
    }
    cases["maple_ladir_elbo_fwd_bwd"] = {
        "shape": [16, 24, 32],
        "parity": _check_fwdbwd_parity(_run_fwdbwd(ml_base), _run_fwdbwd(ml_new)),
        "timing": abba(
            lambda: _run_fwdbwd(ml_base),
            lambda: _run_fwdbwd(ml_new),
            args.rounds,
        ),
    }
    cases["model_reveal_order_greedy"] = {
        "shape": [16, 24, 32],
        "parity": _check_tensor_parity(
            ml_base.model_reveal_order(model, x0, ctx, greedy=True),
            ml_new.model_reveal_order(model, x0, ctx, greedy=True),
            exact=True,
        ),
        "timing": abba(
            lambda: ml_base.model_reveal_order(model, x0, ctx, greedy=True),
            lambda: ml_new.model_reveal_order(model, x0, ctx, greedy=True),
            args.rounds,
        ),
    }

    results = {
        "scope": "Vectorized MAPLE + Uni-LaDiR DAG algebra, incremental Kahn cycle breaking, and batched teacher-forced ELBO",
        "platform": platform.platform(),
        "torch": torch.__version__,
        "threads": args.threads,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "order": "ABBA",
        "rounds": args.rounds,
        "cases": cases,
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
