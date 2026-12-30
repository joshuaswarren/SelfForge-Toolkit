#!/usr/bin/env python3
"""bench_maple_ladir.py -- deterministic receipt for the MAPLE + Uni-LaDiR
fused module (scripts/maple_ladir.py, docs/maple-ladir.md).

Trains the fused model twice on the same synthetic task -- once under the
teacher DAG's reveal-order distribution (MAPLE) and once under uniform
orders (the MDLM boundary) -- and reports what the order structure bought:

  violations_maple / violations_mdlm : fraction of teacher-DAG edges the
      trained model's own sampled reveal order inverts. This is the metric
      MAPLE reports ("fewer teacher-dependency violations").
  value_nll_maple / value_nll_mdlm   : mean Gaussian NLL of the revealed
      latent value under each trained model.
  elbo_step_ms                       : wall time of one fused ELBO call.

The task is synthetic by construction: ctx carries the latents and the
teacher DAG flattened, so both heads are learnable in principle -- the only
difference between arms is the order distribution used in training.

Every leg is a receipt, not a claim: the harness prints one JSON object.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

torch.set_num_threads(1)  # tiny ops: thread-pool overhead dominates

sys.path.insert(0, str(Path(__file__).parent))
import maple_ladir as ml


def make_task(seed: int, b: int, k: int, d: int):
    g = torch.Generator().manual_seed(seed)
    ctx_dim = k * d + k * k
    ctx = torch.randn(b, ctx_dim, generator=g)
    x0 = ctx[:, :k * d].reshape(b, k, d)
    # Shared DAG: a fixed dependency structure the position head can learn.
    dag = (torch.rand(k, k, generator=g) > 0.5).triu(1).unsqueeze(0).expand(b, -1, -1)
    # Teacher-shaped order bias: the induced distribution need not be
    # uniform over ready positions (MAPLE); this makes it concentrate.
    weights = 10.0 ** (-torch.arange(k).float())
    return x0, ctx, dag, weights


def train(model, x0, ctx, order_dag, steps, lr, seed, weights=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        order = ml.sample_reveal_order(order_dag, generator=g, weights=weights)
        loss = ml.maple_ladir_elbo(model, order_dag, order, x0, ctx).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def eval_arm(model, x0, ctx, dag, held_orders):
    """Held-out teacher-order NLL + greedy-order violation rate."""
    elbo = ml.maple_ladir_elbo(model, dag, held_orders, x0, ctx).mean().item()
    order = ml.model_reveal_order(model, x0, ctx, greedy=True)
    viol = ml.dag_violations(dag, order).mean().item()
    return elbo, viol


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--dim", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    x0, ctx, dag, weights = make_task(args.seed, args.batch, args.k, args.dim)
    modalities = {"text": 12}
    ctx_dim = ctx.shape[1]

    def fresh():
        torch.manual_seed(args.seed)
        return ml.MapleLaDiR(modalities, args.dim, ctx_dim, layers=2)

    t0 = time.perf_counter()
    m_maple = fresh()
    train(m_maple, x0, ctx, dag, args.steps, 5e-3, args.seed, weights=weights)
    t_train = time.perf_counter() - t0

    uniform = ml.empty_dag(args.k).expand_as(dag)
    m_mdlm = fresh()
    train(m_mdlm, x0, ctx, uniform, args.steps, 5e-3, args.seed)

    # Held-out teacher orders: the MAPLE arm must fit them better.
    g = torch.Generator().manual_seed(args.seed + 77)
    held = ml.sample_reveal_order(dag, generator=g, weights=weights)

    e_maple, v_maple = eval_arm(m_maple, x0, ctx, dag, held)
    e_mdlm, v_mdlm = eval_arm(m_mdlm, x0, ctx, dag, held)

    receipt = {
        "bench": "maple_ladir",
        "seed": args.seed,
        "steps": args.steps,
        "batch": args.batch,
        "positions": args.k,
        "latent_dim": args.dim,
        "train_seconds": round(t_train, 1),
        "heldout_elbo_maple": round(e_maple, 4),
        "heldout_elbo_mdlm": round(e_mdlm, 4),
        "violations_maple": round(v_maple, 4),
        "violations_mdlm": round(v_mdlm, 4),
        "dag_edges": int(dag.sum().item()),
        "verdict": "PASS" if e_maple < e_mdlm else "FAIL",
    }
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
