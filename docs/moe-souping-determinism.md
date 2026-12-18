# MoE model soup, deterministic combine and top_k ablation

Three small helpers from the PreTrainBench `ApexLM-5.4B-A1B` write-up and its #1 entry (GPT-6.3 Astra). The
benchmark harness is MIT; the published weights, code and traces declare no license, so nothing here is copied from
them. Each helper is written from the description of the technique, runs on CPU, and has tests that pin its behaviour.
The numbers quoted below belong to those runs; none of them is a result of this repo.

| Helper | File | Question it answers |
|---|---|---|
| Dual-branch WSD soup + held-out gate | `scripts/moe_soup.py` | Is `0.80 * HQ + 0.20 * Broad` better than both cooldown branches on every held-out domain? |
| Deterministic MoE combine | `scripts/moe_combine.py` | Does a token get the same bits no matter what else is in the batch? |
| `top_k` inference bump ablation | `scripts/moe_topk_ablate.py` | Does evaluating a model trained at `top_k=3` with `top_k=4` help on our held-out data? |

## 1. Dual-branch WSD soup

A warmup-stable-decay run forks at the end of the stable phase into two cooldowns: Stage-2A on the high-quality mix
and Stage-2B on a broad mix. The reference run reports the `0.80 / 0.20` linear interpolation of the two final
checkpoints beating both branches on all 8 held-out BPB domains (0.7495 to 0.7472) and the 9-benchmark core
(52.28% to 52.94%), at no inference cost.

```python
import moe_soup as ms

res = ms.soup_and_gate(hq_state_dict, broad_state_dict, eval_fn)   # eval_fn(sd) -> {domain: bpb}
if res.ok:
    save(res.state_dict)          # res.bpb and res.report carry the per-domain margins
```

- `soup_state_dicts` interpolates in float32 and casts back once. It refuses mismatched keys, shapes or dtypes,
  non-finite weights, and integer buffers that differ between branches.
- `beats_all` is the gate: strictly lower BPB than every reference on every domain, by more than `min_margin`. A NaN or
  inf anywhere fails closed. (`max(0.0, nan)` is `0.0` in Python; a max-based gate reads a NaN as a pass.)
- `soup_and_gate` scores both branches and the soup and returns the verdict. It does not choose for you.

Limits: `0.80` is the starting ratio from that run, not a tuned value for our models. The gate, run on our own held-out
domains, is what decides. Interpolation only works when both branches share a basin, which branches forked from one
stable-phase checkpoint do and unrelated runs do not. `eval_fn` is the caller's; the helper does no model loading.

## 2. Deterministic MoE combine

`out.index_add_(0, token_idx, expert_out)` accumulates in atomicAdd order on CUDA. In BF16 a different order is a
different rounding, so a token can change bits with the batch it was in (the reference run measured about `1.6e-2`).
`moe_combine.moe_forward` has no accumulation order to race on:

1. `sort_assignments`: stable argsort of the flattened `[N, top_k]` expert ids. Ties keep (token, slot) order.
2. Each expert runs on its contiguous slice.
3. `torch.scatter` returns each output to its own (token, slot) cell. The index is a permutation, so no two writes
   collide.
4. `view(N, top_k, H).sum(dim=1)` reduces over the slot axis. Its length is `top_k` for every token, so the order
   depends on `top_k` alone.

This is the MoE counterpart of `scripts/det_reduce.py` and the rollout-parity gate: the output for a token is a
function of that token only. `tests/test_moe_combine.py` checks, in float32 and BF16, that every token has identical
bits alone, in chunks of 2, 3 and 5, and in the full batch, and that permuting the tokens permutes the output bitwise.
It also shows the `index_add_` path this replaces changing bits when the same contributions arrive in another order.
That last check runs on CPU, where the order is simulated by permuting the inputs; CPU `index_add_` is itself
sequential, so the atomic race is not reproduced here.

Limits:
- Forward combine only. The backward of the gather is an `index_add_`, so training is not made deterministic.
- The experts must be batch-invariant themselves. A GEMM whose tiling depends on its row count can still change bits;
  use a batch-invariant kernel there.
- The slot order within a token is part of the fixed order; a token's `top_k` slots listed in another order can differ
  in the last bit.
- A reference layer on `torch.Tensor`s, not a fused kernel. It is the specification and the test oracle for one.
- Not measured on a GPU. The CUDA atomicAdd jitter figure is the reference run's.

## 3. `top_k` inference bump

The #1 entry trained at `top_k=3` and raised it to 4 at inference for a free lift. `moe_topk_ablate` tests that on our
models:

```python
import moe_topk_ablate as ta

res = ta.ablate_model_top_k(model, eval_model, trained_k=3, candidate_ks=(4,))
res.recommended_k          # 4 only if k=4 beats k=3 strictly on every held-out domain
res.rows[4]["relative_routed_flops"]   # 4/3: the lift costs routed-FFN compute
```

`override_top_k` sets every `top_k` / `num_experts_per_tok` attribute on a model's modules, restores them on exit
(including after an exception), and fails closed if the model has no such field or `k` exceeds a declared
`num_experts`. The recommendation uses the same `beats_all` gate as the soup.

Limits: free in parameters and memory, not in compute, so a decode-bound deployment pays in latency. The routing
weights are whatever the router yields at the new `k`; the helper does not renormalise them. A model that holds
`num_experts_per_tok` only in a config object needs the config edited by the caller.

## Verification

`python3 -m pytest tests/test_moe_soup.py tests/test_moe_combine.py tests/test_moe_topk_ablate.py` runs on CPU with only
`torch`. Each helper was also checked with a one-edit-at-a-time mutation run (18 mutants: weights swapped, tie passes,
infinite margin passes, unstable argsort, dropped scatter, missing restore, and others); every mutant fails the suite.
