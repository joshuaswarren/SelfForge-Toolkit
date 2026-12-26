# Advanced Adapter Souping & Zero-Cost Sweep Guide

`scripts/adapter_soup_lab.py` builds on `scripts/moe_soup.py`, `scripts/rl_release_gate.py` (#89), `scripts/dwm_curvature_lib.py` (#90), and `scripts/preference_train.py` (#94) to turn every post-RL checkpoint pair (or multi-step checkpoint pool) into a zero-training-cost candidate sweep.

## Why Linear Souping Alone Leaves Performance on the Table

In SelfForge Gen-7 MoE (`Qwen4-35B-A3B`), a uniform `0.80 * SFT + 0.20 * RL` soup recovered most of Stage-2 GRPO RL's Python BPB drift (`0.343620 -> 0.338274`) but still sat `+0.001898` above Stage-1 SFT (`0.336377`) and regressed `-1` on OptBench-v4 (`46/60` vs Gen-6 `47/60`). Uniform blending keeps every low-magnitude sign-flipping RL update and every outlier spike equally across all projections.

## Souping Levers in `scripts/adapter_soup_lab.py`

1. **Exact Rank-Concatenation (CLI default):** Combines scaled parent LoRA factors into a rank-sum PEFT adapter. The effective weight delta is the weighted sum of the parent deltas, up to floating-point rounding. There are no cross terms, dense delta matrices, or SVD truncation. The tradeoff is a larger adapter. The opt-in nonlinear grids below still form dense deltas and use SVD to fit back to the target rank.
2. **TIES-Merging (`merge_ties`):** Trims bottom `(1 - density)` coordinates by magnitude, elects weighted consensus sign, and merges strictly sign-agreeing non-zero coordinates. Supports `layer_indices` scoping (e.g. `QWEN4_FULL_ATTN_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`).
3. **DARE-TIES (`merge_dare_ties`):** Applies deterministic seeded Bernoulli drop (`drop_rate`) + `1 / (1 - drop_rate)` rescaling to RL task vectors before TIES, with `preserve_anchor=True` by default so clean SFT weights are never randomly dropped.
4. **Model Breadcrumbs (`merge_breadcrumbs`):** Double-sided outlier + noise mask that strips both bottom `beta` RL noise and top `gamma` extreme RL spikes before blending.
5. **SLERP (`merge_slerp`):** Exact FP64 spherical linear interpolation per tensor preserving weight norms across orthogonal deltas, with collinear/zero-norm fallback.
6. **Per-Layer / Layer-Type Differential Souping (`merge_layer_typed`):** Independent RL alphas for `full_attn_q`, `full_attn_k`, `full_attn_v`, `full_attn_o`, `moe_router`, `moe_expert`, `linear_attn`, `mlp`, `embed_head`, plus optional per-layer-index overrides and TIES trimming.
7. **Curvature-DWM-Guided Delta Souping (`merge_curvature_dwm_soup`):** Preconditions `rl - sft` by `damp * (H_benign + damp * I)^{-1}` via `dwm_curvature_lib.solve_damped_cholesky`, damping RL drift along high-curvature benign Python/language directions while passing low-curvature kernel gains through.
8. **Closed-Form Frobenius-Normalized SWUDI / ASWUDI Spectral Merging (`merge_swudi`, `merge_aswudi`):** Solves the WUDI normal equation `tau C = D` in closed form per 2-D layer with a spectral filter `h_k` (soft `1 - exp(-t * lambda_k)` + `rank_ratio` truncation for SWUDI; adaptive participation-ratio rank for ASWUDI). Embeddings, LM head, norms, biases and MoE routers are averaged instead; see [swudi-spectral-merge.md](swudi-spectral-merge.md).

## Zero-Cost Evaluator CLI & Strict Promotion Gate

```bash
# 1. Build the default exact rank-concatenated candidate(s) on CPU.
python3 scripts/adapter_soup_lab.py \
    --sft /path/to/gen7_sft/adapter \
    --rl /path/to/wh4_grpo/rl \
    --out-dir /tmp/gen7-soup-exact --build-grid-only

# 2. Opt into the legacy nonlinear candidate grid, including multi-checkpoint TIES/DARE.
python3 scripts/adapter_soup_lab.py \
    --sft /path/to/gen7_sft/adapter \
    --rl /path/to/wh4_grpo/rl \
    --extra-rl /path/to/rl-70 --extra-rl /path/to/rl-105 \
    --grid default --full-attn-only \
    --out-dir /tmp/gen7-soup-grid --build-grid-only

# 3. Evaluate the default exact path and promote only if it beats the incumbent.
python3 scripts/adapter_soup_lab.py \
    --sft /path/to/gen7_sft/adapter \
    --rl /path/to/wh4_grpo/rl \
    --full-attn-only \
    --incumbent-metrics incumbent.json --sft-metrics sft.json \
    --eval-cmd "python3 eval_adapter.py --adapter {adapter_dir}" \
    --out-dir /tmp/gen7-soup-sweep
```

A candidate promotes (`decision == "PROMOTE"`) **only** when it strictly beats the prior flagship incumbent on the primary metric (`optbench_v4` or `optbench_v5`) AND has zero regressions against both the incumbent and the SFT anchor on every guard metric (`python_bpb`, `coding_canary`, etc.). Otherwise the CLI records `decision == "HOLD"` and leaves the flagship untouched.

## Diagnostics & cross-generation Pareto (#15594)

Before committing GPU eval budget to the grid, run
`scripts/soup_module_diagnostics.py` for a module-wise read on where the RL
delta concentrates (delta share, SFT/RL cosine, sign agreement, TIES trim
retention per layer type) — it informs the `rl_weights_by_type` alphas and
`ties_density` choices behind `merge_layer_typed`. To act on that diagnosis
directly, `scripts/soup_lever_harness.py` builds module-scoped candidates:
SLERP/TIES/DARE-TIES/SWUDI/ASWUDI/Breadcrumbs/Layer-Typed merges restricted to
the diagnosed hot module types (or an explicit `--scope-layers` set) with the
SFT anchor kept verbatim everywhere else, emitting a `sweep_manifest.json`
that `soup_grid_eval` and `gen_candidate_pareto` consume unchanged. After evals land, roll every candidate receipt
(Gen-6, Gen-7 Dense, Gen-7 MoE, soup survivors) into one
`total_tokens_to_solve` x `wall_s` Pareto report with
`scripts/gen_candidate_pareto.py`; see
[gen8-candidate-pareto-and-soup-diagnostics.md](gen8-candidate-pareto-and-soup-diagnostics.md).
