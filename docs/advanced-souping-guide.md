# Advanced Adapter Souping & Zero-Cost Sweep Guide

`scripts/adapter_soup_lab.py` builds on `scripts/moe_soup.py`, `scripts/rl_release_gate.py` (#89), `scripts/dwm_curvature_lib.py` (#90), and `scripts/preference_train.py` (#94) to turn every post-RL checkpoint pair (or multi-step checkpoint pool) into a zero-training-cost candidate sweep.

## Why Linear Souping Alone Leaves Performance on the Table

In SelfForge Gen-7 MoE (`Qwen4-35B-A3B`), a uniform `0.80 * SFT + 0.20 * RL` soup recovered most of Stage-2 GRPO RL's Python BPB drift (`0.343620 -> 0.338274`) but still sat `+0.001898` above Stage-1 SFT (`0.336377`) and regressed `-1` on OptBench-v4 (`46/60` vs Gen-6 `47/60`). Uniform blending keeps every low-magnitude sign-flipping RL update and every outlier spike equally across all projections.

## Souping Levers in `scripts/adapter_soup_lab.py`

1. **Exact LoRA Delta-Space Merging:** Forms `Delta W = (alpha / r) * (B @ A)` in FP64 per module before applying non-linear merges (eliminating `B_1 A_2 + B_2 A_1` cross-terms), then re-factorizes via truncated SVD back to a drop-in PEFT `(lora_A, lora_B)` adapter with `svd_max_fro_error_pct` telemetry. Also provides `concat_lora_soup` for zero-SVD-error 2-way linear LoRA soups (`r -> 2r, alpha -> 2*alpha`).
2. **TIES-Merging (`merge_ties`):** Trims bottom `(1 - density)` coordinates by magnitude, elects weighted consensus sign, and merges strictly sign-agreeing non-zero coordinates. Supports `layer_indices` scoping (e.g. `QWEN4_FULL_ATTN_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`).
3. **DARE-TIES (`merge_dare_ties`):** Applies deterministic seeded Bernoulli drop (`drop_rate`) + `1 / (1 - drop_rate)` rescaling to RL task vectors before TIES, with `preserve_anchor=True` by default so clean SFT weights are never randomly dropped.
4. **Model Breadcrumbs (`merge_breadcrumbs`):** Double-sided outlier + noise mask that strips both bottom `beta` RL noise and top `gamma` extreme RL spikes before blending.
5. **SLERP (`merge_slerp`):** Exact FP64 spherical linear interpolation per tensor preserving weight norms across orthogonal deltas, with collinear/zero-norm fallback.
6. **Per-Layer / Layer-Type Differential Souping (`merge_layer_typed`):** Independent RL alphas for `full_attn_q`, `full_attn_k`, `full_attn_v`, `full_attn_o`, `moe_router`, `moe_expert`, `linear_attn`, `mlp`, `embed_head`, plus optional per-layer-index overrides and TIES trimming.
7. **Curvature-DWM-Guided Delta Souping (`merge_curvature_dwm_soup`):** Preconditions `rl - sft` by `damp * (H_benign + damp * I)^{-1}` via `dwm_curvature_lib.solve_damped_cholesky`, damping RL drift along high-curvature benign Python/language directions while passing low-curvature kernel gains through.
8. **Closed-Form Frobenius-Normalized SWUDI / ASWUDI Spectral Merging (`merge_swudi`, `merge_aswudi`):** Solves the WUDI normal equation `tau C = D` in closed form per 2-D layer with a spectral filter `h_k` (soft `1 - exp(-t * lambda_k)` + `rank_ratio` truncation for SWUDI; adaptive participation-ratio rank for ASWUDI). Embeddings, LM head, norms, biases and MoE routers are averaged instead; see [swudi-spectral-merge.md](swudi-spectral-merge.md).

## Zero-Cost Evaluator CLI & Strict Promotion Gate

```bash
# 1. Materialize the full zero-training-cost candidate grid on CPU (seconds)
python3 scripts/adapter_soup_lab.py \
    --sft /path/to/gen7_sft/adapter \
    --rl /path/to/wh4_grpo/rl \
    --extra-rl /path/to/rl-70 --extra-rl /path/to/rl-105 \
    --full-attn-only \
    --out-dir /tmp/gen7-soup-grid --build-grid-only

# 2. Sweep live on GPU and promote ONLY if strictly beating incumbent with 0 regressions
python3 scripts/adapter_soup_lab.py \
    --sft /path/to/gen7_sft/adapter \
    --rl /path/to/wh4_grpo/rl \
    --full-attn-only \
    --incumbent-metrics incumbent.json --sft-metrics sft.json \
    --eval-cmd "python3 eval_adapter.py --adapter {adapter_dir}" \
    --out-dir /tmp/gen7-soup-sweep
```

A candidate promotes (`decision == "PROMOTE"`) **only** when it strictly beats the prior flagship incumbent on the primary metric (`optbench_v4` or `optbench_v5`) AND has zero regressions against both the incumbent and the SFT anchor on every guard metric (`python_bpb`, `coding_canary`, etc.). Otherwise the CLI records `decision == "HOLD"` and leaves the flagship untouched.
