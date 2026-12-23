# Closed-Form Frobenius-Normalized SWUDI / ASWUDI Spectral Merging

Clean-room implementation of SWUDI / ASWUDI (arXiv:2606.07289) in
`scripts/adapter_soup_lab.py`, operating in the exact LoRA delta space
(`Delta W = (alpha / r) * (B @ A)` in FP64) alongside the existing TIES /
DARE-TIES / SLERP / Layer-Typed / Curvature-DWM merges.

## Closed form

For 2-D task vectors `tau_i = W_i - W_0` of a layer, the WUDI interference
objective

    L(tau) = sum_i (1 / ||tau_i||_F^2) * ||(tau - tau_i) tau_i^T||_F^2

is quadratic and its stationary point solves `tau C = D`, with

    C = sum_i tau_i^T tau_i / ||tau_i||_F^2        (d_in x d_in)
    D = sum_i tau_i tau_i^T tau_i / ||tau_i||_F^2  (d_out x d_in)

With `C = Q diag(lambda_1 >= ... >= lambda_d) Q^T`:

    tau_m = tau_init + (D - tau_init C) Q diag(h_k / lambda_k) Q^T,
    tau_init = sum_i w_i tau_i,   sum_i w_i = 1, w_i >= 0

`tau_init` is a **convex** combination of the task vectors (uniform mean by
default; `init_weights` overrides and `build_soup_candidate` anchors it at the
spec's own `w_sft` blend point). The correction term then only interpolates
inside the adapters' convex hull, so a collinear same-domain adapter set
(sign_agreement = 1.0) can no longer inflate the merged vector to ~n times a
single adapter's magnitude — the failure mode behind the `swudi_*` 0/60
OptBench collapse on the 12-adapter CloudRift grid.

| Method | Spectral filter `h_k` | Hyperparameters |
| --- | --- | --- |
| SWUDI (`method="swudi"`) | `1[k <= ceil(r * d_in)] * (1 - exp(-t * lambda_k))` | `exp_time` (`t`, default 1300), `rank_ratio` (`r`, default 0.65) |
| ASWUDI (`method="aswudi"`) | `1[k <= K]`, `K = ceil((sum_k sqrt(lambda_k))^2 / sum_k lambda_k)` | none (`exp_time=None, rank_ratio=None`) |

`exp_time=None` drops the soft factor and leaves the hard mask; `rank_ratio=None`
selects ASWUDI's adaptive participation-ratio rank per layer. Null-space
directions (`lambda_k <= eps`) get zero gain, so `1 / lambda_k` is never taken
on an unsupported direction.

## Exclusions and non-2-D tensors

`embed_tokens`, `lm_head`, norms, biases and MoE routers (`is_swudi_excluded`)
plus every non-2-D tensor are merged by averaging their task vectors instead of
the spectral solve. Integer tensors are copied from the anchor, and
`layer_indices` scoping copies out-of-scope keys from the anchor verbatim.

## Frobenius normalization and heterogeneous adapter norms

The per-expert `1 / ||tau_i||_F^2` weighting makes `C` exactly invariant to any
positive rescaling of an individual task vector: a 14x adapter norm spread
leaves the normal matrix and its condition number unchanged (an un-normalized
`sum tau_i^T tau_i` squares the scale into its spectrum). The closed-form
solution stays finite and bounded and remains better on the WUDI objective than
the mean, the sum, or either adapter alone.

## Usage

```python
import adapter_soup_lab as lab

spec = lab.SoupSpec("swudi_r65_t1300", "swudi", {"exp_time": 1300.0, "rank_ratio": 0.65})
adapter_sd, info = lab.build_soup_candidate(spec, sft_sd, rl_sd, lora_alpha=64.0, target_rank=8)

# direct delta-space call
d_sft, _ = lab.lora_to_effective_deltas(sft_sd, lora_alpha=64.0)
d_rl, _ = lab.lora_to_effective_deltas(rl_sd, lora_alpha=64.0)
merged_delta, info = lab.merge_swudi([d_sft, d_rl], exp_time=1300.0, rank_ratio=0.65)
```

Both `swudi_r65_t1300` and `aswudi_adaptive` are part of `default_soup_grid()`.

Tests: `tests/test_swudi_spectral_merge.py`.
