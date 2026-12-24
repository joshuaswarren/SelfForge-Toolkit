# SWA recipes and the MLX window kernels: audit (Workbook #335)

"SWA" means two things in this toolkit, and both were audited:

- **sliding-window attention**: the `3L2G` hybrid layer plan in
  `scripts/sid1_rlvr_guards.py`, recorded by `scripts/gen5_recipe.py`;
- **stochastic weight averaging**: the EMA shadow and tail average in
  `scripts/litetree_speculator_recipe.py`.

The sliding-window half ends in MLX: on Apple GPUs a windowed layer runs
`mx.fast.scaled_dot_product_attention(..., window_size=W)`, whose fused
kernels live in `steel_attention.h` (M1-M4 families) and
`steel_attention_nax.h` (M5 family, GPU Neural Accelerators). The second
part of this audit is a host-only check of those kernels' block arithmetic,
`scripts/steel_attention_nax_harness.py`, read against
[ml-explore/mlx](https://github.com/ml-explore/mlx) v0.33.0 (`e3bfb832`).

Nothing here was run on a GPU. The harness is integer arithmetic in Python;
what it can and cannot show is under [Limits](#limits).

## Recipe findings (fixed here)

| Where | Before | Now |
|-------|--------|-----|
| `hybrid_swa_from_dict` | A misspelled key (`swa_windw`) loaded with the default window. `swa_window: 0`, `-1` and `1.5` loaded (`int(1.5)` is 1). `pin_terminal_global_layer: "false"` pinned the layer (`bool("false")` is `True`). An unsupported `pattern` loaded and was written to the Gen-5 receipt. | Each is a `ValueError`. The window must be a positive int: MLX rejects 0 and reads -1 as "no window". |
| `attention_modes_for_stack` | Checked the pattern only. | Runs the same `HybridSwaConfig.validate()`. |
| `ema_update` | A NaN/Inf parameter entered the shadow and stayed. A parameter of another shape broadcast into it. An integer buffer became float. | Non-finite values and shape changes raise and leave the caller's shadow as it was. Integer and bool state is copied. |
| `swa_average` | Keys came back in `set` order, which changes from run to run for `str` keys, so the saved file's bytes did too. Integer buffers got a truncated mean (steps 100 and 201 gave 150). float64 was averaged in float32. Shapes could broadcast and dtypes mix. | First dict's key order. Integer and bool tensors take the newest dict's value. float64 stays float64. A shape or dtype that differs between dicts, or a complex tensor, raises. |
| `LiteTreeSpeculatorRecipe.validate` | `swa_tail_steps: 2.5` passed and was emitted as `--swa-tail-steps 2.5`. | Must be an int >= 1. |

`swa_average` now expects the dicts oldest first (that decides which integer
state is kept). Float results are unchanged for inputs that loaded before.

## Kernel findings (MLX v0.33.0; nothing to fix in this repo)

1. **Inside the lengths the host allows, the block arithmetic equals the
   definition.** The mirror of `attention_nax`, `attention_nax_dsplit` and
   `attention` agrees with the mask of MLX's unfused fallback for every
   `qL, kL <= 12`, every window, causal or not, at four scaled-down block
   sizes (12,536 shapes), and for sampled lengths around the block edges at
   the four shipped block sizes. No query block reads a key block in which
   none of its rows sees a key. The causal skip test of
   `attention_split_nax` is exact as well.
2. **`has_fused_kernel`'s length test is what keeps windowed attention
   correct.** With a window and no causal mask, `qL > kL` gives rows at
   negative positions; `q_min` is clamped at 0, so the upper window edge is
   placed too high and those rows keep keys the definition hides (smallest
   case: `qL=3, kL=1, window=2`). The host refuses these lengths
   ("requires the query sequence to be no longer than the key sequence"), so
   this is not reachable today. A change that relaxes that test has to fix
   `common_k_max` first. With a causal mask the arithmetic stays right for
   `qL > kL`.
3. **A window near `INT_MAX` wraps.** `int k_max = q_max + window_size - 1`
   and the `k_max + BK - 1` after it overflow once
   `window_size > INT_MAX - q_max - BK + 2`. With two's-complement wrap the
   key loop bound goes negative and the block attends to nothing.
   Only the non-causal windowed path is affected, and only for a caller who
   passes a huge window to mean "none" instead of `-1`. Not run on a GPU;
   signed overflow is undefined in C++, so the real behaviour may differ.
   A window `>= max(qL, kL)` hides nothing, so the host could replace it with
   `-1` before choosing a kernel (`window_is_noop`, tested here against the
   definition). That would also stop compiling one pipeline per oversized
   window value, since `window_size` is a function constant.
4. **Sliding-window layers do not train on the fused kernels.** While
   gradients are traced on a GPU with a float query (and
   `MLX_SDPA_VJP_FALLBACK` unset), `has_fused_kernel` refuses every call with
   `window_size > 0` ("window support for backward attention is NYI"). The
   test does not depend on the GPU family. A `3L2G` stack therefore trains
   the three local layers of each period through the unfused matmul + mask +
   softmax path; only its global layers can take the fused forward and
   backward. The window kernels audited here serve inference.
   `test_hybrid_swa_layers_train_on_the_unfused_path` states this for the
   toolkit's own layer plan.
5. **Upstream's window tests leave most windowed branch combinations unrun
   on Metal.** Of the window tests in `python/tests/test_fast_sdpa.py`, two
   reach a full-attention kernel on Metal (the rest are CUDA-only, use the
   vector kernels, or take gradients). Counting distinct combinations of
   {mode, ragged last query block, ragged last key block, causal / lower /
   upper edge mask, late start, early stop} over windowed shapes around the
   block edges:

   | Backend | Block size (BQ x BK) | Combinations | Run by upstream's window tests |
   |---------|----------------------|--------------|--------------------------------|
   | NAX | 64 x 32 (head dim <= 256) | 65 | 38 |
   | NAX | 32 x 32 (head dim 512) | 68 | 0 |
   | other Apple GPUs | 32 x 32 (head dim < 128) | 68 | 9 |
   | other Apple GPUs | 32 x 16 (head dim >= 128) | 68 | 36 |

   "Combination" is a coverage proxy defined in the harness, not an MLX
   notion, and the shape pool is a sample; the counts say which branches a
   test run takes, not that an unrun branch is wrong (finding 1 says the
   arithmetic is right). `--cover nax` prints 40 shapes that run all 133
   combinations; `--cover steel` prints 37 for all 136. That list is the
   input for a hardware run.

## Running it

```
python3 scripts/steel_attention_nax_harness.py --sweep
python3 scripts/steel_attention_nax_harness.py --cover nax --cover steel
python3 scripts/steel_attention_nax_harness.py \
    --header $MLX/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h \
    --header $MLX/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h
```

`--header` checks that the file still contains each statement the mirror
models, the expected number of times, ignoring comments and layout. It exits
1 on drift; the mirror must then be re-read against the new text before its
sweep means anything for that file. Both v0.33.0 headers pass and match the
recorded sha256.

To try a change to the kernel arithmetic before it goes to hardware: make the
same change in `block_plan` / `block_flags` / `_element_hidden`, run
`--sweep`, and update `ANCHORS` to the new statements.
`test_sweep_catches_a_planted_boundary_error` plants five off-by-one block
edges and requires the sweep to catch each.

## Limits

- The mirror models which keys each query row keeps. It does not model tile
  loads, the MMA, the online softmax, sinks, array masks, half-precision
  rounding or the simdgroup matrix layout. A clean sweep does not show the
  kernel is correct.
- Rows and columns are taken from the kernel's `base_row` / `base_col`
  expressions as written.
- The M1 Ultra and M5 Max were not touched. Findings 2-5 rest on reading the
  source and on the mirror. Finding 3 assumes wrap-around.
- The steel kernel's block size for fp16 head dim 256 on `d`-class GPUs
  (BK 32) is not in the coverage table.
