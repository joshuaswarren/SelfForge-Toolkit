# WSP edits: training-free weight-space patches

`scripts/wsp_edit.py` + `tests/test_wsp_edit.py`. Companion to WB #322's
`depth_distill.py` (looped-model depth distillation): where distillation
*trains* a fewer-loop student, a WSP edit is the training-free complement —
activation directions measured off the model, shipped as tiny weight-space
patches it applies at runtime.

## What a WSP edit is

Two kinds, both training-free and both exported as load-time artifacts,
never as modified base weights:

1. **Direction patches** — rank-1 PEFT LoRA deltas built from activation
   directions captured at the looped block:
   - the **closing direction**: mean block-output difference between the
     final loop and the first loop (what consolidating adds);
   - the **loop direction**: the mean per-loop residual increment, i.e. how far
     one pass moves the residual stream on average.
   The injection is first-order: for a Linear `L` and a block-width
   direction `d`, the delta is `scale * outer(L.weight @ d, d/|d|)` when the
   layer reads block-width activations, symmetrically when it writes them.
   Targets matching neither side are refused. So are the projections inside
   `nn.MultiheadAttention`: that module reads the weight directly, so a PEFT
   adapter there has no effect at runtime.

2. **GDN `dt_bias` sweeps** — a bounded lattice of uniform offsets on every
   decay-bias parameter (`dt_bias` / `ssm_dt.bias` names; the GGUF export
   keeps these F32 for exactly this reason), gated by monotonicity, exported
   as a JSON config patch for the loader.

## The size rule and the never-merge rule

Adapters are FP16 and budget-gated (`DEFAULT_BUDGET_BYTES` = 100 KB for the
whole adapter). They are **never merged** into base weights: a delta this
size washes out inside a merged 4-bit quant (WB #322 kept the looped block
at Q8_0 for the same class of reason). At runtime the adapter rides on the
FP16/dequantized base through peft; `wsp_metadata.json` in every exported
adapter records `merged: false` and the rule itself. The patch is rounded to
FP16 when it is built, so the gates score the values that ship. `lora_B`
carries the scale and `lora_alpha` equals `r`, so PEFT applies it once.

## The gates

Every edit must clear the battery (`run_gates`), each gate named in the
dispatch and defined here:

| gate | definition | mechanism |
|---|---|---|
| Concept Country control | a concept is a region of activation space; the placebo is an **orthogonal** direction (seed-fixed Gram-Schmidt) whose patch is **size-matched**: it changes every target weight by the same Frobenius norm as the edit | `placebo_directions` / `placebo_lora_patch`; the edit must beat its placebo on the same eval set. A dt patch judged together with the edit goes on both arms, so the edit is not credited with what the dt patch gains |
| paired-seed holdouts | the edit-vs-placebo win must replicate at every seed (two or more, distinct), positive mean paired delta; each seed draws its own placebo and its own slice, which calibration never sees. On the mean over those slices the edit must also beat the model without it (`mean_gain`) | `paired_seed_gate` |
| Closed 5k+ deep-coding slice | closed-book long-context fixtures (>= 5,000 tokens): one contract in the first eighth of the filler code, asked for by the last token; non-regression in each of four depth strata (stratified accuracy), so a total cannot hide far contracts lost for near ones gained. A task's stratum is read from its tokens, not from its label | `build_closed_slice` / `score_closed_slice` / `closed_slice_gate` |
| long-context NIAH recall | the 4-key needle fixture, probe and scorer **reused from** `loopres_recall_gate` (WB #71/#239), each needle asked at its own query depth, with values shuffled so that none is where its key would suggest; losing any key the base recalls fails, and so does recalling fewer than two, because one constant answer always recalls one | `score_niah_recall` |
| monotonic effort | the sweep's quality curve must have a single peak: it rises up to the chosen offset and does not rise again after it (flat steps are allowed); the chosen offset must not sit at the range boundary (the bound would be doing the work), and no point with strictly more deviation may outscore the chosen one | `monotonic_effort_gate` |
| weight outliers | `max\|w\| / median\|w\|` of every weight the LoRA edit touches may not grow past 2x its base value: a doubled ratio costs the typical weight one bit on a max-scaled grid | `weight_outlier_ratio` / `weight_outlier_gate` |

A failed gate means the edit does not ship, whatever its headline number. A
retention gate also fails when the edited model solves nothing: 0 against 0
cannot show a regression. Both arms must answer the same slice; scores with
different `slice_digest` values are refused. So is a task that does not state
its answer exactly once, in the first eighth of its context, or that has a
second contract. The dt gate is judged again from the sweep's curve, not from
the verdict stored in the patch.

A depth stratum is compared by its count, so an edit that loses one task and
gains another in the same stratum still passes. `lost_tasks` lists the index of
each task that only the base solves. Read it before you ship.

Beating the placebo is not enough for the paired gate. A placebo of the same
size can break a model that the edit merely leaves alone, and then the edit
wins at every seed with no answer changed. So each seed's row has `base`, the
score of the model without the LoRA edit (with the dt patch, if one is judged
too), and `gain`, the edit's score minus that. The gate fails unless
`mean_gain` is above 0. A model that already solves every holdout task has
nothing to gain, so no LoRA edit passes there: use a harder slice.

The verdict is `pass` only when the shortest task in the slice has 5,000 or
more tokens. Every gate passing on a shorter slice is `pass-below-5k`: good
for a unit test, not for shipping. The slice needs a task in each depth
stratum, so four or more tasks; fewer is refused.

The needles need 4,096 tokens or more. With fewer, a run that is otherwise
clean is `pass-short-niah`.

A depth stratum where base and edit both solve nothing is listed in
`unmeasured_strata`: a regression could not show there. If every gate passes
otherwise, the verdict is `pass-unmeasured-depth`, not `pass`. On a slice
below 5,000 tokens the verdict stays `pass-below-5k`; check the list there.

A touched weight that the outlier gate could not judge is listed in
`unmeasured`. If every gate passes otherwise, the verdict is
`pass-unmeasured-weights`. The verdict is one word, the first that applies of
`fail`, `pass-below-5k`, `pass-short-niah`, `pass-unmeasured-depth`,
`pass-unmeasured-weights` and `pass`, so read the lists as well.

The NIAH row has `needle_distance`, the tokens between each needle and its
question, and `recalled_keys`. The fixture draws the places at random: at the
default seed and 4,096 tokens the four needles are 3,383, 2,928, 912 and 184
tokens back. Recall of the last two alone is not long-context recall. The
battery's long-context evidence is the Closed 5k+ slice, where every contract
is at least seven eighths of the context away.

The outlier gate reports the ratio of each weight, its `growth` (the edit's
ratio over the base's, which is what the limit bounds), and the `[base, edit]`
`max` and `median` behind it, because a ratio can grow from either one. A
weight with a NaN or an infinity in it is refused.

The outlier gate has two limits. The 2x bound is a choice, not a measurement.
A weight that is at least half exact zeros has no median to divide by: it is
reported with `base: null` and not judged. `measured` counts the weights that
were, `unmeasured` names the rest, and the verdict is then
`pass-unmeasured-weights` at best. Trained weights are dense, so this affects
hand-built models, the benchmark's own among them, and layers that start at
zero.

`placebo_delta_ratio` in the report is the size of the placebo's weight change
over the edit's, and is 1 up to rounding. Reports made before the size match
show less, often far less: their placebo barely changed the model, so their
paired gate was easier to pass. If the placebo cannot change a weight that the
edit changes, `run_gates` refuses.

The report names what it judged: `model_digest` for the model, `adapter_digest`
for the LoRA weights (the same before and after saving), `dt_offsets` for the
sweep, and `directions_model_digest` for the model the directions came from.
If that one differs from `model_digest`, the directions were reused.

The gates add the delta to the weight. PEFT does not: it adds the adapter's
output to the layer's. The two agree only if the weight can hold the sum. A
BF16 or FP16 weight often cannot: an edit that scales one column of a random
64-wide layer by 1% loses 17% of itself in BF16 and 2% in FP16.
`apply_lora_patch` refuses when more than 1% (`MERGE_TOLERANCE`) is lost.
Gate a float32 copy, `model.float()`: it holds the half-precision weights
exactly. It also runs them in float32 arithmetic, so the rounding of a BF16
runtime's activations is still not measured.

`load_lora_patch` reads `adapter_config.json` too, and refuses a config under
which PEFT would run something else than the tensors: `lora_alpha` other than
`r`, other targets, excluded targets (`exclude_modules`), dropout, rsLoRA,
DoRA, a bias, an adapter that waits for a token (`alora_invocation_tokens`).
The gates score the tensors, and `adapter_digest` covers only them.

A patch is checked in full before it changes any weight, so a refused patch
leaves the model as it was. If a target shares its weight with another layer,
such as a head tied to the embedding, only the target changes, as in PEFT.

## Checking the gates

`scripts/bench_wsp_gates.py` runs every gate on an LT2 model built by hand. It
retrieves perfectly at any context length and carries one planted defect, a
drift that suppresses every even answer. The right result of each edit is
known before the gate runs. It needs no network and no checkpoint.

```sh
python3 scripts/bench_wsp_gates.py                     # 5,120-token slice, 4,096-token NIAH
python3 scripts/bench_wsp_gates.py --negative-control  # break each gate, expect a failure
```

| suite | an edit that must pass | what must fail |
|---|---|---|
| orthogonal | removing the extracted closing direction, against placebos of the same size | the orthogonal placebo submitted as the edit, alone or next to a dt patch that repairs the model; an edit that changes no answer of a healthy model while its placebos break some |
| export | the saved adapter, loaded by PEFT, equals the gated model | targets PEFT cannot reach, FP16 overflow, a config that doubles the scale, a BF16 or FP16 weight that rounds the delta away |
| closed_5k | healthy model solves every task | one loop, a context without its first eighth, an edit that breaks the question token, a stratum lost at an equal or better total, a plain pass over a stratum neither arm solves, one depth under four labels, a contract next to the question, two different slices |
| niah | healthy model recalls 4 of 4 | an edit that loses one key, or trades two keys for two others; a model that guesses each value from its key |
| monotonic | sweep whose best offset is inside the range | best offset at either bound, a dip, a second bump on either side, a non-finite score, a patch that does not match its curve |
| outlier | a one-hot edit that scales the largest column by 1.5 | the same edit at 2.5, a weight that is not finite |

Exit code 44 means a gate gave the wrong answer.

The planted model is mostly zeros, so its LoRA edits have no outlier ratio.
At full size the closing edit's verdict is `pass-unmeasured-weights`. The
`outlier` suite proves that gate on a random, dense LT2 instead.

### What to copy

| golden file | copy for | carries |
|---|---|---|
| `scripts/bench_wsp_gates.py` | a benchmark for another edit gate | planted model, expected value per check, sabotage list |
| `tests/test_bench_wsp_gates.py` | its CI coverage | one test per suite and one per sabotage, at 512 tokens |

## Definitions claimed by this module

These terms have no earlier in-repo definition; flagged to the coordinator
on claim (the "WB #326" number is likewise not in the cross-pollination
workbook). The module docstring is normative: WSP = Weight-Space Patch,
Concept Country and its size-matched orthogonal placebo, the closing/loop
directions, and the Closed 5k+ slice as specified above. The same holds for
"stratified accuracy" and the "Coreglass max/median weight-outlier" metric:
neither name appears in Coreglass, in this repo or in the workbook, so the
module docstring defines both and the coordinator was told.

## Honest scope

Everything here is verified on CPU with the LT2 prototype and tiny stand-ins.
The benchmark proves that the gates work, not that WSP edits help a trained
model. Measured effects on real
looped models and real Qwen4-GDN checkpoints (upper DLA window, layers
28..38 per `qwen4_dla.py`) are the follow-up lane, on the machine that owns
them; the gates run unchanged there.
