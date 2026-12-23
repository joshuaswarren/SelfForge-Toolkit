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
   - the **loop direction**: the mean per-loop residual increment.
   The injection is first-order: for a Linear `L` and a block-width
   direction `d`, the delta is `scale * outer(L.weight @ d, d/|d|)` when the
   layer reads block-width activations, symmetrically when it writes them.
   Targets matching neither side are refused.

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
adapter records `merged: false` and the rule itself.

## The gates

Every edit must clear the battery (`run_gates`), each gate named in the
dispatch and defined here:

| gate | definition | mechanism |
|---|---|---|
| Concept Country control | a concept is a region of activation space; the placebo is a **norm-matched orthogonal** direction (same L2 norm, orthogonal complement, seed-fixed Gram-Schmidt) | `placebo_directions`; the edit must beat its placebo on the same eval set |
| paired-seed holdouts | the edit-vs-placebo win must replicate at every extraction seed, positive mean paired delta | `paired_seed_gate` |
| Closed 5k+ deep-coding slice | closed-book long-context fixtures (>= 5,000 tokens): one early contract hidden in filler code, asked for at the end; non-regression | `build_closed_slice` / `score_closed_slice` |
| long-context NIAH recall | the 4-key needle fixture and scorer **reused from** `loopres_recall_gate` (WB #71/#239), each needle asked at its own query depth; non-regression | `score_niah_recall` |
| monotonic effort | the sweep's quality curve must rise monotonically up to the chosen offset, the chosen offset must not sit at the range boundary (the bound would be doing the work), and no point with strictly more deviation may outscore the chosen one | `monotonic_effort_gate` |

A failed gate means the edit does not ship, whatever its headline number.

## Definitions claimed by this module

These terms have no earlier in-repo definition; flagged to the coordinator
on claim (the "WB #326" number is likewise not in the cross-pollination
workbook). The module docstring is normative: WSP = Weight-Space Patch,
Concept Country and its norm-matched orthogonal placebo, the closing/loop
directions, and the Closed 5k+ slice as specified above.

## Honest scope

Everything here is verified on CPU with the LT2 prototype and tiny stand-ins
(22 tests: extraction against an unrolled manual capture, delta math against
the first-order formula, budget/FP16 gates, sweep mechanics on a toy GDN,
gate logic on stubs, and the end-to-end battery on a random-init LT2 — which
is allowed to honestly fail its paired gate). Measured effects on real
looped models and real Qwen4-GDN checkpoints (upper DLA window, layers
28..38 per `qwen4_dla.py`) are the follow-up lane, on the machine that owns
them; the gates run unchanged there.
