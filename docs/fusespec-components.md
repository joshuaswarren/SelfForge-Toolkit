# FuseSpec components for the speculator recipes (Workbook #328)

`scripts/fusespec_components.py` adds three parts of FuseSpec
([arXiv:2612.37709](https://arxiv.org/abs/2612.37709)) to the DFlash2 and LiteTree
recipes. It is off by default. Turn it on with `--fusespec`, or in Python:

```python
recipe.fusespec = fusespec_components.FuseSpecOptions()
```

| Part | Paper | What it does |
|---|---|---|
| `draft_tail_carry` | Eq. 16 | Starts the next block's overlapping slots from the previous draft's top-64 token mixture instead of `[MASK]`. No parameters, no gradient. |
| `BigramCorrectionHead` | Eq. 10, Table 7 | Rescores the draft's top-256 tokens from the drafting state and the token chosen just before. Trains in FP32. |
| `two_round_loss` | Eq. 12-13, Suppl. B.1.3 | `2.7 TV + 0.3 CE` with `exp(-j/7)` position weights, pooled over both draft rounds. |

`demo_two_rounds` shows the training order: draft, correct, accept, carry, draft
again, one backward pass.

## What changes in the recipes

- **The loss is replaced, not added.** DFlash2 drops D-PACE CE. LiteTree drops
  `w_ce`, `w_tv` and `loss_decay_beta`. Both would weight positions twice.
- **`j` is 0 at the first draft slot.** DFlash2 rows start each block with an
  anchor and LiteTree rows do not. `recipe.block_layout()` gives the right layout.
- **Memory.** The LiteTree receipt counts both rounds, the head and the gathered
  embeddings. All three presets stay inside the 17 GiB budget.

## Head size

The head has `768 H + 262,913` parameters for hidden size `H`. This gives the
paper's 2.43M, 3.41M and 4.20M at `H` = 2816, 4096 and 5120. At `H` = 2048
(Qwen4-35B-A3B) it is 1.84M.

## Draft LoRA guardrail

The paper drafts with a rank-512 LoRA on the verifier: 370M-990M parameters,
trained through the whole backbone. These recipes train a separate draft model
and need no adapter. If you set `draft_lora_rank`, it must be **32-64**, on the
attention projections only. LiteTree also asks for `capture_mode="resident"`, the
verifier's size in `resident_target_gib`, and a `memory_budget_gib` that holds it.

## Limits

- Nothing has been trained with this yet. The paper reports a gain of 0.06
  accepted tokens per pass for the carry (4.78 to 4.84, Qwen3-8B at 16K and 32K),
  measured on its own design, not on a separate draft model.
- The `--fusespec-*` flags need a trainer that implements them. Upstream
  `speculators` and Model-Optimizer do not.
- `build_litetree` takes one row of scores per depth, so it cannot use bigram
  scores yet: they depend on the parent token.
- The row-gated fused pass, the micro-verifier and its BCE loss are not included.

## Tests

- `pytest tests/test_fusespec_components.py`: the parts against the paper's equations.
- `pytest tests/test_fusespec_wsp_stress.py`: training on toy problems with a known
  answer, chained rounds, boundary shifts, half precision and slots without
  supervision. It also checks that a draft trained before a WSP edit of its
  verifier goes stale exactly where the edit changed an answer: retrain the draft
  after an edit.
