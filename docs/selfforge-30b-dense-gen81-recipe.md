# SelfForge-30B-Dense Gen-8.1 recipe

Gen-8.1 catalyzed finetuning applied to **SelfForge-30B-Dense** (MuseGlimmer text
stack: 52 layers, hidden 6656, 32 attention heads / 2 KV heads, head_dim 128,
1M max position, hybrid attention — 13 full-attention + 39 sliding-attention
layers at window 2048; published F16 artifact 55.73 GB on
`joshuaswarren/SelfForge-30B-Dense`). The training pipeline is
`scripts/gen81_train.py` (PR #188, docs/gen81-catalyst-trainer.md); this recipe
fixes the shapes and the shipping targets for the 30B-Dense line, and makes the
shipping gate machine-checked (`scripts/gen81_30b_targets.py`).

## Stages

1. **Catalyst** — `gen81_train.py catalyst --post <30B-Dense-Gen8.1-BF16>
   --corpus pretrain_like.jsonl --cache cache/`, the pretraining-like corpus at
   4096 tokens per the reference recipe, rank 64 / alpha 128. The catalyst is
   content-addressed in `cache/`, so every later data set reuses it.
2. **Task** — `gen81_train.py task --post <30B-Dense-Gen8.1-BF16>
   --catalyst-adapter <path from stage 1> --corpus task.jsonl --retained
   retained.jsonl`, 2048 tokens, cosine schedule. Attempt groups ride in the
   same rows: path credit weights the positives, one listwise softmax scores
   the group (`--tau 10`), judged failures never train as positives.
3. **Merge** — the trainer writes `sim/`, `sim-ft/`, `fisher.safetensors` and
   the masked `merged/lambda-*/` sweep through `catalyst_merge` (WB #304);
   `scripts/four_axis_retention_gate.py` picks the candidate.
4. **Quantize** — the six targets below, from the gate-winning merged export.
5. **Evaluate** — the gate: ≥ 1,200 clean eval rows, 0 DeepSWE regressions.

## Quant targets

QAD is the recipe's name for the **imatrix-calibrated I-quant builds**
(IQ3_XXS / IQ2_XXS): llama.cpp refuses an interior matrix on those types
without `--imatrix`, and the calibration file is what separates a QAD build
from a blind one — every QAD artifact ships a `*.quant.json` sidecar naming
its calibration imatrix, and `verify` refuses the build without it. (The
"QAD" label was specified without an in-repo definition; this is the expansion
this recipe fixes, chosen to match the existing GSQ-RCO/Atomic-Dynamic
conventions of requiring calibration provenance on I-quants.)

| target | kind | ~size | serve tier | build |
|---|---|---|---|---|
| Q8_0 | GGUF | 28.2 GB | M5 Max 64 / Studio 96+ — near-lossless reference | `llama-quantize Q8_0` on the merged BF16 export |
| NVFP4 | MLX pack | 15.7 GB | the mlx-serve runner (`serve_mlx.sh`, harbor-hf-jobs) — fp4 blocks + fp8 scales | `mlx_lm.convert --quantize nvfp4` |
| Q4_K_M | GGUF | 16.9 GB | M5 Max 64 / Studio 96 — the llama.cpp workhorse (the published Gen7 build is this shape) | `llama-quantize Q4_K_M --imatrix` |
| UD-Q4_K_XL | GGUF | 17.5 GB | dynamic unsloth layout, a notch above Q4_K_M | unsloth UD-Q4_K_XL, imatrix-calibrated |
| QAD-IQ3_XXS | GGUF | 11.1 GB | M5 Pro/Max 32-48 tier (Gen7 IQ3_XXS is 11.14 GB) | `llama-quantize IQ3_XXS --imatrix` + sidecar |
| QAD-IQ2_XXS | GGUF | 8.9 GB | M4 Pro/Max 24-32 tier | `llama-quantize IQ2_XXS --imatrix` + sidecar |

Sizes are planning bounds derived from the F16 artifact and the published Gen-7
builds — treat them as windows, not promises; a build that lands outside its
window needs a `--overrides` JSON and a line in this recipe saying why.

```sh
python3 scripts/gen81_30b_targets.py plan
python3 scripts/gen81_30b_targets.py verify --artifacts out/quant/
```

`NVFP4` is the pack the **Apple Silicon / MLX runner** claims leaderboard rows
with: served by `mlx-serve` (`scripts/serve_mlx.sh` in NielsRogge/harbor-hf-jobs),
which loads NVFP4 packs at their stored width and records the row's exact
`min_unified_gb` memory bound. The GGUF targets serve through `llama-server`
(`serve_llama.sh`) on the GPU jobs.

## Eval gate

```sh
python3 scripts/gen81_30b_targets.py gate --rows eval/ledger.jsonl \
  --baseline eval/baseline.jsonl
```

The gate refuses when either arm fails:

- **≥ 1,200 clean eval rows** — the campaign's eval ledger, one row per scored
  task (`{"suite", "task_id", "reward", ...}`), after the hygiene screens
  (rows flagged `contaminated` or errored don't count; the screens are WB
  #303's zero-support and contamination audits). The intended population is
  the full eval matrix — every quant target × suite × task, DeepSWE-113,
  PLE-29 and the specialist-pairs recall harness — accumulated across the
  campaign's runs, not a single server run.
- **0 DeepSWE regressions** — paired by task id against the baseline ledger
  (`--baseline`, the Gen-7 reference rows), one attempt per task: any DeepSWE
  task scoring below baseline is a regression and refuses the gate. So is a
  task that ran and never got a usable score (an error, or a reward that is
  not a finite number). The gate also refuses when no task was scored in both
  ledgers. Tasks only one side ran are not regressions; `deepswe_not_run`
  counts the baseline tasks the candidate has no score for.

A candidate that fails the gate does not ship, whatever its aggregate score:
the recipe optimizes for "no target-tier got worse" before "the mean went up".
