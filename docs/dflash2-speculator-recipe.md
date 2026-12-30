# DFlash2 3-layer speculator recipe (Workbook #76)

`scripts/dflash2_speculator_recipe.py` packages the RedHatAI DFlash2 training
recipe from Apache-2.0 [`vllm-project/speculators`](https://github.com/vllm-project/speculators)
for SelfForge-35B / Gen-6 verifiers:

| Knob | SelfForge default |
|------|-------------------|
| Draft depth | **3** layers (~385M params budget) |
| Optimizer | **Muon** @ **3e-3** (+ AdamW group @ **6e-4**) |
| Unary loss | **CE** + **D-PACE** per-position weights |
| Draft quant | **FP8_BLOCK** with BF16 keep-list for `conv.kernel_projection`, selector, norms |
| Verifier taps | configurable `tap_layer_ids` (+ optional final layer) |

## Usage

```bash
# Receipt + speculators-oriented YAML
python3 scripts/dflash2_speculator_recipe.py --preset selfforge-35b \
  --emit-json /tmp/recipe.json \
  --emit-yaml /tmp/run.yaml

# CPU D-PACE smoke
python3 scripts/dflash2_speculator_recipe.py --demo-loss
```

Wire into online training (after `speculators prepare-data` + `launch_vllm.py` with the **same** `--target-layer-ids`):

```bash
python -m speculators.train $(python3 -c "
import subprocess, sys
from pathlib import Path
sys.path.insert(0, 'scripts')
import dflash2_speculator_recipe as d2
r = d2._recipe_for_target('selfforge-35b')
print(' '.join(r.speculators_cli_argv(data_path='./output', save_path='./ckpt')))
")
```

Static card: `configs/dflash2-selfforge-35b-3l.yaml`.

A looped verifier (`glm_loop`: `loop_prelude_layers`, `loop_layers`,
`loop_cycles`, `loop_coda_layers`) takes taps as execution slots after the loop,
not physical layers. GLM-5.4: 26 + 2*28 = 82 slots before the coda, so the taps
run 82..106 - 82 is the committed loop output entering the coda, 106 the
residual stream before the final norm (`Inferact/GLM-5.4-DFlash2`,
`glm_loop_taps(82, 24)` gives the five DFlash-2 streams). A KV bridge reads
stored layers instead, so with a looped verifier `kv_bridge` needs explicit
`kv_bridge_tap_layer_ids`.

`--fusespec` switches to FuseSpec's two-round training: see
[fusespec-components.md](fusespec-components.md).

`--omegaloop` enables the Baidu OmegaLoop path (`scripts/omegaloop_components.py`,
[arXiv:2612.35519](https://arxiv.org/abs/2612.35519), WB #374):

- **Uniform first-pass KV context (`PerPassKVCache.first_pass_view`)**: each core
  pass keeps its own KV cache, and the single-loop drafter reads only detached
  pass-1 KV (prelude, pass-1 core, and pass-1 coda) so committed and draft tokens
  stay depth-uniform across any target depth $k_\star$.
- **0.70% stop-gradient attention-only MTP drafter (`OmegaLoopMTPDrafter`)**:
  shares the backbone's frozen embeddings, RMSNorms, FFN/MoE, and readout via
  detached weights; trains only its own attention projections and $M-1$ learned
  mask embeddings with asymmetric next-token draft alignment and
  `omegaloop_mtp_loss`.
- **FLOPs-aligned stratified loop training (`stratified_loop_step`) & lossless
  ASD (`aggressive_speculative_decode`)**: distributes each batch across depths
  $1 \dots K$ at exact baseline core-pass cost (default `28, 16, 12, 8` for
  $B=64, k_{\text{fix}}=2$) and accelerates inference with shallow-gated
  multi-block drafting and exact joint deep verification.

```bash
# CPU OmegaLoop smoke (0.70% stop-grad drafter + stratified step + lossless ASD)
python3 scripts/dflash2_speculator_recipe.py --omegaloop --demo-loss

# Matched CPU benchmark (stratified vs fixed-depth NLL, Pass-1 vs final-loop KV, ASD ABBA)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 scripts/bench_omegaloop.py
```

## FP8_BLOCK BF16 ignore list

Regex patterns in `fp8_block_bf16_ignore_patterns()` keep dynamic conv
`kernel_projection`, the candidate selector bilinear head, and RMSNorm paths in
BF16 while block-quantizing the remaining draft weights.

## Tests

`pytest tests/test_dflash2_speculator_recipe.py`
