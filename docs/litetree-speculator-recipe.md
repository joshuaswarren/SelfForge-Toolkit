# LiteTree speculator recipe for Gen-7 (P0 #15060)

`scripts/litetree_speculator_recipe.py` packages a decoupled cached
dual-context online T=1.0 speculator distillation + SWA/EMA LiteTree recipe
for SelfForge Gen-7 verifiers on DGX Spark and M5 Macs, inside a
**17 GiB/GPU** training budget. All ported pieces come from Apache-2.0
upstream work; nothing downloads a checkpoint.

## What each knob names

| Phrase | Meaning | Upstream (Apache-2.0) |
|---|---|---|
| **decoupled** | The draft never re-encodes the prompt and keeps its own cache contract; the verifier stays frozen and is never replicated per rank | Model-Optimizer DFlash/LiLiCorr streaming mode (PR #2589) |
| **cached dual-context** | Block queries attend to (1) the *cached* frozen-target hidden states as K/V context and (2) bidirectionally inside their own block | `hf_dflash.py`, arXiv:2608.20530 §3 |
| **online T=1.0** | Train on the verifier's own temperature-1.0 samples; the TV term *is* the T=1 acceptance probability `sum_s prod_{j<=s}(1 - TV(p_j,q_j))` | Model-Optimizer PR #3765 |
| **SWA/EMA** | EMA shadow (decay 0.999) during training + uniform tail average of the last 5 checkpoints | speculators/SoloSpec pipeline |
| **LiteTree** | Pending token + 7 drafts arranged as an 8-node best-first tree in the same 8 target rows a 7-token chain uses; correlator-as-scorer default (no extra tree head training) | vllm PRs #71962, #73140 |
| **17 GiB/GPU** | `validate()` fails closed when `estimate_train_memory_gib` exceeds the budget; cached capture keeps a 35B-A3B verifier off the training GPU entirely | — |

## Recipe card

```bash
python3 scripts/litetree_speculator_recipe.py --preset gen7-35b-spark \
    --emit-json /tmp/recipe.json --emit-yaml /tmp/run.yaml
python3 scripts/litetree_speculator_recipe.py --demo-loss --demo-tree
```

| Knob | Spark | M5 | 9B |
|---|---|---|---|
| Verifier | SelfForge-35B-Gen7 | SelfForge-35B-Gen7 | SelfForge-9B-Gen7 |
| Draft layers / budget | 3 / 450M | 3 / 450M | 4 / 300M |
| Block / tree | 8 (anchor+7) / 8 nodes | same | same |
| `batch_anchors` | 64 | **48** | 96 |
| Estimated total | **7.48 GiB** | 7.41 GiB | ~7.5 GiB |

Loss pair: `0.1·CE(dflash_decay β=2.0) + 0.9·TV(T=1 acceptance)` —
CE teaches the marginals, the TV term prices exactly what temperature-1
serving accepts.

Memory receipt (spark preset): params+grads 1.68, optimizer trio 5.03,
cached hidden states 0.001, activations 0.014, logits buffers 0.76,
resident target **0.0** → 7.48 GiB. The `capture_mode="resident"` knob
adds `target_weight_gib` honestly for small verifiers.

Resident capture needs the verifier's size in `resident_target_gib`; the recipe
refuses to run without it. `--fusespec` switches to FuseSpec's two-round training:
see [fusespec-components.md](fusespec-components.md).

## LiteTree serving contract

`build_litetree` is best-first over per-row top-K candidates scored by
`correlator_child_scores` (log-softmax of the correlator transition — the
candidate's own log-prob is an input already, so it is *not* added again,
per #73140). `tree_ancestry_mask` gives the one-pass verification mask;
`litetree_accepted_tokens` is the lossless walk (deepest matching path,
mismatch commits the verifier's own sample as the bonus token).

Static card: `configs/litetree-gen7-35b-spark.yaml` (emitted by the script).

## Tests

```bash
pytest tests/test_litetree_speculator_recipe.py   # 27 tests, CPU only
```
