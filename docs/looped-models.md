# Looped models: depth distillation and quantization

A looped model runs one block of layers several times per token with the same
weights. Two tools here follow NVIDIA's Dory2.0 4B release of December 22, 2026.
Neither has been run on a real looped model yet: the tests use the small LT2
prototype in `scripts/lt2.py` and NVIDIA's published tensor list.

## Depth distillation

`scripts/depth_distill.py`. The model at more loops teaches the same model at
fewer. The student samples an answer at loop count `k`, the teacher scores
every token, and `log p_teacher - log p_student` is that token's advantage.

```python
import depth_distill as dd

hidden = lambda ids, loops: model.forward_hidden(ids, n_loops=loops)
frozen = dd.FrozenTop(model, hidden, max_loops=4, probe_ids=probe)

for step, prompts in enumerate(loader):
    k = 1 + step % 3
    ids, labels = dd.sample(model, hidden, prompts, k, 512, eos_id=eos)
    loss, stats = dd.depth_distill_loss(model, frozen, ids, labels, k, audit=audit)
    loss.backward(); optimizer.step(); optimizer.zero_grad()
    if step % 100 == 0:
        frozen.verify()          # raises if a shared base weight changed
```

`audit` is a `mopd.TeacherAudit` for the full-depth model. It is required,
because a model that learned to exploit its reward would teach that too.

| Option | Choices |
|---|---|
| `schedule` | `top` (default): every student learns from the frozen deepest model. `ladder`: each learns from the next loop count up, and only the deepest teacher is frozen. **`ladder` is what NVIDIA trained.** |
| `divergence` | `sampled` (default): the published policy-gradient step. `reverse_kl`, `forward_kl`, `jsd`: the exact divergence over the whole vocabulary. `reverse_kl` has the same expected gradient per token as `sampled`, without sampling noise. |

We have not compared the two schedules. NVIDIA reports its 13-benchmark average
rising 4.8 points at one loop and 0.5 at four with `ladder`.

**Memory.** `FrozenTop` copies only the trainable weights. With LoRA that is the
adapter, so no second model or GPU is needed. With full fine-tuning it is a
whole extra copy of the weights.

**Differences from NVIDIA's description.** `mopd_loss` clips advantages at ±5;
the post mentions no clip. Pass a large `clip` to turn it off.

## Quantization

### What NVIDIA's search kept

`quantization_allocation.json` in the 3.5 GB NVFP4 release (`searched-3p5gb`)
lists a format for all 774 tensors. It does not protect the whole looped block.
Tensors kept at 8 bits or more:

| Projection | Input block | Looped block | Output block |
|---|---:|---:|---:|
| `q_proj` | 1/8 | **13/14** | 5/7 |
| `o_proj` (attention) | 1/2 | **3/3** | 0/1 |
| `out_proj` (GDP) | 3/6 | **8/11** | 4/6 |
| `up_proj` | 0/6 | 5/10 | 1/7 |
| `k_proj` | 2/8 | 5/14 | 0/7 |
| `v_proj` | 1/8 | 3/14 | 1/7 |
| `down_proj` | 0/6 | 2/10 | 0/7 |

### The rule

`loop_quant.protection` holds two groups at `Q8_0`:

| Group | Tensors | Share of matrix weights | NVIDIA kept at 8+ bits |
|---|---:|---:|---:|
| query and output projections inside the loop | 28 | 5.4% | 86% |
| tensors that steer the loop (conditioning, seam, state update) | 235 | 5.0% | 69% |
| everything else | 203 | 89.7% | 36% |

The planner then spends what is left of the same size budget on the rest:

```bash
python3 scripts/rco_recipe.py plan --gguf model-bf16.gguf --bpw 3.25 \
    --loop-config config.json --plan-json plan.json --tensor-type-file types.txt
```

`--loop-config` is the model's `config.json` with `n_input_layers`,
`n_recurrent_layers`, `n_output_layers` and `n_recurrent_loops`. Without it no
loop rule applies. A `glm_loop` config (GLM-5.4: `loop_prelude_layers`,
`loop_layers`, `loop_cycles`, `loop_coda_layers`) is read the same way; its
damp gates, indexer norms and noaux_tc router are then protected, matching the
quantization_config z.ai ships. So are both halves of its query projection
(`q_a_proj`, `q_b_proj`) inside the loop. The MTP layer after the coda belongs to
no region, and the indexer runs in the first cycle only, so neither counts in the
imatrix depth check.

On Dory2.0's tensor shapes at 3.25 bits per weight, both plans come to 1.344 GB.
The loop-aware one holds 263 tensors at `Q8_0` and pays by moving 44 others down
to `IQ2_XXS`, against 10 in the plain plan. It took 4.5 minutes on a busy CPU.
These are plans only; we have not built or scored either file.

### Check the imatrix

An imatrix collected at one loop looks normal but has never seen the later
passes. A shared tensor is counted once per pass, so the counts show the depth:

```bash
python3 scripts/loop_quant.py --config config.json --imatrix model.imatrix.gguf
```

It exits 1 when the looped tensors were not seen `n_recurrent_loops` times per
token. If you serve several loop counts and combined one run per count, pass
the token-weighted average with `--passes`.

## Limits

- The rule comes from one model at one size. NVIDIA's search also mixed 4-bit
  and 8-bit formats, while our planner fills the rest with 2-bit and 3-bit types.
- No quality measurement backs the rule on our side.
- The imatrix check assumes llama.cpp counts a shared tensor on every pass. We
  tested it on imatrix files we generated, not on one from a real looped model.
- `FrozenTop` swaps weights in place, so it does not work when FSDP or
  DeepSpeed shards them.
- No trainer in this repo calls depth distillation yet.

## Sources

- [Dory2.0 4B release post](https://research.nvidia.com/labs/nemotron/dory2.0/)
- [NVFP4 release with the allocation file](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4)
- [llama.cpp Dory 2.0 support](https://github.com/ggml-org/llama.cpp/pull/32766), for the GGUF tensor names
