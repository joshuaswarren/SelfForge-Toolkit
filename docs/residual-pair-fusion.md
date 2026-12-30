# Fuse an RL LoRA into the fp16 pair of a 2- or 3-bit model

`scripts/residual_pair_fusion.py` adds a trained adapter to a 2- or 3-bit model without touching the
quantized weights.

An RL adapter changes the weights very little. ANEMLL measured 0.1-0.2 % per weight for one RL
adapter on Qwen3.8-27B, where the 3-bit quantization error is 21-42 %
([Forge 0.3 notes](https://github.com/Anemll/anemll-forge/blob/main/docs/RELEASE_NOTES_v0.3.md)).
Merge such an adapter into the quantized weights, quantize again, and every code rounds back to
where it was: the adapter is gone.

Some 2- and 3-bit models carry a small fp16 low-rank pair beside each quantized matrix `Q`, to
correct part of its error. That pair has the precision the codes lack, so the adapter goes there:

```
before:  y = Q x + U (D x) + scale * B (A x)
after:   y = Q x + U' (D' x)
```

A model without a pair gets one that holds the adapter alone.

## Commands

```bash
python3 scripts/residual_pair_fusion.py \
    --base model-3bit --residual pair --adapter rl-lora --out fused

# later, or on another machine: is this still the base the pair was made for?
python3 scripts/residual_pair_fusion.py --verify --base model-3bit --out fused
```

| Input | Format |
|---|---|
| `--base` | safetensors in the MLX affine layout, `quantization` in `config.json`. Only read, never written |
| `--adapter` | a PEFT LoRA (fp16, bf16 or fp32). `use_rslora`, `rank_pattern` and `alpha_pattern` are followed |
| `--residual` | optional: the model's fp16 pair, as a PEFT LoRA with scale 1 |

`--out` gets a PEFT adapter with scale 1 and `residual_pair_fusion.json`, the receipt. Load it on
the quantized base only. It also corrects that base's quantization error, so on the full-precision
model it is wrong, and `base_model_name_or_path` names the quantized one for that reason.

## Rank

By default nothing is lost: `U' = [U | B]` and `D' = [D ; A]`. The old pair is kept bit for bit, and
only the adapter's factors are rounded to fp16. The rank grows by the adapter's, and so do the
pair's memory and its share of the compute.

`--rank` caps it, for a runtime with a fixed rank. The tool then takes the best pair of that rank
(a truncated SVD of the sum, computed on small matrices). This is where an adapter gets lost: the old
pair is hundreds of times larger, so the best small pair is mostly the old one. The tool measures
that and refuses the fusion when a layer gets more than `--max-error` (default 10 %) of the adapter
wrong.

ANEMLL reaches a fixed rank another way: it starts from such a truncation and then trains the pairs
by distillation. This tool does not train.

## Two numbers per layer

| Receipt field | Meaning |
|---|---|
| `error` | norm of (fused pair - old pair - adapter), divided by the norm of the adapter's change |
| `retention` | how much of the adapter's change is left, along its own direction. Never below `1 - error` |

## What is refused

Nothing is written unless every layer passes.

- **Base:** a layer the adapter needs that is not 2- or 3-bit affine, codes whose width does not
  match the config, scales or biases of the wrong shape or with NaN, or any file that changes while
  the tool runs.
- **Adapter:** DoRA, trained biases, extra modules, a rank or alpha that disagrees with the tensors,
  NaN, a layer the base does not have, or no change at all.
- **Residual pair:** anything but fp16 with scale 1.
- **Result:** a value outside the fp16 range, or an error above the limit.

`--verify` compares the base and the fused pair with the SHA-256 values in the receipt.

## Not covered

- Tested on small CPU tensors. No real model has been fused or evaluated with this tool.
- `error` and `retention` compare weights, not answers. Run the held-out evaluation before you ship
  a fused pair.
- Mixture-of-experts layers that keep all experts in one 3-D tensor are refused.

The idea is from ANEMLL Forge 0.3 (MIT). This is a separate implementation; no code was copied.
