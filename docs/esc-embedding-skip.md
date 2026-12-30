# Zero-init Embedding Skip Connections (Workbook #330)

`scripts/esc_skip.py` adds Embedding Skip Connections (ESC) to a pretrained
model without changing what it computes, and measures which layers would use
them before anything is trained.

ESC comes from *Residual Stream Expansion in Practice: Costs, Trade-offs, and
Embedding Skip Connections* (Abreu, Pagnoni, Fazel-Zarandi, Lewis, Bhosale,
Gonugondla, Rajput, FAIR at Meta, [arXiv:2612.36000v1](https://arxiv.org/abs/2612.36000)).
The paper released no code; this is written from the paper alone. ESC adds the
normalized token embedding to the residual stream before every layer after the
first, through one learned scalar per layer:

```
e = RMSNorm_E(u)              u: the token embedding; one norm shared by all layers
h(0) = alpha_0 * u
h(l) <- h(l) + alpha_l * e    l = 1 .. L-1, before the layer's sublayers
```

With `n` residual streams (the paper's mHC and Gated Residual sections) there
is one scalar per layer and stream: `h_i <- h_i + alpha_{l,i} * e`.

## What is different here

The paper trains from scratch and starts every scalar at 1. A model that is
already trained has no use for a shortcut of that size on its first step, so
here every parameter starts at zero and zero is the pretrained model:

| Parameter | Shape | Meaning | Paper |
|---|---|---|---|
| `alpha` | `[L-1, n]` | the shortcut scalar of layer `l`, stream `i` | `alpha_l`, starts at 1 |
| `scale_delta` | `[n]` | the embedding scale is `1 + scale_delta` | `alpha_0`, starts at 1 |
| `gain_delta` | `[d]` | the shortcut norm's gain is `1 + gain_delta` | `RMSNorm_E`'s gain |

- An untrained ESC returns the base model's logits exactly. The tests compare
  them with `torch.equal` in FP32, FP64 and BF16, with and without gradients,
  in train and eval mode, and through a cached greedy decode.
- Weight decay pulls every parameter toward the pretrained function.
- The gradient of `alpha` at zero is not zero, so training starts on the first
  step. The gradient of `gain_delta` is exactly zero until some `alpha` has
  moved, because the gain only ever multiplies `alpha`. It follows one step
  later.

Whether a zero-init ESC helps a post-trained model is not known. The paper's
result (the baseline's loss with about 11% fewer training FLOPs) is for models
trained from scratch with the shortcut present from the first step.

## Use

```python
import esc_skip

esc = esc_skip.attach(model)              # hooks only; the model's weights are untouched
optimizer = torch.optim.AdamW(adapter.parameters() + list(esc.parameters()), lr=1e-4)
...
esc.save(out_dir)                         # esc_model.safetensors + esc_config.json
esc = esc_skip.load(model, out_dir)       # on a fresh copy of the same model
```

`attach` finds the decoder's layer list and the token embedding by itself for
the usual layouts and takes the stream count from the config's `hc_count`;
`layers=`, `embedding=` and `streams=` override each. The parameters live
outside the model, so `model.requires_grad_(False)` and `attach_lora` leave
them trainable and `save_pretrained` does not write them.

What ESC would add to a model, from its `config.json` alone:

```
python3 scripts/esc_skip.py plan --config MODEL/config.json
```

| Model | Layer modules | Streams | Runs of a layer per token | Shortcut scalars | All parameters |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B (40 layers, `hc_count` 4, width 2048) | 40 | 4 | 40 | 156 | 2,208 |
| Qwen4-27B dense, community upcycle `gxunda/Qwen4-27B-Upcycle-PLE` (64 layers, `hc_count` 4, width 5120) | 64 | 4 | 64 | 252 | 5,376 |
| GLM-5.4 (`glm_loop`: 26 prelude, 28 looped twice, 24 coda, width 6144) | 78 | 1 | 106 | 77 | 6,222 |

There is no official Qwen4-27B release. The pruned community model
`ManniX-ITA/Qwen4-27B-A3B-Coder` keeps the 35B-A3B trunk, so its plan is the 35B row.

## The diagnostic

```
python3 scripts/esc_skip.py diagnose --model MODEL --corpus rows.jsonl --out receipt.json
```

`--layers`, `--embedding` and `--streams` are `attach`'s arguments of the same
names, for a model whose layer list or token embedding is not found by itself.
`rows.jsonl` holds rows as `gen81_train.py` reads them (`messages` or `text`).
The command loads the model as the trainer does, attaches a zero-init ESC,
proves on two examples that the loss with the hooks equals the loss without
them, and then takes one backward per example. The receipt
(`selfforge-esc-diagnostic/1`) lists for every layer after the first, per
stream:

- `grad`: the gradient of the mean token loss with respect to `alpha`. To
  first order, a shortcut of size `s` changes the loss by `s * grad`.
- `stream_rms`: the RMS of the stream entering the layer. The normalized
  embedding has RMS 1, so `alpha = stream_rms` is a shortcut as large as the
  stream itself. Pretrained streams are often much larger than 1; this number
  says what learning rate `alpha` needs.
- `sensitivity = grad * stream_rms`: the loss change per stream-sized
  shortcut. This is the number to compare layers by, and `ranking` sorts the
  layers by its largest absolute value.
- `cosine`: the cosine between the stream and the embedding, a measure of how
  much of the token the stream still carries at that depth.

It also reports the gradient of the embedding scale and confirms that the
norm gain's gradient is exactly zero. Everything is first order: it says where
a shortcut would start to move and how fast, not where training ends.

## Looped models and stream layouts

- **Qwen4** keeps `hc_count` gated residual streams side by side in the last
  dimension, so the stream entering a layer is `hc_count * hidden_size` wide.
  Each stream gets its own scalar. A wrong stream count is refused at the
  first forward.
- **GLM-5.4** (`glm_loop`) runs its loop region once per cycle with the same
  weights. A scalar belongs to a layer module, like every other weight of a
  looped layer: the module adds its shortcut on every cycle and the scalar's
  gradient is the sum over the cycles. `transformers` has no `glm_loop` class
  yet, so the plan is checked against GLM-5.4's published region sizes and the
  forward behavior on a small decoder of the same shape in the tests.
- The embedding scale multiplies the first layer's input. That is the token
  embedding in a rotary model such as these two. If the first layer is inside
  the loop the scale would be applied on every cycle, so `attach` refuses it;
  pass `embedding_scale=False`.

## With the Gen-8.1 trainer and GRPO

`gen81_train.fit` takes the ESC parameters next to its LoRA's:

```python
gen81_train.fit(model, adapter.parameters() + list(esc.parameters()), windows, credit, ...)
```

The listwise scoring pass, the forward-determinism check and the Fisher pass
all run through the hooks; a zero-init ESC leaves the Fisher values unchanged.
A GRPO step built from `gated_erl.masked_grpo_loss` trains it as well. A group
with no reward spread has zero advantages, gives ESC an exactly zero gradient
and leaves it at zero, weight decay included.

`gen81_train.py` has no `--esc` flag, on purpose: its task stage ends in
`catalyst_merge`, which transplants weight differences, and a trained ESC is
not a weight difference (see Limits).

## Limits

- Nothing has been trained with this on a real model. The tests use a real
  tiny Qwen4 built from its config and a small looped decoder.
- A trained ESC cannot be merged into a checkpoint: it is a new term in the
  forward pass. `catalyst_merge`, adapter souping, GGUF and MLX export do not
  carry it, and no serving stack here applies it. Until one does, a trained
  ESC is a research artifact and the diagnostic is the usable part.
- The shortcut reads the embedding with a stop-gradient. Every trainer here
  freezes the base model, so nothing changes for them; a run that trains the
  embedding table would not get the gradient the paper's shortcut gives it.
- A BF16 stream rounds small changes away. On a random normal stream, a
  shortcut of 1% of the stream's RMS arrives whole, one of 0.3% at 93% and one
  of 0.1% at 52%. An embedding scale within 0.0019 of 1 does nothing. AdamW
  moves a parameter by about `lr` per step, so the Gen-7 preset's 2e-5 over
  150 steps reaches about 0.003. Give the ESC its own parameter group with a
  larger `lr`; `stream_rms` in the diagnostic says how large.
- The model must be called with `input_ids`. A call with `inputs_embeds` is
  refused, because there is no token embedding to normalize.
- Call the model you attached to. A call that enters below it, such as
  `model.model(input_ids)`, still gets its own embedding: when the first
  layer runs again, it takes the one lookup made since a layer last ran. That
  also holds after a forward that failed. An embedding that was stored for a
  forward and read by no layer is dropped when the decoder is given new token
  ids. What the attached model looks up
  after its layers, as a multi-token prediction head does, is dropped when
  its forward ends, so it is never taken for the next prompt. With two
  lookups since a layer last ran, the call below is refused, because the
  token embedding cannot be told apart. That is a head inside the module
  that was called, a read of the table by other code, or a second read
  before the first layer. `esc.reset()` before the call avoids the question.
  The same call with `inputs_embeds` is not detected and reuses the previous
  forward's embedding when the shapes match.
- `esc_skip.attached(model)` returns the ESC of a model, for code that did
  not keep what `attach` returned and needs to `remove()` it. A PEFT wrapper
  and the model inside it give the same one, and neither takes a second.
- `copy.deepcopy(model)` copies the ESC with the model: `attached(copy)` is
  its own, with its own parameters. A copy starts enabled and between two
  prompts, also when it is made inside `disabled()`.
- PEFT's `disable_adapter()` turns off the LoRA only. A reference that has to
  be the base model needs `esc.disabled()` as well.
- `load` refuses a saved config whose fields are not of the type `save`
  writes. `bool("false")` is true, so a hand-edited `"embedding_scale":
  "false"` would otherwise attach the scale.
  It also refuses a tensor that is not floating point or is not finite in the
  parameter's own type, and an `eps` outside float32's normal range.
- A `glm_loop` config must name its loop regions. Without them it would be
  planned as a model that runs every layer once.
- With gradient checkpointing on, the backward has to run before the next
  forward, as it does in `gen81_train.fit`: a checkpointed layer replays its
  shortcut from the embedding of the latest forward.
- `fit`'s default Gen-8 optimizer keeps Adam's second moment in FP16 at a
  1,024x scale. For a gradient below about `1.7e-4` that buffer rounds to zero
  between steps, and the parameter then takes larger steps than under plain
  AdamW. `fit` divides gradients by the window's token count, so ESC's few
  scalars can fall under that line; pass `gen8=False` for a run where it
  matters. This is a property of that optimizer, not of ESC, and is not
  changed here.
- A model that adds position embeddings before its first layer gets those
  scaled by the embedding scale too; pass `embedding_scale=False` there.
- Mixed-modality inputs: for an image placeholder the shortcut carries the
  placeholder token's embedding, not the image feature.
- The ESC parameters live on the token embedding's device. When accelerate
  keeps that table on disk, or in the memory of another device, its weight is
  a placeholder with a shape and no values. The parameters then live where
  the table runs. Any other weight on disk, an n-gram table among them,
  changes nothing for ESC. This is tested on a CPU with the table on disk,
  and not with a GPU.
- `embedding=` must name the table the tokens are looked up in. A table that
  is first read inside a layer, as Qwen4's n-gram tables are, is refused at
  the first forward.
- Qwen4 saves each n-gram table as `split_ngram_parts` shards. ESC is in
  neither the state dict nor the checkpoint: `save_pretrained` under a trained
  ESC writes the base model, and `esc.save` writes the ESC.

## Tests

- `pytest tests/test_esc_skip.py`: the plan for the published Qwen4-35B-A3B,
  27B and GLM-5.4 configs, tiny Qwen4 models with full-attention and PLE layers
  and without experts, zero-init
  identity, the hooks against the paper's equations and their gradients
  (including central differences in FP64), looped layers, gradient
  checkpointing, save and load, the diagnostic and both commands.
- `pytest tests/test_esc_edge_cases.py`: a call below the attached model
  after a forward that did not finish, saved configs with fields of the wrong
  type, layer counts no model has, two loop namings that disagree, and
  `diagnose --embedding`.
- `pytest tests/test_esc_stray_lookups.py`: a call below the attached model
  after a lookup that is no token embedding (a head after the layers, a read
  of the table outside any forward), one checkpoint around the whole stack,
  and a call below on a tiny Qwen4.
- `pytest tests/test_wb330_338_failure_injection.py`: a forward that dies at
  any module, a save that stops at any file call, and a GRPO step with a LoRA,
  an ESC and an expert budget that dies anywhere and is taken again.
- `pytest tests/test_esc_gen81_grpo.py`: `gen81_train.fit` with a LoRA and ESC
  together under both optimizers, the listwise pass, the Fisher pass, and GRPO
  steps with plain and probability-weighted advantages.
- `pytest tests/test_esc_ngram_tables.py`: a tiny Qwen4 through its sharded
  checkpoint, PLE layers on the first, the last and every linear layer, cached
  decoding from prompts no longer than the n-gram context, gradient
  checkpointing through PLE layers, a step next to the freeze guard of
  WB #317, the n-gram table and the token embedding on disk, and `embedding=`
  naming an n-gram table.
