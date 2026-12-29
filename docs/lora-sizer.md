# Size a LoRA adapter from dataset bits

`python3 -m selfforge size-lora` estimates the smallest **uniform** adapter rank
that can store 95% of an SFT dataset's information under a specified base
model. It implements the approach in Engram's
[Predicting LoRA size for any dataset](https://engram.com/blog/lora-size).
Dataset code length is computed
from supervised-token likelihoods; rank capacity is a separate estimate of
how much of that code length training could remove. Neither number measures
generalization.

## 1. Score the dataset

The code length is `sum(-log2 p_base(token | preceding tokens))` over the
supervised token positions. Prompt tokens and unsupervised turns still provide
context; they contribute no bits to the sum. The same text can cost different
numbers of bits under different base checkpoints, tokenizers, templates, or
label masks. Score the actual training examples with the same base checkpoint
(including revision) and supervision policy.

### Offline scoring

No torch or Transformers installation is needed. Provide one JSON object per
line, with exactly one of these encodings (which may be mixed in one file):

```jsonl
{"nlls": [0.75, 1.25, 0.10]}
{"nll": 42.0, "num_tokens": 20}
{"loss": 1.75, "num_tokens": 32}
```

- `nlls` holds one negative log-likelihood per **supervised** token.
- `nll` is a **sum**, and `loss` is a **mean**. Both require the number of
  supervised tokens in that sum or mean. A mean is multiplied by its count;
  means are not averaged across rows. A row may summarize a batch if its
  `loss` is a true token-weighted mean.
- The default unit is nats (as in torch cross-entropy). For base-2 inputs use
  `--loss-unit bits`. Do not supply perplexity, label-smoothed loss, regularized
  loss, or loss measured after adapting the model. Rounded loss inputs limit the
  precision of the result.

```sh
python3 -m selfforge size-lora --offline base-losses.jsonl \
  --matrix 512x1024 --max-rank 128 --check-rank 16
```

### Live scoring

Install torch and Transformers (`requirements.txt` lists the toolkit's training
dependencies). Supply either chat text or unpadded token IDs and SFT labels:

```jsonl
{"messages": [{"role": "user", "content": "Name a prime."}, {"role": "assistant", "content": "Seven."}]}
{"prompt": "Name a prime.", "response": "Eleven."}
{"input_ids": [1, 16, 77, 2], "labels": [-100, -100, 77, 2]}
```

- Text rows use the checkpoint's chat template and its `{% generation %}`
  spans. All tokens marked by that mask are supervised; EOS/turn delimiters
  count only if the mask includes them. `target` is an alias for `response`.
  With a `messages` row, optional `chosen` turns are appended; `rejected`
  turns are ignored.
- Use `input_ids` and `labels` when the tokenizer cannot return an assistant
  mask or when your training mask differs, for example for final-turn-only
  supervision. Labels must match the token IDs where supervised and use `-100`
  elsewhere. The first token must be masked: every supervised token needs
  preceding context, such as BOS. Remove padding and do not include an
  `attention_mask` field. The token IDs above are illustrative.
- The causal LM runs in evaluation mode on one device, one row at a time, with
  no sampling or truncation. `--max-length` adds a rejection limit; the model's
  declared `max_position_embeddings` also applies when available. Full logits
  are used, so very long rows and large vocabularies can require substantial
  memory. Results are relative to the loaded model's numerical precision.

```sh
python3 -m selfforge size-lora --dataset sft.jsonl --model /path/to/base \
  --device cuda:0 --matrix 512x1024 --max-rank 128
```

## 2. Choose the capacity model

### One target matrix: Fisher/Wilks

Under a local quadratic likelihood approximation, with a Kronecker-factored
Fisher and base-distributed data, a rank-`r` update captures the top `r`
squared singular values of an iid standard Gaussian `m × n` matrix, in
expectation, divided by `2 ln(2)`. The default uses the Marchenko–Pastur
upper-tail integral as a large-matrix approximation. Rank zero stores no bits;
full rank has expected capacity `m*n/(2 ln(2))`. For small matrices, use
`--mc-samples` with NumPy installed to estimate the finite-matrix expectation
with Gaussian SVDs (`--seed` makes sampling reproducible). SVDs can be costly
for large shapes. This capacity is an approximation for real SFT data, not a
hard limit or a hardware/VRAM estimate.

### Multiple target matrices: joint empirical calibration

Joint adaptation may be super-additive, so the tool does **not** size a
multi-matrix adapter by summing independent Fisher/Wilks estimates. Calibrate
on the same base checkpoint, target matrices, and training recipe; use
comparable probe data with enough bits not to cap the measured curve. At each
rank, train the matrices **together** and measure bits stored at multiple
checkpoints: `base_code_length_bits - checkpoint_code_length_bits`, on the
same supervised calibration tokens. Record nonnegative stored bits at four or
more distinct positive steps per rank, with a measurable rise:

```jsonl
{"rank": 4, "steps": 250, "bits": 2000}
{"rank": 4, "steps": 500, "bits": 4000}
{"rank": 4, "steps": 1000, "bits": 6000}
{"rank": 4, "steps": 2000, "bits": 7200}
```

Install SciPy to fit these runs (`python3 -m pip install scipy`). For each rank,
the fitter estimates `bits(T) = bits_inf * T^c / (T^c + tau^c)`, with positive
parameters. `tau` is the half-capacity step; `bits_inf` is the estimated
infinite-training capacity. The result includes the fitted parameters, RMSE,
and a warning when the last checkpoint is below 80% of the fitted asymptote or
when the fit approaches a parameter bound. These are diagnostics, not confidence
intervals. Some runs never saturate within a usable training budget:
include late checkpoints, and validate capacity at the actual budget you intend
to use. In Python, `fit.bits_at(steps)` evaluates the finite-budget fit.

```sh
python3 -m selfforge size-lora --offline base-losses.jsonl \
  --matrix 512x1024:24 --matrix 1024x3584:24 \
  --calibration joint-runs.jsonl --max-rank 32 --check-rank 4
```

Repeat `--matrix` for each shape; `:COUNT` handles repeated shapes. A common rank
can't exceed the smallest target dimension. `additive_bits` is the sum of
isolated Fisher/Wilks predictions for comparison. A `joint_to_additive_ratio`
above one shows gain over that theoretical baseline, not proof of gain over
separately trained adapters. The tool does not assume a fixed boost, force
monotonicity, or interpolate/extrapolate to unmeasured ranks. Calibrate more
ranks around the threshold if the smallest evaluated rank is not precise enough.

## 3. Interpret the recommendation

The command prints JSON. `recommended_rank` is the smallest evaluated rank
at or above `target_bits = dataset.bits × --target` (default `0.95`). It is `0`
when the supervised tokens have zero code length, and `null` when no rank
qualifies. `--check-rank` assesses a specific evaluated rank without changing
the recommendation. Without it, the assessment describes the recommendation,
or the best evaluated capacity if no rank qualifies.

- **`under_capacity`**: even the assessed capacity is below the target. Try a
  higher allowed rank or broaden and calibrate the adapter scope. If no
  evaluated rank qualifies, the command still prints a report and exits 0.
- **`over_capacity`**: capacity is at least `--overcapacity-ratio` times the
  **entire** dataset code length (default 2), or is positive for zero-bit data.
  That rank may be over-parameterized. It is not evidence that the model has
  overfit: check held-out loss and task metrics, and consider a smaller rank or
  earlier stopping.
- **`meets_target`**: estimated capacity clears the threshold. Verify the rank
  with a short training run. A higher-than-necessary checked rank gets a warning
  even when it does not cross the excess-capacity threshold.
