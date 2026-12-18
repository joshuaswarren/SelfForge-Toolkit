# CrossDLM: suffix-gradient distillation for block-parallel drafters

`scripts/crossdlm.py` implements the teacher supervision of *Distilling Language
Knowledge Across Generative Processes* (Zhang et al., arXiv:2612.03006) for
training a block-parallel student (a diffusion LM, or a parallel draft head such
as a DFlash2-style drafter) from a frozen causal teacher. It is a loss module,
not a trainer.

## What it computes

A parallel student at a denoising state sees visible tokens on both sides of a
masked slot and cannot resolve the other masked slots. Causal-prefix
distillation asks the teacher for `p(v | z_<i)` on one finished rollout, which
fixes unresolved slots to their final values and ignores visible tokens to the
right. CrossDLM targets the teacher's conditional marginal
`p(X_i = v | visible tokens)` instead, estimated as follows (paper Eq. 13-17):

1. Draw `K` completions from the student's one-step product distribution,
   visible tokens fixed (`sample_completions`).
2. Per completion: **one** teacher forward gives `log p(z)` and the exact
   current-token term; **one** backward to the input embeddings gives
   `g_i = d log p(z) / d e_{z_i}`, which by causality is the suffix gradient.
   `Delta_i(v) ~ log p(v|z_<i) - log p(z_i|z_<i) + gamma * g_i . (e_v - e_{z_i})`.
3. Local conditional `softmax_v Delta_i`; importance weight
   `log w_ik = log p(z_k) + logsumexp_v Delta_i - sum_{j != i} log F_j(z_kj)`;
   target `pi_i = sum_k softmax_k(beta * log w_ik) * G_ik`.
4. Loss `-(1/|M|) sum_i sum_v sg[pi_i(v)] log F_i(v | s)`. Targets and weights
   are constants; only the student log-probabilities carry gradient.

All of it runs in float32 log space (float64 inputs stay float64).
`scoring="exact"` replaces step 2 with one teacher forward per substituted
token (`O(K |M| V)` forwards): a validation reference, not for training.

## API

```python
from crossdlm import (CrossDLMConfig, make_block_state, crossdlm_marginal_loss,
                      crossdlm_batch_loss, collect_denoising_states)

cfg = CrossDLMConfig(block_size=4, num_completions=4)   # block_size in 4..16
state = make_block_state(prefix_ids, block_tokens, visible_mask, cfg.block_size)
loss, stats = crossdlm_marginal_loss(student_logits, state, teacher, cfg)
loss.backward()
```

- `student_logits` is `[L, V]`; `teacher` is a HuggingFace-style causal LM
  (`get_input_embeddings()` and `teacher(inputs_embeds=...)` returning logits),
  in eval mode. Its parameters are never touched.
- `prefix_ids` (prompt plus completed blocks) must have at least one token.
- `crossdlm_batch_loss` takes a list of states (prefix lengths differ, so states
  are processed one at a time, each with `K` batched completions).
- `collect_denoising_states` produces the on-policy states: start fully masked,
  reveal slots above `reveal_threshold` (0.9) with their argmax token, or the
  single most confident slot if none qualifies.
- Defaults follow the paper's main runs: `K = 4`, `gamma = beta = 1`, top-16
  sparsification of the final target (kept mass is not renormalised), unit
  temperature proposals over the full vocabulary.
- CLI flags for trainers: `add_crossdlm_args(ap)` / `config_from_args(args)`
  (`--crossdlm`, `--crossdlm-block-size`, `--crossdlm-num-completions`,
  `--crossdlm-gamma`, `--crossdlm-beta`, `--crossdlm-top-k`,
  `--crossdlm-scoring`, `--crossdlm-reveal-threshold`,
  `--crossdlm-logits-to-keep`).
- `python3 scripts/crossdlm.py selfcheck` prints a `crossdlm-selfcheck/1` JSON
  receipt (finite-difference parity of the suffix gradient, float64) and exits
  non-zero on failure; `demo` runs one loss/backward on a toy teacher.

## Cost and memory

Per state: `K` teacher forwards over `prefix + block`, one input-embedding
backward, and a `[K, |M|, V]` score tensor (`4 * 16 * 248,320 * 4 B` is about
254 MB at the largest block size and a 248k vocabulary). The paper reports a
4.1% training-time overhead against causal-prefix distillation on 8 H100s
(90.73 h vs 87.15 h at K = 4); this module has not been timed. For HuggingFace
teachers, `logits_to_keep=True` avoids computing logits for the whole prefix.

## What the tests establish

`tests/test_crossdlm.py` compares against independent computations:

- the suffix gradient against central finite differences of the teacher's block
  log-likelihood in float64, for a small attention LM and for a HuggingFace
  Llama, and against the gradient of the suffix-only sum (causality);
- the Taylor score against explicit token substitution: exact at the last slot
  and at the current token; for tokens whose embedding is `eps` away the error
  falls 4x per halving of `eps` (0.137, 0.040, 0.0104 at 0.2, 0.1, 0.05);
- the estimator with exact local scores against brute-force enumeration of the
  teacher joint, and against the paper's binary example (teacher marginal 0.5;
  without importance weights, `beta = 0`, the biased 0.82);
- a hand-computed Eq. 15-16 reference, the loss and its gradient
  (`(softmax - target)/|M|`), and that no gradient reaches the teacher.

Twelve deliberate breakages of the module (dropping a weight term, the
`- e_{z_i}` term, `gamma`, a wrong gradient slot, a wrong normaliser, and so on)
are each caught by the suite.

## Limits

- **No trained student.** No drafter was trained and no accept-length, GSM8K or
  other benchmark was run; the paper's figures (for example 4B GSM8K 85.8 to
  92.5 at matched settings) are the paper's, not reproduced here.
- **No trainer is wired.** Nothing in `train_qlora.py` or the Gen-5 runner calls
  this module. A training loop needs a student with per-slot heads, an
  on-policy rollout loop that calls `collect_denoising_states`, and an optimiser
  step; none of that is included. The paper treats state collection as separate
  from the supervision (Sec. 2), and so does this module.
- **The Taylor score is local.** Token embeddings are not close, so the
  first-order term can misrank substitutions; the paper reports 66-76% lower
  local error than causal-prefix scoring, and a larger `K` averages anchors but
  does not remove systematic error (App. A.6, A.8). Use `scoring="exact"` on a
  small vocabulary to measure it.
- **Self-normalised weights are biased at finite `K`**, and the product-form
  student cannot represent dependencies between slots (App. A.3, A.7).
- Proposals are unit-temperature over the full vocabulary; any truncation or
  temperature change would have to enter the proposal probabilities, which this
  module does not do.
- `block_size` is validated to 4..16 in `CrossDLMConfig` and `make_block_state`;
  the lower-level `build_targets` works for any block length.
- Teacher dropout must be off (eval mode is enforced); MoE routing noise and
  bf16 gradients were not examined.
