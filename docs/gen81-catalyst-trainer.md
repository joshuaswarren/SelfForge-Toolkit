# Gen-8.1 core trainer: catalyzed finetuning with the Fisher post-step

`scripts/gen81_train.py` is the trainer that `scripts/catalyst_merge.py` (WB #304,
PR #182) assumed: its docstring says the two training stages happen "outside
these tools". This module produces their inputs, so one command chain goes from a
post-trained checkpoint to the masked lambda-sweep candidates #182's merge writes,
and `scripts/four_axis_retention_gate.py` judges them. Nothing here re-implements
the merge: the simulate and post-step calls are #182's own functions, so the
arithmetic a candidate was produced with is the arithmetic the merge documents.

Written clean-room from two Apache-2.0 sources, from the papers/code alone:

* *Catalyzed Finetuning: Simulating Pretrained Models Improves Continual
  Learning for Post-Trained Models* (Wu, Chavan, Raghunathan —
  arXiv:2612.34081), the recipe: simulate a pretrained donor, finetune it on
  the new task, transplant `theta_sim_ft - theta_sim` back onto the
  post-trained model.
* *PathDAG* (DrHB, https://github.com/DrHB/PathDAG), two ideas lifted into the
  trainer's data path: PathFlow's log-space support propagation over a DAG
  (`scripts/path_credit.py`), and the listwise contrast that scores a whole
  candidate group in one softmax.

## The five steps

```sh
# 1. catalyst: a LoRA trained on pretraining-like text, cached by content
python3 scripts/gen81_train.py catalyst --post POST --corpus pretrain.jsonl \
    --cache CACHE --out adapter --nf4

# 2-5. task: train on the new corpus on top of theta_sim, measure Fisher on
# the retained skills, write the masked lambda sweep
python3 scripts/gen81_train.py task --post POST \
    --catalyst-adapter <the path step 1 printed> \
    --corpus new_task.jsonl --retained retained.jsonl --out RUN \
    --rho 0.2 --fisher-on retained --nf4
```

`RUN/` then holds `sim/` (theta_sim), `adapter/` (the update LoRA), `sim-ft/`
(theta_sim_ft), `fisher.safetensors`, `merged/lambda-*/`, and `report.json`,
which names the retention-gate command with the candidate directories filled
in. The gate decides; the trainer only writes candidates.

### What each stage does

1. **Catalyst stage** — a fresh LoRA (PEFT-layout keys, Kaiming A, zero B)
   trains on `{"text": ...}` rows, loss on every token. The adapter is
   content-addressed through `scripts/catalyst_cache.py`: the key hashes the
   full checkpoint plus the recipe, so one catalyst serves every later data
   set and a byte-identical rerun is a cache hit.
2. **Simulate** — `catalyst_merge.simulate_dir` writes
   `theta_sim = theta_post + catalyst` to disk.
3. **Task stage** — a fresh LoRA trains on top of the *materialized* theta_sim
   (chat rows: loss on the final assistant turn only, plus EOS; plain rows: all
   tokens). Training happens in eval mode, because the listwise contrast
   scores each candidate in its own pass and dropout would make those passes
   disagree. A row may carry an attempt group (see below); its weight is that
   attempt's path credit.
4. **Fisher pass** — per-example squared gradients of the update directions,
   one backward per example, accumulated in FP32 on the CPU through forward
   hooks on the frozen base. A module the model calls twice per forward is
   refused (the square of a summed gradient misranks the mask); gradient
   checkpointing is switched off for the pass and restored after.
5. **Post-step** — `catalyst_merge.merge_dirs` applies
   `theta_post + lambda * (m_rho * (theta_sim_ft - theta_sim))` with the mask
   ranked by the Fisher file, for each lambda in the sweep.

### The Fisher caveat

#182's merge documents a Fisher accumulated on `theta_post` itself. Measuring
that on a frozen-LoRA trainer is awkward (post's weights receive no
gradients), so this trainer ships a different estimator: the squared
per-example gradient of the *update adapter's effective directions*
(`B_grad @ A_grad * alpha/r`) on the finetuned simulated model, evaluated on
the retained rows. It is a per-tensor sensitivity ranking on the same axes the
mask writes, not the same number. Pass `--fisher-file` to use #182's own
Fisher file instead; the merge cannot tell the difference.

## Attempt-DAG path credit (`scripts/path_credit.py`)

Rows may carry an attempt group:

```json
{"id": "t7#1", "group": "task-7", "parents": [],
 "outcome": "timeout", "score": 0.0,
 "messages": [{"role": "user", "content": "..."},
              {"role": "assistant", "content": "..."}]}
```

A group is a DAG of attempts. PathFlow's recurrence runs over it in log space:
each attempt's support is the log-sum-exp of its parents' supports plus its
own `score` (a per-step log weight; default 0 makes every path count equally),
and credit is the share of successful path weight through the attempt.
`success` ends a chain — an attempt that builds on a success is refused as a
recording bug, the same rule `selfforge/efficiency_lab/loop_graph.py` applies.

Training semantics: a judged failure never trains as a positive even when its
retry succeeded — its completion was bad, whatever it set up. The trainable
positives are the successes and the unjudged steps on winning paths, weighted
proportionally to raw credit (a node on several winning paths trains harder
than a node on one), normalized per group. Negatives are the judged failures
plus the abandoned branches, weighted by a listwise contrast: one softmax over
every candidate's length-normalized completion log-prob, temperature
`--tau` (default 10), soft targets = path-credit weights. The coefficients are
computed before gradients flow (`path_credit.listwise_coefficients` documents
the identity), so each candidate is scored in its own pass and the window
never holds more than one candidate's graph. A group's candidates always land
in one optimizer window; a group larger than `--batch` is refused.

What is *not* ported from PathDAG: the chemistry (fragment DAGs, collision
energies, neutral-loss heads), the bypass entry term (recorded attempts have
no orphan starts), the learned edge score (edges here carry no features), and
the diagnostic-isomer and peak-falsification loss terms (no counterpart).

## Hyperparameters

Defaults follow the reference recipe's *full-finetuning* training loop,
adapted to LoRA — the paper's results do not cover the LoRA adaptation, the
Gen-8 optimizer, or the path-credit weighting; these are defaults, not claims.

| flag | default | reference anchor |
| :--- | :--- | :--- |
| optimizer | Gen-8 (`gated_erl.build_optimizer`) | repo standard; `--no-gen8-optimizer` gives AdamW with the paper's betas (0.9, 0.95) |
| weight decay | 0.01 | paper §B.1 |
| grad clip | 1.0 | paper §B.1 |
| catalyst schedule | linear warmup, then constant | paper §B.1 (warmup 45 updates) |
| task schedule | linear warmup, then cosine | paper §B.1 (warmup fraction 0.1 reasoning / 0.04 alignment) |
| catalyst lr | 2e-4 | paper sweeps 1e-7..1e-3 per task for full FT; LoRA needs a larger one |
| task lr | 1e-4 | paper sweeps per task for full FT |
| rank / alpha | 64 / 128 | this repo's QLoRA recipe (`train_qlora.py`) |
| batch | 8 examples per optimizer window | paper: global batch 32 sequences of 4096 |
| seq len | 2048 (catalyst corpora: 4096 in the paper) | turnkey 24 GB shape |
| rho, fisher-on | 0.2, retained | WB #304's merge semantics |

Gradient accumulation normalizes by the window's weighted supervised token
count, so a heavily-weighted candidate moves the step exactly in proportion to
its weight (`tests/test_gen81_train.py` checks the identity against a hand
computation).

## Tests

* `tests/test_path_credit.py` — 20 cases; the recurrences are checked against
  brute-force path enumeration (the oracle shares no code with the
  implementation), plus refusal cases and the listwise-coefficient identity
  against autograd.
* `tests/test_gen81_train.py` — 22 cases: convergence on a toy model, the
  accumulation/weighting identities, the Fisher estimator against a manual
  loop, refusals (nondeterministic forwards, double-called modules, empty
  windows), the adapter layout round-tripping through `catalyst_cache` and
  `catalyst_targets`, the full simulate/merge chain against hand-computed
  masked arithmetic on BF16 checkpoints, and an end-to-end run of both CLI
  stages on a real two-layer Llama with a locally-built tokenizer — no
  downloads, no network.
