# Cascade RL and training-integrity gate

`scripts/cascade_rl_gate.py` runs before RL money is spent and again when the
trainer has loaded its data. It needs no GPU. Exit codes: 0 clean, 1 blocked,
2 the gate could not judge the run. Treat 2 as blocked.

## What it checks

| Check | Blocks when | Why |
|---|---|---|
| Prompt overlap | an SFT prompt or task id reappears in an RL stage, or in two RL stages; also when 80% of the shorter prompt's word 5-grams are in the other | Nemotron-Cascade keeps SFT and RL "strictly disjoint in terms of prompts" so RL cannot reward memorized answers |
| Anti-loop opening | the first RL stage is not `rlhf` with a working repetition penalty | the same paper runs RLHF first because it cuts verbosity and repetition before the verifier-graded stages |
| Reward conflict | one stage rewards a signal another penalizes, by declared weight or by scores on the same completions | later stages should not undo earlier ones |
| Row manifest | rows were dropped, added or changed since corpus prep | a loader filter can drop rows without an error |
| Verifier | it sits in the training tree, has write bits, contains symlinks, or differs from the pinned digest | the policy must not be able to edit its own grader |
| Reasoning leak | a `<think>`-style tag or a `reasoning_content` field reaches a rubric grader | grading the chain of thought trains the model to write it for the grader |

`scripts/rl_release_gate.py` also compares `optbench_v4_no_cot`: OptBench-v4
with thinking disabled. RL that wins only with visible reasoning counts as a
regression and takes the usual 0.80/0.20 soup path. Pass `require_no_cot=True`
(or `--require-no-cot`) to refuse a decision without that score.

## Use

```bash
python3 scripts/cascade_rl_gate.py manifest --data sft.jsonl --out sft.manifest.json
python3 scripts/cascade_rl_gate.py verifier-digest --path /opt/verifier
python3 scripts/cascade_rl_gate.py preflight --config cascade.yaml --receipt gate.json
```

The first two print a sha256. Pin it somewhere the training job cannot write,
such as the reviewed config in git. A digest stored next to the data proves
nothing, because whoever changes the rows can rebuild the manifest.

```yaml
schema: selfforge-cascade-rl/1
sft: {data: sft.jsonl, manifest: sft.manifest.json, manifest_sha256: <printed>}
stages:
  - name: rlhf
    kind: rlhf
    anti_loop: {ngram: 8, max_repeat_fraction: 0.2, penalty: 1.0}
    rewards: {preference: 1.0, repetition: -1.0}
    data: rlhf.jsonl
    manifest: rlhf.manifest.json
    manifest_sha256: <printed>
  - name: math
    kind: rlvr
    rewards: {verifier_pass: 1.0}
    data: math.jsonl
    manifest: math.manifest.json
    manifest_sha256: <printed>
verifier: {path: /opt/verifier, training_root: /work/train, sha256: <printed>}
boilerplate: []                  # shared template text, named explicitly
rubric_inputs: rubric.jsonl      # optional: what the rubric grader receives
reward_scores: scores.json       # optional: {stage: [score per completion]}
```

Paths are relative to the config file. The receipt lists skipped optional
inputs under `not_checked`.

Inside a trainer:

```python
import cascade_rl_gate as gate

# after the trainer's own filtering and truncation
if gate.diff_manifest(manifest, loaded_rows, PINNED_SHA256):
    raise SystemExit("training rows differ from the prepared corpus")
reward += gate.anti_loop_penalty(completion, anti_loop_config)   # opening stage
grade = rubric_grader(gate.final_answer(completion))             # never the CoT
```

Run `verifier_findings` before and after training. The second run shows that
the grader did not change while the job ran.

## Limits

- No trainer in this repo calls the gate yet.
- Overlap is lexical. A paraphrase that shares few 5-grams, or a translation,
  passes.
- The declared reward check knows a few synonyms (`verbosity`, `brevity`,
  `length`). Supply `reward_scores` to catch conflicts the names hide.
- Write bits do not stop a trainer running as root. The pinned digest is what
  detects a change.
- The 80%, 0.2 repeat and -0.3 correlation thresholds are starting points, not
  measured optima.

## Sources

- Nemotron-Cascade, [arXiv:2512.13607](https://arxiv.org/abs/2512.13607),
  section 4: disjoint prompts, RLHF first, and the point that reward
  structures should overlap across stages.
- METR, [assessment of Anthropic models](https://evals.alignment.org/blog/2026-12-22-anthropic-alignment-assessment),
  December 22, 2026: background on no-CoT capability and leaked graders.

The manifest, verifier and release checks are our own design. Neither source
prescribes them.
