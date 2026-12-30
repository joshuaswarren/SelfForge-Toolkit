# Gated ERL for Gen-7 RLVR (workbook #87)

[Experiential Reinforcement Learning](https://arxiv.org/abs/2602.13949) adds an
experience–reflection–consolidation loop. **Gated** ERL triggers reflection only
when the first attempt fails (`r^(1) < 1`), so passing trajectories never enter
the reflect path (avoids off-policy collapse).

## Modules

- `scripts/gated_erl.py` — gate, experience record, `L_distill` on `x → y2`
  (Gen-8 state-guided repair additions: [gated-erl-gen8.md](gated-erl-gen8.md))
- `scripts/gen7_recipe.py` — `rlvr_erl_step` on top of `gen5_recipe.rl_step`

## Experience tuple

`(x, y1, stderr/feedback, Delta, y2)` with `r1`, `r2`; schema `gated-erl/1`.

## Deploy

Keep policy gradients on the sampled answers. For a verified repair, pass
`replay(prompt_ids, repair_text)` to `rlvr_erl_step`. Return the repair token
IDs and fresh policy logits of shape `[prompt_len + repair_len, vocab]`.
Use the same policy and tokenizer, without the reflection. To record repairs
without training on them, set `distill_weight=0`.

For [Pion](https://github.com/Sphere-AI-Lab/pion) (MIT), construct
`PionOptimizer(projection_weights, lr=1e-6)` once. Pass trainable 2-D
policy matrices, excluding embeddings and the output head. Call
`optimizer.step_from_receipt(receipt)` once per successful RLVR step.
It clears gradients, backpropagates the loss and consumes it. The alternating
second-order update preserves singular values approximately. Each matrix
needs two momentum buffers, one square per dimension.

## Train Qwen4-35B-A3B adapters

Use a local Qwen4 checkpoint and the Gen-7 YAML preset. The [multi-effort recipe](https://huggingface.co/blog/qwen4-harness-adapters)
uses one group of eight attempts per effort. Give `--tasks` one JSON object per line:

```json
{"task_id":"build-17","base_passes":{"low":1,"high":2,"xhigh":2}}
```

```sh
python scripts/gen7_recipe.py --qwen4 capability --model ./qwen4 --tasks tasks.jsonl --out ./initial
python scripts/gen7_recipe.py --qwen4 compression --model ./qwen4 --tasks tasks.jsonl
```

Both commands print the exact targets and the `low`, `high` and `xhigh` sampling pools.
With `--out`, the command also saves an **untrained** rank-32 adapter. Without it, only `config.json` is needed.
`capability` uses Filtered data + adapted reward. For each effort, count passes in three prior base attempts.
Drop tasks with three passes and keep a seeded tenth of those with none.
`compression` uses Baseline and keeps every task. It needs only `task_id`.

In the trainer, call `gen7_qwen4.attach(model, cfg["qwen4_lora"])` for a fresh policy.
Only the language model's full-attention q/k/v/o adapters train. MoE experts, routers, GDN, MTP and vision stay frozen.
Pass each pool's `chat_template_kwargs` to the rollout tokenizer. Call
`grpo_loss(preset, mode, logp, old_logp, mask, passed, tools)` with `[3, 8, tokens]`
log probabilities and a boolean generated-token mask. Pass `[3, 8]` verifier booleans and tool counts.
Only passes earn efficiency adjustments.
Use the plan's `lr` and `steps` for the optimizer and training loop.

The loss is the mean of one token mean per effort, so long `xhigh` rollouts do not dominate.
`effort_weight_cap: 3` limits how far an effort with few tokens in a step is scaled up. It caps the
effort's weight, not the advantage of a rollout. If a step accumulates several micro-batches, pass
`step_tokens`, the step's trained tokens per effort, to every call. The losses then sum to the step's
loss, so do not average them. Pass the counts as integers: half precision is refused, because the sum
of a normal step overflows float16 and the loss would be 0.

The loss raises `ValueError` when a trained token's probability ratio is not a finite float32, which
happens when the rollout server reported that token as `-inf` or `-9999`. Skip the step or drop the
rollout: the alternative was a finite loss with NaN gradients. Values under the mask are never read.

To go on after a stop, call `gen7_qwen4.load(model, cfg["qwen4_lora"], adapter_dir)` on a fresh copy of the base.
Don't use `PeftModel.from_pretrained` for this. When a tensor is missing or named for another layout, PEFT warns
and trains a fresh adapter in its place. `load` refuses that, a NaN, and an adapter saved with other settings.
Save the optimizer's state next to the adapter and load it too. An ESC and an expert order have files of their
own (`esc_skip.load`, `NestedOrder.from_json`). The tests stop a run with all three and get the same bits.

### Choose the checkpoint

Do not take the last step by default. A group where every rollout passes still rewards the shorter
ones, and a group where every rollout fails has no gradient, so a long run can get shorter than its
hard tasks allow. Save a checkpoint every 10 steps. Run the last few and the base model on held-out benchmarks at all
three efforts, three attempts per task. Write one JSON line per attempt; the script's docstring shows the fields.

```sh
python scripts/gen7_checkpoint_select.py --mode compression --attempts evals.jsonl > choice.json
```

A checkpoint is refused if, in any benchmark at any effort:

- fewer than 90% of the tasks are graded for both models,
- its solve rate drops by more than 5 points, or the 95% interval of the change is below zero,
- in `compression`, it does not save both output tokens and tool calls per solved attempt.

`capability` then takes the best mean solve rate. `compression` takes the fewest tokens among checkpoints
within 1.5 points of the best mean. These limits are our choice. With the results published for the
[Pi](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) and
[OpenCode](https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted) adapters they pick step 140, as released.
The chosen checkpoint's scores are biased upward, because the same runs chose it. Report a fresh run.

Checkpoints that are still level go to the earliest step, read as a number: `step-90` before `step-100`.
The step is the number after `step`, `checkpoint`, `ckpt` or `iter`, so `seed2-step-90` comes before
`seed1-step-100`. A name that states no step, such as `final` or `gen7-final`, comes after those that do.
The report lists the others under `tied`. With a small eval this happens: three attempts on 89 tasks
move a setting's solve rate in steps of 0.37 points. A non-empty `tied` means the eval could not
separate those checkpoints, not that the first is better.

The report also has `budget_curves`: the share of all attempts solved within each `--budgets` value of
output tokens, for the base and the checkpoint on the same tasks. Failed attempts count as unsolved.

### Use one adapter at every effort in Oh My Pi

[`configs/omp-qwen4-multi-effort`](../configs/omp-qwen4-multi-effort) has a provider (`models.yml`) and a
role preset (`config.yml`): `smol` runs at `low`, `default` at `high`, `slow` and `plan` at `xhigh`.
Merge `models.yml` into `~/.omp/agent/models.yml`, then:

```sh
vllm serve Qwen/Qwen4-35B-A3B --tokenizer-mode hf \
  --enable-lora --max-lora-rank 32 --lora-modules qwen4-omp=./my-adapter \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 --max-model-len 262144
omp --config configs/omp-qwen4-multi-effort/config.yml --preset qwen4-multi-effort
```

For evals, fix the effort with `--model qwen4-vllm/qwen4-omp --thinking low` (or `high`, `xhigh`).
Bring your own adapter: the only public one for Oh My Pi was trained at `xhigh` alone.

## Restore Muse-Glimmer-1.5-30B response routing

Use the original local parent and its unmerged text RL LoRA. The [route8 recipe](https://huggingface.co/Jiunsong/SuperMuse-Glimmer-1.5-Uncensored#response-routing)
requires 192 non-tool text examples. Each JSONL row has this form:

```json
{"prompt":"What is 2 + 3?","reasoning":"Add the two integers.","answer":"5"}
```

```sh
python scripts/gen7_recipe.py --route8 --model ./muse --adapter ./text-rl \
  --tasks text.jsonl --images first.png second.png third.png --out ./route8
```

Use Transformers with native Qwen4 and Muse-Glimmer support, PEFT, Pillow and a matching torchvision build.
Eight AdamW updates minimize KL from the frozen parent at the `self` and `user` recipient positions.
The images never enter training. Export requires three valid greedy image headers.
This checks initial routing on those images only. It does not measure vision answer quality.

## Compare retention and adaptation

Run `python3 scripts/bench_gen7_retention.py --seed 7` for a CPU example
with synthetic labels. For real tasks, call `run_benchmark(base, target_train,
general_eval, target_eval, block_size=9)` with a pretrained linear classifier
and three separate `(features, class_ids)` pairs. Each method trains on the
same target split. Choose a block size that divides the input width and gives
a whole LoRA rank at the same parameter count.

[OFTv2](https://arxiv.org/abs/2506.19847) uses input blocks and the exact
Cayley transform, as supported by [PEFT](https://github.com/huggingface/peft)
(Apache-2.0). Retention counts how often the adapted classifier keeps a
correct general answer. Plasticity measures the change in target accuracy.
Forgetting measures the drop in general accuracy. All three use fractions.

## Load negative kernel traces

```sh
python3 scripts/negative_kernel_traces.py train.parquet \
  --source makora-ai/triton-gpu-latency --license Apache-2.0
```

Use local JSONL or Parquet exports. Verify the source license before import.
Each `negative-kernel-trace/1` JSON line records the source, license, upstream
link, row, identity, outcome and evidence. Discard partial output on error.
Keep upstream notices and attribution with exports. The source license does
not cover all third-party code or quoted text.

| Source | Required license | Negative observations |
|---|---|---|
| `lxe/inference-optimization` | `CC0-1.0` | `id` with `projects`, or `technique_id` with a single project. Each needs `project`, `result` and rejected, reverted or failed `status`. |
| `ethduke/okc-gpu-kernel-sglang-agent-traces` | `CC-BY-4.0` | `task` with a failed `job_id` (`passed`, `label_passed` or `status`), or a `lever_id` with a rejected or failed-to-run `verdict`. |
| `makora-ai/triton-gpu-latency` | `Apache-2.0` | Program `x` with explicit null `y`. The loader never runs the program. |
| `Infatoshi/kernelbench-traces` | `MIT` | Local export contract: `run_id` or `trace_id` and explicit failure (`passed`, `success` or `status`). No assumed upstream URL. |
| `Infatoshi/kernelbench-{cuda,mega,hard}-traces` | `MIT` | Use the exact board name and its `manifest.csv`. Keep incorrect runs or explicit check failures. Skip audit rejections and unverified outcomes. |
| `local/falsified` | `LicenseRef-Internal` | Private Apple, Vulkan or ANE results: `fingerprint`, `claim`, `part` or `device`, `measurements` and a falsified `status` or `verdict`. Keep these records private. |

For example, the [Hard manifest](https://huggingface.co/datasets/Infatoshi/kernelbench-hard-traces/blob/main/manifest.csv)
identifies each run by `run_id`, `board` and `path`. The loader reads only
the manifest. It never opens the referenced session files.

```sh
python3 scripts/negative_kernel_traces.py manifest.csv \
  --source Infatoshi/kernelbench-hard-traces --license MIT
```

## Score completed generations

Run `python3 scripts/gen7_recipe.py --generation-history history.json`.
Supply a JSON array of consecutive runs, oldest first. Example row:

```json
{"generation":7,"train_seconds":300,"train_flops":1e15,"eval_suite":"frozen/v1",
 "heldout_accuracy":{"math":0.52,"coding":0.61},"improved_by":6,"loop_artifact":"run/6/patch"}
```

SelfForge measures [Ghodsi's four conditions](https://www.youtube.com/watch?v=1bR0gtecoHU&t=2782s)
over the supplied runs:

1. Gains in inverse training time increase each generation.
2. Total training FLOPs decrease each generation.
3. Accuracy gains stay positive and never shrink in any domain. Keep the suite and at least two domains fixed.
4. All three trends hold across at least two transitions. Each run after the first names the previous generation and a distinct improvement artifact.

The report includes the inputs. Exit 0 means all four passed, 44 means
insufficient or negative evidence, and 2 means invalid input. The score
describes this window only. It does not verify the contents of artifacts.
Set `Gen7Config.generation_history` to include the same score in step reports.
Missing history yields null factors. A dry run or a successful RLVR step
cannot establish recursive improvement.

## Smoke

```sh
python3 scripts/gen7_recipe.py --demo
pytest tests/test_gated_erl.py tests/test_gen7_recipe.py -q
```