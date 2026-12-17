# Gen-5 training dataset

`scripts/gen5_dataset.py` turns FineEnvs records into the dataset `gen5_train.sh` trains on. Target base:
the abliterated Heretic Qwen3.5 hybrid (`xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic`). Rows are
plain chat messages, so the base's own chat template renders them in the trainer.

```bash
# 1. FineEnvs -> task and trajectory records (pinned revisions, see scripts/fineenvs.py)
python3 scripts/fineenvs.py --root data/fineenvs --out data/gen5-records

# 2. records -> training dataset
python3 scripts/gen5_dataset.py --fineenvs data/gen5-records --out data/gen5

# 3. train (the runner takes the dataset dir; each backend reads its own file from it)
scripts/gen5_train.sh --backend cuda --model /path/to/base-heretic --corpus data/gen5 --out runs/g5
```

## Output

| file | what |
|---|---|
| `train.jsonl`, `mlx/train.jsonl` | `{"messages": [...]}` SFT episodes (QLoRA/GGUF read `train.jsonl`, MLX reads `mlx/`) |
| `mlx/valid.jsonl` | episodes of tasks held out of training, for the SFT loss |
| `rl_prompts.jsonl` | `gen5-task/1` records plus `rollouts: {n, zero_variance}`, for GRPO / Delightful-PG sampling |
| `report.json` | counts, every drop reason, length percentiles, sha256 of each file |

## Rules

- **Held-out tasks never reach any output.** A rollout whose task is not in `tasks.jsonl` is dropped too, since
  it cannot be shown not to be held out.
- **Success-only by default** (`--min-reward 1.0`). Malformed episodes (no final assistant turn, unknown role,
  non-string content) and exact duplicates are dropped and counted in `report.json`.
- **The split is by task.** A task's rollouts from four harnesses are near-copies; a row split would put one in
  train and its twin in valid. At least two tasks are needed. `--valid-frac` is a fraction of tasks.
- **Deterministic.** Same input and seed give byte-identical files.
- **`--seed`** defaults to 10815, the toolkit's seed.

## What is and is not a data-layer property

- **Multi-harness tasks:** the teacher rollouts (codex, claude-code, opencode, mini-swe-agent) are the SFT
  episodes. `report.json` counts them per harness.
- **Delightful Policy Gradient** (`scripts/delight.py`) gates each term by the policy's own token log-probs, so
  it runs in the trainer. The data layer supplies the zero-variance flag: the published rollouts are
  success-only, every group they form has advantage 0, and fresh groups have to be sampled for RL.
- **Invariant-kernel** (`scripts/invariant_kernel.py`) is a property of the rollout engine and trainer sharing
  kernels. The dataset has no effect on it, and `report.json` says so.

## Message normalisation

Every real harness emits assistant turns with `content: null` and `tool_calls`. Those are kept. Each message
is reduced to what a chat template reads (`role`, `content`, `tool_calls`, `tool_call_id`, `name`): null
OpenAI fields and vendor fields are dropped, a tool-call turn's null content becomes `""` (a null renders as the
text "None"), and tool-call `arguments` become mappings instead of JSON strings (templates would encode a string
a second time). The teacher's `reasoning_content` is dropped unless `--keep-reasoning` is given: rows are
shorter and whether to train on it is a template decision. An episode that ends on a tool call with no answer is
dropped as malformed.

## Length

Rows are not truncated. `report.json` gives p50/p90/max characters and how many rows fit in 4096, 8192 and
16384 characters (about 1k, 2k and 4k tokens). The trainers drop rows longer than `--seq-len` tokens and log
how many fit, so pick `--seq-len` from that table.

## First live build (2026-12-17)

Pinned FineEnvs revisions, one rollout shard per harness (the full rollout set is 52 shards, 3.5 GB), the
multi-harness train and held-out tasks plus the two repo2rlenv sets. The Lean set (5.5k files) was not fetched:
nothing here can grade a Lean proof.

| | |
|---|---|
| tasks loaded | 5,000 train + 250 held-out multiharness, 100 pr_runtime, 100 equivalence |
| rollouts in | 256 (four harnesses x 64), all on train tasks |
| SFT episodes kept | **254**: claude-code 64, codex 64, mini-swe-agent 62, opencode 64 |
| dropped | 2 malformed (ended on a tool call, no answer); 0 held-out, 0 below reward, 0 duplicate |
| split | 71 train tasks / 250 rows, 1 valid task / 4 rows (`--valid-frac 0.02` of 72 tasks) |
| tool-call arguments | 1,334 parsed to mappings, 0 left as strings |
| RL prompts | 5,200 (250 held-out tasks excluded); 72 groups already zero-variance |

Rendered through the **Heretic base's own chat template** (and Qwen3's): 250 of 250 rows render, tool calls come
out as tool-call blocks, and the 43 rows containing the text "None" are code or tool output, not null content.

Length with the Heretic tokenizer: p50 5,231 tokens, p90 9,221, max 15,512. Rows within 2048 / 4096 / 8192
tokens: **23 / 90 / 216 of 250.** At the QLoRA default `--seq-len 2048` about 90% of these rows are dropped, and
at the GGUF default of 1024 almost all are. A useful run needs `--seq-len` 8192, which is a memory question for a
24 GB card that this build does not answer.

A bug the first live run caught and a synthetic corpus did not: the first version called content-null tool-call
turns malformed, which silently dropped every codex and claude-code episode (99 kept, two harnesses missing).
`tests/test_gen5_dataset.py` now pins it.
