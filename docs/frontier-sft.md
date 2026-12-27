# Frontier SFT (#18381)

This implements the [Dec 27 Frontier SFT recipe](https://timxsy.com/blog/frontier-sft/): work backward from a verified deliverable, vary the agent harness within each task, and keep only verified trajectories from the checkpoint being trained. The [Qwen3-Coder-Next report](https://arxiv.org/abs/2603.00729) motivates varying tool-call templates at collection time, not renaming tools after generation.

## Collect and export

Run from the toolkit root with Python 3.11+. `synthesize` also needs authenticated `gh` access to the selected source PRs. Supply trusted local adapter executables as described below.

```sh
python -m selfforge.frontier_sft synthesize configs/frontier-sft-deliverables.json \
  --seeds /private/approved-real-queries.json --generator /path/to/generator > tasks.jsonl

python -m selfforge.frontier_sft plan tasks.jsonl \
  --checkpoint student@immutable-revision --samples 2 > plan.jsonl

python -m selfforge.frontier_sft reject tasks.jsonl \
  --checkpoint student@immutable-revision --samples 2 \
  --runner /path/to/runner --verifier /path/to/grader > on-policy.jsonl

python -m selfforge.frontier_sft distill tasks.jsonl \
  --checkpoint student@immutable-revision --samples 2 \
  --runner /path/to/runner --verifier /path/to/grader \
  --teacher /path/to/teacher > recovered-mix.jsonl
```

`reject` and `distill` are alternative exports. `distill` also includes passing first attempts; don't blindly concatenate the two outputs. `plan` is an optional preview, not an input to export. The CLI writes JSONL to stdout and aggregate counts to stderr. A bad receipt is rejected; process/JSON failures abort the command with no rows emitted. A successful command can have zero kept rows: check the counts before training.

### Reverse queries

The manifest's `deliverables` key holds an array (bare arrays still work). The named source check must have at least one success. Cancelled reruns are ignored; any failure or unfinished run blocks synthesis.

The bundled manifest points to real merged [omarchy-mlx #2942](https://github.com/joshuaswarren/omarchy-mlx/pull/2942), [TensorFold #12109](https://github.com/ashhart/TensorFold/pull/12109), and [NeuralSplice #545](https://github.com/joshuaswarren/neuralsplice/pull/545) deliverables. An entry names `repo`, `pr`, the `source_check` that must have passed on the PR, and a nonempty `required_checks` list for evaluating new rollouts. These are different checks: a green source PR is not a grade for a new rollout. Omit `path` to use the merged PR diff; specify a changed `path` to use one kernel/config/file at the merge commit. The runner checks out the merge commit's first parent. Curate merge/squash PRs or single-commit rebase PRs; a multi-commit rebase can put part of the solution in that parent.

Pass `--seeds` a JSON array of real user queries approved for use with your generator. Don't commit raw user logs or send private artifacts to an unapproved model service. The generator sees the deliverable and seed prompts, but neither is copied into the task record; the output carries the query, source provenance and check names. Review generated queries for reference disclosures, task/check alignment and realism before running them. The prompt targets about 26 words and the gate refuses queries over 40 words or 320 characters, multiline output, code fences and copies of the seed prompts. The measured corpus median is reported on stderr. **26 vs. 36 words is the article's seeded/unseeded comparison, not a measured result from this toolkit.**

### Harnesses and rejection

Every task is collected in both harnesses, with `--samples` attempts **per harness**. They vary system instructions, tool names, argument names and descriptions. The runner provides matching feedback: the first harness can return plain test output; `check_target` in the second returns status and output (as JSON text). The runner must expose the supplied tools before sampling and preserve the actual calls and results. It must not synthesize an alternative transcript after the fact.

A rollout only passes if the independently configured grader returns exactly the required check names, each with JSON `true`. Missing, extra, unknown, skipped, non-boolean and false checks never pass. The final training row contains only `messages` and `tools`. `scripts/train_qlora.py` passes per-row tools to a tool-capable tokenizer template. Use the same tool-capable rendering at collection and training; use full-trajectory SFT rather than `--answer-only` when supervising tool calls.

### Hint isolation and export gate

For a genuinely failing clean rollout, `distill` asks the teacher for a diagnostic hint and runs a fresh assisted attempt. If that attempt passes, it schedules a fresh clean replay of the original job and grades that replay independently. Only the clean replay can be exported. The implementation never removes a hint and then reuses any assistant/tool turn from the guided run: those turns could paraphrase or encode the guidance. This transfers the teacher's signal through **which tasks get another clean attempt**, not through direct imitation of a hinted trajectory. If the student can't solve the task unaided, there is no training row.

The final gate requires the exact original clean context and scans the entire row, including tool schemas, arguments and results, for the teacher marker and normalized four-word fragments of the hint (the whole hint if shorter). A hit drops the entire row; no redaction can turn a failed row into a pass. This is a backstop, not a semantic or encoded-secret detector. Zero hint leakage depends on isolation: each attempt starts in a different workspace, the clean replay receives no teacher text or guided artifacts, and adapters must not share mutable caches, state, remote sessions or working trees between attempts. Keep grader/teacher outputs and logs outside both the model context and the training corpus.

## Adapter contract

An adapter is a trusted executable, potentially a wrapper around an existing model or grading harness. It receives the operation as its first argument and a single JSON request on stdin, and emits one JSON response on stdout. Use stderr for local diagnostics (adapter output is not forwarded into the corpus). No default provider or arbitrary shell-command tool is included.

| Operation | Request | Response |
|---|---|---|
| `query` | `instruction`, `deliverable`, `seed_prompts` | `{"query":"…"}` |
| `rollout` | `rollout_id`, `checkpoint`, `checkout` (`repo`, `commit`), `messages`, `tools` | `{"rollout_id":"…","checkpoint":"…","turns":[…]}` |
| `verify` | `task` (query, source, required checks), `rollout` (its request), `turns` | e.g. `{"correctness":true,"performance":false}` |
| `hint` | `instruction`, `task`, failed `turns`, `failed_checks` | `{"hint":"…"}` |

The runner must resolve `checkpoint` to the immutable checkpoint supplied and echo the actual checkpoint and rollout ID. Give the model only the provided system/user messages and tool definitions; `checkout` is runner metadata for staging a fresh worktree, not an extra prompt. Have the grader inspect the actual artifacts in that workspace, with trusted test definitions (not tests controlled by the model). Runner and grader share the attempt workspace; the teacher gets only its request and its own workspace. The toolkit doesn't authenticate a model on the runner's behalf, validate that an external grader ran its checks, or sandbox model tool actions. Run adapters and tool actions with appropriate sandboxing, read-only test inputs, no write credentials, and no access to the reference solution from the model's checkout.

A tool-call turn has `role: "assistant"`, string `content` (may be empty) and `tool_calls`, e.g. `[{"id":"c1","type":"function","function":{"name":"read_file","arguments":{"path":"src/scan.comp"}}}]`. Each call has exactly one matching `{"role":"tool","tool_call_id":"c1","content":"…"}` result before the next assistant turn. IDs must be unique. Finish with one assistant text turn. Unknown roles, keys, tools and arguments are refused rather than silently stripped.
