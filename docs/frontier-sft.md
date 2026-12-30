# Frontier SFT (#18381)

This implements the [Dec 27 Frontier SFT recipe](https://timxsy.com/blog/frontier-sft/): work backward from a verified deliverable, vary the agent harness within each task, and keep only verified trajectories from the checkpoint being trained. The [Qwen3-Coder-Next report](https://arxiv.org/abs/2603.00729) motivates varying tool-call templates at collection time, not renaming tools after generation.

## Collect and export

Run from the toolkit root with Python 3.11+. GitHub sources need authenticated `gh` access.
Local patches need `git` but no GitHub access. Use a local chat model or a trusted query adapter.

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

For whole PRs, synthesis compares the pinned first parent with the merge commit and validates the unified diff.
Use `test_oracles` as in the bundled manifest: map **each** `required_checks` name to one line describing the
observable behavior its test expects. For example, `"partial_blocks": "A short final block must sum only the valid elements."`
These are trusted descriptions, not executable tests, hidden fixtures or proof of a pass. The writer gets only the
descriptions in check order. The task retains the check names for grading, not the descriptions.
Omitting `test_oracles` preserves the original artifact-only adapter request.

#### Local kernel, systems and config diffs

Use a trusted check that records the SHA-256 of the exact UTF-8 diff it tested, including the final newline.
Keep the check result in a JSON file with these fields:

| Field | Value |
|---|---|
| `repo`, `base_commit` | The checkout in `owner/repo` form and the 40-character lowercase commit before the change |
| `source_check`, `conclusion` | The check name and `SUCCESS` |
| `sha256` | The lowercase hex digest from the check |

For example, combine a check result and a patch without editing or escaping the patch by hand:

```sh
jq -n --rawfile diff change.patch --slurpfile checks verification.json \
  '{deliverables: [{kind: "kernel_patch", diff: $diff, verification: $checks[0],
                    required_checks: ["parity", "partial_blocks"]}]}' > changes.json
```

Use `systems_patch` for systems code and `config_diff` for config changes. Set `required_checks` to the tests for the new rollout.
The CLI compares the digest and parses the diff with `git apply --numstat` without applying it.
It rejects broken hunks, binary changes and added conflict markers.
It trusts the check result. It does not authenticate the issuer, rerun the check or test applicability to the base.
Do not generate the digest anew at import time.

#### Write prompts and prepare jobs

Pass `--seeds` a JSON array of approved, de-identified user requests.
Keep logs, private artifacts and personal data out of the manifest and examples.
The writer sees one artifact and up to four style examples at a time.
The toolkit screens for common secrets, email addresses, home paths and network addresses.
These checks cannot identify every private detail. Review inputs before use and prompts before training.

For a local Transformers chat model, install the project dependencies and supply a model directory.
Use a model that returns one JSON object with a `query` string and no surrounding text.

```sh
python3 -m selfforge.frontier_sft synthesize changes.json \
  --seeds style.json --model ./writer --candidates 3 \
  --checkpoint student@immutable-revision --samples 2 > plan.jsonl
```

`--candidates` sets a maximum per deliverable (default: one). The writer rotates examples between calls.
The toolkit screens inputs and outputs against the same held-out benchmarks and reserved IDs as trajectory collection.
It rejects duplicate changes within a run even when paths and hunk offsets differ. Candidates must contain at least
three distinct words. The writer rejects boilerplate, multiline replies, check names and normalized five-word
overlaps with the artifact, oracle descriptions, **all** seeds or previously selected prompts in this run.
A rejected copy can be retried within the candidate budget; exhausting it aborts the batch without partial JSONL.
These lexical checks do not catch every paraphrase.
The limits are 40 words and 320 characters. The closest valid request to 26 words wins, with the first winning ties.
An exact match ends sampling early. The toolkit never pads or truncates requests.
The reported median counts each selected prompt once, before harness expansion.
The [recipe's 26-word median](https://timxsy.com/blog/frontier-sft/#curated) is a target, not a guarantee.

Omit `--checkpoint` and `--samples` to save tasks for review, `reject` or `distill`.
Add `--checkpoint` to emit the same jobs as `plan` directly. Two samples give four jobs per task.
The jobs contain the base checkout, not the reference diff, examples, check names or verification receipt.

### Harnesses and rejection

Every task is collected in both harnesses, with `--samples` attempts **per harness**. They vary system instructions, tool names, argument names and descriptions. The runner provides matching feedback: the first harness can return plain test output; `check_target` in the second returns status and output (as JSON text). The runner must expose the supplied tools before sampling and preserve the actual calls and results. It must not synthesize an alternative transcript after the fact.

A rollout only passes if the independently configured grader returns exactly the required check names, each with JSON `true`. Missing, extra, unknown, skipped, non-boolean and false checks never pass. The final training row contains only `messages` and `tools`. `scripts/train_qlora.py` passes per-row tools to a tool-capable tokenizer template. Use the same tool-capable rendering at collection and training; use full-trajectory SFT rather than `--answer-only` when supervising tool calls.

### Hint isolation and export gate

Both exporters keep passing first attempts (`accepted`). Only a valid grade with at least one failed check triggers a diagnostic hint and a fresh assisted attempt. The grader checks the assisted attempt in its own workspace. The export policy determines what happens if it passes:

- **Clean replay (`frontier_sft distill`):** run and independently grade a fresh, unassisted replay. Export only the passing replay (`recovered`). No assisted turns enter training.
- **Hint/context distillation ([`trajectory_sft export --teacher`](../README.md#verification-suite)):** require the exact original request with only the retry ID and injected system suffix changed. Pair the original clean prompt and tools with the verified retry's unchanged assistant and tool turns (`distilled`). There is no third attempt. This is not on-policy: review samples for reasoning that depends on the removed context.

The toolkit screens task text, hints and turns for known private data before forwarding them. A match aborts the export without printing the trace. Use only approved, de-identified inputs; screening cannot detect every disclosure.

The final gate requires the exact original clean context and scans the entire row, including tool schemas, arguments and results, for the teacher marker and normalized four-word fragments of the hint (the whole hint if shorter). A hit drops the entire row; no redaction can turn a failed row into a pass. This is a backstop, not a semantic or encoded-secret detector. Zero hint leakage depends on isolation: each attempt starts in a different workspace, the clean replay receives no teacher text or guided artifacts, and adapters must not share mutable caches, state, remote sessions or working trees between attempts. Keep grader/teacher outputs and logs outside both the model context and the training corpus.

## Adapter contract

An adapter is a trusted executable, potentially a wrapper around an existing model or grading harness. It receives the operation as its first argument and a single JSON request on stdin, and emits one JSON response on stdout. Use stderr for local diagnostics (adapter output is not forwarded into the corpus). No default provider or arbitrary shell-command tool is included.

| Operation | Request | Response |
|---|---|---|
| `query` | `instruction`, `deliverable`, `seed_prompts`, optional `test_oracles` (array of behavior descriptions) | `{"query":"…"}` |
| `rollout` | `rollout_id`, `checkpoint`, `checkout` (`repo`, `commit`), `messages`, `tools` | `{"rollout_id":"…","checkpoint":"…","turns":[…]}` |
| `verify` | `task` (query, source, required checks), `rollout` (its request), `turns` | e.g. `{"correctness":true,"performance":false}` |
| `hint` | `instruction`, `task`, failed `turns`, `failed_checks` | `{"hint":"…"}` |

The runner must resolve `checkpoint` to the immutable checkpoint supplied and echo the actual checkpoint and rollout ID. Give the model only the provided system/user messages and tool definitions; `checkout` is runner metadata for staging a fresh worktree, not an extra prompt. Have the grader inspect the actual artifacts in that workspace, with trusted test definitions (not tests controlled by the model). Runner and grader share the attempt workspace; the teacher gets only its request and its own workspace. The toolkit doesn't authenticate a model on the runner's behalf, validate that an external grader ran its checks, or sandbox model tool actions. Run adapters and tool actions with appropriate sandboxing, read-only test inputs, no write credentials, and no access to the reference solution from the model's checkout.

A tool-call turn has `role: "assistant"`, string `content` (may be empty) and `tool_calls`, e.g. `[{"id":"c1","type":"function","function":{"name":"read_file","arguments":{"path":"src/scan.comp"}}}]`. Each call has exactly one matching `{"role":"tool","tool_call_id":"c1","content":"…"}` result before the next assistant turn. IDs must be unique. Finish with one assistant text turn. Unknown roles, keys, tools and arguments are refused rather than silently stripped.
