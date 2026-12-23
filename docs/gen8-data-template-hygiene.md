# Gen-8 Muse Glimmer 30B & Qwen3.5/4 data/template hygiene (Halo T1-05)

Four fail-closed checks from the Halo competition winners that protect Gen-8 Muse Glimmer 30B and Qwen3.5/4
LoRA/SFT data. Pure stdlib (`scripts/gen8_data_template_hygiene.py`), deterministic, CPU-only — no weights, no
model download. Exit 0 pass, 44 refuse (same convention as `sft_overfit_guard`).

## What it checks

1. **Base-model self-generated general replay invariant** (`replay`).
   Dropping general replay collapses BFCL from 0.87 to 0.0375 (23x). `replay_invariant()` enforces a replay fraction
   floor (`MIN_GENERAL_REPLAY_FRAC = 0.30`) over the whole corpus and requires every replay row to declare
   `replay_source: base-self-generated` and `replay_kind: general` (top level and/or under `meta`, both locations
   checked independently so one never masks the other; conflicting values fail). A replay row without the
   provenance markers is a failure (`unverified_replay_rows`), not silently counted. `--no-provenance` counts
   legacy `replay: true` rows for older corpora. `min_replay_frac` must be a finite number in `[0, 1]` — NaN,
   infinity and out-of-range values are refused (exit 44, strict JSON receipt).

2. **Qwen3.5/4 multi-turn last-turn unrolling** (`unroll`).
   Qwen3.5's chat template emits the `<think>` reasoning scaffold only for the *last* assistant turn; earlier
   assistant turns render the history form with an empty `<think>\n\n</think>` block, losing their
   `reasoning_content`. `unroll_last_turn(messages)` splits a conversation into one example per assistant turn
   (`messages[:i + 1]`) so every answer is rendered in the last-turn position (`render_qwen35`) with its reasoning
   in the scaffold; `unrolled_renders()` returns the rendered texts. The delimiters are plain ASCII `<think>` /
   `</think>` (bytes `3c 74 ...`, no U+200B).

3. **D-112 eval seeds + deterministic FlashAttention lock** (`seeds`, `det-fa`).
   `eval_seed(row_id, sample, request)` is a SHA-256 of the canonical `(row, sample, request)` tuple mapped to a
   non-negative 63-bit integer (`d112-row-sample-request-sha256/1`): same tuple -> same seed on every process;
   any component change gives a new seed. `eval_seed_grid()` enumerates a full grid. `lock_det_fa(recipe)` returns a
   copy with `deterministic: true`, `attn_implementation` defaulting to `sdpa`, and a `flash_attention_2` recipe
   carrying `flash_attn_deterministic: true` plus `env.FLASH_ATTENTION_DETERMINISTIC=1`;
   `check_det_fa_lock()` refuses an unlocked recipe and `check_muse_glimmer_lora_recipe()` requires a Muse Glimmer
   model name, a non-empty `lora` block, an integer `seed` and the lock.

4. **Parallel tool-call / anti-IPI DPO+SFT dataset schema** (`dataset`).
   `check_parallel_tool_call_row()` requires >= 2 tool calls in one assistant message, unique ids, `function.name`,
   JSON-object `function.arguments`, one matching `role: tool` reply per call before the next non-tool message,
   no orphan tool replies and an assistant answer at the end. `check_anti_ipi_dpo_row()` requires the prompt,
   distinct non-empty `chosen`/`rejected` (a string, or a message list whose final message is the assistant
   answer — user/tool text never counts for distinctness or retention), an `injection` description and (when given)
   the `decoy_true_value`
   retained in `chosen`; `check_anti_ipi_sft_row()` requires the final assistant answer, `injection` and decoy
   retention. `check_dataset(..., kind="mixed")` dispatches on each row's `kind` and refuses a mix that is missing
   any of the three kinds (anti-IPI DPO+SFT must be co-mixed with parallel tool-call pairs; single-call anti-IPI
   training regressed BFCL `parallel_multiple` 80.0% -> 62.5%).

## Usage

```sh
python3 scripts/gen8_data_template_hygiene.py replay out/train.jsonl
python3 scripts/gen8_data_template_hygiene.py dataset pairs.jsonl --kind mixed
python3 scripts/gen8_data_template_hygiene.py unroll chat.json
python3 scripts/gen8_data_template_hygiene.py seeds --rows 4 --samples 2 --requests 2
python3 scripts/gen8_data_template_hygiene.py det-fa recipe.json --lock
```

Every subcommand takes `--json` for a `selfforge-gen8-data-template-hygiene/1` receipt with `ok`, counts,
`failures` (or `findings`). `det-fa --lock` also prints the locked recipe.

## Tests

`tests/test_gen8_data_template_hygiene.py` — 68 synthetic, deterministic, CPU-only pytest cases: floor/borderline/
missing/unverified/legacy replay rows (including meta/top-level masking and conflicting provenance, non-finite
floors), the multi-turn render losing history reasoning and unroll restoring every turn's reasoning as last turn
(plus plain-ASCII delimiter bytes), seed determinism/golden value/grid uniqueness/argument validation, the det-FA
lock and Muse Glimmer recipe contract (plus malformed env), each tool-call and anti-IPI row error path (including
message-list replies), the mixed co-mix requirement, non-string row kinds and CLI refusal exit codes.

```sh
python3 -m pytest tests/test_gen8_data_template_hygiene.py -q
```

## Limits

The Qwen3.5/4 renderer models the observed last-turn `<think>` behaviour as pure Python (it is not the real
Jinja chat template and not a tokenizer); the dataset schema is the Gen-8 training-data contract, not a guarantee
of training quality.
