# Distillation data exporter: SelfForge-12B / SelfForge-35B (G21)

`python3 scripts/distill_export.py` turns a batch of 594B teacher-rollout
traces (`selfforge-teacher-rollout/1`, verified by
`selfforge/teacher_rollout_verifier.py`) into SFT-ready JSONL in the exact
chat token format of each production text stack. Stdlib-only, deterministic,
CPU-only; no GPU, network service, or teacher checkpoint.

## Fail-closed pipeline

1. Every row is re-verified in-process (`verify_teacher_rollout`): teacher
   identity, CUDA/Metal target, sparse-logit well-formedness, and both SHA-256
   receipts. Rows the verifier rejects are skipped and counted — the exporter
   audits, it never trusts a "verified" label.
2. A verified trace still needs a renderable payload: `messages`
   (`[{"role", "content"}, ...]`), non-empty `response`, optional `reasoning`.
   All three are sealed by the trace's `trace_sha256` (the canonical digest
   covers every key except `trace_sha256`), so what is exported is exactly
   what was audited. A verified trace without a usable payload refuses the
   whole run (exit 44, strict JSON receipt) — that is a producer bug.
3. `trace_id` values must be unique; zero verified traces or an empty family
   refuse the run.

## Token formats

* **SelfForge-12B** (`google/gemma-4-12B-it`, `gemma4_unified`): `<bos>` plus
  one `<|turn>{role}\n{content}<turn|>\n` block per message, assistant
  rendered as `model`. The generation context ends with the
  `<|channel>thought\n<channel|>` empty-thought block. Both `prompt` and
  `text` retain it exactly once at the answer boundary, even if the teacher
  already included it. It is masked, never part of `completion`.
  `system`/`tool` prompts are not renderable in this contract and count as
  per-family `unrenderable` in the receipt.
* **SelfForge-35B** (`Qwen/Qwen4-35B-A3B`, `qwen4_moe`): Qwen3.5/4 ChatML with
  the last-turn `<think>` quirk, byte-identical to
  `gen8_data_template_hygiene.render_qwen35` (pinned by
  `test_qwen4_renderer_matches_gen8_hygiene`). History assistant turns render
  the empty `<think>\n</think>` scaffold; `reasoning` lands in the final
  turn's think block; the completion closes it and ends at `<|im_end|>`.

Each row stores the training sequence as `text == prompt + completion`.
To match `train_qlora.answer_only`, tokenize `prompt` and `completion`
separately without extra special tokens, concatenate their token IDs and
mask all prompt labels with `-100`. Model ids and `model_type` come from
`configs/five-domain.json`, never from a local copy.

## Run

```sh
python3 scripts/teacher_rollout_verifier.py batch.jsonl        # audit first (exit 0 = all accepted)
python3 scripts/distill_export.py batch.jsonl --model both --out-dir out --receipt out/receipt.json
```

`--model` is `SelfForge-12B`, `SelfForge-35B` or `both`. Outputs are
`distill-sft-12b.jsonl` / `distill-sft-35b.jsonl`; the receipt
(`selfforge-distill-export/1`) records verified/rejected counts, rejection
codes, per-family row counts, unrenderable counts and output digests.
Exit 0 on success, 44 on refuse. A worked sample (4 verified + 1 corrupted
trace) lives in `data/distill_export_sample/` with its receipt and digests.

## Source-bound artifact

`distill_export.py` skips rejected rows and does not record its source file.
To train from a full captured batch, use the strict builder:

```sh
python3 scripts/g21_sft_artifact.py --samples samples.jsonl --receipts receipts.jsonl --out-dir out
python3 scripts/g21_sft_artifact.py --samples samples.jsonl --receipts receipts.jsonl --verify out
(cd out && sha256sum -c SHA256SUMS)
```

The batch must clear `scripts/g21_rollout_gate.py` (300+ rollouts, a local pass
for every line) and every rollout must render for both students; otherwise
nothing is written and the exit code is 44. `receipt.json`
(`selfforge-g21-sft-artifact/1`) records the SHA-256 of both source files, each
rollout's `input_sha256` and `trace_sha256` in source order, and each SFT file's
digest, row count and `distinct_texts`. `--verify` rebuilds the artifact from
the source files and compares every byte. `sha256sum -c` checks integrity only.
Receipts are unsigned, so neither check proves who sampled or graded a rollout.

## Tests

`tests/test_distill_export.py` — CPU-only tests cover both pinned token
formats, gen8-hygiene byte-parity, Gemma input and label parity, corrupted and
resealed-malformed trace filtering, payload refusals, duplicate ids, CLI exit
codes and byte-determinism.
