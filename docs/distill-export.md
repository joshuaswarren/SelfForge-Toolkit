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
4. **Oracle gate (G21).** Every verified rollout must carry a passing score
   from each of the four local oracles, supplied as a ledger and bound to the
   rollout's exact bytes — see below. A rollout without one refuses the whole
   run before any SFT file is written: a partially graded batch is not
   exportable.

## Oracle gate (G21)

`--oracle-scores` is required; there is no ungated export. The ledger
(`selfforge-594b-oracle-scores/1`, strict JSONL, one object per rollout)
comes from the local oracles, never from the sampler — the exporter checks
coverage, binding and evidence shape, not the origin of the file:

```json
{"schema": "selfforge-594b-oracle-scores/1", "trace_id": "teacher-cuda-0001",
 "trace_sha256": "<the rollout's canonical digest>",
 "oracles": {
   "kernel":    {"verdict": "pass", "verifier": "cuda", "task_id": "v5-pub-001",
                 "speedup": 2.5, "max_abs_err": 0.0},
   "inference": {"verdict": "pass", "target": "cuda", "token_count": 3,
                 "logit_rows": 3, "vocab_size": 262144},
   "rsi":       {"verdict": "pass", "finish_reason": "stop"},
   "remnic":    {"verdict": "pass", "records": 3, "bundle_sha256": "<sha256 of bundle.json>"}}}
```

* **Binding.** A row is found by `trace_id` and must hold the `trace_sha256`
  of the rollout it grades; the exporter re-verifies that digest from the
  bytes, so scores for other bytes — the same rollout before an edit, or a
  sibling rollout — never bind. A row naming a rollout the batch does not
  hold, a duplicate row, a duplicate JSON key, `NaN`/`Infinity`, a missing
  oracle, or any field beyond the ones shown (per row, and per score) refuses
  the run.
* **kernel** — the `selfforge-594b-rollout-receipt/1` row
  `scripts/verify_594b_rollouts.py` emits: `verifier` is `cuda`, `metal` or
  `unit`; a measured pass carries a finite `speedup` of at least 1 and a
  finite non-negative `max_abs_err` from the rollout's own accelerator (the
  per-task threshold, 1.5x on both pinned suites, is the receipt producer's
  check); a bugfix-gauntlet `unit` pass carries neither.
* **inference** — the `selfforge-teacher-rollout-verify/1` result for the
  rollout. `target`, `token_count`, `logit_rows` and `vocab_size` must equal
  what the exporter just re-verified in-process, so the score cannot be
  copied between rollouts.
* **rsi** — the RSI-3 attempt rule of `scripts/trace_verifier.py`: a `pass`
  must have finished with `finish_reason: stop`; a truncated attempt is not a
  verified win.
* **remnic** — the memory export the rollout drew on verified under
  `trace_verifier.verify_remnic_export`: at least one record, and the export
  is named by the SHA-256 of its `bundle.json`.

Every failing oracle is named in the refusal. Rows for rollouts the teacher
verifier rejected are not consulted (nothing of theirs is exported) but must
still be well-formed ledger rows. The receipt's `oracles` section records the
required set, the per-oracle pass counts, the kernel verifiers seen and the
canonical digest of the ledger (`scores_sha256`); every exported row carries
`oracles`: the four verdicts that let it through.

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
python3 scripts/verify_594b_rollouts.py --allow-kernel-execution < batch.jsonl > kernel-receipts.jsonl
python3 scripts/distill_export.py batch.jsonl --model both \
    --oracle-scores oracle-scores.jsonl --out-dir out --receipt out/receipt.json
```

`--model` is `SelfForge-12B`, `SelfForge-35B` or `both`; `--oracle-scores`
is the ledger above, one row per verified rollout. Outputs are
`distill-sft-12b.jsonl` / `distill-sft-35b.jsonl`; the receipt
(`selfforge-distill-export/1`) records verified/rejected counts, rejection
codes, the `oracles` section, per-family row counts, unrenderable counts and
output digests. Exit 0 on success, 44 on refuse, and nothing is written on a
refusal. A worked sample (4 verified + 1 corrupted trace, its
`oracle-scores.jsonl`, the outputs, receipt and `SHA256SUMS`) lives in
`data/distill_export_sample/`; like the sample's logits, its scores show the
format, not a record of real grading.

## CI

The `python` job runs `tests/test_distill_export.py` on every PR, whatever
Squeal selects: the committed sample must reproduce byte for byte beside its
ledger and `SHA256SUMS`, and dropping any one oracle from any one of its
rollouts — or a failing verdict, a score for other bytes, a copied inference
result, a truncated RSI pass, an empty Remnic export — must refuse the export
with exit 44 and no output file.

## Tests

`tests/test_distill_export.py` — CPU-only tests cover both pinned token
formats, gen8-hygiene byte-parity, Gemma input and label parity, corrupted and
resealed-malformed trace filtering, payload refusals, duplicate ids, CLI exit
codes and byte-determinism, and the oracle gate: one refusal per failing
oracle shape, binding to the rollout bytes, ledger integrity, and the
committed-sample positive and negative controls.
