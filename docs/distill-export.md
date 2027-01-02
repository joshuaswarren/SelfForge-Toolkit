# Distillation data exporter: SelfForge-12B / SelfForge-35B (G21)

`python3 scripts/distill_export.py` turns verified 594B teacher-rollout
*wins* into SFT-ready JSONL in the exact chat token format of each production
text stack, with the source rollout hash of every row kept alongside it.
Stdlib-only, deterministic, CPU-only; no GPU, network service, or teacher
checkpoint.

A *win* here is narrow: a rollout the local verifier scored as a pass on all
four oracles (`kernel`, `inference`, `rsi`, `remnic`). The `distill_export.py`
CLI will not export anything else. The two callers that already grade their own
units — the Fireworks sampler and the strict builder — say so through
`prescreened` and are labelled that way on the receipt.

Two entry points share this exporter:

* `scripts/distill_export.py` — the four-oracle CLI, bound to per-rollout
  `selfforge-594b-rollout-receipt/2` receipts.
* `scripts/g21_sft_artifact.py` — the strict builder for a full captured batch:
  it clears `scripts/g21_rollout_gate.py` (300+ rollouts, a passing local
  verifier receipt for every line) and then requires every rollout to render
  for both students.

Neither writes a file on refusal, and both produce a checksummed artifact.

## Fail-closed pipeline

1. Every row is re-verified in-process (`verify_teacher_rollout`): teacher
   identity, CUDA/Metal target, sparse-logit well-formedness, and both SHA-256
   receipts. Rows the verifier rejects are skipped and counted — the exporter
   audits, it never trusts a "verified" label.
2. **Four-oracle gate.** A verified trace is exported only when the local
   verifier's receipt for it (`scripts/verify_594b_rollouts.py`, schema
   `selfforge-594b-rollout-receipt/2`) shows overall `verdict: pass` *and* a
   `pass` from each of `kernel`, `inference`, `rsi` and `remnic`. The receipt is
   bound to the rollout twice over: by `trace_sha256` (the sealed trace) and by
   `input_sha256` (the exact source line), and the line digest is checked
   against the batch, so a receipt for one line cannot admit another.

   Receipts are only meaningful with the batch line digests, so passing
   `oracle_receipts` without `source_digests` refuses: otherwise a row could
   carry an `input_sha256` that nothing checked.

   The one escape is `prescreened`: a caller that already graded every unit
   with its own oracle (the 594B sampler does, unit by unit, before keeping it)
   passes the oracle's name. It is recorded under `oracle.prescreened`, the rows
   carry no `oracles` passes because none were produced, and an empty name is
   refused. Passing `prescreened` together with receipts refuses — two
   admission paths at once leave it unclear which evidence admitted a row. It
   exists so that prescreened data is labelled, not so a plain batch can skip
   the gate; `scripts/distill_export.py` never sets it.

   Anything short of that is excluded and counted under `oracle.excluded`
   (`no_oracle_receipt` when there is no receipt for the trace, `oracle_fail`
   when a receipt exists but is not a four-pass one), with the failing oracles
   tallied under `oracle.failing`. A kernel-only `/1` receipt is not four
   passes, and the presence of an oracle line is not a pass — only
   `verdict: pass` counts. `--oracle-receipts` is required: with no receipts at
   all, and when no rollout passes all four, the run refuses (exit 44) rather
   than emit an empty or unearned dataset.
3. A verified, four-pass trace still needs a renderable payload: `messages`
   (`[{"role", "content"}, ...]`), non-empty `response`, optional `reasoning`.
   All three are sealed by the trace's `trace_sha256` (the canonical digest
   covers every key except `trace_sha256`), so what is exported is exactly
   what was audited. A four-pass trace without a usable payload refuses the
   whole run (exit 44, strict JSON receipt) — that is a producer bug.
4. `trace_id` values must be unique; zero verified traces or an empty family
   refuse the run.

## Provenance and checksums

Every exported row records, beside the rendered text:

* `input_sha256` — SHA-256 of the source rollout line it came from;
* `trace_sha256` — the sealed trace's own digest;
* `oracles` — the four passes it was admitted on
  (`{"kernel": "pass", "inference": "pass", "rsi": "pass", "remnic": "pass"}`).

So each SFT row traces back to one exact byte line of the source batch, and
the receipt (`selfforge-distill-export/1`) records each family's `sha256`,
`rows` and `distinct_texts` — the last because repeated samples of one prompt
can be byte-identical, and a row count alone would overstate the distinct
distillation data.

The output directory is a self-checking artifact:

```
distill-sft-12b.jsonl
distill-sft-35b.jsonl
receipt.json
SHA256SUMS
```

`SHA256SUMS` is sorted and `sha256sum -c`-readable, so integrity can be checked
without the source batch. `--verify DIR` rebuilds the artifact from the batch
and receipts and compares it byte for byte with `DIR`, including `SHA256SUMS`
itself and that the published sums describe the files present; an edited row
whose digests were recomputed still fails, because the rebuild comes from the
sources. Files are staged beside the destination: a new directory appears at
once, a populated one is replaced file by file, and a refusal writes no SFT
file.

Receipts are unsigned: this proves which rollouts the SFT came from, not who
sampled or graded them.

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
# 1. Grade the batch locally; one pass/fail receipt per rollout per oracle.
python3 scripts/verify_594b_rollouts.py samples.jsonl > receipts.jsonl

# 2. Export only the four-pass wins, with checksums.
python3 scripts/distill_export.py samples.jsonl --model both \
    --oracle-receipts receipts.jsonl --out-dir out --receipt out/receipt.json

# 3. Re-check a published artifact against its sources.
python3 scripts/distill_export.py samples.jsonl --model both \
    --oracle-receipts receipts.jsonl --verify out
(cd out && sha256sum -c SHA256SUMS)     # integrity only, without the sources
```

`--model` is `SelfForge-12B`, `SelfForge-35B` or `both`. Exit 0 on success, 44
on refuse.

A worked sample lives in `data/distill_export_sample/`: 5 traces, 4 four-pass
wins (one of which Gemma cannot render) and 1 corrupted control that has no
receipt, with `oracle-receipts.jsonl`, the receipt and `SHA256SUMS`. Each SFT
row's `input_sha256` matches the digest of the source line it came from.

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

The builder prescreens: it does not run the four oracles, so its export receipt
records `prescreened: scripts.g21_rollout_gate.local_verifier` under `oracle`
and its rows carry no `oracles` passes. That is deliberate — a builder that
graded every line with one local verifier must not present a batch as
four-oracle verified, which is the check `distill_export.py --oracle-receipts`
exists to make.

## From the sampler

`scripts/fireworks_rollouts.py` exports captured sampler output directly, and
also requires a correct answer, not just intact digests:

```sh
python3 scripts/fireworks_rollouts.py --rollouts a.jsonl b.jsonl --out-dir runs/sft
```

`selfforge/rollout_gate.py` passes each unit to `scripts/verify_594b_rollouts.py`
before the next one is read. The first unit without a pass aborts the run: exit
44, no output directory, and `runs/sft.abort.json`
(`selfforge-594b-export-abort/1`) with the reason, the number of units passed
before it and the verifier's receipt for the failed unit. A later run to the
same directory removes that file first. On success, `receipt.json` names the
gate as the prescreened oracle (`oracle.prescreened`) and counts the passes
per oracle under `sampler.oracle`. The artifact carries the same
`SHA256SUMS`, sealed over the SFT files and that final `receipt.json`, so
`(cd runs/sft && sha256sum -c SHA256SUMS)` verifies it without the sources.

CUDA and Metal units need `--allow-kernel-execution` on an isolated host with
that device, so one run cannot mix the two backends. `--dry-run` uses synthetic
offset arithmetic, graded by recomputing each offset.

## Tests

`tests/test_distill_export.py` — CPU-only tests cover both pinned token
formats, gen8-hygiene byte-parity, Gemma input and label parity, corrupted and
resealed-malformed trace filtering, the four-oracle gate (missing receipts, a
kernel-only `/1` receipt, one failing oracle, an oracle present but not
passing, and a receipt bound to the wrong source line), payload refusals,
duplicate ids, `SHA256SUMS` and `--verify` tamper detection, CLI exit codes and
byte-determinism.
