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
2. **Oracle gate.** A verified trace is exported only when the local verifier's
   receipt for it (`scripts/verify_594b_rollouts.py`, schema
   `selfforge-594b-rollout-receipt/2`, bound to the exact trace by
   `trace_sha256` and `trace_id`) shows an overall pass and a pass from each of
   the four oracles: kernel, inference, rsi and remnic. A trace without such a
   receipt is excluded and counted under `oracle.excluded`
   (`no_oracle_receipt`, or `oracle_fail` with the failing oracles counted);
   a batch with no receipts at all refuses the run (`--oracle-receipts` is
   required). Every exported row carries the four passes it was admitted on
   (`"oracles": {"kernel": "pass", ...}`).
3. A verified trace still needs a renderable payload: `messages`
   (`[{"role", "content"}, ...]`), non-empty `response`, optional `reasoning`.
   All three are sealed by the trace's `trace_sha256` (the canonical digest
   covers every key except `trace_sha256`), so what is exported is exactly
   what was audited. A verified trace without a usable payload refuses the
   whole run (exit 44, strict JSON receipt) — that is a producer bug.
4. `trace_id` values must be unique; zero verified traces, an empty family or
   no four-pass rollout refuse the run.

## The four oracles

`scripts/verify_594b_rollouts.py` scores each sealed rollout against the four
kinds of the zero-contamination trace loader (`scripts/clean_trace_loader.py`).
A rollout passes only when a local reference owns its prompt and all four
oracles pass; nothing the sampler says about itself is trusted.

| oracle | owns the prompt when | passes when |
|---|---|---|
| kernel | it is an OptBench-v5 (CUDA), OptBench-Apple (Metal) or bugfix-gauntlet (unit) task, or the canonical prompt of a verified kernel trace | the answer passes the task's real tests and timing (`--allow-kernel-execution` for CUDA/Metal on an isolated GPU host; the gauntlet always runs in its sandbox), or is byte-identical to the verified kernel and cites that trace's own measurement; otherwise every ```python block parses |
| inference | it is an inference pair's `prompt` | the answer carries every measurement the reference `response` carries; every lxe citation names a pair |
| rsi | always | the attempt row shaped from the rollout clears `trace_verifier.rsi_findings` (verdict, `finish_reason: stop` on a pass), and a `verdict: pass` stamped on a kernel task agrees with what the kernel oracle measured |
| remnic | it is a recall probe's query over a verified store | the store verifies against its manifest, the answer carries every expected record verbatim and no other; every cited memory path is in the store; no store, no pass |

Receipts are unsigned: the CUDA/Metal workers stay trusted local hosts.

## Run

```sh
python3 scripts/verify_594b_rollouts.py --inference pairs.jsonl --rsi attempts.jsonl \
    --remnic memory/ --probes probes.jsonl batch.jsonl > receipts.jsonl   # exit 1 = some rollout failed
python3 scripts/distill_export.py batch.jsonl --model both --out-dir out \
    --oracle-receipts receipts.jsonl --receipt out/receipt.json
```

`--model` is `SelfForge-12B`, `SelfForge-35B` or `both`. Outputs are
`distill-sft-12b.jsonl` / `distill-sft-35b.jsonl`; the receipt
(`selfforge-distill-export/1`) records verified/rejected counts, rejection
codes, the oracle gate (`admitted`, `excluded`, `failing` per oracle),
per-family row counts, unrenderable counts and output digests.
Exit 0 on success, 44 on refuse.

A worked sample lives in `data/distill_export_sample/`: `verified-rollout-batch.jsonl`
(4 rollouts a reference owns, over harvest prompts and a Remnic probe, plus 1
corrupted trace), `inference-pairs.jsonl`, the `oracle-receipts.jsonl` the
verifier gives them, both SFT files and `receipt.json` (4 admitted, 1 rejected
by the teacher verifier, 1 unrenderable for 12B), with digests in `SHA256SUMS`.
`tests/test_g21_rollout_batch.py` recomputes the receipts and the export.

## CI receipt

`.github/workflows/g21-oracle-receipt.yml` runs `scripts/g21_rollout_batch.py`:
the committed kernel traces, harvest rows and Remnic snapshot are verified by
`scripts/trace_verifier.py`, screened for zero contamination against the
committed training corpora (only clean rows become references), then a batch of
300+ 594B rollouts is scored against the four oracles and exported under the
gate. Without `--samples` the batch is a deterministic control batch built over
the clean references — positive controls (the references' own answers) must
pass all four oracles and be exported, negative controls (a mutated kernel, a
program that does not parse, an answer without the reference's measurements, a
truncated pass, the wrong memory, a prompt nothing owns) must fail the oracle
they target and stay out of SFT. It is not Fireworks output, and it never
executes the gauntlet: hosted runners cannot create user namespaces, so there
the unit oracle fails closed (`tests/test_verify_594b_rollouts.py` runs it where
they exist). A harvest can hold several verified tuning candidates of one
kernel task, whose canonical prompts are identical: the fastest measured
candidate (its timestamp, then `trace_id`, breaking ties) is that prompt's
kernel reference. `data/receipts/g21_oracle_receipt.json` is that batch's
committed receipt: 322 rollouts, 209 four-pass and exported, 113 controls
excluded, zero exported without four passes; every control-batch run must
reproduce it
(`--check`), so a moved reference or a changed oracle fails the job. A captured
batch gets the same receipt with `workflow_dispatch` (upload `samples.jsonl` as
a `g21-rollouts` artifact and pass the run id); the capture and its SFT text
are never uploaded.

## Sampler gate

`scripts/g21_sampler_batch.py` wires the Fireworks 594B free-tier rollout
budget (`tools/fireworks_sampler.py`: at most 300 requests per session, none at
or after 2027-01-07 00:00 UTC) to the local verifier gate. It builds 300
requests over the prompts the clean kernel, inference, RSI and Remnic
references own, drives the sampler session with a local replay sampler command
(`--emit-answers`: the references' own answers; no Fireworks client, no API
key), grades the sampler's stdout with `scripts/verify_594b_rollouts.py` and
checks every rollout with `scripts/g21_rollout_gate.py` — all 300 must pass all
four oracles. Only then is `rollouts.jsonl` written, beside `receipts.jsonl`
and `receipt.json`; the receipt records `paid_api_calls: 0` and the sampler
session (`used: 300` of `max_rollouts: 300`).

`.github/workflows/g21-fireworks-sampler.yml` runs that pipeline in CI under
the outbound-network counter (`tools/ci_airgap_smoke.py --receipt`): the run
must report zero outbound cloud calls, and the committed
`data/receipts/g21_sampler_receipt.json` must reproduce (`--check`).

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

## Tests

`tests/test_distill_export.py` — CPU-only tests cover both pinned token
formats, gen8-hygiene byte-parity, Gemma input and label parity, corrupted and
resealed-malformed trace filtering, the oracle gate (no receipts, a missing or
failing receipt, a receipt bound to another trace, four passes on every row),
payload refusals, duplicate ids, CLI exit codes and byte-determinism.
`tests/test_verify_594b_rollouts.py` — each oracle's pass and fail lines against
real references, the all-four rule, bad input. `tests/test_g21_rollout_batch.py`
— the control batch, the SFT gate and the committed receipts.
`tests/test_g21_sampler_batch.py` — the sampler gate: 300 verified rollouts,
`paid_api_calls: 0`, the 300-request session, refused exports when an oracle
fails, and the committed receipt reproducing.
