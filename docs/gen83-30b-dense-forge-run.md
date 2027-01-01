# Gen-8.3 30B-Dense Forge training run (Goal G54)

The 30B-Dense sibling of the Gen-8.3 12B-Dense Forge run
(`docs/gen83-12b-dense-forge-run.md`, PR #634): a single Darkhorse Forge job
trains the SelfForge-30B-Dense candidate on included-credit GPUs under the
`free_only` tier policy — metered spend is zero by construction — and commits
its run receipt.

## Run config

`configs/gen83-30b-dense-run.json` pins:

| field | value |
| --- | --- |
| family / generation | `30B-Dense` / `8.3` |
| base model | `meta-models/Muse-Glimmer-1.5-30B` @ `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` (Apache-2.0, ungated; `configs/five-domain.json` SelfForge-30B-Dense) |
| quantization | NF4 double-quant (bitsandbytes), bf16 compute |
| LoRA | r 64, alpha 128, dropout 0.0 on the language-model attention/MLP projections only |
| hyperparameters | lr 8e-6 (from `configs/five-domain.json` SelfForge-30B-Dense), seq 1024, 1 epoch, batch 1, grad-accum 8, seed 10830, PagedAdamW8bit |
| loss masking | assistant tail only (template-rendered answer + `<|eot|>`; the template's `esc()` escaping of caller text is replicated so every row masks exactly) |
| CE path | target-only chunked CE (chunk 128) behind a hard parity gate (|diff| <= 1e-2) against the stock HF loss — Muse-Glimmer's 202k vocab + `final_logit_softcapping` / `output_multiplier` head does not fit an L4 full-vocab |
| dataset | `data/gen83_30b_dense_corpus.jsonl` (769 rows: 689 train / 80 val), SHA-256 pinned in the config |
| dispatch | Forge compute queue, provider `colab`, GPU `L4`, timeout 10800 s, `--budget-units 60` stop threshold |

## Dataset

`scripts/gen83_30b_dense_corpus.py` builds the corpus from committed repo data
(seed 10830, byte-reproducible; the config pins the output SHA-256): LXE
inference-technique pairs, Apple Silicon M5/M6 sizing pairs, agentic-safety
calibration pairs, and 128 seeded General-5-shaped rows. It is the 12B-Dense
corpus recipe re-sampled for the 30B size. `data/heldout_math_tasks.json` is
deliberately not a source (contamination).

## Dispatch path

1. `tools/gen83_30b_forge_dispatch.py add` queues the job on the Forge queue of
   the dispatch host (a box with the authenticated `colab` CLI); the queue
   assigns the Forge job id `dh-<32 hex>` and the script digest.
2. `tools/gen83_30b_forge_dispatch.py watch --job <id>` ticks the queue until
   the job reaches a terminal state. Colab L4 allocation can fail transiently
   (the 12B run hit the same); failed attempts cost 0.00 compute units because
   allocation never reached a running VM.
3. The worker uploads `scripts/gen83_30b_dense_forge_train.py` as the job's
   `train.py`, runs it on the allocated VM, and syncs `checkpoints.tar` back to
   `forge/runs/<job id>/`.
4. `tools/gen83_30b_forge_receipt_merge.py` extracts that tar, checks the job
   row is `succeeded`, and writes the committed receipt
   `data/receipts/gen83_30b_dense_forge_receipt.json`.

## What the job produces

The job (same structure as the 12B job, plus the Muse-Glimmer specifics):
pinned config + SHA-verified corpus download, pinned-revision base snapshot,
NF4 double-quant QLoRA with assistant-tail-only masking, the parity-gated
target-only chunked CE, one epoch, held-back val eval, atomic adapter save
(`adapter_model.safetensors` + `files_sha256.json`), a fresh-reload acceptance
generation (greedy 128 tokens, stop ids from `generation_config.json` plus
`<|eot|>`/`<|eom|>`), and `checkpoints/run_receipt.json`.

## Results

<!-- RESULTS-PLACEHOLDER -->

## Scope

This run produces and accepts the candidate checkpoint. The Gen-8.3 release
decision (vs the Gen-8.2 baselines, General-5 / Canary-50 / OptBench legs) stays
with `scripts/gen83_compare_and_promote.py` and is out of scope here.
