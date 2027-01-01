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
| LoRA | r 32, alpha 64 (alpha/r = 2), dropout 0.0 on the language-model attention/MLP projections only — the r64/alpha128 default ran out of memory at the first training step on the L4 (21.26 GiB allocated); r32 halves the adapter footprint |
| hyperparameters | lr 8e-6 (from `configs/five-domain.json` SelfForge-30B-Dense), seq 1024, 1 epoch, batch 1, grad-accum 8, seed 10830, PagedAdamW8bit |
| loss masking | assistant tail only (template-rendered answer + `<|eot|>`; the template's `esc()` escaping of caller text is replicated so every row masks exactly) |
| CE path | target-only chunked CE (chunk 128) behind a hard parity gate (|diff| <= 1e-2) against the stock HF loss — Muse-Glimmer's 202k vocab + `final_logit_softcapping` / `output_multiplier` head does not fit an L4 full-vocab |
| dataset | `data/gen83_30b_dense_corpus.jsonl` (769 rows: 689 train / 80 val), SHA-256 pinned in the config |
| dispatch | Forge compute queue, provider `colab`, GPU `L4`, timeout 10800 s; `--budget-units 60` is forwarded to the queue and the Forge Colab provider stops the job once the observed drop in account compute units reaches it (a stop threshold, not a purchase) |

## Dataset

`scripts/gen83_30b_dense_corpus.py` builds the corpus from committed repo data
(seed 10830, byte-reproducible; the config pins the output SHA-256): LXE
inference-technique pairs, Apple Silicon M5/M6 sizing pairs, agentic-safety
calibration pairs, and 112 seeded General-5-shaped rows. It is the 12B-Dense
corpus recipe re-sampled for the 30B size. `data/heldout_math_tasks.json` is
deliberately not a source (contamination).

## Dispatch path

1. `tools/gen83_30b_forge_dispatch.py add` queues the job on the Forge queue of
   the dispatch host (a box with the authenticated `colab` CLI); the queue
   assigns the Forge job id `dh-<32 hex>` and the script digest. `add` refuses
   (exit 2) unless the config's `forge_dispatch` block is the free-only shape
   (provider `colab`, `tier_policy` `free_only`, `allow_paid` false,
   `budget_usd` `"0"`), so a config edit cannot turn this into a paid job.
2. `tools/gen83_30b_forge_dispatch.py watch --job <id>` ticks the queue until
   the job reaches a terminal state. Colab L4 allocation can fail transiently
   (the 12B run hit the same); failed attempts cost 0.00 compute units because
   allocation never reached a running VM.
3. The worker uploads `scripts/gen83_30b_dense_forge_train.py` as the job's
   `train.py`, runs it on the allocated VM, and syncs `checkpoints.tar` back to
   `forge/runs/<job id>/`.
4. `tools/gen83_30b_forge_receipt_merge.py` extracts that tar, checks the job
   row is `succeeded`, and writes the committed receipt
   `data/receipts/gen83_30b_dense_forge_receipt.json`. The queue row, not the
   job's own claims, decides the spend statement: a row that authorized paid
   quota, carries a non-zero USD budget, or ran on a tier other than the
   included-credit ones is refused (exit 44), and the receipt's `spend_check`
   block records the coverage that paid for the run.

## Two trainer defects fixed before the first full run

Both only show up on the GPU, and each would have cost an L4 allocation before
failing; `tests/test_gen83_30b_forge_train.py` pins them on CPU.

- **Ragged parity probe.** The gate stacked the first three train rows into one
  batch. They tokenize to different lengths and are never padded, so
  `torch.tensor` raised `ValueError: expected sequence of length 549 at dim 1
  (got 615)` after the base download, before a step trained. The gate now scores
  one row per forward and gates on the worst per-row gap; the per-row probes land
  in the receipt as `training.ce.probe_detail`.
- **Trained model kept alive at the acceptance reload.** `del pmodel` plus
  `backbone = lm_head = None` still left `model` (the pre-PEFT handle on the
  same base object) bound, so the trained text stack stayed resident next to the
  fresh NF4 base, which does not fit an L4. Every closure now reaches the model
  through the `live` dict, the reload clears it, and `model` goes with `pmodel`.
- `eval_before_loss` was computed after training; it is now the true
  pre-training pass over the val rows.

## What the job produces

The job (same structure as the 12B job, plus the Muse-Glimmer specifics):
pinned config + SHA-verified corpus download, pinned-revision base snapshot,
NF4 double-quant QLoRA with assistant-tail-only masking, the parity-gated
target-only chunked CE, one epoch, held-back val eval, atomic adapter save
(`adapter_model.safetensors` + `files_sha256.json`), a fresh-reload acceptance
generation (greedy 128 tokens, stop ids from `generation_config.json` plus
`<|eot|>`/`<|eom|>`), and `checkpoints/run_receipt.json`.

## Results

Forge job `dh-7e03c742efd047a282fc0b1130a1331c` (the succeeded job; the six
earlier attempts are listed below): full receipt in
`data/receipts/gen83_30b_dense_forge_receipt.json`.

| acceptance field | value |
| --- | --- |
| Forge job | `dh-7e03c742efd047a282fc0b1130a1331c`, state `succeeded`, tier `subscription_included`, GPU `NVIDIA L4`, queued 2027-01-01T04:29:16Z, last heartbeat 05:35:45Z; the trainer's own `elapsed_seconds` 3,828 s runs from its first log line, after the L4 allocation |
| dataset hash | `b54b32c168a24e7c1eda990bdab7de6bd456995ff10a649902d0146aebc34163` (re-verified by the job from the committed corpus bytes; 689 train / 80 val, `assistant_tail` masking on every row, 0 rows dropped, 769/769 prompt-prefix matches, 290,439 target tokens) |
| base-model revision | `meta-models/Muse-Glimmer-1.5-30B` @ `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` (`muse_glimmer`; snapshot `config.json` sha256 `31b40c16…`) |
| CE parity gate | target-only 2.225494 vs stock HF 2.224412; worst probe row 0.002439 against the 1e-2 gate (`output_multiplier` then softcap 20.0; per-row probes in the receipt's `training.ce.probe_detail`) |
| val CE, before → after | `2.329958` → `1.955723` over the same 34,378 target tokens (80 held-back rows) |
| final training loss | `2.025098` (mean of the last 10 optimizer steps; 87 steps over 689 micro-batches, the last step one row) |
| peak VRAM | `21.05 GiB` on the 22.03 GiB L4 |
| checkpoint | PEFT adapter r32/alpha64, `adapter_model.safetensors` sha256 `6eaea6b0ae71efb0c9a271b225d31e7fcfe254117d9fe09ed21c85edc880b89a`; synced `checkpoints.tar` (866,795,520 B) sha256 `52c398b824b15320029232f876767d86dc484d48f81286e035a9d5f33a9383e4` |
| acceptance load + generation | adapter reloaded fresh from disk after the trained copy was released (0.80 GiB still allocated); one greedy 128-token generation from val row `lxe/attention-kernels/shape-based-attention-launch-planner` (output sha256 `c33db16dac1e0faedc117e65a9570c34e9a75e938b725091bc3ce04b3bd5f1b4`, 32.8 s, ran to the token cap without hitting a stop id) |
| metered spend | `spend_usd: 0`, `allow_paid: false`, `tier_policy: free_only`, `budget_usd: "0"`; provider-measured `compute_units_used: 2.73` — included-credit Colab units, no paid quota. The merge tool judged the queue row and wrote `spend_check` (`metered_spend_usd: "0"`, coverage "included Colab compute units (subscription)") |
| environment | torch 2.14.1+cu130, transformers 5.24.1, peft 0.22.0, bitsandbytes 0.51.0, Python 3.13.18 (Colab L4 runtime) |
| executed bytes | queue-row script digest `cc90b333282c5be1c2438cc6b6404012f2931c3faa66ab96d0dc18b27b45e9c7` = `scripts/gen83_30b_dense_forge_train.py` and config digest `b04186274154422dc8d3b7cc1b6ed4c91f0f768903efbfdf72dc7b9737b0f093` = `configs/gen83-30b-dense-run.json`, both at this commit |

The trained checkpoint stays in the synced `checkpoints.tar` under
`forge/runs/dh-7e03c742…/` on the dispatch host; the receipt records its
digests. Promotion against the Gen-8.2 baselines is the separate
compare-and-promote gate.

### Earlier attempts on the same queue (all 0 USD)

| job | outcome | included units |
| --- | --- | --- |
| `dh-c62c33b3…`, `dh-4b3e75de…`, `dh-0e677ba4…`, `dh-c9ba80c9…`, `dh-80800b8d…` | `colab new --gpu L4` timed out or exited non-zero (no L4 capacity at the time); never reached a VM | 0.00 |
| `dh-0a3f1a8e…` | cancelled by its dispatcher before training (the trainer it carried still had the ragged parity probe) | 0.09 |
| `dh-157e57520d844134aacc7cc967f3bfee` | everything up to the first training step passed (769/769 masked, parity 0.002439, val CE before 2.3300), then the r64/alpha128 adapter ran out of memory on the 22.03 GiB card; the config moved to r32/alpha64 | 0.18 |

Queue-measured included Colab compute units across the goal: 3.00 (0.09 + 0.18 +
2.73). The account balance read 3761.75 at 03:47Z (with the cancelled job
already on its VM) and 3758.20 after the job (3.55): the difference is
allocation waiting that the provider recorded as 0.00 because no heartbeat ran.

### Dispatch-host note

The dispatch host runs Python 3.11, below Darkhorse's declared
`requires-python >= 3.12`, and `SSHGPU.sync_artifacts` uses the 3.12+
`NamedTemporaryFile(delete_on_close=…)` API. Forge jobs there sync through a
staged Darkhorse copy with a 3.11-compatible `sync_artifacts`
(`~/src/darkhorse-g54`); the durable fix is a 3.12+ interpreter on that host,
not a change to Darkhorse's contract.

## Scope

This run produces and accepts the candidate checkpoint. The Gen-8.3 release
decision (vs the Gen-8.2 baselines, General-5 / Canary-50 / OptBench legs) stays
with `scripts/gen83_compare_and_promote.py` and is out of scope here.
