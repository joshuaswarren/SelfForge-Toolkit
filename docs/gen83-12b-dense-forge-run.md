# Gen-8.3 12B-Dense Forge training run (Goal G54)

The Gen-8.3 12B-Dense candidate is trained as a **Darkhorse Forge compute job** on
included-credit GPUs, never on paid quota: the job is queued with `tier_policy:
free_only`, `budget_usd: 0`, `allow_paid: false`, so metered spend is zero by
construction (the Forge queue refuses paid dispatch for this job, and the receipt
records the provider-measured cost fields from the queue row).

## Run config

`configs/gen83-12b-dense-run.json` pins:

| field | value |
| --- | --- |
| family / generation | `12B-Dense` / `8.3` |
| base model | `google/gemma-4-12B-it` @ `43c9d014b231474fa7212dbb48a762566c2b255d` (Apache-2.0, ungated) |
| quantization | NF4 double-quant (bitsandbytes), bf16 compute |
| LoRA | r 64, alpha 128, dropout 0.05 on the language-model attention/MLP projections only |
| hyperparameters | lr 1.5e-5 (from `configs/five-domain.json` SelfForge-12B), seq 1024, 1 epoch, batch 1, grad-accum 8, seed 10815 |
| loss masking | assistant tail only (exact tail-span match; `full_text` recorded if a template drift forces the degraded mode) |
| dataset | `data/gen83_12b_dense_corpus.jsonl` (729 rows: 649 train / 80 val), SHA-256 pinned in the config |
| dispatch | Forge compute queue, provider `colab`, GPU `L4`, timeout 7200 s, `--budget-units 40` stop threshold |

## Dataset

`scripts/gen83_12b_dense_corpus.py` builds the corpus deterministically (seed
10815, byte-reproducible — `cmp` clean on rebuild) from committed repo data only:

- `data/lxe_inference_techniques_pairs.jsonl` — 560 sampled SelfForge domain pairs,
- `data/applesilicon_m5m6_specialist_pairs.jsonl` — 25 sizing pairs,
- `data/agentic_safety_calib.jsonl` — 32 calibration rows split into turns,
- 112 General-5-shaped synthetic rows (arithmetic, capitals, year extraction,
  list formatting, summary bounds) computed from the seed.

`data/heldout_math_tasks.json` is deliberately **not** a source: it is the
held-out math eval and training on it would contaminate that suite. The Forge job
re-verifies the corpus SHA-256 against the run config before training.

### Why the corpus was rebuilt (2027-01-01)

The Gen-8.3 release gate's holdout audit (`scripts/gen83_compare_and_promote.py`,
`_audit`) requires the training corpus to pass admission with **zero rejections**.
Run on the first build (`c60cd5fe…`) with the Gen-8.2 harness's own screen
(`gen8_dataset_hygiene.run_hygiene`, 13-gram index over the four gate suites plus
the v5 / Apple / python-bpb holdout benches, toolkit `1fe9e6fb`), it reported
0 contamination hits on every bench but **19 exact-duplicate rows**: the capitals
section drew 14 cities with replacement 32 times, so 10 groups of
`general/capital-*` rows repeated their payload under fresh ids, and `build()`
guarded ids only. The gate holds on exactly that ("holdout audit must pass every
training row with no rejections"), so the first checkpoint (`dh-3de9aac8…`, adapter
`63df10ab…`) could not promote whatever its benchmark scores.

The rebuilt corpus (`91768e0d…`) keeps 729 rows (649 train / 80 val); the lxe,
Apple Silicon, safety and arithmetic rows are byte-identical, the capitals now use
one city per row, and `build()` refuses duplicate row content (exit 44). Its audit:
729 in = 729 clean, 0 exact/AST/near duplicates, 0 contaminated, 0 hits on all nine
benches. `tests/test_gen83_12b_dense_corpus.py` pins all of this; both audits
are committed under `data/receipts/gen83-12b-dense-evidence/holdout-audit/`.
Until the retrain on the rebuilt corpus lands, the receipt below describes the
run that trained on `c60cd5fe…` (its checkpoint cannot promote); the retrain's
receipt replaces it and the first is kept under a dated name. The 35B-A3B run
shares this corpus file and still carries the superseded build in its committed
receipt (retrain pending); the 30B-Dense corpus has the same defect (18 exact
duplicates in `b54b32c1…`).

## Dispatch path

1. `tools/gen83_forge_dispatch.py add` queues the job on the Forge queue of the
   dispatch host (a box with the authenticated `colab` CLI); the queue assigns the
   Forge job id `dh-<32 hex>` and the script digest.
2. `tools/gen83_forge_dispatch.py watch --job <id>` ticks the queue until the job
   reaches a terminal state. Allocation can fail transiently when Colab has no L4
   capacity (HTTP 503 — the gen7 Colab runs hit the same); the dispatcher retries
   with a bounded backoff and stays on the same zero-spend policy. Each failed
   attempt costs 0.00 compute units because allocation never reached a running VM.
3. The worker uploads `scripts/gen83_12b_dense_forge_train.py` as the job's
   `train.py`, runs it on the allocated VM, and syncs `checkpoints.tar` back to
   `forge/runs/<job id>/`.
4. `tools/gen83_forge_receipt_merge.py` extracts that tar, checks the job row is
   `succeeded`, and writes the committed receipt
   `data/receipts/gen83_12b_dense_forge_receipt.json`.

## What the job produces

`checkpoints/run_receipt.json` (schema `selfforge-gen83-12b-dense-forge-run/1`)
carries every acceptance field:

- `forge_job_id` — the queue's `dh-…` id,
- `dataset.sha256` — recomputed from the bytes the job actually trained on,
- `base_model.revision` — the exact pinned HF commit plus the snapshot
  `config.json` SHA-256,
- `training.final_train_loss` and `training.eval_loss`,
- `checkpoint.adapter_model_safetensors_sha256` and per-file digests,
- `generation_check` — the acceptance load: the saved adapter is reloaded fresh
  from disk and completes one real greedy generation from a val prompt, with the
  prompt/output SHA-256 and token counts,
- `dispatch` — the zero-metered-spend facts (`spend_usd: 0`, `paid: false`,
  `tier_policy: free_only`), with the provider-measured `compute_units_used` in
  the merged `forge_job` section.

## Results

Forge job `dh-b3b95143d31643fcba5f828a26c4981d` (the retrain on the rebuilt
corpus; state `succeeded`): full receipt in
`data/receipts/gen83_12b_dense_forge_receipt.json`.

| acceptance field | value |
| --- | --- |
| Forge job | `dh-b3b95143d31643fcba5f828a26c4981d`, state `succeeded`, tier `subscription_included`, GPU `NVIDIA L4`; 1991 s end to end |
| dataset hash | `91768e0d8ff42a422ee41ac5a0d5b403c76cd326ca8f48e7c4215a56a41b4c02` (re-verified by the job from the committed corpus bytes; 649 train / 80 val, `assistant_tail` masking on every row) |
| base-model revision | `google/gemma-4-12B-it` @ `43c9d014b231474fa7212dbb48a762566c2b255d` (snapshot `config.json` sha256 `478c46e8…`) |
| final training loss | `2.189052` (last optimizer step; 82 steps, 649 micro-batches; mean of the last 10 steps `2.204565`), train time 1751 s |
| eval loss | `2.379668` over the 80 held-back val rows |
| checkpoint | PEFT adapter, `adapter_model.safetensors` sha256 `78dde5634d1e429ff4418340661c9802afac105e2a71629422b18c3dd2446c15`; `checkpoints.tar` sha256 `782de4577dc2d9e1d4da3ba48e2615d52d5e44f9fbf74d9479d8f54502a8da0b` |
| acceptance load + generation | adapter reloaded fresh from disk; one real greedy 128-token generation from val row `lxe/speculative/rejected-drafter-alternatives-survey` (output sha256 `01480745…`) |
| metered spend | `spend_usd: 0`, `allow_paid: false`, `tier_policy: free_only`; provider-measured `compute_units_used: 1.42` — included-credit Colab units, no paid quota |
| environment | torch 2.14.1+cu130, transformers 5.24.1, peft 0.22.0, bitsandbytes 0.51.0, Python 3.13.18 (Colab L4 runtime) |

The trained checkpoint stays in the synced `checkpoints.tar` under
`forge/runs/dh-b3b95143…/` on the dispatch host; the receipt records its
digests.

### Gate result: hold (2027-01-02)

The retrained checkpoint was evaluated with the unchanged Gen-8.2 harness
(`sf82.tar` `e5775db3…`) in int8 on a Colab L4 (no ≥ 37 GiB tier was
allocatable; 15.35 included units, $0) and compared against the Gen-8.2
12B-Dense baseline by `scripts/gen83_compare_and_promote.py`. Evidence and the
gate's own output: `data/receipts/gen83-12b-dense-evidence/`.

| suite | retrained (int8, L4) | Gen-8.2 (bf16, RTX PRO 6000) | gate |
| --- | --- | --- | --- |
| General-5 | 5/5 | 5/5 | floor ok |
| Canary-50 | 50/50 | 50/50 | floor ok |
| OptBench-v4 | 29/60 turn 1, 32/60 after repair | 21/60, 47/60 | −15, p = 6.1e-5 |
| OptBench-v5h | 15/42 turn 1, 18/42 after repair | 26/42, 31/42 | −13, p = 0.0072 |
| Combined-157 | 99 / 105 / 157 | 102 / 133 / 157 | **hold** |

Holdout audit on `91768e0d…`: 729 rows, 0 contaminated (passes). Decision
`models["12B-Dense"].decision = "hold"`, batch `hold`. The two-turn repair
gains +3 and +3 for this checkpoint where the baseline gains +26 and +5. Of the
32 per-task regressions across the two legs (15 on v4, 17 on v5h), 28 are
code-correctness failures — the kind int8 or a slower GPU does not explain —
and 4 are sub-1.5× speedup-bar misses where the baseline measured 2.8–6.6× on
the same task (plausibly the L4); 4 tasks were gained on v5h. The checkpoint is
not promoted and nothing is published.

Allocation took 19 queue attempts: Colab's assignment backend answered the
`POST /tun/m/assign` with a generic HTTP 503 on every GPU tier from 08:32Z to
about 12:28Z on 2027-01-01 (110 consecutive failures across A100, G4, H100 and
L4 in the CLI log; the offer `GET` kept returning 200, balance unchanged), so
each failed attempt cost 0 units.

#### Provenance: the first checkpoint

`dh-3de9aac8acc644fb844ba32e0d0ad1f8` trained on the first corpus build
`c60cd5fe…` (adapter `63df10ab…`, tar `3748111e…`, final training loss
`2.159761`, eval loss `2.400856`, 1.45 units). Its receipt is kept as
`data/receipts/gen83_12b_dense_forge_receipt-2026-12-31-dup-corpus.json`. It
cannot promote: the gate's holdout audit holds on the 19 duplicate rows in
that build (see *Why the corpus was rebuilt*).

### Dispatch-host note

The first completed run surfaced a Darkhorse Forge bug: `ssh_gpu.sync_artifacts`
uses `tempfile.NamedTemporaryFile(delete_on_close=…)` (Python 3.12+), so on a
Python 3.11 dispatch host every training run finished and then failed at
artifact sync with `TypeError`. The G54 dispatch host runs a staging copy of
Darkhorse with a 3.11-compatible `mkstemp`-based sync; upstream Darkhorse needs
the same one-line fix before Python 3.11 hosts can sync Forge jobs.

## Scope

This run produces and accepts the candidate checkpoint. The Gen-8.3 release
decision (vs the Gen-8.2 baselines, General-5 / Canary-50 / OptBench legs) stays
with `scripts/gen83_compare_and_promote.py` and is out of scope here.
