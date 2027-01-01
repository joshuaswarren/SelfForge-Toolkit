# Gen-8.3 35B-A3B Forge training run (Goal G54)

The Gen-8.3 35B-A3B candidate is trained as a **Darkhorse Forge compute job**. The job is
queued `auto` so the Forge offers the zero-cost tiers first on every tick - trusted SSH, then
the included Colab units - and only when neither places may it rent the one budgeted
CloudRift variant the run config declares, under a hard `budget_usd` cap. That
rental is settled from the account's **promotional balance** (included credit), and the
receipt proves it from the provider ledger (`included_credit`) instead of asserting it. Paid
quota in the sense of a card is never reachable: the cap is two orders of magnitude below the
balance, and the ledger has no card payment on it.

## Run config

`configs/gen83-35b-a3b-run.json` pins:

| field | value |
| --- | --- |
| family / generation | `35B-A3B` / `8.3` |
| base model | `Qwen/Qwen4-35B-A3B` @ `c93e56b88723044caa5fb44d752795e41f7a0cc8` (Apache-2.0, ungated; `Qwen4MoeForConditionalGeneration`: 40 hybrid layers - 10 `indexed_attention`, 30 `linear_attention` - 256 routed experts, k = 8, a vision tower, an MTP head and a hashed n-gram PLE table) |
| snapshot | 33 safetensors shards, 113,646,523,896 bytes (105.84 GiB); the n-gram table alone is 38.15 GiB in bf16 (10,000,000 x 2048) |
| tokenizer | `tokenizer-compat/` (stock TokenizersBackend). The root tokenizer carries a `trust_remote_code` auto_map and is never used |
| quantization | NF4 double-quant (bitsandbytes), bf16 compute, `attn_implementation="sdpa"` |
| placement | n-gram PLE table on CPU, unmapped in `device_map`; every other tensor on GPU 0; the worker preflight refuses a machine under 38 GiB GPU / 48 GiB host RAM / snapshot + 20 GiB disk before the download starts |
| LoRA | r 64, alpha 128, dropout 0.05 on the q/k/v/o projections of the 10 full-attention layers only (40 modules, ~13.8 M trainable parameters); routers, routed and shared experts, linear-attention layers, the vision tower, the MTP head and the PLE table stay frozen - the `configs/five-domain.json` SelfForge-35B surgical policy, re-derived inside the job from `text_config.layer_types` and verified against the trainable parameter names |
| hyperparameters | lr 2e-5 and dropout 0.05 from `configs/five-domain.json` SelfForge-35B; seq 2048 from its `colab-a100` profile; 1 epoch, batch 1, grad-accum 8, seed 10815 |
| loss masking | assistant tail only - the content plus `<|im_end|>`; the empty `<think></think>` scaffold the Qwen4 template emits before an answer-only turn is masked, never supervised (the #543 rule) |
| dataset | `data/gen83_12b_dense_corpus.jsonl` (729 rows: 649 train / 80 val), SHA-256 pinned in the config; the corpus is family-agnostic and shared with the 12B-Dense run |
| dispatch | Forge compute queue; first choice Colab `A100` under `free_only` (0 USD, `--budget-units 40`); opt-in fallbacks declared by the config only: a reserved node-quota slice (`promo_credit_fallback`) and the budgeted rental (`budgeted_fallback`: `rtxpro6000-7-72-750-xam.1`, 1.99 USD/h, `budget_usd` 6.50, `urgent`: no free-wait head start); timeout 10800 s; artifact + step contract (`checkpoints/run_receipt.json`, `checkpoints/adapter/adapter_model.safetensors`, `metrics.json` steps >= 1) |

### Validation before dispatch (real artifacts, no weights)

With the real `tokenizer-compat` tokenizer at the pinned revision and the committed corpus:

- `assistant_tail` exact on all 729 rows; the trainable span decodes to exactly `answer + <|im_end|>` on every row, and the scaffold ids `[248068, 248069]` (`<think>`, `</think>`) sit immediately before every boundary;
- longest row 975 tokens, so nothing truncates at seq 2048;
- the generation prompt rendered for the acceptance check is the direct-reply form (`...assistant\n<think></think>`), matching what training supervises.

With the module tree instantiated from the pinned `config.json` on the meta device
(`Qwen4MoeForConditionalGeneration`, transformers 5.27.1): the full-attention layers are
`[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]`, the scope regex matches exactly their 40 q/k/v/o
projections, nothing from the vision tower, MTP head, indexer, experts or linear-attention
layers, and the n-gram table tensor
`model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight` is found (the
checkpoint stores it as `shard_N` slices, which the loader merges). The Forge's own
non-executing preflight accepts the trainer, and its `_guard` accepts both the quota-slice
and the budgeted offers exactly as the dispatch tool builds them.

## Dispatch path

1. `tools/gen83_forge_dispatch.py add --family 35B-A3B [--promo-expires ISO] [--allow-paid]`
   queues the job on the Forge queue of the dispatch host. Without a flag the job is pinned to
   the Colab tier under `free_only`; `--promo-expires` adds the config's reserved quota slice;
   `--allow-paid` adds the config's budgeted rental (`urgent`: no free-wait head start, which
   on this host was a 30-minute wait with `waiting: free_wait_budget` while neither free tier
   could place; they are still offered first on every tick). Both
   fallbacks are declared by the run config, never by the operator, and the worker (`watch`)
   exports the CloudRift recipe and key name the config pins for every verb, because the
   ticking process is not the enqueueing one.
2. The worker uploads `scripts/gen83_35b_a3b_forge_train.py` as the job's `train.py`, runs it
   on the allocated VM and syncs `checkpoints.tar` back to `forge/runs/<job id>/`. The Forge
   enforces the artifact and step contract before it marks the job `succeeded`.
3. `tools/gen83_cloudrift_credit_evidence.py` reads the provider ledger (balance before and
   after, the job's rentals and usage debits, every credit entry by kind) and
   `tools/gen83_forge_receipt_merge.py` merges the worker receipt, the queue row and that
   evidence into the committed receipt `data/receipts/gen83_35b_a3b_forge_receipt.json`.

The trainer bootstraps its own stack: it installs the pinned packages in place where pip may
write (a Colab runtime) and otherwise builds a job venv and re-executes itself, so a fresh
rental VM (Ubuntu + R580 driver, no torch in the system Python) works without ever forcing a
system interpreter with `--break-system-packages`.

### What this dispatch host could and could not do (probes, 2027-01-01)

- **Colab units were not reachable from here.** `command -v colab` -> not found, `pip3 list
  | grep -i colab` -> nothing, and the CLI's documented auth modes are an OAuth2 browser login
  or `gcloud` Application Default Credentials (`~/.config/gcloud` absent). A Colab-pinned job
  (`dh-d1206146c3ff47deb944df9965813052`) was accepted by the Forge under `free_only` and
  failed at allocation with `FileNotFoundError`, at zero cost.
- **No idle trusted CUDA host answered.** `ssh spark` (Tailscale route) timed out; the LAN
  route answered with three resident compute apps holding ~90 GB of the unified memory, GPU at
  95 %, 24 GB RAM available and the disk 98 % full (45 G free), which the Forge `ssh` provider
  refuses by design; `jarvis-ml` answered with a resident `llama-server` on its RTX 3090
  (7.4 GB free); `raptor`, `llmprobe`, `jarvis`, `main-orchestrator` answered with no GPU; the
  Codex/Claude boxes did not answer on either configured route within 8 s (LAN: no route;
  Tailscale: timeout). None of these hosts has the `colab` CLI either.
- **The quota tier had nothing to place on.** `quotas/list` -> `[]` and `reservations/list`
  -> `[]` for the account, so every coverage-required rent is refused server-side:
  `403 Forbidden: No active allocation on this node for this account`, 19 times across
  `l40s-24c-kn.1` (`dh-2d772184c8144ea583985c3020242618`) and
  `rtxpro6000-7-72-750-xam.1` (`dh-983b54d506c645518bbda56f8d15cfc8`), both cancelled at zero
  cost. The Forge dropped the reason on each re-queue (by design for automatic jobs); the
  refusals were read from the provider's HTTP error bodies.
- **The balance is included credit.** `account/transactions/list`: one `PromoCode` credit of
  100,000 cents (`joshua-grant-1000`, 2026-12-07) and 374 `Usage` debits; no card payment or
  top-up entry. Balance before this dispatch: 42,200 cents (04:37:37Z). Today's other Forge
  jobs on the account (`dh-5527028f…`, `dh-110d0c4c…`) and the Gen-8.3 30B/12B rentals bill at
  the same variant's rate, which is how the covered variant was identified.
- **No Python 3.11 sync bug here.** The dispatch host runs the Darkhorse `origin/main`
  checkout (`~/src/darkhorse-g54`) under a Python 3.14 venv, so `sync_artifacts` uses the
  3.12+ `delete_on_close` API unchanged. The host's synced ssh config pins `IdentityAgent` to
  a macOS 1Password socket, so the worker ran under a temporary `HOME` whose ssh config offers
  only the registered `cloudrift-grant` key, with all Forge state under a temporary XDG home.

## What the job produces

`checkpoints/run_receipt.json` (schema `selfforge-gen83-35b-a3b-forge-run/1`) carries every
acceptance field:

- `forge_job_id` - the queue's `dh-…` id;
- `dispatch` - the config's first-choice tier and the fact that the worker itself can spend
  nothing; the tier the Forge actually used and the provider-measured cost live in the merged
  `forge_job` section, the ledger proof in `included_credit`;
- `dataset.sha256` - recomputed from the bytes the job actually trained on, plus the masking
  modes and the number of rows whose thinking scaffold was masked;
- `base_model.revision` and the snapshot `config.json` SHA-256, the snapshot size and the
  CPU-resident n-gram table tensor names;
- `training.final_train_loss`, `training.eval_loss`, the LoRA module count and layer list;
- `checkpoint.adapter_model_safetensors_sha256` and per-file digests;
- `generation_check` - the acceptance load: the saved adapter is reloaded fresh from disk and
  completes one real greedy generation from a val prompt (direct-reply prompt), with the
  prompt/output SHA-256 and token counts;
- `placement` - the worker preflight readings (GPU, GPU memory, host RAM, disk) and the
  measured peak GPU allocation.

## Results

RESULTS_PLACEHOLDER

## Scope

This run produces and accepts the candidate checkpoint. The Gen-8.3 release decision (vs the
Gen-8.2 baselines, General-5 / Canary-50 / OptBench legs) stays with
`scripts/gen83_compare_and_promote.py` and is out of scope here.
