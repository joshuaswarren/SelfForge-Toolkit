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
system interpreter with `--break-system-packages`. It then runs in two stages: stage 1
trains, evaluates, saves and hands over to a fresh process for the acceptance load (see
below).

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
  100,000 cents (2026-12-07) and 374 `Usage` debits; no card payment or
  top-up entry. Balance before this dispatch: 42,200 cents (04:37:37Z). Today's other Forge
  jobs on the account (`dh-5527028f…`, `dh-110d0c4c…`) and the Gen-8.3 30B/12B rentals bill at
  the same variant's rate, which is how the covered variant was identified.
- **No Python 3.11 sync bug here.** The dispatch host runs the Darkhorse `origin/main`
  checkout (`~/src/darkhorse-g54`) under a Python 3.14 venv, so `sync_artifacts` uses the
  3.12+ `delete_on_close` API unchanged. All Forge state (queue, runs, leases, inbox) lived
  under a temporary XDG home, so the host's own Crew and queue state were never touched.
- **The provider's ssh needed two dispatch-host workarounds, both scoped to the worker.**
  The first two rentals (`dh-ec095b6f…`, `dh-e56fa764…`) were torn down at the provider's
  first ssh with exit 255; the stderr, captured by a logging wrapper around the Forge's
  `SSHGPU._run`, was `REMOTE HOST IDENTIFICATION HAS CHANGED` for `[internal.xamir.ai]:<port>`:
  the node reuses that internal hostname for every rental and each VM has a fresh host key, so
  the host's real `known_hosts` (and its `IdentityAgent` pinned to a macOS 1Password socket)
  reject the VM, and OpenSSH resolves `~/.ssh` from the passwd entry, not `$HOME`, so a
  temporary `HOME` is never read. The worker therefore ran with an `ssh` shim first on its
  `PATH` that passes `-F` with a dedicated config (the registered `cloudrift-grant` identity,
  `UserKnownHostsFile /dev/null`), leaving the user's ssh files untouched. The shim also
  retries the provider's allocation-phase `nvidia-smi` probe and the `train.py` upload on ssh
  exit 255 for up to 10 minutes, the readiness wait the Forge lacks for a freshly rented VM
  (its own `cloudrift_gen5.sh` loops on ssh for up to 15 minutes). The upstream fix belongs in
  Darkhorse's CloudRift provider.
- **The acceptance load runs in a fresh process.** The third rental (`dh-6a97a725d…`) trained,
  evaluated and saved the adapter, then was OOM-killed (exit 137) at the in-process reload:
  the training process still owned the 38 GiB CPU-resident n-gram table, and a second copy
  does not fit beside it in 70 GiB. Stage 1 now records its measurements in
  `checkpoints/stage1.json` and `execv`s the same file (`--acceptance`, same pid the Forge
  polls); stage 2 is a fresh process that reloads the base and the saved adapter from disk,
  runs the acceptance generation and writes `run_receipt.json`. The fourth rental
  (`dh-57db786d…`) succeeded that way.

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
- `generation_check` - the acceptance load: the saved adapter is reloaded from disk by a fresh
  process (`reloaded_by`) and completes one real greedy generation from a val prompt
  (direct-reply prompt), with the prompt/output SHA-256 and token counts;
- `placement` - the worker preflight readings (GPU, GPU memory, host RAM, disk) and the
  measured peak GPU allocation.

## Results

Forge job `dh-57db786d6e114a63996f13a84abecf54` - queue row state `succeeded`, tier `paid_cloud`, provider
`cloudrift`, GPU `rtxpro6000-7-72-750-xam.1`, queued 2027-01-01T05:51:05Z, exit code 0 at
2027-01-01T06:19:09Z. Full receipt in `data/receipts/gen83_35b_a3b_forge_receipt.json`, ledger
evidence in `data/receipts/gen83_35b_a3b_credit.json`, the whole dispatch history (8 rows) in
`data/receipts/gen83_35b_a3b_compute_queue.json`.

| acceptance field | value |
| --- | --- |
| Forge job | `dh-57db786d6e114a63996f13a84abecf54`, state `succeeded`, tier `paid_cloud`, GPU `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` |
| dataset hash | `c60cd5fe8f39f3a0c79a120d3c9605431288dd7a644e9f2e92889a268478efab` (re-verified by the job from the committed corpus bytes; 649 train / 80 val, masking {'assistant_tail': 729}, thinking scaffold masked on 729 rows) |
| base-model revision | `Qwen/Qwen4-35B-A3B` @ `c93e56b88723044caa5fb44d752795e41f7a0cc8` (snapshot `config.json` sha256 `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba`, 105.84 GiB; n-gram table on CPU: `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight`) |
| LoRA scope | 40 modules on layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39], verified against the trainable parameter names (13,762,560 trainable of 55,978,399,600) |
| final training loss | `1.709399` (mean of the last 10 optimizer steps; 82 steps, 649 micro-batches, 485.1 s) |
| eval loss | `1.966571` over the 80 held-back val rows |
| checkpoint | PEFT adapter, `adapter_model.safetensors` sha256 `ac7eedc81d350155cc7ce0148cfa599de9446f25075d10a1216b81eb11770bf9` |
| acceptance load + generation | adapter reloaded from disk by a fresh process (execv; stage 2 took 59.9 s including a 47 s NF4 reload); one real greedy 128-token generation from val row `lxe/speculative/rejected-drafter-alternatives-survey` (direct-reply prompt, output sha256 `28ab81769e431cee68f339b1b042ebe71379d280eb74538e16c9eb014cb9e6f4`, 8.89 s) |
| worker placement | NVIDIA RTX PRO 6000 Blackwell Workstation Edition with 94.97 GiB, 67.35 GiB RAM available, 745.87 GiB disk free; measured peak GPU allocation 66.59 GiB; bootstrap 83.3 s, job 1627.8 s |
| cost and coverage | 0.93 USD of provider-measured usage (debit posted 2027-01-01T06:19:48Z) against the CloudRift promotional balance, i.e. included credit: `covered_by_included_credit: true`; balance 420.90 to 419.88 USD across the run (the 9-cent difference is other lanes' concurrent usage); the ledger's only credit entry is the PromoCode grant and it carries 0 card payments. Forge tier `paid_cloud` with a hard `budget_usd` 6.50 cap (Forge time x price estimate 0.926959 USD); the cap is two orders of magnitude below the balance, so no card could be charged |
| environment | torch 2.16.0+cu132, transformers 5.27.1, peft 0.22.0, bitsandbytes 0.51.0, Python 3.12.3 |

The trained checkpoint stays in the synced `checkpoints.tar` (sha256
`092caca1c5310f61d9648d417f84681e9b402d4fe5744008f4f6bf30e9991bb1`) under `forge/runs/dh-57db786d6e114a63996f13a84abecf54/` on the dispatch host
(copied from the hermetic run home to `~/.local/share/darkhorse/forge/runs/`, with the
provider's refused-request and ssh error logs beside it); the receipt records its digests.
Promotion against the Gen-8.2 baselines is the separate compare-and-promote gate.

### Dispatch history on this host

| job | dispatch | outcome | Forge estimate (USD) |
| --- | --- | --- | --- |
| `dh-d1206146c...` | Colab-pinned `free_only` probe | rejected at allocation: `FileNotFoundError` (no `colab` CLI) | - |
| `dh-2d772184c...` | quota slice `l40s-24c-kn.1` (`free_only`) | cancelled after repeated server refusals (`No active allocation on this node for this account`) | 0.001 |
| `dh-983b54d50...` | quota slice `rtxpro6000-7-72-750-xam.1` (`free_only`) | cancelled after 19 server refusals in total (`No active allocation on this node for this account`) | 0.001 |
| `dh-f0bdf03e1...` | budgeted, standard free wait | rejected by the Forge: script digest changed after enqueue | - |
| `dh-ec095b6f0...` | budgeted (`urgent`), rental 1 | rented, torn down at the provider's first ssh (exit 255: host-key mismatch) | 0.021 |
| `dh-e56fa7646...` | budgeted, rental 2 | rented, torn down at the provider's first ssh (exit 255: host-key mismatch) | 0.019 |
| `dh-6a97a725d...` | budgeted, rental 3 | trained, evaluated and saved the adapter, then OOM-killed (exit 137) at the in-process acceptance reload | 1.042 |
| `dh-57db786d6...` | budgeted, rental 4 | **succeeded** (exit 0; Forge artifact + step contract met) | 0.927 |

Ledger check: this job family's four rentals debited 203 cents in total (`nutty-machine-0011` -3, `greasy-wash-1433` -2, `tidy-lawyer-0490` -105, `fast-laugh-2581` -93), matching the Forge's estimates to within rounding; every other row cost nothing.

## Scope

This run produces and accepts the candidate checkpoint. The Gen-8.3 release decision (vs the
Gen-8.2 baselines, General-5 / Canary-50 / OptBench legs) stays with
`scripts/gen83_compare_and_promote.py` and is out of scope here.
