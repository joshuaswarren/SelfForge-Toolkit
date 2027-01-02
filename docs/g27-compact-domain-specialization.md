# G27: compact 12B-30B domain-specialization config for the 16 GB zero-data-leak tier

Goal G27 defines one config for a compact, domain-specialized model from the
12B-30B SelfForge band that trains and serves on a 16 GB host without ever
touching swap and without learning from any held-out suite:

- config: `configs/g27-compact-12b-30b-domain-specialization.yaml` (schema
  `selfforge-g27-compact-training-config/1`)
- schema: `specs/g27_compact_12b_30b_domain_specialization.schema.json` (Draft 2020-12)
- validator: `scripts/g27_compact_training_config.py validate`
- gate: `.github/workflows/g27-memory-guard.yml`, job `g27/compact-12b-30b-config`
  (every pull request and push to main, whatever Squeal selects)

```bash
python3 scripts/g27_compact_training_config.py validate \
  --config configs/g27-compact-12b-30b-domain-specialization.yaml --receipt /tmp/g27.json
```

Exit 0 with a `PASS` receipt, 1 with every refusal reason on stderr, 2 when the
document cannot be read. Dependencies: stdlib + pyyaml + jsonschema; offline.

## What "DS-Flash class" means here

The term is defined by this config. **DS** is Domain-Specialized: the training
split covers inference optimization, Apple Silicon M5/M6, agentic safety and
general replay (`domain_specialization.domains`). **Flash** is the compact
serving class: one 16 GB process holds, at the same time,

| piece | bytes | source |
|---|---:|---|
| SelfForge-12B-Dense weights, `mlx-4bit-g64` | 6,803,923,520 | measured, `data/receipts/g27_12b_quant_profile_16gb.json` |
| DFlash-2 speculative drafter | 600,000,000 | `configs/g27-lightweight-profile.json`, id `dflash2-fp8-block` (midpoint of the 0.4-0.8 GB band in `docs/apple-silicon-sizing.md`) |
| 12B sliding-window KV, fixed at 1,024 tokens x 40 layers | 335,544,320 | pinned Gemma-4 12B geometry in `scripts/g27_12b_quant_profile_16gb.py` |
| growing KV at 16,384 tokens: 12B full attention 16,384 B/token + drafter 1,536 B/token | 293,601,280 | same geometry; drafter from the lightweight profile (3 layers, 2 KV heads, head_dim 64, bf16) |
| runtime workspace | 268,435,456 | `selfforge/memory_guard.py` `WORKSPACE_BYTES` |
| **required RSS** | **8,301,504,576** | `size_kv_rss(PROFILE_16GB, ...)`, 7.73 GiB |

The 12B-Dense KV is hybrid: 40 sliding layers cap at a 1,024-token window and 8
full-attention layers grow at 16,384 B per token. At 16,384 tokens the model's
KV is 603,979,776 B (335,544,320 + 16,384 x 16,384), the exact `kv_bytes` the
committed quant profile plans for `16gb-unified`; the validator cross-checks its
decomposition against that function. The guard takes the fixed part as
`extra_bytes` and the growing part as `kv_bytes_per_token`, which is why the
table lists them separately. The validator reads every one of these numbers
from the committed receipts and the lightweight profile; none is typed into the
config.

Result: the guard admits the full 16,384-token plan, 2.27 GiB under the
ceiling, and the scope it builds for it carries `MemoryMax=8301502464` and
`MemorySwapMax=0`.

## Hard non-swapping KV/RSS guards

`guards` in the YAML binds the config to `selfforge/memory_guard.py`
`PROFILE_16GB` (#686). Every number under it must equal what the guard module
computes; the validator refuses drift in either direction.

| guard | value | how it is proven |
|---|---|---|
| RSS ceiling | 10 GiB = 12 GiB available - 2 GiB desktop reserve | `rss_budget_bytes(PROFILE_16GB)`; the training peak (9.45 GiB) and the serving plan (7.73 GiB) must both sit under it. The looser pool budgets (12 GiB unified, 14.5 GiB VRAM) in `memory_budget.profiles` never relax it. |
| swap | 0 | the launch scope the guard's own `scope_argv` builds for each worker is parsed back with `parse_scope_flags`: `MemorySwapMax` must be 0 and `MemoryMax` must be the page-aligned plan RSS, no larger than the ceiling, with `--verify-scope` before exec. A guard that stopped emitting `MemorySwapMax=0` fails validation. |
| KV | block-aligned to 256 tokens, minimum 8,192 | `size_kv_rss` must admit the plan at the full target context (a plan the guard truncates is refused). |
| policy | fail-closed | a refused plan is never retried unguarded (`selfforge/memory_guard.py` never falls back). |

The RSS-ceiling row is the one the first cut of this config missed: it checked
the peak against the 12 GiB and 14.5 GiB pool budgets, which a 10.5 GiB peak
satisfies, and never against the guard's 10 GiB host ceiling. The test
`test_hard_rss_ceiling_is_the_guards_and_binds_before_the_pool_budgets` pins a
peak of about 11.6 GiB that fits the 12 GiB budget and is refused.

## Zero-data-leak tier

The config does not assert the zero; the validator recomputes it from the
checkout, the same way `scripts/validate_g21_train_config.py` does for the 594B
split:

1. `heldout_suites_used` is pinned empty by the schema (`maxItems: 0`).
2. The corpus `data/gen83_12b_dense_corpus.jsonl` is pinned by SHA-256
   (`91768e0d…`) and by split counts (649 train / 80 val).
3. Every row is screened by `scripts/gen8_dataset_hygiene.py` against the three
   held-out oracle sets the hygiene gate holds out (`optbench-v5h`,
   `optbench-apple-heldout`, `heldout-math`) for shared 13-gram windows, task
   ids, short docs and code identity. On the committed corpus: 729 rows
   screened, **0 content hits**.
4. Two planted controls must trip the same gate: a restated held-out math
   statement (shares its windows) and a reused oracle task id. If a control
   stops tripping, the zero is no longer proven and validation fails.
5. train and val share no row id and no messages payload; the corpus has no
   duplicate id or payload.

Two rows carry the bare split-marker word (`heldout`) in an LXE technique name
(`lxe/quant-calibration/held-out-calibration-transfer-diagnostics`,
`lxe/methodology/teacher-logit-kl-quality-gate`). That is not leaked content;
the receipt counts them as `split_marker_only_rows: 2` so a reader sees them.

## Training recipe

QLoRA on SelfForge-12B-Dense (`google/gemma-4-12B-it` @ `43c9d014…`,
`config_sha256` `478c46e8…`): NF4 double quant, bf16 compute, surgical
full-attention-only LoRA (`lora_mode: attention`, `r=16`, `alpha=32` over
`q/k/v/o_proj`), `paged_adamw_8bit`, gradient checkpointing, 128-token chunked
cross-entropy, `seq_len 1024`, `batch 1` x `grad_accum 8`, one epoch, loss on
assistant tokens only, and an overfit guard (`token_acc_cap 0.95` over a
3-eval window). The adapter is kept as a PEFT safetensors checkpoint, not
merged.

Deterministic peak: **10,144,591,306 B (9.45 GiB)** including a 15% safety
margin, 0.55 GiB under the guard's ceiling, and inside both pool budgets.
The upper band is pinned as the negative control: `meta-models/Muse-Glimmer-1.5-30B`
estimates 20.74 GiB (calibrated within ~2% of the committed 21.05 GiB Colab L4
receipt) and `expected_fits_16gb: false` is a schema constant, so a config that
claims the 30B fits cannot validate.

## Moving a pin

Edit the corpus, then update `dataset.sha256`, `rows`, `train_rows`/`val_rows`,
and re-run the validator; the refusal message carries the recomputed SHA-256.
If the audit refuses, a new row overlaps a held-out oracle set and does not
belong in the training split. To change the serving plan, change
`ds_flash_target.context_tokens` to a multiple of 256 the guard admits; the
receipt's `guards.serving.guard_context_tokens` is what it admits.

## Why the gate lives in `g27-memory-guard.yml`

The always-on gates of `ci.yml` close the `python` job, and that list is being
restructured (#709 inserted the `g27-kv-sizer` job mid-list; #710 moves it
back). A step added to that list today can land in a job without the test
venv, and `g27-kv-sizer` is pinned by #710 to exactly its own gate. This gate
carries its own dependencies in the G27 16 GB workflow, next to the
`PROFILE_16GB` guard tests it depends on, and is not affected by the order in
which those PRs merge. `tests/test_g27_compact_training_config.py` still runs
in the `python` job's pytest.

## Limits

- Memory fit is an analytical deterministic bound, calibrated against the
  committed 30B L4 receipt; it is not a live 16 GB training run. Measure on the
  target machine before trusting the headroom.
- The DFlash-2 drafter is a planning number (0.6 GB, the midpoint of the
  documented band) plus a 1,536 B/token draft-side KV from the lightweight
  profile; acceptance rate is a separate question (`docs/dflash2-speculator-recipe.md`).
- The DS-Flash plan sizes one KV cache for one stream; concurrent streams
  multiply the KV.
- The config is a scaffold: no trainer reads it yet. It is the gate-checked
  definition the trainer and launcher are to be wired to.
