# SelfForge-Toolkit

Turnkey scripts for reproducing the SelfForge training loop on a single
consumer GPU or Apple Silicon Mac — pick a verified abliterated base,
train a LoRA on a curated corpus, score it on a frozen held-out split,
and ship it.

## SelfForge family hardware tiers

| Model | Base | Params | Trains on | Runs on | Format |
|---|---|---|---|---|---|
| **SelfForge-9B** | `xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic` (Apache-2.0, abliterated) | 9.2 B dense (Qwen3.5 hybrid) | **24 GB RTX 3090** (NF4 QLoRA) or **32 GB Mac** (mlx-lm LoRA) | 8 GB+ (Q4_K_M) | adapter + GGUF |
| SelfForge-35B | `Qwen/Qwen4-35B-A3B` (Apache-2.0) | 35 B-A3B MoE | 64–128 GB workstation (DGX Spark / Mac Studio), or an 8 GB+ NVIDIA GPU with Unsloth GGUF LoRA ([guide](docs/gguf-training.md), not yet run on our hardware) | 32 GB+ (Q4_K_M) | adapter + GGUF |

Everything below targets **SelfForge-9B**: the sibling that both *runs*
and *trains* on a 24 GB RTX 3090 or a 32 GB Mac.

## Verification suite

`tests/` is a pytest suite that runs without weights or services —
tests that need a GPU skip or fail closed without one — backing every
recipe and gate in this repo:

```bash
python3 -m pytest tests/ -q                          # whole suite (~2,500 tests)
python3 -m pytest tests/test_optbench_v5_eval.py -q  # one file
```

Coverage follows the pipeline end to end: corpus builders and hygiene
gates, training recipes (gen5–gen8, RSI-3, MoE souping), eval harnesses
(OptBench v5, Apple-Silicon held-out, agent-injection bench), and the
export/promotion gates. CI runs ruff on `scripts/` and `tests/`, a
byte-compare regeneration of the committed lxe corpus, and the pytest
files Squeal selects for the diff — the full suite on pushes to `main`.

See [Frontier SFT](docs/frontier-sft.md) for verified merged-PR query
synthesis, multi-harness rollouts, and hint-isolated on-policy export.

For direct hint distillation, use the same task JSONL and adapters with
`selfforge.trajectory_sft`. Preview the four tool schemas before collection:

```bash
python3 -m selfforge.trajectory_sft plan tasks.jsonl --checkpoint student@revision
python3 -m selfforge.trajectory_sft export tasks.jsonl --checkpoint student@revision \
  --runner ./runner --verifier ./grader --teacher ./teacher > train.jsonl
```

The runner must support `search_files` with `apply_patch` and `find_text`
with `edit_text`, alongside the two whole-file schemas. Omit `--teacher` to
keep only unassisted passes. With `--teacher`, a failed check permits one
fresh attempt with a diagnostic. The exporter keeps the verified assisted
turns and removes only the diagnostic from the system message. It rejects
held-out matches, hint fragments and explicit hint references. Review for
paraphrases before training. Use `frontier_sft distill` instead if you need
an independent, unassisted replay.

## What you need

| Piece | 24 GB RTX 3090 | 32 GB Mac |
|---|---|---|
| OS | Linux, NVIDIA driver ≥ 560 | macOS 15+ |
| Python | 3.11+ | 3.11+ |
| Deps | `pip install -r requirements.txt` | `pip install 'mlx-lm>=0.26'` |
| Disk | ~25 GB free | ~15 GB free |
| Time | ~1–2 h per 1 k corpus rows | ~2–4 h |

## The three steps

### 1. Verify the base (do this before any training)

Weights for the approved base are ~19 GB on Hugging Face
(`xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic`) or pick the
Q4_K_M GGUF from `mradermacher/...-GGUF` for a fast llama.cpp check.

```bash
# serve it (any OpenAI-compatible server works)
llama-server -m DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q4_K_M.gguf \
    --jinja --port 8115 --alias selfforge-9b-base

python3 scripts/verify_model.py \
    --endpoint http://127.0.0.1:8115/v1 --model selfforge-9b-base
```

`verify_model.py` must print `verdict: PASS — refusals 0/10`. If it
doesn't, the checkpoint is wrong or the abliteration didn't take — do
not train on it.

### 2. Prepare the corpus

```bash
python3 scripts/prepare_corpus.py --corpus /path/to/shards --out data/run
```

Accepts contrastive rows (`messages`+`chosen`/`rejected`), plain
`messages` rows, flat `prompt`/`response` pairs, and RSI agent-note
rows (rebuilt into scenario→fix pairs). Writes `train.jsonl` for the
3090 path and `mlx/{train,valid}.jsonl` for the Mac path plus a
sha256-provenance `report.json`.

### 3. Train

**24 GB RTX 3090 — NF4 QLoRA:**

```bash
python3 scripts/train_qlora.py \
    --model /path/to/base-heretic \
    --corpus data/run/train.jsonl \
    --out runs/selfforge-9b-gen1 --merge
```

Loads the base in 4-bit NF4, with LoRA r=64 α=128, `paged_adamw_8bit`,
seq 2048, and grad-checkpointing. The default `--lora-mode auto` targets
only the full-attention text projections declared by hybrid SSM/DeltaNet
checkpoints. Recurrent blocks, MLPs, the vision tower and MTP heads stay
frozen in that mode. Dense checkpoints retain the previous language-model
linear scope; `--lora-mode all` explicitly requests that legacy scope.
Writes `adapter/` and, with `--merge`, `merged/` (BF16 safetensors).

To choose a rank before training, use [`python3 -m selfforge size-lora`](docs/lora-sizer.md).
It measures supervised dataset bits under the base model and estimates the
smallest rank that can store 95% of them. Multi-matrix adapters require joint
calibration runs.

For exact-answer tasks, use [multi-turn online RLVR](docs/verifiable-rlvr.md#multi-turn-online-rlvr)
to sample and update the current adapter policy rather than training on
recorded completions.

**Delightful Policy Gradient** (Osband, arXiv:2603.14608) — optional
gate on contrastive corpora:

```bash
python3 scripts/train_qlora.py ... --delight-gate --delight-eta 1.0 \
    --delight-filter 0.0   # optional: drop rollouts below this delight
```

Each contrastive row trains as a chosen/rejected rollout pair
(advantage ±1). Per example, delight `χ = U·(-log π)` gates the
policy-gradient term through `w = σ(χ/η)`: rare successes
(breakthroughs) keep their full gradient, rare failures (blunders)
are suppressed toward zero, familiar actions gate near ½. `η → 0`
hard-gates on positive delight; `η → ∞` recovers standard PG.
`scripts/delight.py` exposes the same math (`dg_pg_loss`, `pg_loss`,
`group_advantages`, `delight_diagnostics`) for the Gen-5 RL loop; see
[docs/dpg-ab-eval-receipt.md](docs/dpg-ab-eval-receipt.md) for the
5-seed offline A/B evaluation against standard PG on 960 recorded
OptBench-v4 rollouts.

**Full-Vocab Blockwise OPD** (Brandon Amos, Dec 2026) — exact full-vocabulary
on-policy distillation without materializing `[N, V]` logits (essential for
Qwen4's `V = 248,320` vocabulary on 24–128 GB GPUs):

```bash
python3 scripts/train_qlora.py ... --opd --opd-divergence reverse_kl \
    --opd-token-chunk 128 --opd-vocab-tile 32768 \
    --opd-teacher-head teacher_lm_head.safetensors \
    --opd-teacher-packets packets_dir \
    --delight-gate --delight-eta 1.0   # optional: fuse DPG + Full-Vocab OPD
```

Teachers transmit compact pre-LM-head hidden states `[N, d_T]` (`60–121x`
smaller than `[N, 248320]` logits) with SHA-256 LM-head verification; the
trainer computes exact `reverse_kl`, `forward_kl`, or generalized `jsd` in
`O(C * V)` (or `O(C * B)` with `--opd-tile-projection`) memory with analytic
recomputed backward. See [docs/full-vocab-opd.md](docs/full-vocab-opd.md).

**32 GB Mac — mlx-lm LoRA:**

```bash
scripts/train_mac.sh /path/to/base-heretic data/run/mlx runs/selfforge-9b-gen1
```

Converts the HF checkpoint to MLX 4-bit on first run, then `mlx_lm.lora`
(16 layers, iters 800, lr 1e-5) and fuses to `fused/`.

**Hardware FP8 experiment — M6 Metal 4.1 or Blackwell:**

```bash
python3 scripts/fp8_training_recipe.py plan m6  # or blackwell
python3 scripts/fp8_training_recipe.py gate m6 fp16.json fp8.json
```

The [recipe](scripts/fp8_training_recipe.py) plans a matched FP16 control
and FP8 candidate; it does not launch a GPU kernel or change the trainers
above. Use `DynamicBlockScaler` per operand to refresh scales before each
cast. Record the same starting checkpoint, ordered batches, seed and held-out
split in both receipts. The gate requires every scheduled validation loss
to satisfy `FP8 − FP16 ≤ 0.03` nats, including the final step. See `--help`
for the receipt fields.

### 4. Score, export, publish

```bash
# held-out score against a frozen split (judge = a stronger local model)
python3 scripts/eval_heldout.py held-out.jsonl \
    --gen-endpoint http://127.0.0.1:8115/v1 --model selfforge-9b \
    --judge-endpoint http://127.0.0.1:8091/v1 --judge-model <judge>
# endpoints needing a bearer token: --gen-key / --judge-key or
# SELFFORGE_GEN_KEY / SELFFORGE_JUDGE_KEY; judge calls automatically
# disable thinking so verdicts return as a bare PASS/FAIL

# merge + quantize for llama.cpp — runs a mandatory integer-tensor
# integrity gate (verify_export.py) on the merged dir and the GGUF:
# every non-float base tensor must land bit-exact or the export fails
scripts/export_gguf.sh runs/selfforge-9b-gen1 /path/to/llama.cpp/build/bin
```

A bare `.gguf` can also be audited without the base checkpoint:
`verify_export.py --export model.gguf` flags PLE hash constants that
were round-tripped through bf16 (`qwen4exp.ple.*` metadata on the bf16
value grid — the COS-878 gen3.2 failure signature). A generation
promotes only when its held-out score strictly beats the base's on the
same split, with zero safety/format regressions — the same gate
SelfForge-35B ships under.

## Checks before RL and before trusting an eval

**Base-coverage screen.** A task that the starting policy never solves gives RL
no signal, so its rollouts are wasted. Run the starting policy at least `k`
times per task, then split the task file:

```bash
python3 scripts/pre_rl_coverage_screen.py --tasks tasks.jsonl \
    --rollouts base-rollouts.jsonl --k 8 --out-dir runs/coverage
```

| Output | Rule |
|---|---|
| `rl.jsonl` | at least one pass |
| `sft_cold_start.jsonl` | zero passes in `k` or more graded attempts |
| `needs_rollouts.jsonl` | zero passes, fewer than `k` graded attempts |

Zero passes are weak evidence at small `k`: 0 of 8 only shows that the true pass
rate is below about 31% (95% bound), 0 of 32 below about 9%. `report.json` gives
the bound for each task. Attempts that were not graded never count as failures.

**Contamination audit.** Flags held-out documents that the model may have trained
on. It needs the loss of every eval document at every saved checkpoint:

```bash
python3 scripts/checkpoint_contamination_audit.py --losses losses.jsonl \
    --eval-docs eval.jsonl --train corpus/*.jsonl --out-dir runs/contamination
```

A document is excluded if either signal fires, and the report says which one:

- its loss falls 5% or more between consecutive checkpoints, relative to the
  median change in its category; or
- 10% or more of its word 13-grams appear in the training text.

`clean_doc_ids.txt` lists what is left. Documents in a category with fewer than
five members are reported as `unscreened`, not clean. The loss method follows
Prime Intellect's [INTELLECT-5-mini report](https://www.primeintellect.ai/pretraining);
the 10% overlap limit is our own choice. Neither tool has been run on a real
SelfForge checkpoint series yet.

**Eval signal gate.** Checks that a prompt or tool eval can tell good from bad
before you use its score:

```bash
python3 scripts/eval_signal_gate.py --suite suite.jsonl \
    --results results.jsonl --whitelist whitelist.json
```

| Row kind | Rule |
|---|---|
| `case` | must be graded; a failure counts in the score |
| `control` | ordinary work, "all clear" is right: more than half of its samples must pass |
| `canary` | an answer known to be wrong: every sample must fail |

The whitelist names the cases that caught a real bug in the last 30 days, each
with a date, a link or commit, and a reason. Those cases must stay in the suite
and must pass; a protected ID cannot be marked as a `canary`, where failure is
the expected result. The gate also refuses an entry that is older than 30 days
or has no reason. The file formats are at the top of the script. No SelfForge
suite runs this gate yet.

**Fireworks promo expiry in the promotion gates (G43).** Fireworks' free
serverless training promotion - free trainer tokens and free rollout sampling
from an active run - stops at the 2027-01-07 00:00 UTC cutoff
(`selfforge.fireworks_free.FIREWORKS_FREE_PROMO_END`, exclusive, the one
`free_training_available()` already applies); from then on every Fireworks
path bills at paid rates. Both gates that can let a release out consult the
same clock and requirement text (`fireworks_free.PAID_FALLBACK_REQUIREMENT`):

- `python -m selfforge.rsi gate` holds a candidate that would otherwise
  promote (`promote: false`, exit 1) until it declares its paid fallback with
  `--paid-fallback-usd 0`; anything else (`0.50`, `1e-999`, unstated) refuses.
- `scripts/promote_flagship.py`, the step that releases into the flagship
  repo, refuses the same way (exit 2, dry runs included, before any HF
  access):

```bash
python3 scripts/promote_flagship.py --from-repo o/staging=new.gguf \
    --paid-fallback-usd 0
```

The date is the UTC clock; there is no flag for it. A refusal logs a
`REFUSED:` line stating that the release needs a $0 paid fallback; a declared
$0 releases and logs that it did. `gen6_pipeline.py` passes the declaration
through to its promote step with the same flag.

The scheduled training-trigger rehearsal is wired to the local trace harvest
and runs offline: the daily `G43 training trigger dry-run` workflow (or the
same local command below) verifies the harvest (`--harvest`, default the
committed sample under `data/rsi_trace_harvest_sample/`), builds one Gen-6
corpus per loop model from that model's own rows with
`scripts/rsi_trace_harvest.py corpus`, and invokes `scripts/colab_g4_notebook.py`,
the notebook driver for the `colab-g4` backend, once per model on that corpus;
the driver rehearses `gen6_pipeline.py` without training or publishing. The
runner also plans the exact
`FiretitanServiceClient.create_lora_training_client` free-tier invocation with
the same harvest files as its `dataset`, without opening a network connection,
and asserts both sides of the cutoff: before it Fireworks is first and Colab
G4 is the fallback; on or after 2027-01-07 the free request is blocked,
routing falls back to Colab G4, and the release dry run succeeds only through
the declared exact-$0 fallback. It writes `g43-training-trigger-dryrun.json`
and `.log` artifacts; the receipt's `input_source` names the trace files with
their sha256, what each of the three models kept, and the next RSI iteration
they feed. A harvest that does not verify fails the run and no trigger is
invoked (see [docs/rsi-trace-harvest.md](docs/rsi-trace-harvest.md)):

```bash
python3 scripts/g43_training_trigger_dryrun.py \
    --artifact-dir data/run/g43-training-trigger \
    --harvest data/rsi_trace_harvest_sample/traces.jsonl
```

**HF release tag behind the promotion gate (G43).** `scripts/release_tag.py`
is the release step: it runs `selfforge.rsi`'s promotion gate over the
candidate's receipt (`candidate_score` is the Combined-157 score, which must
beat `--incumbent-score`; `coding_canary` must be >= 48/50; `prefix_leaks`
must be 0; then the Fireworks promo check), renders the model card from the
validated measurements only and lints it, and only then touches Hugging Face:
an existing tag is refused before anything is written, the card is committed
to the repository's `main` unless those exact bytes are already there, and
that commit is tagged. A held candidate exits 1 with one `REFUSED: <reason>`
line per failed check (`combined_157_not_above_incumbent`,
`coding_canary_below_floor`, `prefix_leaks_present`); evidence that cannot be
trusted (NaN, bool, out of range, duplicate key, another model) exits 2
before anything is decided. `plan` is the same gate and card with no Hub
access, `publish --dry-run` the publish command with none either, and
`negative-control` feeds the release one broken receipt per rule - through
`plan` and through `publish` against a recording Hub - and exits 0 only when
every one is refused and the honest one releases:

```bash
python3 scripts/release_tag.py negative-control
python3 scripts/release_tag.py plan --model 35B --receipt eval.json \
    --incumbent-score 81 --tag gen8.3 --out-dir data/run/release-plan
python3 scripts/release_tag.py publish --model 35B --receipt eval.json \
    --incumbent-score 81 --tag gen8.3 --paid-fallback-usd 0
```

The card itself is the fixed fact-only template in `selfforge/model_card.py`:
four fixed headings, and every value comes from the fact set (model, parameters,
architecture, the three measurements) - `render` refuses any other fact set and
`verify` refuses any card whose bytes are not the template's rendering, so a
release card needs zero manual edits. The standing cards for all three models
live in `data/model-cards/` (a fact sheet and the rendered `README.md` per
model) and `cards` verifies them byte-for-byte:

```bash
python3 scripts/release_tag.py cards
```

The `G43 HF release tag` workflow runs the same three steps: a `gate` job
(`negative-control`, then `plan`) whose `promoted` output is the only thing
that lets the `release` job run - and only in this repository - and the
release job's `publish`, which re-runs the gate on the same bytes so the tag
binds to the receipt the gate promoted. A manual dispatch rehearses by default
(`dry_run`); the publish step is the only one that holds `HF_TOKEN`. In
`gen6_pipeline.py` the gate is wired in front of the release: whenever the
chain would promote into the flagship repo, `--release-receipt`,
`--incumbent-score`, `--release-model` and `--release-tag` are required
together (the `release-evidence` preflight refuses otherwise), the
`promotion_gate` step runs `release_tag.py plan` before `promote_flagship`,
and `release_tag` publishes after it. `colab_g4_notebook.py` forwards the four
flags. See `docs/g43-hf-release-tag.md`.

**RSI-2 promotion gate.** A pull request that adds or changes a skill in
`rsi2/skills/<name>/` or a harness in `rsi2/harnesses/<name>/` must carry the
outcomes of its live PAWL holdout: tasks that ran with it and tasks it was
withheld from. CI recomputes the score, the smoothed success rate with it minus
the rate without it, and fails when the score is below the threshold in
`configs/rsi2-holdout-gate.json`. It also fails when an arm has too few
outcomes, when they are too old, or when they are for a different version of the
files. The job log and summary show the score of every promotion.

```bash
python3 scripts/rsi2_holdout_gate.py request --kind skill --name <name> --outcomes outcomes.jsonl
python3 scripts/rsi2_holdout_gate.py check --base origin/main   # after committing
```

The outcomes format is at the top of the script. The request file is public, so
use task IDs that reveal nothing.

To re-evaluate a promoted skill, run `request` again with newer PAWL outcomes
on the same skill files. If the score drops below threshold, `request` retires the
skill: it deletes the files in `rsi2/skills/<name>/`, prints a receipt and writes it
to the ledger entry at `rsi2/promotions/skills/<name>.json`. The receipt records
`status: retired`, the failing score, threshold and latest outcome time (UTC).
Commit both changes. CI verifies the retirement against the base commit and
reports `retire`, not a promotion; it rejects a receipt whose skill files remain.
`python3 scripts/rsi2_holdout_gate.py active` lists the skills still in the pool.
A regression committed without that entry is rejected, and the row shows the
retirement CI computed, so the pull request cannot carry the skill through as
a promotion. Once merged, that skill ID is excluded from future requests, even
if someone restores older passing evidence. A failing new version is rejected
instead.

Every pull request also fails while any skill in `rsi2/skills/`, touched or not,
is active below the threshold without a recorded retirement. To clear it, run
`request` with outcomes from the last 14 days and commit the retirement, or
remove the skill. Raising the threshold judges the active skills in the same
pull request.

**Gen-8.1 preflight.** `scripts/gen81_preflight.py` refuses a Gen-8.1 run that
breaks a standing rule, before anything is allocated on a GPU. It reads only the
config and the rows file and imports no torch:

```bash
python3 scripts/gen81_preflight.py --config configs/gen81.yaml --curated data/curated.jsonl
```

```yaml
dense:
  lr: 3.0e-5
post_step:
  kind: fisher_catalyzed
  lambda: 0.25
  rho: 0.2
  fisher_on: retained
```

| Rule | Refused when |
|---|---|
| curated rows | fewer than 1,200 rows in the JSONL file |
| dense `lr` | not above 0, not finite, or above the 3e-5 cap |
| `post_step` | `kind` is not `fisher_catalyzed`; `lambda` or `rho` is not above 0 and at most 1; `fisher_on` is not `retained` or `new` |

Both sections are required, so a recipe cannot drop a rule by leaving it out. The
exit status is 0 when the run may start, 1 with every broken rule listed, and 2
when a file cannot be read or parsed. Write a rate with a decimal point: PyYAML
reads `3e-5` as the text `"3e-5"`, which is refused. The `post_step` bounds are the
ones `scripts/catalyst_merge.py` enforces at merge time, and a test holds the two
together. Rows are counted, not judged; content and duplicates stay with the
corpus builder (`applesilicon_specialist_corpus.load_pairs`), and the Fisher file
and catalyst adapter are not looked for. No Gen-8.1 config exists yet, so this
schema is the script's to change.

## Experimental BF16 checkpoint deltas

`scripts/bf16_delta.py` losslessly encodes raw, little-endian BF16 tensor bytes
against a frozen base with the same length and tensor layout. It does not parse
safetensors, optimizer state, or checkpoint manifests, or update a running server.
Extract matching BF16 tensors first; retain their names, shapes, and dtype in the
caller's manifest. Inputs must not change during compression or restoration.
NumPy is the codec's only non-standard-library dependency.

```bash
python3 scripts/bf16_delta.py compress --base base.bf16 --input next.bf16 --out delta.bin
python3 scripts/bf16_delta.py restore --base base.bf16 --input delta.bin --out restored.bf16
python3 -m pytest -q tests/test_bf16_delta.py
python3 scripts/bench_bf16_delta.py --words 1048576 --repeats 5
python3 scripts/bench_bf16_delta.py --base base.bf16 --target next.bf16
```

The CLI memory-maps inputs, processes bounded blocks, and publishes a temporary
output only after validation. Existing outputs are never replaced. Buffer APIs
are `compress_delta` and `restore_delta`; streaming APIs are `iter_compressed`
and `iter_restored`. Restored chunks are provisional: exhaust the iterator and
verify its final digest before publishing or applying any weights.

Format v1 starts with little-endian `<8sQHI32s32s`: magic `SFBF16D1`, word count,
stripe count, block word count, base SHA-256, and target SHA-256. Each block
(default 65,536 words) has round-robin stripes (default 32), each prefixed by a
little-endian uint32 payload length. A word maps to `(~w & 0xffff)` if negative,
otherwise `w ^ 0x8000`. Target-minus-base ordered-word deltas are signed integers,
not floating-point subtraction; inversion preserves signed zero and NaN payloads.
Nonzero deltas use ZigZag (`2*d` for positive, `-2*d-1` for negative), then unsigned
LEB128. Token zero introduces a positive zero-run length in unsigned LEB128.
The decoder rejects invalid lengths, noncanonical varints, out-of-range results,
wrong bases, trailing data, and target hash mismatches. Digests detect accidental
mismatches; they are not authentication. No reference implementation was copied.

**Not a fast-sync default.** The [committed synthetic benchmark](docs/bf16-delta-benchmark.json)
uses 1,048,576 words, seed 19, and ten warmed restore samples per method in
palindromic order on x86_64. For the synthetic 25%-updated SFT case:

| Method | Raw/payload ratio | Restore MiB/s |
|---|---:|---:|
| Raw BF16 copy | 1.00 | 11,902.1 |
| XOR + zstd level 3 | 5.18 | 454.5 |
| ord16 + striped zero-run | 3.18 | 11.5 |

This prototype loses to XOR+zstd on both measures in that case. Codec timing
includes base/target digest validation; baseline digests are checked after timing.
All payload bytes, including the codec header, count toward the ratio. Raw and
XOR baselines carry no identity metadata. The benchmark uses installed `libzstd`
in-process, excludes disk/network costs, and records uncontrolled host load and
all samples. No real RLVR/SFT checkpoints, GPU training, or end-to-end serving
speedup have been measured. Nothing enables this codec in a training/sync path.

## CloudRift launcher (Gen-5 35B)

`scripts/cloudrift_gen5.sh` rents a CloudRift GPU VM (auto-picks 2x
H200/H100 or RTX PRO 6000 96 GB from `rift instance-type list`), clones
the repo at `--ref` on the VM, runs the full Gen-5 pipeline — FineEnvs
4-harness fetch -> corpus -> NF4 QLoRA -> merge -> vllm-serve held-out
verify -> HF upload — fetches the artifacts, and terminates the
instance on every exit path: normal end, error, Ctrl-C, and (via a
detached watchdog) even if the launcher is killed. `--sweep` kills any
`selfforge-gen5`-tagged zombie instances; `--dry-run` prints the plan
without spending.

```bash
# needs: rift CLI (curl -L https://cloudrift.ai/install-rift.sh | sh),
#        `rift configure` or CLOUDRIFT_API_KEY, an ssh public key
scripts/cloudrift_gen5.sh --dry-run
HF_TOKEN=... scripts/cloudrift_gen5.sh \
    --image <VM_IMAGE_URL> --hf-repo joshuaswarren/SelfForge-35B-Gen5
# launch against an unmerged PR head once it lands:
scripts/cloudrift_gen5.sh --ref pull/16/head --dry-run
# extra VM-side command between train and eval (RL wiring); if unset the
# launcher auto-runs scripts/gen5_rl.sh|py when the cloned ref provides it:
SF_EXTRA_CMD='bash scripts/gen5_rl.sh' scripts/cloudrift_gen5.sh ...
```

`--sweep` is idempotent and safe to run from cron as a zombie guard.

## Quantization, calibration, and safety eval

```bash
# NVFP4/AWQ MoE calibration on Blackwell (GB10), VRAM-adaptive batching
# with auto OOM halving via vendored modelopt-fast-moe (Apache-2.0)
python3 scripts/calibrate_nvfp4_moe.py --model /path/to/bf16-moe \
    --corpus calib.txt --cfg NVFP4_AWQ_FULL_CFG --out out/ckpt-nvfp4

# interleave an agentic-safety slice into a plain-text calibration corpus
python3 scripts/safety_calib.py mix --corpus calib.txt --frac 0.10 \
    --out calib.safety.txt

# nested monotonic bpw-rung gate: a higher-bpw build can never invert a
# tensor below its lower-bpw sibling, and eval metrics must not regress
# (rungs are self-ordered by measured matrix bpw)
python3 scripts/rco_rung_gate.py check-alloc \
    --rung iq2s=pack-iq2s.gguf --rung q3k=pack-q3k.gguf
python3 scripts/rco_rung_gate.py check-evals \
    --eval iq2s=out/iq2s.json --eval q3k=out/q3k.json \
    --metric safety.pass_rate

# advisory prompt-injection bench against any OpenAI-compatible endpoint
# (vendored agent-injection-bench, MIT; SPDE #15216)
python3 scripts/agent_injection_bench.py \
    --base-url http://127.0.0.1:8220/v1 --model muse-glimmer-1.5 \
    --receipt out/muse-q4km-injection.json --bpw 4.85

# pre-exec safety check for agent commands: rules plus a local 4B-9B model,
# with live git status and repo visibility (docs/wb336-preexec-safety.md)
python3 scripts/preexec_safety_eval.py --arm rules

# Qwen replaced the MTP layer of Qwen4-35B-A3B on 2026-12-07: find a GGUF cache
# from before it, download the changed tensors alone (594 MB for UD-Q4_K_XL)
# and graft them in (docs/wb338-gguf-delta-graft.md)
python3 scripts/gguf_delta_graft.py check --release models/UD-Q4_K_XL
python3 scripts/gguf_delta_graft.py fetch-patch --target models/UD-Q4_K_XL/SHARD1.gguf --out blk40.gguf
python3 scripts/gguf_delta_graft.py graft --target models/UD-Q4_K_XL/SHARD1.gguf --patch blk40.gguf
```

For an experimental oQ3e/STQ-4-style alternative to uniform 4-bit on
40-layer `qwen4exp`, use the merged BF16 GGUF. Only routed experts go
below eight bits (Q3_K gate/up, Q4_K down). Attention and shared expert
projections use Q8_0, routers F32, and the BF16 fallback protects
Engram/PLE, token embeddings and the output head. This is a policy, not
a measured quality or speed claim.

```bash
python3 scripts/gen_ad_tensor_types.py --gguf merged.gguf \
    --recipe configs/mixed-precision-q3e.json --out q3e.txt
llama-quantize --tensor-type-file q3e.txt merged.gguf q3e.gguf Q8_0
python3 scripts/verify_export.py --base merged.gguf --export q3e.gguf
```

The tensor-type generator (`gen_ad_tensor_types.py`) understands an
optional `mtp` recipe block for draft-attached sources: tensors past the
trunk layer count or matching draft patterns route to dedicated MTP
rules (norms/fusion full-rank, Muon-trained projections at the
protective default) and `expected_count` fails loud when the head is not
the declared 31-tensor DFlash-2 layout
(`dflash2_speculator_recipe.mtp_draft_tensor_names()`).

Vendored sources (`vendor/`, byte-identical to the recorded commits,
licenses + provenance beside each tree):

- `vendor/modelopt-fast-moe` — AEON-7/modelopt-fast-moe, Apache-2.0
- `vendor/agent-injection-bench` — sentinelden/agent-injection-bench, MIT

## Layout

- `scripts/cloudrift_gen5.sh` — CloudRift VM launcher for Gen-5 35B
  (auto-terminate on every exit path + detached watchdog + `--sweep`)
- `scripts/cloudrift_vm_run.sh` — the VM-side pipeline the launcher pushes
- `scripts/train_qlora.py` — NF4 QLoRA SFT (CUDA)
- `scripts/train_gguf_unsloth.py` — Unsloth LoRA on a Qwen4 GGUF (8 GB+
  NVIDIA); see `docs/gguf-training.md`
- `scripts/train_mac.sh` — mlx-lm LoRA (Apple Silicon)
- `scripts/prepare_corpus.py` — corpus → train files + provenance
- `scripts/autoscientist_recipe.py` — offline [Adaption Labs AutoScientist](https://docs.adaptionlabs.ai/autoscientist/running-autoscientist)
  column check and recipe generator for **already verified**, flat JSONL exports.
  No SDK, credentials, uploads or training. For example:
  ```bash
  python3 scripts/autoscientist_recipe.py validate wins.jsonl --corpus optbench-v4 --method sft
  python3 scripts/autoscientist_recipe.py recipe pairs.jsonl --corpus agentic-rsi --method dpo \
    --dataset-id "$DATASET_ID" > recipe.json
  ```
  SFT uses `prompt` and `completion`, falling back to `source` for `optbench-v4`/`optbench-v5h`
  or `response` for `agentic-rsi`. DPO uses `prompt chosen rejected`. For renamed
  **processed** columns, pass `--columns` in that role order. `validate` checks every row,
  including evaluation data. `recipe` also rejects marked failures, non-training splits,
  detected private data and benchmark holdout matches (including v5h). It emits JSON
  kwargs for one `autoscientist.create` iteration, not proof of remote readiness.
  Confirm the dataset ID, schema and minimum effective size (1,000 SFT rows or 12,000 DPO
  pairs). DPO requires adapted `preference_pairs`; a raw upload can fall back to SFT.
- `scripts/distill_export.py` — verified 594B teacher-rollout *wins* →
  checksummed SFT JSONL in the SelfForge-12B / SelfForge-35B chat token
  formats; a rollout is exported only with a passing receipt from all four
  oracles, and every row carries its source line's SHA-256 (G21); see
  `docs/distill-export.md`
- `scripts/g21_sft_artifact.py` — the strict builder for a full captured
  batch: gates on `scripts/g21_rollout_gate.py` (300+ rollouts, a passing
  local receipt per line), then requires every rollout to render for both
  students, and writes an artifact bound to both source files (G21)
- `scripts/verify_594b_rollouts.py` — offline grades for captured Inkling 2
  Small (594B) rollouts: one `selfforge-594b-rollout-receipt/1` JSONL row
  per sample, verified by the local OptBench-v5 (CUDA), OptBench-Apple
  (Metal) or bugfix-gauntlet (unit) oracle that owns the prompt
- `tools/rollout_capture/grade_local.py` — regenerates 12 sealed synthetic
  controls for the local unit oracle; see the
  [G21 sample receipt](docs/g21-local-verifier-receipt.md) (6 pass, 6 fail)
- `scripts/fireworks_rollouts.py` — sampled 594B rollouts → SFT JSONL, only
  if every unit passes that local verifier (`selfforge/rollout_gate.py`);
  otherwise exit 44 and `<out-dir>.abort.json` names the failed oracle
- `scripts/g21_rollout_gate.py` — the G21 rollout gate behind
  `.github/workflows/g21-rollout-gate.yml`: fails unless every line of a
  submitted `samples.jsonl` + `receipts.jsonl` batch (300+ rollouts) has
  a matching local CUDA, Metal or unit pass; `ci` runs its positive and
  negative controls on every PR
- `scripts/g21_sft_artifact.py` — turns a batch that clears that gate into
  SelfForge-12B and SelfForge-35B SFT files with `SHA256SUMS` and a receipt
  that lists every source rollout hash; `--verify` rebuilds and compares
- `scripts/verify_model.py` — generation + 0/10 refusal gate
- `scripts/fireworks_594b_client.py` — Fireworks 594B rollout sampling with
  hard $0 free-tier quota tracking and a session receipt at 300+ rollouts
  (`docs/fireworks-594b-sampling.md`)
- `scripts/eval_heldout.py` — frozen held-out + safety/format probes
- `scripts/heldout_math.py` — frozen held-out math split (56 tasks across 8
  domains, each a statement with its exact expected result) behind a loader
  that refuses mutation: a byte pin on the committed fixture and a content pin
  on the task table, frozen rows, canonical answers only, and deterministic
  rational grading with no judge model; see `docs/heldout-math.md`
- `scripts/run_math_benchmark.py` — runs that split once and writes
  `benchmark_report.json`; a task tagged `verification: formal_lan` must carry
  a passing Lean 4 kernel receipt, so a refused/missing proof refuses the run
  (exit 44) and an ungraded one is inconclusive (exit 3) even when every scored
  answer is right. `scripts/math_formal_receipt_gate.py` runs the CI red/green
  controls for that rule against the real kernel
- `scripts/math_research_pipeline.py` — the G45 end-to-end entry point: one
  command runs the frozen split check, the Lean 4 kernel verification, the
  refusal audit and the benchmark report, and exits with the worst stage's code
  so a red stage cannot be averaged away. Writes `benchmark_report.json` plus
  `math_pipeline_report.json`; runs from a checkout or an exported tree; see
  `docs/selfforge-mathematics.md` §8
- `scripts/merge_adapter.py` — CPU adapter merge (no GPU needed); casts
  floating-point tensors only, integer buffers pass through bit-exact
- `scripts/residual_pair_fusion.py` — fuses an RL LoRA into the fp16 low-rank
  pair of a 2- or 3-bit model; the quantized weights stay as they are
  (`docs/residual-pair-fusion.md`)
- `scripts/verify_export.py` — pre-upload integer-tensor integrity gate
- `scripts/gguf_delta_graft.py` — byte-exact tensor patch for a cached GGUF
  (temporary file, flush, SHA-256 against the published file, one rename,
  rollback), its download by byte range, and the cache check before a retrain; see
  `docs/wb338-gguf-delta-graft.md`
- `scripts/promote_flagship.py` — promotes winning generation GGUF, LoRA GGUF, and MLX-4bit weights directly into flagship `joshuaswarren/SelfForge-35B` via server-side `CommitOperationCopy` (refuses to overwrite prior generations by default; from the 2027-01-07 UTC cutoff on, refuses a release unless `--paid-fallback-usd 0` declares a $0 paid fallback - the same check `selfforge.rsi gate` applies)
- `scripts/release_tag.py` — the G43 HF release tag: `selfforge.rsi`'s promotion gate (Combined-157 score above the incumbent, coding canary >= 48/50, zero prefix leaks, Fireworks promo) and the model-card lint decide; only a promoted candidate's card is committed and tagged on the flagship repo (`plan`, `publish`, `publish --dry-run`, `negative-control`); `cards` renders the three standing model cards in `data/model-cards/` from the fixed fact-only template (`selfforge/model_card.py`) and verifies the committed ones byte-match it, which CI runs on every push and the release workflow runs before it trusts a candidate; see `docs/g43-hf-release-tag.md`
- `scripts/g43_training_trigger_dryrun.py` — offline scheduled-trigger rehearsal for the Colab G4 notebook driver and Fireworks training client, run on a corpus built from the local trace harvest for every loop model; writes JSON/text artifacts naming the harvest as the input source of the next RSI iteration and proving the 2027-01-07 UTC promo cutoff and exact-$0 fallback logic
- `scripts/delight.py` — Delightful Policy Gradient gate, GRPO
  `group_advantages`, `pg_loss`, diagnostics, and trainer
- `scripts/pedagogical_rl.py` — Pedagogical RL trajectory format, reward (`R * G_jump * G_leak`)
  and surprisal-gated imitation loss; see `docs/pedagogical-rl.md`
- `scripts/full_vocab_opd.py` — Full-Vocab Blockwise OPD (hidden-state
  transport, exact chunked/tiled reverse KL / forward KL / JSD with
  recomputed backward, and zero-logit-materialization DPG + OPD fusion);
  see `docs/full-vocab-opd.md`
- `scripts/crossdlm.py` — CrossDLM suffix-gradient distillation loss for
  block-parallel drafters (one teacher forward + one input-embedding backward
  per completion, K importance-weighted one-step student completions, block
  size 4..16); see `docs/crossdlm.md`
- `scripts/quantize_gsq_rco.py` — ISTA-DASLab GSQ-RCO non-uniform GGUF
  packer (`Q3_K` ~16.61 GB / `IQ2_S` ~13.39 GB for 24 GB GPUs & 32 GB
  Macs, Strata-ready); see `docs/gsq-rco-quantization.md`
- `scripts/speedup_coverage_reward.py` — whole-program ABBA wall-clock
  speedup-coverage reward (Dragstrip) with strict bit-exact / 0-ULP gate
  and process-group isolation
- `scripts/kernel_spec_prover.py` — SMT-LIB/z3 kernel specification proof
  runner with training/verification splits and a machine-checkable receipt;
  see `docs/kernel-spec-proofs.md`
- `scripts/lean_kernel_spec_prover.py` — Lean 4 counterpart of the same
  kernel-spec track (`specs/kernel/lean/`): proves the contracts with the
  pinned Lean kernel, pins each theorem's statement, and gates every PR on a
  machine-checkable receipt; see `docs/kernel-spec-proofs.md`
- `scripts/artrl_rewriter.py` — ArtRL trace-guided task rewriter for
  zero-variance OptBench groups + decoupled blind RSI-Audit verifier +
  frozen held-out isolation
- `scripts/eval_dpg_ab.py` — reproducible offline DPG vs Standard PG A/B
  evaluator; measured receipt in `docs/dpg-ab-eval-receipt.md`
- `scripts/optbench_apple_heldout.py`, `scripts/gen8_promotion_gate.py` —
  the held-out sibling of the public OptBench-Apple benchmark for the Gen-8
  promotion gate (20 Metal/MLX, Honeykrisp/Borealis Vulkan and ANE/Core ML
  tasks plus 24 architecture knowledge items, disjoint from the public
  split, graded by static rules and a pure-Python oracle on any host), and
  the gate that composes it with OptBench-v5h, Coding Canary-50 and
  General-5 into one fail-closed decision; see `docs/optbench-apple-heldout.md`
- `scripts/optbench_apple_diagnostics.py` — deterministic diagnostics for
  public OptBench-Apple runs. The eval's `<out>.summary.json` now carries
  failure clusters (by verifier failure signature) and a family-bootstrap 95%
  CI on the solve rate; `--audit report.json` (from
  `checkpoint_contamination_audit.py`, run with one document per `task_id`)
  adds the rate over clean tasks, and `optbench_apple_compare.py --audit`
  scores both runs on those tasks only.
  The comparison includes a paired B-minus-A solve-rate delta on common tasks.
  For three independent seeds per model, supply distinct receipts in matched
  seed order (the receipts do not record the sampling seed):
  `python3 scripts/optbench_apple_diagnostics.py three-seed c1.jsonl c2.jsonl c3.jsonl --baseline b1.jsonl b2.jsonl b3.jsonl`.
  Per task, pass@1 is the fraction solved, Best@3 is any solve, and Worst@3
  is all three. Rates and candidate-minus-baseline deltas have task-weighted
  95% percentile CIs resampling whole families, not individual seeds.
  Omit `--baseline` for candidate rates alone.
  `hodoscope-export trace.jsonl --out-dir DIR` turns `--trace-out` rows into
  [Hodoscope](https://github.com/AR-FORUM/hodoscope) trajectories for
  `hodoscope analyze DIR` (that step sends prompts and replies to the LLM and
  embedding APIs you configure)
- `scripts/fineenvs.py` — FineEnvs RL sources (SmolDataEnvs multi-harness,
  repo2rlenv pr-runtime + equivalence-tests, openai-math Lean) and the
  Qwen3.8-27B multi-harness teacher rollouts → Gen-5 `gen5-task/1` /
  `gen5-traj/1` JSONL at pinned revisions, with held-out rollouts dropped:
  `python3 scripts/fineenvs.py --root data/fineenvs-src --out data/fineenvs`.
  The published rollouts are success-only (one per task per harness), so
  their GRPO groups are flat: use them for MOPD and sample GRPO groups from
  the task records
- `scripts/team_rl.py` — multi-agent RL credit and reward shaping: CoMO
  counterfactual message advantages (Caltech) and Hydra's group-relative
  cost/latency penalties, modeled call latency, turn-level credit
  redistribution, groundedness reward and CISPO loss (Perplexity); see
  `docs/multi-agent-rl.md` for what is ported and what is not
- `scripts/nibbling.py`: the Base Labs Nibbling recipe for fewer output
  tokens at the same accuracy. Length-penalized teacher rewards (a linear
  price per token, or a per-environment length budget), per-domain MOPD on
  the sampled token with beta 0.2, and the first-48-groups batching rule
  with a lag limit of 16
- `scripts/icvl.py`: In-Context Value Learning (arXiv:2611.35388). Builds
  the critic context from sibling rollouts and their rewards, the critic's
  training loss, and per-token advantages from its values, so one late bug
  is charged to its token. Needs a trained critic; none is included
- `scripts/chorus_grad.py`: Generalized Sigsoftmax from CHORUS-GRAD, a
  two-scalar LM-head normalization that starts as plain softmax and never
  changes token ranking. llama.cpp does not apply it, so a GGUF samples
  from plain softmax
- `scripts/moe_soup.py`, `scripts/moe_combine.py`, `scripts/moe_topk_ablate.py`:
  three PreTrainBench-derived MoE helpers. A `0.80 HQ + 0.20 Broad` WSD
  checkpoint soup with a strict held-out BPB gate; a stable-argsort +
  scatter + fixed-axis-sum combine so a token's bits do not depend on its
  batch; and a train-k=3 / infer-k=4 `top_k` ablation. CPU tests only, no
  GPU measurement; see `docs/moe-souping-determinism.md` for the limits
- `scripts/nested_moe.py`: orders a MoE's experts so that every memory budget
  is a prefix (Nested-MoE). Removal costs come from the signed Gram matrix of
  the expert outputs, with a floor that protects the positions before
  `</think>` and the end of the turn. Also trains two budgets together with
  the probe-free "All" gradient mask. CPU tests only, no trained model yet;
  see `docs/nested-moe-ordering.md`
- `selfforge/efficiency_lab/` — the Sample-Efficiency Breakthrough Lab: a
  fixed-budget (100 / 500 / 2,000 verified traces) ablation harness comparing
  raw SFT, Coreglass-diff causal credit (register-spill delta → minimal fix),
  surprise-gated nightly fast-weight LoRA consolidation guarded by the unseen
  OptBench-v5h + OptBench-Apple holdouts, and looped depth with marginal-NLL
  halting and orthogonal-cluster budget allocation; identical traces and
  optimizer steps per cell, CPU-simulable; see `docs/efficiency-lab.md`
- `selfforge/rd_trajectory.py` — `selfforge-rd-trajectory/1`: one strict JSONL
  row per closed RSI loop turn (hypothesis, Coreglass profile, patch, bit
  parity, matched ABBA, keep/revert decision) with hardware id, commit SHA,
  before/after medians and a dead-end tag. The decision is derived from the
  measurements. Recorded by `campaign_state.py trajectory` (RSI-1) and
  `rsi3_stage_verified_wins.py --trajectory-out` (RSI-3); the G08 count gate
  byte-recomputes the committed artifact and audits every row back to its
  harvested evidence (`scripts/g08_final_evidence_audit.py`); see
  `docs/rd-trajectory.md`
- `scripts/g08_sft_holdout_eval.py`: what did the trajectory SFT artifact
  (pinned to the graded 550-row milestone; 575 rows now harvested) buy over
  mining the same turns as static code pairs? Both corpora render
  from the same rows (the trajectory arm carries the measured verdicts, the
  static-pair arm carries nothing verdict-shaped); each trains a checksummed
  student and both are scored on the frozen OptBench-v5h holdout by selecting
  among deterministic candidate pools graded live by the real `verify_v5_pair`
  parity gate, with a shuffled-verdict control and full hyperparameter
  robustness probes in the receipt. The >= 5 pp goal gate is wired and
  honestly short so far; see `docs/g08-sft-holdout-eval.md`
- `scripts/sample_efficiency_ablation.py`: does step-level credit need fewer
  verified traces than outcome reward? Same three budgets, scored by solve rate
  on the OptBench-v5h and OptBench-Apple held-out tasks, with a shuffled-credit
  control. CPU toy only so far, no model result; see `docs/efficiency-lab.md`
- `scripts/cascade_rl_gate.py`: preflight for SFT-then-RL cascades. Blocks on
  prompts shared between SFT and RL, a missing anti-loop RLHF opening stage,
  conflicting stage rewards, rows lost between corpus prep and the trainer, an
  editable verifier, or reasoning text reaching a rubric grader; see
  `docs/cascade-rl-gate.md`
- `scripts/depth_distill.py`: a looped model at full depth teaches itself at
  fewer loops, after NVIDIA's Dory2.0. The frozen teacher costs one copy of the
  trainable weights. Tested on the LT2 prototype only; see
  `docs/looped-models.md`
- `scripts/loop_quant.py`: keeps a looped model's most sensitive tensors at 8
  bits inside the same size budget (`rco_recipe.py --loop-config`), and checks
  that an imatrix was collected at full loop depth; see `docs/looped-models.md`
- `scripts/role_lora.py`: role-specialist LoRAs (triage, sentinel, code review,
  compaction, kernel proposals) that stay unmerged next to one base model. Turns verified
  traces and OpenTeam event logs into per-role SFT rows, prints the training
  command, scores the adapter against the base on held-out tasks, and writes a
  manifest for request-time serving. No adapter is trained yet; see
  `docs/role-lora.md`
- `scripts/replay_curator.py`: turns raw model traces into labeled replay rows
  for the Gen-8.1 recipe gate. Drops failed, cut-off, looping, leaked and
  duplicate answers with a counted reason; see `docs/replay-curator.md`
- `scripts/repo_curriculum.py`: slices a git history into PR/kernel change
  slices, emits each in five curriculum formats (whole, resume, plan,
  discover, repair) and mixes the long and short rows into one joint SFT set;
  see `docs/repo-curriculum.md`
- `scripts/general_replay_log.py`: picks general prompts from OASST2 and records
  the base model's own answers, as input for the replay curator
- `scripts/rsi_trace_harvest.py`: local trace harvest for the three-model RSI loop
  (`selfforge.rsi.MODELS`: 30B-Dense, 35B, 12B-Dense). Asks each model where it is served,
  refuses a server that does not answer under an id naming its slug, and appends RSI-3
  attempt rows that clear the local trace verifier without a verdict (the harvester runs no
  verifier). `verify` passes only with more than zero rows per model and no finding; `corpus`
  builds one Gen-6 training corpus per model from that model's own rows as the input of the
  next RSI iteration; see `docs/rsi-trace-harvest.md`
- `scripts/trace_verifier.py`: local integrity verifier for RSI and Remnic traces: an RSI-3 row
  verifies only with non-empty `prompt`/`source`, a verdict the loop writes, and a `pass` that
  finished with `finish_reason: stop`; a Remnic `export --format json` verifies only when every
  record matches the SHA-256 and size its manifest lists, with no wiped or empty record. Exit 0
  verifies, 1 a mutated trace, 2 refused input
- `scripts/clean_trace_loader.py`: zero-contamination trace loader (Inkling 2 Small): loads verified kernel, inference, RSI and Remnic traces and fails
  a trace that shares an id, a rare 13-word window, or half of its windows with the training set.
  RSI rows and Remnic exports clear `scripts/trace_verifier.py` first, so a mutated trace refuses
  the load before the contamination check ever runs
- `scripts/validate_g21_train_config.py`: validates the 594B Inkling 2 Small attention-only LoRA
  training config (`configs/inkling2-small-594b-attn-lora.yaml`) against
  `specs/inkling2_small_594b_attn_lora_train_config.schema.json` (all four trace sources required,
  attention-only scope only), then recomputes from the checkout every pin and cross-receipt, every
  row's verifier verdict, the row counts, the 13-gram split fingerprint and the zero overlap with
  the held-out oracle sets (with planted controls). Always-on CI step; exit 0 passes, 1 refuses
  (G21); see `docs/g21-train-config.md`
- `scripts/export_gguf.sh` — merged → Q4_K_M GGUF (gates included)
- `scripts/offline_upgrade_pack.py`: builds, verifies and applies a signed
  upgrade bundle for a stack with no internet access, from a file or a mirror on
  the local network; see `docs/offline-upgrade-pack.md`
- `tools/airgap_audit.py`: lists the call sites that can open an outbound
  connection; `docs/airgap-audit.md` says what air-gapped mode does to each
- `tools/airgap_log.py`: writes one egress log for SelfForge and its sibling
  projects, with the evidence that each call site is blocked
- `tools/airgap_verdict.py`: turns the five projects' egress receipts into one
  pass/fail verdict
- `specs/airgap_integration_receipt.schema.json`: the format of the receipt for one
  air-gapped run of all five projects; see `docs/airgap-integration-receipt.md`
- `tools/airgap_record.py`: writes the daily run's pass/fail receipt, which CI
  commits to the `airgap-receipts` branch
- `tests/` — pytest suite covering DPG, GSQ-RCO quantization, whole-program
  speedup-coverage grading, ArtRL + RSI-Audit, DPG A/B eval, and GGUF
  LoRA training
- `configs/` — pinned run configs, including `inkling2-small-594b-attn-lora.yaml`, the G21 594B
  attention-only LoRA training config over the verified zero-contamination trace split
  (`docs/g21-train-config.md`)

## BPB trackers for checkpoint series and code evals

**EMA vs raw domain tracker.** Compares each domain's loss (BPB) on the raw
checkpoint and its EMA twin, checkpoint by checkpoint. A domain whose raw
checkpoint improves faster than its EMA while the other domains stay put is the
early signature of a mix that is fitting that domain's recent data. Gaps are
standardized against the median and MAD across domains per checkpoint, so a
drop that hits every domain equally is invisible; a domain is flagged when its
gap stays at least `--min-z` (2.5) and `--min-gap` (0.05 BPB) below the peer
median for `--consecutive` (2) checkpoints, after `--warmup` (1) checkpoint.
Categories with fewer than four domains are refused: a peer baseline needs
peers.

```bash
python3 scripts/ema_domain_tracker.py --bpb bpb.jsonl --out-dir runs/ema-tracker
```

**Code BPB harness.** Equal weight to predicting complete files from private
repositories and recent public-repo diffs given the surrounding code, the shape
Prime Intellect uses for INTELLECT-5-mini's internal code benchmark. `build`
assembles items (private trees; git commits in `--since-days` with their
changed regions as targets and the old file as context), `score` runs a local
HF causal LM teacher-forced over the target bytes, and `report` gives
byte-weighted BPB per side, the 50/50 combined score, and percentile bootstrap
95% CIs that resample whole repositories — items within a repo are not
independent. Sides with fewer than two repos are refused; a one-repo bootstrap
would redraw that repo forever and report a zero-width interval.

```bash
python3 scripts/code_bpb_harness.py build --private ~/repos/a ~/repos/b \
    --git ~/repos/public --since-days 30 --out items.jsonl
python3 scripts/code_bpb_harness.py score --model <hf-model> --items items.jsonl --out losses.jsonl
python3 scripts/code_bpb_harness.py report --losses losses.jsonl --out-dir runs/code-bpb
```

Neither tool has been run against a real SelfForge checkpoint series or a real
model yet; thresholds are defaults to tune on a real run.
