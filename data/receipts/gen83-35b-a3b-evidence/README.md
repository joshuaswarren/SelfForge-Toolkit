# Gen-8.3 35B-A3B promotion evidence (G54)

Evidence staged outside the publishing surface (`data/receipts/gen83/`,
`data/receipts/gen82/`, `docs/model_cards/gen8.3/`) so the CI batch gate stays
vacuous, exactly like the 12B-Dense and 30B-Dense lanes
(`docs/gen83-promotion-ci.md`). Nothing here promotes or publishes Gen-8.3.

## Verdict on this lane's work: HOLD (candidate evaluation not run)

| Artifact | State |
| --- | --- |
| `gen82-35b-a3b/` | The pinned Gen-8.2 baseline bundle (`gen83-eval-receipt/1`, generation `8.2`), built from the published release and validated with the gate's own loader: OptBench-v4 50/60, OptBench-v5h 38/42, Canary-50 50/50, General-5 4/5, Combined-157 142/157 (136 at first attempt) |
| `gate-evidence.json` | The honest gate verdict for the trained candidate: **hold** — no candidate eval receipt exists, and the as-trained corpus audit holds on 19 duplicate rows (zero contamination hits) |
| `../gen83_35b_a3b_forge_receipt.json` (unchanged) | The trained checkpoint: LoRA `ac7eedc8…` on `Qwen/Qwen4-35B-A3B` @ `c93e56b8…`, Forge job `dh-57db786d…` succeeded |

## Gen-8.2 baseline provenance

- Published release `joshuaswarren/SelfForge-35B`, tag `gen-8.2`
  (`6b908430f7390882fa17a858bb9ec9c6668eae41`), fetched from its pinned
  revision (never `main`); `gen8.2/eval_receipt.json` sha256
  `c8ffcc84e4a490f5bcfa791cffd5c64db9622d30ea74428184f292e83dc3e1c7`,
  byte-identical to the value in that release's `gen8.2/SHA256SUMS`.
- `receipt.json` pins that provenance: adapter `66988b61…`, base
  `Qwen/Qwen4-35B-A3B` @ `c93e56b8…` — the same pinned base revision the
  Gen-8.3 checkpoint trains on — backend `RTX PRO 6000 Blackwell CUDA`, seed
  `20261228`.
- Per-suite verdict rows are normalized from the release receipt's 157
  per-task outcomes: `passed=true` maps to `verdict=pass`, `false` to
  `verdict=fail`. No timings or speedups are inferred; the release publishes
  none. The loader accepts the bundle (`gen83_compare_and_promote.
  load_eval_run`, release `("35B-A3B", "8.2")`), and every count was
  recomputed from the rows before writing, then re-checked by the loader.

## What the gate requires of a candidate (receipt targets)

Pairing against the pinned baseline under the CI policy
(`configs/gen83-promotion-ci.json`: strict wins, `min_optbench_delta_passes`
1, `min_coding_canary_50` 48):

- General-5 5/5 and Canary-50 >= 48/50 (`gen83_compare_and_promote.FLOORS`).
- OptBench-v4 >= 51/60 and OptBench-v5h >= 39/42: one more solve than the
  Gen-8.2 arm on each paired suite, with zero regressions anywhere.
- Holdout audit over the trained-on corpus with zero contaminated rows, no
  rejections, and zero hits on every indexed benchmark — the gate's
  prefix-leak evidence (`gen83_ci_gate.evaluate_family`).

## Candidate checkpoint: trained, not yet evaluated

The Forge receipt records the accepted checkpoint: adapter
`adapter_model.safetensors` sha256 `ac7eedc8…` (digest pinned in
`data/gen83-promotion-manifest.json`, verified by
`gen83_promotion_pipeline.py manifest verify`), checkpoint tar `092caca1…`,
job `dh-57db786d6e114a63996f13a84abecf54` `succeeded` on a CloudRift
`rtxpro6000` (94.97 GiB, bf16 stack: torch 2.16.0+cu132, transformers
5.27.1, peft 0.22.0, bitsandbytes 0.51.0), final train loss 1.709399, eval
loss 1.966571 over 80 held-back rows, acceptance reload + 128-token greedy
generation passed.

**This lane could not run the candidate evaluation** and records the hold
honestly instead. A CUDA GPU is required for every remaining leg
(`gen83_eval_bundle.py`: generation goes through the served model, OptBench
v4/v5h verify on-device). This worker (`worker-j7`, 2 cores, 20 GiB RAM, no
GPU device) has no route to one:

- No CloudRift credential: the Forge providers authenticate via
  `CLOUDRIFT_API_KEY` or the Secret Service keyring (`darkhorse.core.secrets`
  via `secret-tool`); neither exists on this host. The 35B training dispatch
  ran on `worker-j3` (hermetic XDG home, recorded in
  `gen83_35b_a3b_compute_queue.json`); this host is not that box.
- No `colab` CLI, no `DARKHORSE_SSH_GPU` trusted host, and the only SSH GPU
  candidate — the GB10 Spark — is LAN-unreachable from this worker's subnet
  (no Tailscale here). The Spark answers directly on `192.168.10.105`, but
  that route is not in the Forge's allowlist.
- The checkpoint tar is not on any reachable host at the documented path
  (`forge/runs/dh-57db786d…/checkpoints.tar`, dispatch host).

What must run, on the dispatch host (worker-j3) or a fresh budgeted rental
(the CloudRift promotional balance still covers it; the training run cost
0.93 USD of included credit):

1. Recover the checkpoint: `checkpoints.tar` from the Forge run home, verify
   sha256 `092caca1…`, extract `adapter/` (adapter sha `ac7eedc8…`).
2. Serve the candidate: `Qwen/Qwen4-35B-A3B` @ `c93e56b8…` bf16/sdpa with the
   adapter attached (`peft`), exposed as an OpenAI-compatible endpoint; keep
   greedy temperature 0 to stay paired with the Gen-8.2 harness.
3. OptBench-v4 leg: `scripts/muse_glimmer_optbench_v4_endpoint.py --v4p
   ~/scratch/speed-leg/v4p` (that checkout lives on the Spark; copy it or run
   the leg there) → receipt rows `opt-001..opt-060` with timed verdicts.
4. Candidate bundle + audit: `scripts/gen83_eval_bundle.py --family
   35B-A3B --generation 8.3 --endpoint … --artifact-sha256 ac7eedc8… --v4-receipt …
   --v4-tasks ~/scratch/speed-leg/v4p/v4-tasks.jsonl --canary
   <canary-50.jsonl> --corpus data/gen83_12b_dense_corpus.jsonl --out
   data/receipts/gen83/35b-a3b` — this runs v5h, General-5, Canary-50 and the
   holdout audit, then self-validates with the gate's loader.
5. Decide the corpus first, though — see below. If the checkpoint trains on
   the rebuilt corpus instead, steps 1–4 rerun against the new Forge receipt.
6. Gate:
   `scripts/gen83_compare_and_promote.py --candidate
   35B-A3B=data/receipts/gen83/35b-a3b/receipt.json --baseline
   35B-A3B=data/receipts/gen83-35b-a3b-evidence/gen82-35b-a3b/receipt.json`,
   then `scripts/gen83_ci_gate.py check --base origin/main`.

## The trained corpus holds the gate today (0 prefix leaks, 19 duplicates)

`build_holdout_audit` needs a `--v4-tasks` file, and none is committed: the
60-task set lives only in the Spark checkout (`v4_bench_impls.json`), and no
`canary-50.jsonl` is committed either — the canary rows exist here only as
graded Gen-8.2 outputs. So this lane validated the audit evidence directly
against the gate instead of re-deriving it:

- The as-trained corpus `c60cd5fe…` (`data/receipts/gen83-12b-dense-evidence/
  holdout-audit/c60cd5fe-first-build.json`, matched byte-for-byte to the
  Forge receipt's `dataset.sha256`): **0 contaminated rows, 0 hits on all
  nine indexed benches** — i.e. zero prefix leaks — but 19 exact-duplicate
  rows, so `gen83_compare_and_promote._audit` holds:
  `holdout audit must pass every training row with no rejections`.
- The rebuilt corpus `91768e0d…` (current `data/gen83_12b_dense_corpus.jsonl`,
  what 12B-Dense retrained on in PR #647): its audit **passes** `_audit`, but
  it is not the corpus this checkpoint trained on, so it cannot be attached
  to this candidate.
- The five pinned General-5 prompts also screen clean against the committed
  corpus: 729 rows in, 729 clean, 0 hits.

Consequence: the candidate as trained cannot promote even with perfect eval
scores. Either retrain 35B-A3B on the rebuilt corpus (same pattern as the
12B-Dense retrain), or move the corpus fix into the training path first.

## Scope

Baseline pinned and loader-validated; gate verdicts recorded honestly; the
checkpoint and both corpora remain exactly as committed. The Gen-8.3 release
decision stays with `scripts/gen83_compare_and_promote.py` once the candidate
evaluation exists.
