# Gen-6 recipe: Stage-1 SFT + Stage-2 RL

`scripts/gen6_recipe.py` is the orchestration layer for the post-Stage-0
Gen-6 curriculum. It composes the pieces this repo already carries —
`sft_overfit_guard` (the Gen-5 overfit guard), `nfcot.py` (NF-CoT +
LaDi-RL), `crossdlm.py` (CrossDLM drafter distillation), `ttsp.py` (the
Stage-0 gate), `invariant_kernel` (the rollout-vs-train logp audit), and
`gen5_recipe`'s grader/ArtRL helpers — into receipt-carrying steps that
refuse the exact ways Gen-5 run 5 failed.

## Why Gen-5 collapsed (the failure modes this recipe hard-codes against)

From `docs/gen5-overfit-rca.md`: Gen-5 run 5 trained 758 steps on a 100%
FineEnvs kernel-task corpus — **0% replay mix** — hit 97% token accuracy,
and scored 13/50 on the general-coding canary plus 0/240 OptBench-v4 wins
(84 rows cheating the kernel contract via banned `torch.matmul`/`topk`/`cat`
delegation learned straight from unfiltered teacher rows). Three causes,
three gates:

| Gen-5 failure | Gen-6 gate |
|---|---|
| 0% replay mix → forgetting | `corpus_gate`: `min_replay_frac = 0.30` floor, refuses below it |
| banned-op teacher rows → contract cheats | `corpus_gate`: AST scan of assistant code vs the OptBench banned-op list |
| no mid-run visibility → 97% acc unnoticed | `early_stop_decision`: token-acc saturation + mid-run canary regression stop the job |

## Stage 0 (prerequisite, unchanged)

`ttsp.py` runs test-time self-pretraining and emits a `ttsp-gate/1`
receipt; `Gen6Config(require_ttsp_gate=True, ttsp_gate=...)` makes
`rl_step` refuse unless it is a PASS — same wiring as Gen-5.

## Stage 1 — replay-mixed SFT

0. **Corpus build** — `scripts/gen6_dataset.py` assembles the corpus:

   ```sh
   python3 scripts/gen6_dataset.py --fineenvs fe_out/ \
       --replay replay_pool.jsonl --out gen6_corpus/
   ```

   It reads the FineEnvs multi-harness records (same layout as
   `gen5_dataset.py`), mixes `{"replay": true}`-tagged rows from the
   coding/canary pool to `--replay-frac` (default 0.30, sized against the
   whole corpus the guard scans — train + rl_prompts), and tags every row
   with a `reasoning_effort` in the Matilda Quokka 1 convention
   (`xhigh`/`low` merge that level's steering text into the leading
   system block; `medium` emits none). Fresh rows default to `xhigh`,
   replay rows to `medium`; `--effort-mix xhigh=0.5,medium=0.3,low=0.2`
   spreads the fresh rows so all levels are taught. The build self-gates
   with `sft_overfit_guard.check_corpus` (strict) and refuses with 44 on
   a fail — a corpus on disk is a gated corpus.

1. **Corpus gate** — before launch, the corpus must produce a PASS
   `corpus_gate` receipt:

   ```sh
   python3 scripts/gen6_recipe.py --corpus-gate corpus.jsonl
   # or, on a prepare_corpus.py output dir (same checks):
   python3 scripts/sft_overfit_guard.py check-corpus corpus/ --min-replay-frac 0.30
   ```

   `replay_frac` counts rows carrying `{"replay": true}` /
   `{"source": "replay"}` (top-level or under `meta`); `prepare_corpus.py`
   preserves the marker and reports `replay_frac`. The receipt attaches to
   `Gen6Config.corpus_receipt`; `sft_step` refuses to run without it.

2. **Supervised step** — `sft_step(flow, head, packet, config)` runs the
   NF-CoT warmup leg (`nfcot.supervised_loss`: exact `e→u` change of
   variables + LM token loss) when the packet carries a continuous-CoT
   target `e` plus `ctx`/`h`; a `token_logp`-only packet runs the plain LM
   leg. `loss` is the differentiable tensor; `losses.total` is its float.

3. **Early-stop gate** — `early_stop_decision(log_history, config,
   canary_results=..., canary_baseline=...)` fires on either signal:
   - token-acc saturation (`acc_saturated`: last `acc_cap_window` log
     entries all ≥ `token_acc_cap` = 0.95 — the memorization signature);
   - a mid-run canary eval that regresses the incumbent (the tsuki-50
     `canary_gate`, mirrored from `tools/rsi/inkling_sft.canary_gate`:
     full 50-id coverage, numeric scores, zero regressions).

   The canary PASS receipt lands on `Gen6Config.canary_receipt` and is the
   hard Stage-1 → Stage-2 gate (`require_canary_gate`).

   The trainer-side equivalents are already wired by `gen5_train.sh`
   (with the guard from #31): `check-corpus` pre-flight plus
   `train_qlora.py --token-acc-cap --replay-drift` in-process callbacks.
   For Gen-6 pass `--min-replay-frac 0.30` on the corpus gate.

## Stage 2 — LaDi-RL (N × M uncoupled credit)

`rl_step(task, latents, config, verify=..., artrl_ctx=...)` runs one
LaDi-RL update on CPU-testable tensors:

1. **Gates** — held-out task ids refuse; `require_ttsp_gate` requires the
   Stage-0 receipt; `require_corpus_gate`/`require_canary_gate` require
   the Stage-1 receipts on the config — a run that skipped the replay
   floor or regressed the canary gets no RL stage.
2. **Rewards** — every latent's M text answers are scored by
   `gen5_recipe.score_responses` (same grader contract as Gen-5).
3. **Advantages** — `nfcot.ladi_advantages` computes the uncoupled pair:
   `A_latent` standardizes the decoder-marginalized `R̄_n` across latents
   (the latent policy is graded on the reasoning path, not the surface
   sample); `A_text` standardizes strictly within each latent's M answers
   (the text policy is never penalized for a poor latent). Zero-variance
   groups get advantage 0 and are flagged.
4. **Audit** — the invariant-kernel check is unchanged: each text
   rollout's `logits` vs `train_logits` must give bitwise-identical logp,
   or the receipt fails (`invariant_check`).
5. **Losses** — `ladi_latent_loss` (GRPO clip over the K thought
   positions; position i plays denoising step `t = K − i`) and
   `ladi_text_loss` (asymmetric clip εˡ/εʰ), joined by
   `ladi_joint_loss(alpha)`. `loss` is the differentiable tensor.
6. **Rollout guidance** — the receipt carries the annealed
   repulsive-KDE schedule (`gamma_max`, `anneal[i]`) the rollout sampler
   should have used (`nfcot.repulsive_nf_sample`), so a runner can assert
   the group was sampled with diversity guidance, not greedily.
7. **ArtRL** — a zero-variance latent group routes through
   `artrl_rewriter` when `artrl_ctx` is supplied, exactly as Gen-5.

## CrossDLM drafter leg

`drafter_step(states, student_logits, teacher, config)` trains the
block-parallel drafter from a frozen causal teacher:
`crossdlm.crossdlm_batch_loss` over denoising states (on-policy states
from `crossdlm.collect_denoising_states`, or fixtures), paper defaults in
`Gen6Config.crossdlm_cfg` (`block_size=4`, `K=4` completions, `γ=β=1`,
top-16 targets). Independent of `rl_step` — same receipt discipline.

## Ready-to-launch sequence

```sh
# Stage-0 gate receipt must already exist (lab-w7Z TTSP pilot)
python3 scripts/ttsp.py check-gate gate.json

# 0. corpus build — replay-mixed, effort-tagged, self-gated (refuses 44 on fail)
python3 scripts/gen6_dataset.py --fineenvs fe_out/ \
    --replay replay_pool.jsonl --out gen6_corpus/

# 1. corpus gate (refuses < 30% replay or banned-op rows)
python3 scripts/gen6_recipe.py --corpus-gate gen6_corpus.jsonl

# 2. Stage-1 SFT — guard flags pin the anti-forgetting posture
./scripts/gen5_train.sh --corpus gen6_corpus/ --min-replay-frac 0.30 \
    --token-acc-cap 0.95 ...
#    (train_qlora.py --token-acc-cap 0.95 --replay-drift 0.25 in-process;
#     sft_overfit_guard.py watch as the sidecar early-stop)

# 3. canary eval each checkpoint -> early_stop_decision; PASS receipt ->
#    Gen6Config.canary_receipt, then Stage-2 rl_step / drafter_step run
#    under the launcher with invariant_check on.
```

## Zero-delay handoff

`scripts/gen6_pipeline.py` chains the whole run behind one fail-closed
command — Stage-0 gate wait -> corpus gate -> Stage-1 -> Stage-2 ->
merged-weights check -> GGUF (+ optional MLX) quant -> endpoint evals ->
HF upload -> flagship promotion — with a per-step receipt in
`<work-root>/handoff/`:

```sh
python3 scripts/gen6_pipeline.py --wait-gate \
    --ttsp-gate gate.json \
    --corpus /mnt/offload/selfforge-gen6-stage1/corpus \
    --work-root /mnt/offload/gen6-run \
    --model <gen6-base> --hf-repo <org/Gen6> \
    --harbor-root <task-bundles> --llama-bin <llama.cpp/build/bin> \
    --canary-results '{work}/prose-canary.jsonl'
```

The flagship promotion runs by default and refuses unless the prose-voice
canary passes at 95% or better. Its graded rows (`{"passed": bool | null}`, one
per sample) must exist at `--canary-results` by then: write them from an
`--eval-cmd`, or by hand. The canary score is in
`handoff/promote_flagship.log`. `--no-promote-flagship` skips the promotion.

Preflight refuses BEFORE anything launches (exit 44): no GPU / VRAM
floor, work-root on the root filesystem (the CT-bloat rule — bulk goes
to offload storage), missing HF auth, missing tools, malformed corpus.
`merged/` is verified (weights + processor configs) and the remote-code
tokenizer map repaired before the quant leg — fail-closed when the run
never merged. `ok` receipts skip on re-run (`--force` overrides);
`--stage1-cmd`/`--stage2-cmd`/`--eval-cmd` override the default step
commands; `--dryrun` prints the plan + live preflight verdicts.

## Smoke

`python3 scripts/gen6_recipe.py --demo` runs the whole chain on synthetic
CPU tensors: corpus gate → NF-CoT sft_step → canary + early-stop → N=4×M=4
LaDi-RL rl_step → CrossDLM drafter_step.
