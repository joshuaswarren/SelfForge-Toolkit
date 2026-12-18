# Gen-5 run 5 SFT overfit — RCA and the guard that prevents it

Verdict receipt: `joshuaswarren/SelfForge-35B-Gen5/postrun/verdict.json` —
**hold** (fail-closed). Canary 13/50 vs incumbent 50/50; OptBench-v4 honest
reverify 0/240 wins, mean_delta −15.87 (45/60 tasks regressed).

## What happened

758 QLoRA steps (r=64, α=128, lr 1e-4, cosine, 2 epochs, NF4 on the
Qwen4-35B-A3B heretic base) on a corpus of pure FineEnvs kernel-task teacher
rollouts. Token accuracy converged to ~0.97 — memorization, not capability.
The model then produced kernel-shaped answers that delegate the core op:
84/240 eval rows rejected by the banned-call AST gate (@ matmul operator
35, torch.cat 26, torch.topk 16, einsum 3, stack 3), 96 ran but produced
wrong outputs, 60 runtime errors. Zero wins.

## Root causes

1. **Zero replay mix.** `gen5_dataset.py` emits only target-domain
   (kernel/fleet-task) episodes; `prepare_corpus.py` mixed nothing back.
   Two epochs at lr 1e-4 on a single-domain distribution collapsed the
   general-coding manifold — the canary regression (38/50 prompts
   regressed) is textbook catastrophic forgetting.

2. **No eval-contract filter on training data.** The OptBench banned-op
   list (`torch.matmul`, `@`, `torch.cat`, `torch.topk`, `torch.einsum`,
   `torch.stack`, `.topk()`, …) is enforced by `kernel_verifier.py` at
   eval time but was never applied to SFT rows. Teacher solutions that
   delegate the measured op taught the model to cheat the harness —
   84/240 rows did exactly that.

3. **No early stop.** `train_qlora.py` ran fixed 2-epoch cosine with
   `save_strategy=epoch` and no eval-loss, canary, or saturation probe.
   Token accuracy crossed the memorization band (~0.95) mid-epoch-2 with
   nothing watching; the run kept descending into narrower minima.

## The guard (this change)

Three layers, all fail-loud with exit 44:

* `scripts/sft_overfit_guard.py check-corpus` — pre-flight on the
  `prepare_corpus.py` output dir: refuses when the replay-row fraction
  falls below `--min-replay-frac` (default 0.10; a replay row carries
  `{"replay": true}` or `{"source": "replay"}`) or when more than
  `--max-banned-frac` (default 0.05) of assistant answers AST-match the
  OptBench banned-op contract. `prepare_corpus.py` now preserves the
  replay marker into train/valid JSONL and reports `replay_frac` in
  `report.json`. Corpora predating the marker warn rather than refuse
  unless `--strict`.

* `scripts/train_qlora.py` — two `TrainerCallback` early-stops, on by
  default (`--no-overfit-guard` opts out):
  - `_AccCap`: stops when `--token-acc-cap` (default 0.95) is met for
    `--acc-cap-window` (default 3) consecutive `logging_steps` — the
    memorization signature.
  - `_ReplayDrift`: at each epoch end, NLL of `--probe-rows` (default 8)
    replay rows vs the epoch-0 baseline; stop when drift exceeds
    `--replay-drift` (default 25%). This is the in-train canary —
    forgetting shows up as replay-NLL inflation while train loss still
    falls. Disabled with a loud warning when the corpus has no replay
    rows (the check-corpus gate is what enforces the fix there).

* `scripts/sft_overfit_guard.py watch` — sidecar for non-HF trainer
  paths (GGUF/Unsloth, MLX): polls `checkpoint-*/trainer_state.json` and
  writes a stop file on token-acc saturation.

`gen5_train.sh` runs `check-corpus` before any backend launch and
forwards the guard flags to `train_qlora.py`; `--no-overfit-guard`
disables both.

## Residual questions

- Is 10% replay the right floor? Gen-6 telemetry should tune it; the
  knob is `--min-replay-frac`.
- The banned-op scan reads assistant text as Python — a teacher answer
  that is prose-plus-fenced-code is scanned per fenced block, so
  non-code answers cost nothing.
- `watch` is a signal file, not a kill switch: an outer harness must
  honor it (the postrun VM watcher pattern applies).
