# Fireworks free-tier rollout smoke (G21)

`scripts/fireworks_rollout_smoke.py` ties the two G21 halves together and
proves the chain end to end: the zero-contamination loader
(`scripts/clean_trace_loader.py`) picks the rollout prompts, and
`selfforge/fireworks_free.py` samples rollouts from Fireworks without a
single billable request.

## What it proves

1. **Zero contamination.** The candidate pairs are screened against the
   training set before any model call: an id, a rare 13-word window, or
   half the windows shared with the training set quarantines the row. Only
   screened rows are eligible; the pick is seeded, so a rerun draws the
   same prompts. Every drawn reply is rechecked against the same training
   snapshot after decoding — a rollout that echoes training text fails the
   smoke with exit 1.
2. **$0, request by request.** Fireworks prices rollout sampling at $0
   only from the *active free run's own checkpoint*; a base model or an
   expired run's checkpoint bills at paid sampler rates. The smoke opens
   one explicitly free LoRA run (dedicated key, `trainingTier=free`
   re-read from the control plane), saves a sampler checkpoint from that
   run, and samples every rollout from that checkpoint alone. Each request
   is bracketed by a fresh control-plane read — session and run READY with
   `trainingTier=free` before dispatch, and again after the reply — and
   both reads land in the receipt. The raw sampling shortcut
   (`sample`, `save_weights_and_get_sampling_client`) stays refused: it
   dispatches without per-request validation.

The default `--model` is Inkling 2 Small
(`accounts/fireworks/models/inkling-2-small`) — 594,050,672,720 parameters
by its Hugging Face safetensors metadata (`thinkingmachines/Inkling-2-Small`)
— which Fireworks serves free alongside GLM 5.3 Flash; only models in
`fireworks_free._FREE_MODELS` can be requested. The tokenizer id is the same
HF repo: `--tokenizer auto:thinkingmachines/Inkling-2-Small`.

## Run it

```bash
pip install "fireworks-ai[training-sdk]>=1.2.49"
export FIREWORKS_FREE_API_KEY=fw_...   # a dedicated key; FIREWORKS_API_KEY is ignored

python3 scripts/fireworks_rollout_smoke.py \
    --tasks data/lxe_inference_techniques_pairs.jsonl \
    --train data/kernelbench_cuda_corpus.jsonl \
    --tokenizer auto:thinkingmachines/Inkling-2-Small \
    --count 10 \
    --out receipts/fireworks-rollout-smoke.json
```

The loader leg runs alone, offline, with no key:

```bash
python3 scripts/fireworks_rollout_smoke.py \
    --tasks data/lxe_inference_techniques_pairs.jsonl \
    --train corpus/train.jsonl \
    --tokenizer byte --screen-only
```

Exit 0 when the draws are sampled, screened clean and free; 1 when a drawn
reply overlaps the training set; 2 on bad input; 3 when the free-tier
boundary refuses (missing key, paid tier, foreign checkpoint, cap
exceeded). The receipt (`selfforge-fireworks-rollout-smoke/1`) carries
digests, not text: per-draw prompt/reply digests, token counts, the
pre/post free-run evidence, and the loader audit of the pool and the
training set.

## Limits

- The free run trains nothing here; a run with zero optimizer steps is
  still a valid active run, and its untouched snapshot answers exactly as
  the base model would.
- The control-plane read cannot be atomic with the sampler dispatch. A run
  expires 10 minutes after it goes inactive, and the smoke keeps its run
  active for the whole pass, so the between-reads window is seconds; if a
  post-read ever reports anything but READY + free, the receipt flags it
  and the smoke exits 3.
- `--tokenizer byte` (UTF-8 byte ids) exists for offline plumbing checks;
  the live smoke must pass `auto:...` so the ids match the base model's
  tokenizer.
