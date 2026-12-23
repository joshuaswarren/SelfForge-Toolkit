# Apple Silicon specialist LoRA (M5/M6, Gen-6 Stage-1)

Goal #14006 / Gen-7 gate #14189: a curated hardware specialist adapter on top of
`joshuaswarren/SelfForge-35B-Gen6-Stage1`.

## What ships here

| Artifact | Role |
|---|---|
| `data/applesilicon_m5m6_specialist_pairs.jsonl` | High-signal Q&A: G17/G18 AGX, H18 dual-ANE, Honeykrisp/Vulkan, Coreglass spill-cliff / measurement discipline |
| `scripts/applesilicon_specialist_corpus.py` | Renders pairs to `train.jsonl` / `mlx/*.jsonl`, optional `--raw` from `build_applesilicon_corpus.py`, `--replay` for the Gen-6 30% floor |
| `configs/selfforge-35b-gen6-m5m6-specialist-lora.yaml` | Training knobs for the second pass |
| `scripts/build_applesilicon_corpus.py` | Commit/receipt harvest at a pinned git `--ref` (default `origin/main`) |
| `scripts/applesilicon_gen7_eval.py` | Gen-7 keyword-recall fixture + validate/score/check for LoRA smoke |

Curated pair `sources` cite public repos (`omarchy-mlx`, `omarchy-ane`, `mesa-1`,
SelfForge-Toolkit) only — no private fleet paths or lane identifiers in training
artifacts.

## Build the corpus

```bash
# Curated only (requires replay pool for guard at 30%):
python3 scripts/applesilicon_specialist_corpus.py \
  --replay /path/to/general_replay.jsonl \
  --out ./out/apple-specialist-corpus

# Optional: distill merged repo rows (after walking real checkouts):
python3 scripts/build_applesilicon_corpus.py --out /tmp/raw.jsonl
python3 scripts/applesilicon_specialist_corpus.py \
  --raw /tmp/raw.jsonl --raw-limit 200 \
  --replay /path/to/general_replay.jsonl \
  --out ./out/apple-specialist-corpus
```

`report.json` carries `guard` from `sft_overfit_guard.check_corpus`.

## Gen-7 eval harness

```bash
python3 scripts/applesilicon_gen7_eval.py validate
python3 scripts/applesilicon_gen7_eval.py fixture --out /tmp/gen7-fixture.json
# After base/adapter generations (pair_id + answer JSONL):
python3 scripts/applesilicon_gen7_eval.py score-answers \
  --fixture /tmp/gen7-fixture.json --answers /tmp/base.jsonl --out /tmp/base-score.json
python3 scripts/applesilicon_gen7_eval.py check \
  --baseline /tmp/base-score.json --candidate /tmp/lora-score.json
```

## Train

Reference config: `configs/selfforge-35b-gen6-m5m6-specialist-lora.yaml`.

```bash
python3 scripts/train_qlora.py \
  --model joshuaswarren/SelfForge-35B-Gen6-Stage1 \
  --corpus ./out/apple-specialist-corpus/train.jsonl \
  --out ./out/apple-specialist-lora-run \
  --lr 5e-5 --lora-r 32 --lora-alpha 64 --epochs 1 \
  --token-acc-cap 0.95 --replay-drift 0.25
```

Stage-2 FORGE two-phase notes (receipt bootstrap then commit RLVR) live in
`docs/stage2-roadmap.md`; not wired in this PR.