# Muse-Glimmer-1.5-30B base candidate (#14216)

Joshua greenlit evaluating **Meta Muse-Glimmer-1.5-30B** (Apache-2.0, ~29.6B dense,
52 layers: 39 SWA + 13 full-attention global) as a SelfForge base — **abliterated
required** before any Gen-7 specialist LoRA.

## Hugging Face inventory

See `data/muse_glimmer_hf_abliteration_inventory.json`. As of 2026-12-18 there is
**no published Heretic-measured abliteration** for the **1.5** checkpoint; community
`OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored` exists but is not our verification
contract (`scripts/verify_model.py` 0/10 refusals). Prior **30B** (non-1.5) Heretic
repos are reference only.

## Spark warm storage

```bash
# WARM tier on spark (T5)
/mnt/offload/muse-glimmer-1.5/
  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
  mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
```

Serve with llama.cpp, then:

```bash
python3 scripts/muse_glimmer_base_candidate_eval.py \
  --endpoint http://127.0.0.1:8220/v1 --model muse-glimmer-1.5 \
  --out receipts/muse-glimmer-stock-eval.json
```

Compare to SelfForge-35B-gen4 incumbent: **50/50** rsi3-print-50 canary,
**34/60** OptBench-v4 GPU wins (run `~/scratch/speed-leg/v4p/optbench_eval.py`
on spark with the same harness hash).

## Heretic abliteration (Gen-7)

```bash
pip install -U heretic-llm torch
python3 scripts/muse_glimmer_heretic_abliterate.py layer-plan
python3 scripts/muse_glimmer_heretic_abliterate.py heretic-cmd --run \
  --out out/muse-glimmer-1.5-heretic
```

Re-run `verify_model.py` on the abliterated weights before training.

## HF publish (#14224)

See `docs/muse-glimmer-1.5-abliteration-hf-publish.md` and `scripts/muse_glimmer_hf_publish.py`
for `joshuaswarren/Muse-Glimmer-1.5-30B-Heretic-Abliterated` (Apache-2.0, model card, SHA256,
safetensors + GGUF/INT4).
