# Muse-Glimmer-1.5-30B: Heretic abliteration + HF publish (#14224)

After verified Heretic abliteration, publish as **joshuaswarren/Muse-Glimmer-1.5-30B-Heretic-Abliterated**.

1. Baseline + post receipts (`muse_glimmer_base_candidate_eval.py`, OptBench-v4).
2. `muse_glimmer_heretic_abliterate.py record-recipe` then `heretic-cmd --run`.
3. Post gate: 0/10 refusals, canary not below stock.
4. `muse_glimmer_hf_publish.py validate` then `render` → copy safetensors + GGUF/INT4, `SHA256SUMS`, upload via `huggingface-cli`.

Apache-2.0 + Meta attribution. Model card includes exact Heretic command and before/after tables.
