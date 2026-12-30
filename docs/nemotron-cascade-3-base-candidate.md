# Nemotron-Labs Cascade-3 30B-A3B — Gen-7 Arm 3 (#14362)

3-way shootout: Qwen4-35B-A3B | Muse-Glimmer-1.5-30B | **Cascade-3 30B-A3B**.

Inventory: `data/nemotron_cascade_hf_inventory.json`.

Warm tier on spark: `/mnt/offload/nemotron-cascade-3/` (never QNAP / NVMe scratch).

Eval: `scripts/nemotron_cascade_base_candidate_eval.py` + spark OptBench harness.

## Heretic abliteration + HF (#14371)

Run-6 verified **directional biprojection** (Muse winner `od_bi_all52@1.0`, bank `bi`):
`W_new = W - a1 * outer(r1, r1 @ W)`. Reference harvest:
`~/scratch/colab-sf-gen7-r6-harvest/muse_glimmer_heretic_recipe_r6b.json`.

```bash
python3 scripts/nemotron_cascade_heretic_abliterate.py layer-plan
python3 scripts/colab_r6_nemotron_cascade_heretic.py   # GPU (Spark/Colab)
python3 scripts/nemotron_cascade_hf_publish.py validate --baseline-receipt ... --abliterated-receipt ...
```

Publish target: `joshuaswarren/Nemotron-Labs-Cascade-3-30B-A3B-Heretic-Abliterated` (OpenMDW-1.1 + NVIDIA attribution).

Readiness: NemotronH needs `trust_remote_code=True`; omarchy-mlx and NeuralSplice have no in-tree fast path yet (see inventory JSON).
