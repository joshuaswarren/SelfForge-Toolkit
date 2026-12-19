# Nemotron-Labs Cascade-3 30B-A3B — Gen-7 Arm 3 (#14362)

3-way shootout: Qwen4-35B-A3B | Muse-Glimmer-1.5-30B | **Cascade-3 30B-A3B**.

Inventory: `data/nemotron_cascade_hf_inventory.json`.

Warm tier on spark: `/mnt/offload/nemotron-cascade-3/` (never QNAP / NVMe scratch).

Eval: `scripts/nemotron_cascade_base_candidate_eval.py` + spark OptBench harness.

Readiness: NemotronH needs `trust_remote_code=True`; omarchy-mlx and NeuralSplice have no in-tree fast path yet (see inventory JSON).
