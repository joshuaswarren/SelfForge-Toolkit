# Goal G44: 31-Pair Contrastive DPO Dataset for OptBench `pass@1` Lift

Defines the schema and deterministic collection pipeline for a 31-pair contrastive DPO dataset harvested from existing public OptBench rollouts.

- **Schema:** [`specs/contrastive_dpo_31.schema.json`](../specs/contrastive_dpo_31.schema.json) (JSON Schema Draft 2020-12)
- **Harvester & validator:** [`scripts/harvest_contrastive_dpo_31.py`](../scripts/harvest_contrastive_dpo_31.py)
- **Tests:** [`tests/test_contrastive_dpo_31.py`](../tests/test_contrastive_dpo_31.py)

## Why 31 Pairs and Why `pass@1` Lift

OptBench-Apple covers 31 distinct `apple_*` operator families (`oa-pub-001` .. `oa-pub-093`). Rather than letting a handful of noisy tasks dominate preference updates, the harvester uses family-stratified round-robin selection to emit exactly 31 contrastive preference pairs (covering all 31 families when OptBench-Apple rollouts are supplied, or balancing evenly across OptBench-v5 and OptBench-v4 public families).

Two contrastive pair sources target `pass@1` lift directly:

1. **`retry_self_repair`**: within one multi-turn rollout (or flat per-turn rollout rows from the same run), pairs an earlier failing attempt (preferring turn 1) as `rejected` against a later passing attempt as `chosen`, conditioned strictly on the **initial turn-1 prompt** (`[user]` or `[system, user]`). Retry feedback is stripped and refused at validation time so DPO teaches the model to emit the winning kernel on turn 1.
2. **`cross_run_contrast`**: across runs or attempts on the same public task, pairs the best passing completion as `chosen` against a failing completion as `rejected` on the same initial turn-1 prompt.

## Contamination & Fail-Closed Guarantees

- **Public OptBench IDs & held-out content firewall:** `task_id` must match `^(oa-pub-[0-9]{3}|v5-pub-[0-9]{3}|opt-[0-9]{3})$` (agreeing between top-level and `trace.task_id`) and `split` must be public. Any held-out or private-confirm row (`v5-hld-*`, `v5-cfm-*`, `apl-hld-*`, `apl-knw-*`, `canary-*`, non-public `split`), contradictory `verdict`/`solved` judgment, or held-out 13-gram/AST overlap (`gen8_dataset_hygiene.heldout_benches()`) fails closed with exit `44` and writes nothing.
- **Exact 31-pair contract:** fewer than 31 distinct contrastive pairs fails closed with exit `44` and writes no partial dataset.
- **Downstream training compatibility:** the emitted 31-line JSONL uses the canonical `{"messages": [...], "chosen": [...], "rejected": [...], "meta": {...}}` row shape accepted directly by `scripts/preference_train.py`, `scripts/prepare_corpus.py`, `scripts/gen8_dataset_hygiene.py`, and `scripts/dataset_rlvr_hygiene_gate.py`.

## Usage

```bash
# Harvest 31 contrastive pairs from OptBench rollouts (JSONL for training + JSON/YAML dataset bundle)
python3 scripts/harvest_contrastive_dpo_31.py harvest \
    --rollouts receipts/apple_run_a.jsonl receipts/apple_run_b.jsonl \
    --names gen8-35b gen8-12b \
    --out data/g44_contrastive_dpo_31.jsonl \
    --dataset-out data/g44_contrastive_dpo_31.json

# Validate a 31-pair dataset bundle (.json or .yaml/.yml) or training .jsonl
python3 scripts/harvest_contrastive_dpo_31.py validate --in data/g44_contrastive_dpo_31.json
python3 scripts/harvest_contrastive_dpo_31.py validate --in data/g44_contrastive_dpo_31.jsonl

# Screen the harvested pairs against held-out benchmarks
python3 scripts/gen8_dataset_hygiene.py \
    --traces data/g44_contrastive_dpo_31.jsonl \
    --bench-v5h --bench-apple-heldout \
    --out-dir hygiene/g44-dpo-31
```

Exit codes: `0` on success, `44` on gate refusal (contamination, fewer than 31 pairs, or schema/invariant violation), `2` on malformed input files or invalid CLI arguments.
