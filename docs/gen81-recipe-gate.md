# Gen-8.1 recipe gate

`scripts/gen81_recipe_gate.py` stops the Gen-8 failure of 2026-12-22 from happening again. That run trained the 30B
Dense model on 280 rows at lr 1e-4. Token accuracy reached the 0.95 cap at step 80 of 140 (57%). None of its 92
Apple rows held a fenced answer or a Python twin, and the model then solved 0 of 20 OptBench-Apple tasks.

Each command prints one JSON object. Exit 0 is a pass, exit 44 a refusal with the reasons under `refused`.

```bash
# 1. Build the corpus. Nothing is written on a refusal.
python3 scripts/gen81_recipe_gate.py assemble --replay replay.jsonl --cuda shards/cuda/sft-*.jsonl \
    --apple apple-twins.jsonl --out corpus/
# 2. Before training.
python3 scripts/gen81_recipe_gate.py preflight --corpus corpus/ --recipe recipe.json
# 3. After training, before any time goes into Fisher or a merge.
python3 scripts/gen81_recipe_gate.py check-run --corpus corpus/ --train-receipt gen81_dense_receipt.json
# 4. The WB #304 merge. It runs check-run first.
python3 scripts/gen81_recipe_gate.py merge --corpus corpus/ --train-receipt gen81_dense_receipt.json \
    --post post/ --sim sim/ --sim-ft sim_ft/ --fisher fisher.safetensors --rho 0.2 --out merged/
```

## Rules

| Step | Refused when |
|---|---|
| `assemble` | fewer than 1,200 rows are left; replay, CUDA or Apple rows are missing; general replay is under 30%; over 5% of rows use banned ops |
| `preflight` | the corpus changed after assembly; lr is above 3e-5 for a `_dense` model; the accuracy cap is not set |
| `check-run` | the run used another corpus; lr is above the ceiling; under 70% of the target steps are done |
| `merge` | `check-run` refuses, or the run did not train on the `--sim` model |

Rows are counted after bad rows, exact and near duplicates, and text from OptBench-v5, v5h or the Apple held-out set
are dropped. So repeating rows does not reach 1,200. A usable row ends with an assistant answer, and:

* **replay** is labeled `replay: true`, `replay_source: base-self-generated`, `replay_kind: general`. Let
  `replay_curator.py` set these labels from the traces (`replay-curator.md`);
* **cuda** is a graded win from `gen8_shard_packager.py`: `backend: cuda`, `grade: win`;
* **apple** is a graded win whose answer OptBench-Apple can parse into a kernel and a Python `forward(...)` twin. The
  held-out prompt asks for one fenced `json` object with `source` and `python_twin`.

A run that the accuracy cap stops at 70% or later passes with a warning. Any other early stop counts the same way.
`_moe` models have no lr ceiling yet, so they pass with a warning.

`recipe.json` holds `model_family`, `lr`, `steps_target`, `accum`, `token_acc_cap` and `acc_cap_window`. The training
receipt is the one the Gen-8 trainers write.

`merge` always ranks by the Fisher of the retained skills and writes the lowest entries (`--fisher-on retained`). Run
`four_axis_retention_gate.py` on the merged models afterwards. See `wb304-catalyst-merge.md`.

## Limits

* The gate checks labels, not where a row really came from. A wrong `base-self-generated` label passes.
* It parses the Python twin and does not run it, so it does not prove that the twin matches the kernel.
* It sets no upper limit on replay. A corpus of 1,190 replay rows and 10 new ones passes. Read `groups` in the report.
* It does not look for private data or credentials.
