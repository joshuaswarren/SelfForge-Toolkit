# Gen-8 candidate Pareto report + module-wise soup diagnostics (#15594)

Two read-only levers for Gen-8 post-training decisions, both pure-Python
receipt tools that sit downstream of the existing soup grid and eval
harnesses.

## `scripts/gen_candidate_pareto.py` — cross-generation Pareto report

Gen-8 flagship selection compares candidates that cost different amounts of
tokens and wall-clock to solve the same suite: the Gen-6 incumbent, Gen-7
Dense, Gen-7 MoE, and any `adapter_soup_lab`/`soup_grid_eval` survivors.
`token_accounting.py` (#15595) already records `total_tokens_to_solve` and
`wall_s` per task inside every eval receipt; this script rolls those receipts
up into one Pareto-frontier report.

```bash
python3 scripts/gen_candidate_pareto.py \
    --candidate 'gen6=gen6=receipts/gen6-eval.json' \
    --candidate 'gen7dense=gen7_dense=receipts/gen7-head-to-head/report.json' \
    --candidate 'gen7moe=gen7_moe=receipts/gen7-head-to-head/report.json' \
    --candidate 'soupgrid-{name}=soup=receipts/soup-grid/grid_eval.json' \
    --baseline gen6 \
    --out-json receipts/gen8-pareto.json \
    --out-md receipts/gen8-pareto.md \
    --out-svg receipts/gen8-pareto.svg
```

Receipt shapes accepted per `--candidate name=family=path`:

- `bench_gen7_dense_vs_moe.py` head-to-head `report.json` — its
  `metrics.<key>.<side>` cells yield one candidate per side; put `{side}` in
  the name to control labeling.
- Flat metrics JSON (`collect_metrics` output) — `total_tokens_to_solve` is
  the merged summary dict.
- `optbench_v5_eval.py` `*.summary.json` — top-level
  `total_tokens_to_solve` aggregate.
- `soup_grid_eval.py` `grid_eval.json` — each `candidates[]` row becomes a
  candidate; put `{name}` in the spec name to expand it.

Axes: **tokens per solved task** (x) vs **wall-clock seconds per solved
task** (y); solve rate gates dominance — a candidate must solve at least as
large a share of the suite before its costs count. Candidates with no
measured token summary or zero solves are listed under "Excluded" and never
reach the frontier. The report carries per-candidate deltas vs the baseline
(default: the `gen6` family, else the first measured candidate) and a
per-family best pick.

## `scripts/soup_module_diagnostics.py` — module-wise MoE soup diagnostics

`adapter_soup_lab.py` reports only *global* merge statistics. Before picking
per-layer-type RL alphas or a TIES density, it helps to see **which modules
the RL delta actually moves and whether SFT and RL agree there**. This script
compares an SFT adapter against one or more RL adapters element-wise and
aggregates per module type (`full_attn_q/k/v/o`, `linear_attn`, `moe_router`,
`moe_routed_expert`, `moe_shared_expert`, `mlp`, `embed_head`, `other`) with
optional per-layer-index rows:

- `delta_share` — fraction of total ||RL−SFT||²_F the module carries.
- `cosine` — SFT-vs-RL tensor cosine (~1 amplifies, ~0/−1 fights).
- `sign_agree_rate` — sign agreement over elements nonzero on both sides.
- `trim_mass_retention` — fraction of the RL delta's L1 mass surviving a
  top-`density` TIES magnitude trim; low values mark diffuse noise TIES will
  discard.
- `zero_frac_sft` / `zero_frac_rl` — per-side sparsity.

```bash
python3 scripts/soup_module_diagnostics.py \
    --sft /path/to/gen7_sft/adapter \
    --rl /path/to/rl-a --extra-rl /path/to/rl-b \
    --density 0.35 --per-layer \
    --out-json receipts/soup-diag.json --out-md receipts/soup-diag.md
```

Inputs are PEFT adapter dirs (`adapter_model.safetensors`) or bare
`.safetensors` files; non-float tensors are skipped and schema mismatches are
counted, not fatal.

## `scripts/soup_lever_harness.py` — diagnostics-driven scoped lever grid

Turns the diagnostics into candidates. Builds module-scoped merges — SLERP,
TIES, DARE-TIES, SWUDI/ASWUDI, Breadcrumbs, Layer-Typed, or linear — restricted
to the diagnosed hot module types (`--top-share` picks the smallest type set
covering a cumulative `delta_share`, or pass `--focus-types` explicitly) and/or
an explicit `--scope-layers` set. Out-of-scope tensors keep the SFT anchor
verbatim. LoRA adapters are merged in exact effective `Delta W` space and
re-factorized via SVD, identical to `adapter_soup_lab --build-grid-only`;
output is a `sweep_manifest.json` + `lever_receipt.json` that
`soup_grid_eval.py` and `gen_candidate_pareto.py` consume unchanged.

```bash
python3 scripts/soup_lever_harness.py \
    --sft /path/to/gen7_sft/adapter --rl /path/to/rl-a \
    --diagnostics receipts/soup-diag.json --top-share 0.6 \
    --methods ties,dare_ties,slerp,swudi,linear \
    --scope-layers 3,7,11 \
    --param ties.density=0.4 \
    --out-dir runs/lever-grid
```
