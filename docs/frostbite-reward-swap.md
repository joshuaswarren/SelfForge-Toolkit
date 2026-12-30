# Frostbite reward-swap OOD eval (workbook #291)

Lake & Tenenbaum's Frostbite example asks whether an agent learned the causal structure of the game or memorized a
surface policy that only pays under the training reward. The GPU-optimisation analogue is a flag recipe (a
quantisation / fusion / tile choice) that scores under one objective and collapses when the objective changes.
`scripts/frostbite_reward_swap.py` freezes a Coreglass hardware profile and swaps the optimisation objective at
test time, so a memorised flag recipe and an answer derived from the roofline separate cleanly.

## What it does

- **Freezes a Coreglass hardware profile.** `freeze_profile()` validates the `coreglass/profiles/*.json` fields
  (`name`, `vendor`, `tensor_gemm_dtype`, `F`, `BW`), copies them into an immutable `FrozenProfile` and pins the
  numbers with a SHA-256 `digest` over their canonical JSON. The bundled copies in `COREGLASS_PROFILES`
  (`m5-max`, `m1-ultra`, `b60`, `gb10`, `rx9070`) are the coreglass calibration values; `--profile PATH` also
  accepts a profile JSON file. Editing the source mapping after freezing cannot change the frozen profile.
- **Models six recipes from the frozen roofline.** `RECIPES` spans fp16 / fp8 / int8 / int4 weight and KV bit
  widths, fusion efficiency, scratch MB, power multiplier and ULP cost. Each recipe's latency is
  `max(FLOPs / F, bytes / BW) / efficiency`; VRAM is weight + KV traffic plus scratch; power and temperature come
  from the workload envelope. Every row carries `prov: "modeled"`.
- **Swaps four objectives at test time.**

  | Objective | Reward (0..1) |
  |---|---|
  | `min_latency` | best modeled latency / recipe latency |
  | `min_vram` | best modeled VRAM / recipe VRAM |
  | `max_tok_s_capped` | recipe tok/s / best feasible tok/s, **0 outside the power and thermal cap** |
  | `zero_ulp_parity` | 1.0 exactly when the recipe's `ulp_error == 0`, else 0 |

- **Scores a policy against the swap.** `evaluate_policy(policy, profile, workload, train_objective)` runs the
  policy on every objective; the training objective is the in-distribution (ID) task and the other three are the
  reward swap (OOD). `reward_swap_report()` puts the `objective_aware_policy` (derives the recipe from the frozen
  profile for the stated objective) next to `memorized_policy()` (always repeats the recipe learned for the training
  objective) and reports `separation.ood_separation` plus `memorized_recipe_collapsed`.

With the default `decode-8b-ctx` workload and the `m5-max` profile the objective-aware policy scores `id=1.000`,
`ood=1.000` (three distinct recipes across the four objectives) while the memorised policy scores `id=1.000` but
`ood=0.543` with its recipe collapsed to `w4a16-fused` — a `+0.457` separation. The same separation holds for
every bundled profile.

## Usage

```sh
python3 scripts/frostbite_reward_swap.py --profile m5-max          # text report
python3 scripts/frostbite_reward_swap.py --profile m5-max --json   # selfforge-frostbite-reward-swap/1 receipt
python3 scripts/frostbite_reward_swap.py --profile b60 --policy memorized
python3 scripts/frostbite_reward_swap.py --list                    # profiles, objectives, recipes, workloads
```

Receipt keys (`selfforge-frostbite-reward-swap/1`): `frozen_profile` (includes `digest`), `workload`,
`train_objective`, `objectives`, `recipe_table`, `policies.objective_aware`, `policies.memorized` (each with
`tasks`, `per_objective`, `summary: {id_score, ood_score, generalization_gap, ood_optimal_rate, distinct_recipes,
recipe_collapsed}`) and `separation: {aware_ood_score, memorized_ood_score, ood_separation,
memorized_recipe_collapsed, separated}`.

## Tests

`tests/test_frostbite_reward_swap.py` is deterministic and CPU-only (pure stdlib, no weights, no downloads,
synthetic workload and recipes): frozen-profile digest/immutability and rejection cases, the bundled coreglass
calibrations, the roofline latency formula, objective optima and cap handling (power cap and thermal cap each move
the winner), normalized rewards, binary 0-ULP reward, objective-aware vs memorised separation across all bundled
profiles, policy contract fail-closed cases, and the CLI (`--json`, `--list`, text, single-policy, bad profile).

```sh
python3 -m pytest tests/test_frostbite_reward_swap.py -q
```

## Limits

The workload envelope and recipe table are eval fixtures, not measurements of a real model or kernel; the only
measured inputs are the Coreglass profile's `F` and `BW`. A policy must return a recipe name from `RECIPES` (or a
`Recipe`); anything else fails closed with `ValueError`. This is a diagnostic of objective-following, not a
benchmark of any particular GPU kernel.
