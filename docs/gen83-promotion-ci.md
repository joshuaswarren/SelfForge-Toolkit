# Gen-8.3 promotion gate in CI (G54)

`scripts/gen83_ci_gate.py` is the CI enforcement of the Gen-8.3 release gate
(`scripts/gen83_compare_and_promote.py`). The workflow
`.github/workflows/gen83-promotion-gate.yml` runs it on every pull request
and push to main, without a path filter, because it is a required check.

## What blocks a PR

A pull request that touches the Gen-8.3 publishing surface — the candidate
receipts under `data/receipts/gen83/`, the pinned Gen-8.2 baselines under
`data/receipts/gen82/`, or the card at `docs/model_cards/gen8.3/` — is failed
unless **all three sizes** (`12B-Dense`, `30B-Dense`, `35B-A3B`) pass, each:

| Gate | Passes when | Blocked when |
|---|---|---|
| OptBench | strictly beats Gen-8.2 on both paired suites (`optbench_v4`, `optbench_v5h`) | a tie or any solve-count regression |
| Coding canary | >= 48/50 (General-5 must be 5/5 too) | below the floor |
| Prefix leaks | the training-corpus contamination audit reports zero contaminated rows and zero hits on every indexed benchmark | any non-zero count |

The OptBench rule is deliberately stricter than the release gate's
non-regression policy (`min_optbench_delta_passes` 0 there, 1 here): a
candidate that merely ties Gen-8.2 has not earned a promotion.

PRs that touch no Gen-8.3 publishing surface pass vacuously while the eval
receipts are still pending — the same diff-scoped contract the RSI-2
promotion gate uses — so wiring the gate never blocks unrelated work.
Receipts that already exist are re-verified on every run even when the change
does not touch them, so stale broken evidence cannot hide behind an unrelated
diff.

## Receipt layout

Paths are pinned in `configs/gen83-promotion-ci.json`:

```
data/receipts/gen83/<12b-dense|30b-dense|35b-a3b>/receipt.json   # gen83-eval-receipt/1, generation "8.3"
data/receipts/gen82/<...>/receipt.json                           # generation "8.2" baseline, OptBench legs only
```

Each receipt points at its full-157 evaluator bundle (`eval_summary`, the
four `<suite>.jsonl` files) and, for a candidate, the training corpus digest
and holdout audit. The gate validates evidence, not signatures; supply
receipts from the trusted producer only.

## The bar cannot be lowered by the change it judges

The policy numbers are combined as the stricter of the built-in defaults, the
base commit's config and this change's config
(`effective_policy`). A pull request cannot weaken the floor it is judged
by; raising a floor binds on the raising PR itself.

## What CI runs

```
python3 scripts/gen83_ci_gate.py negative-control     # one planted-broken bundle per rule; each must hold
python3 scripts/gen83_promotion_pipeline.py negative-control
python3 scripts/gen83_promotion_pipeline.py manifest build --out "$RUNNER_TEMP/gen83-promotion-manifest.json"
python3 scripts/gen83_promotion_pipeline.py manifest verify
python3 scripts/gen83_promotion_pipeline.py train --size 12B-Dense --dry-run
python3 scripts/gen83_ci_gate.py check --base origin/main
python3 scripts/gen83_ci_gate.py check --require-all --bundle-out "$RUNNER_TEMP/gen83-publish"
```

## Promotion pipeline Forge training and artifact manifest

`scripts/gen83_promotion_pipeline.py` wires the Forge GPU training jobs for all
three Gen-8.3 sizes (`12B-Dense`, `30B-Dense`, `35B-A3B`) into the promotion
pipeline and enforces the committed promotion artifact manifest at
`data/gen83-promotion-manifest.json`:

```
python3 scripts/gen83_promotion_pipeline.py train --size 12B-Dense [--dry-run]
python3 scripts/gen83_promotion_pipeline.py manifest build
python3 scripts/gen83_promotion_pipeline.py manifest verify
python3 scripts/gen83_promotion_pipeline.py promote --base origin/main
```

- `train --size 12B-Dense` schedules the `12B-Dense` Forge GPU training job
  (`scripts/gen83_12b_dense_forge_train.py` under `configs/gen83-12b-dense-run.json`,
  `free_only` / `budget_usd: "0"` / `allow_paid: false`) via
  `tools/gen83_forge_dispatch.py`.
- `manifest build` emits the same deterministic manifest in CI and uploads it
  as the `gen83-promotion-artifact-manifest` workflow artifact.
- The manifest is checkpoint **provenance**, not a publishability
  certificate: a listed checkpoint still cannot promote or publish until its
  size's eval receipts clear `gen83_ci_gate.py` (the corpus audit refuses any
  trained-on corpus with rejections).
- `manifest verify` (and `gen83_ci_gate.py check` whenever the manifest is
  present or deleted in a PR) fails CI if the `12B-Dense` checkpoint — or any
  pinned Gen-8.3 family checkpoint — is missing from
  `data/gen83-promotion-manifest.json` or disagrees with its pinned canonical
  Forge receipt and run config. The manifest also pins the current run-config
  SHA-256 and the training-time run-config SHA-256 recorded by the Forge
  receipt; hyperparameters common to both records must match, and base-model
  repo/revision provenance is mandatory in all three records.

`negative-control` plants a broken bundle for every gate rule — an OptBench
tie on either suite, a regression, a 47/50 canary (with and without a
publishing change), a 4/5 General, a one-hit prefix leak, a missing baseline,
a missing candidate receipt, and `--require-all` holds on pending/partial
trees — and requires every one to hold before the honest batch is believed.
Run it after every edit to the gate.

Exit status: `0` no blocked promotion (including a vacuous pass); `1`
blocked; `2` the gate could not run. One JSON row per family lands on stdout,
a decision table lands in `$GITHUB_STEP_SUMMARY`, and `decision` / `promoted`
land in `$GITHUB_OUTPUT` (`promoted=true` only when all three sizes pass).

## Publish job gating

`.github/workflows/gen83-promotion-gate.yml` declares a `publish` job with
`needs: promotion-gate` that runs only on `workflow_dispatch` or
`workflow_call` in the home repository when `promotion-gate` succeeds and
emits `promoted=true`. On those triggers `promotion-gate` runs with
`--require-all`, so any missing size or failed OptBench, canary, or
prefix-leak check fails `promotion-gate`, sets `promoted=false`, and blocks
`publish`. Inside `publish`, the workflow re-runs `negative-control` and
`check --require-all --bundle-out` plus `scripts/release_tag.py cards` before
uploading the verified `gen83-publish-bundle` artifact.

## Landing the receipts

When a size's evaluation completes, commit its candidate bundle and the
pinned Gen-8.2 baseline bundle at the paths above. The PR that carries them
is a publishing change: it merges only when all three sizes pass, which is
exactly the point — Gen-8.3 cannot be published until every size has strictly
beaten Gen-8.2 on OptBench, scored >= 48/50 on the canary, and leaked zero
prefixes.
