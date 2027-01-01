# Gen-8.3 12B-Dense promotion evidence (G54)

Evidence for the Gen-8.3 release gate (`scripts/gen83_compare_and_promote.py`),
staged outside the publishing surface (`data/receipts/gen83/`, `gen82/`, the
model card) so the CI batch gate stays vacuous until every size is ready to land
at its pinned path (docs/gen83-promotion-ci.md). Nothing here publishes anything.

## What is here

| Path | What | State |
| --- | --- | --- |
| `gen82-12b-dense/` | The pinned Gen-8.2 12B-Dense baseline bundle (`gen83-eval-receipt/1`, generation 8.2): adapter `2d836286…`, full-157 evaluator outputs | final, validated with the gate's loader (v4 47/60, v5h 31/42) |
| `holdout-audit/c60cd5fe-first-build.json` | Holdout audit of the corpus the first Gen-8.3 checkpoints trained on | final: 0 contamination hits, 19 exact duplicates → the gate's `_audit` **holds** |
| `holdout-audit/91768e0d-rebuild.json` | Holdout audit of the rebuilt corpus (PR #647) | final: 729 in = 729 clean, 0 hits → `_audit` **passes** |
| `gen83-12b-dense/` | The candidate bundle for the retrained 12B-Dense checkpoint | pending: the retrain and its full-157 eval (see below) |

## Gen-8.2 baseline provenance

- Adapter `adapter_model.safetensors` sha256
  `2d836286be8bd4d7ba3adbb8cdad066e7fb94daa78ba987aee9651b49bc5a26f`, base
  `google/gemma-4-12B-it` @ `43c9d014b231474fa7212dbb48a762566c2b255d`, r 16 /
  alpha 32, bf16, seed 20261228 (`gen82-12b-dense/eval/summary.json` carries the
  suite numbers; `complete.json` is the harness's own `verify_suite` re-check).
- Produced by the Gen-8.2 full-157 evaluator (`run_colab_surgical_fa.eval_bf16_full_157`,
  harness bundle `sf82.tar` sha256 `e5775db3…`, toolkit `1fe9e6fb`) on an
  NVIDIA RTX PRO 6000 Blackwell (97,887 MiB, driver 580.159.03), 2026-12-28.
- Cross-checked against the published release: every one of the 157 per-task
  outcomes is identical to `joshuaswarren/SelfForge-12B-Dense` at tag `gen-8.2`,
  `gen8.2/eval_receipt.json` (sha256
  `3867b8c1771196b064d7c936daf88879db51de48e6e8b0a8aafa26df0ef32d85`, the value
  in that release's `SHA256SUMS`), which pins the same adapter digest and base
  revision. General-5 5/5, Canary-50 50/50, OptBench-v4 47/60, OptBench-v5h 31/42,
  Combined-157 133/157 (102/157 at first attempt).

## Holdout audits

Both audits were produced with the Gen-8.2 harness's own admission screen
(`gate.benches()` then `gen8_dataset_hygiene.run_hygiene(..., near_dedup_workers=4)`
from `sf82.tar`, toolkit `1fe9e6fb`): a 13-gram index over the four gate suites
(`general_5`, `coding_canary_50`, `optbench_v4`, `optbench-v5h`) plus
`v5-public+confirm`, `apple-public`, `v5h-prompts`, `optbench-apple-heldout` and
`python-bpb`, with exact, AST and near-duplicate detection. Each file records the
producer facts and the gate's verdict is reproducible with
`gen83_compare_and_promote._audit` on a stub receipt pointing at it.

- `c60cd5fe…` (the first build; trained on by 12B-Dense `dh-3de9aac8…` and by
  35B-A3B, which shares the corpus): 0 contamination hits on all nine benches,
  but 19 exact-duplicate `general/capital-*` rows (25 train / 4 val rows sit in a
  duplicate group). The gate holds:
  `holdout audit must pass every training row with no rejections`.
- `91768e0d…` (PR #647): 0 exact / AST / near duplicates, 0 hits, 729 in = 729
  clean. The gate's `_audit` passes.

The 30B-Dense corpus (`b54b32c1…`, 769 rows) was screened the same way on
2027-01-01: 18 exact duplicates, 0 contamination hits — same class of defect,
not yet fixed.

## Candidate: retrained 12B-Dense on the rebuilt corpus

- Dispatched through the Forge queue with `configs/gen83-12b-dense-run.json`
  (`free_only`, `budget_usd: 0`, Colab L4, `--budget-units 40`), job script
  fetching config + corpus from the PR #647 branch. The merged receipt lands at
  `data/receipts/gen83_12b_dense_forge_receipt.json`; the first checkpoint's
  receipt (trained on `c60cd5fe…`) is kept under a dated name for provenance.
- Evaluation: the unchanged Gen-8.2 harness (`sf82.tar`, same prompts, graders,
  greedy decoding, two-turn repair and subprocess-isolated CUDA verification),
  base bf16/sdpa on a single device, adapter attached from disk, batch 6 — the
  12B arm's own settings — so the comparison with the baseline is paired.
- Gate: `scripts/gen83_compare_and_promote.py --candidate 12B-Dense=<candidate>
  --baseline 12B-Dense=gen82-12b-dense/receipt.json`; the per-family decision is
  `models["12B-Dense"].decision`. The batch decision stays `hold` until the other
  two sizes have candidate bundles.

## Publishing policy (unchanged)

`docs/gen83-promotion-ci.md`: the PR that lands receipts at the pinned paths is a
publishing change and merges only when all three sizes pass. A 12B-Dense card on
the Hub follows `scripts/release_tag.py` from a validated receipt after that.
