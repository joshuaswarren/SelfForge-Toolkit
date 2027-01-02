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
| `gen83-12b-dense/` | The complete candidate bundle for the retrained 12B-Dense checkpoint (int8, L4): `gen83-eval-receipt/1`, full-157 outputs, run receipt, holdout audit | **final: 105/157 — gate `hold`** |
| `gate-run/` | `scripts/gen83_compare_and_promote.py` output on that bundle vs `gen82-12b-dense/`: `receipt.json` + `comparison.md` | **final: batch `hold`; 12B-Dense `hold` (v4 −15, p = 6.1e-5; v5h −13, p = 0.0072)** |
| `partial-int8-l4-20270101T235726Z/` | The first run (same checkpoint, int8, L4), three legs, v5h lost to the poll window | superseded by `gen83-12b-dense/`; kept as the reproducibility record: every task's pass/fail and turn-1 outcome is identical in the complete run (5/5, 50/50, 29/60 → 32/60); only measured speedups differ |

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

## Candidate: retrained 12B-Dense on the rebuilt corpus — **gate hold, 105/157 vs 133/157**

| suite | retrained (int8, L4, batch 2) | Gen-8.2 baseline (bf16, RTX PRO 6000) | gate |
| --- | --- | --- | --- |
| General-5 | 5/5 | 5/5 | floor 5/5 ok |
| Canary-50 | 50/50 | 50/50 | floor 48/50 ok |
| OptBench-v4 | 29/60 turn 1 → **32/60** after repair | 21/60 → **47/60** | −15, McNemar p = 6.1e-5 |
| OptBench-v5h | 15/42 turn 1 → **18/42** after repair | 26/42 → **31/42** | −13, McNemar p = 0.0072 |
| **Combined-157** | **99 / 105 / 157** | **102 / 133 / 157** | **hold** |

Contaminated rows: 0 (the holdout audit that blocked the first checkpoint now
passes on `91768e0d…`). `verify_suite` re-check: `{'p1': 99, 'p2': 105, 'total': 157}`.
The gate's own table is `gate-run/comparison.md`; the per-family decision is
`models["12B-Dense"].decision = "hold"` and the batch decision is `hold`.

What the gap is made of (per task against the baseline's rows, same task ids):

- **v4: 15 regressed, 0 gained.** The candidate is better at turn 1 (29 vs 21) but
  gains only +3 from the repair turn where the baseline gains +26. Eleven are
  correctness failures after repair (7 `uniform: output mismatch`, 2 `extremes`,
  1 shape error, 1 timeout); four are "correct but below the 1.5× bar" where the
  baseline measured 2.8–6.6× on the same task — plausibly the L4, since the bar is
  measured live on the eval GPU.
- **v5h: 17 regressed, 4 gained; all 17 are code-correctness failures** (8 shape /
  unpack RuntimeErrors, 4 non-tensor outputs, 2 `no_code`, 1 NameError, 1 dtype,
  1 `max_abs_err`), none speedup-bar; p@1 is lower too (15 vs 26). The baseline's
  turn-1 numbers come from its own bf16 run.

The precision (int8 vs bf16) and the GPU (L4 vs RTX PRO 6000) differ from the
baseline's run and are recorded in the receipt; they could account for the four
speedup-bar tasks on v4, not for the 28 code-correctness regressions across the
two legs. A bf16 run on a ≥ 37 GiB tier is still the paired measurement and none was
allocatable on 2027-01-01/02 (every A100 / H100 / G4 request returned 503); it
would have to recover 28 tasks to change the decision.

Run facts: session `g54-12b-eval-20270102T043348Z`, tier `subscription_included`,
15.35 included units, $0, wall 19,584 s (v4 5,224 s, v5h 14,299 s). Harness
`sf82.tar` `e5775db3…`, toolkit `1fe9e6fb`, adapter digests verified on the VM
against the merged Forge receipt before load; `hugging_face_uploads: 0`,
`training_performed: false`. The driver's `gpu_facts()` failed to parse
`nvidia-smi` output (`gpu_query_error` in `eval_run_receipt.json`); the GPU is
attested by the orchestrator's `nvidia-smi` query and the Colab session hardware
and is recorded in `receipt.json` for that reason.

### Provenance

- Forge job `dh-b3b95143d31643fcba5f828a26c4981d` (state `succeeded`, Colab L4,
  `free_only`, `spend_usd: 0`, 1.42 included units): 82 optimizer steps over the
  649 train rows of `91768e0d…` in 1751 s, final training loss 2.189052, eval loss
  2.379668. Adapter `adapter_model.safetensors`
  `78dde5634d1e429ff4418340661c9802afac105e2a71629422b18c3dd2446c15`;
  `checkpoints.tar`
  `782de4577dc2d9e1d4da3ba48e2615d52d5e44f9fbf74d9479d8f54502a8da0b` (verified
  against the synced artifact; all 7 files match). Merged receipt:
  `data/receipts/gen83_12b_dense_forge_receipt.json`. The first checkpoint's
  receipt (trained on `c60cd5fe…`) is kept under a dated name for provenance.
- Dispatched with `configs/gen83-12b-dense-run.json` (config sha256
  `3d4d9d2d9164c20fa4fb05760141cfaa82fac08bf127205af657308b6df7c6f9`),
  job script fetching config + corpus from the PR #647 branch. It took 19 queue
  attempts: Colab's assignment backend answered the allocation `POST` with a
  generic HTTP 503 on every GPU tier from 08:32Z to about 12:28Z on 2027-01-01
  (the offer `GET` kept returning 200; balance unchanged), so each failed attempt
  cost 0 units.
- Getting there: from 13:08Z to 17:30Z on 2027-01-01 the 503 met all 53
  allocation attempts (0 units). From 18:36Z L4 sessions allocated but the
  tunnel stalled on single large uploads; the chain now uploads large files in
  48 MB parts and verifies them by sha256. The first full upload
  (`partial-int8-l4-20270101T235726Z/`, 9.65 units) lost its v5h leg when the
  orchestrator's 3.5 h poll window expired; the window is now ~8.5 h and the
  second run completed. Colab's `bitsandbytes` is installed by the chain for
  the quantized path.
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
