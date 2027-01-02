# Gen-8.3 35B-A3B promotion evidence (G54)

Evidence and promotion-gate receipts for **SelfForge-35B-A3B** (`scripts/gen83_compare_and_promote.py`
and `scripts/gen83_ci_gate.py`), staged outside the publishing surface (`data/receipts/gen83/`,
`data/receipts/gen82/`, `docs/model_cards/gen8.3/`) so the CI batch gate stays vacuous while
35B-A3B remains on **HOLD** (see `docs/gen83-promotion-ci.md`). Nothing here promotes or publishes
Gen-8.3.

## Summary verdict: HOLD

Neither existing Gen-8.3 35B-A3B checkpoint clears every promotion gate today:

| Artifact | General-5 | Canary-50 | OptBench-v4 (vs 50/60) | OptBench-v5h (vs 38/42) | Prefix leaks / Holdout | Gate verdict |
| --- | ---: | ---: | --- | --- | --- | --- |
| Gen-8.2 baseline (`66988b61…`) | 4/5 | 50/50 | 50/60 | 38/42 | — | Baseline |
| Gen-8.3 6-layer mid+late (`8b05dcf9…`) | 5/5 | **48/50** (floor 48) | **54/60** (+4 strict win) | **37/42** (-1 regression) | 0 hits / 0 contaminated / 87 clean | **HOLD** (`optbench_v5h` regression -1) |
| Gen-8.3 Forge (`dh-57db786d…`, `ac7eedc8…`) | not eval'd | not eval'd | not eval'd | not eval'd | 0 hits / 0 contaminated, **19 exact duplicates** | **HOLD** (`_audit` rejects duplicate corpus rows) |

Nine additional Gen-8.3 35B-A3B sweep checkpoints evaluated on the same matched 157-task harness
also hold on `optbench_v5h` (all scored 32/42 to 36/42 vs Gen-8.2's 38/42); `8b05dcf9…` is the
highest-scoring clean-corpus candidate (144/157 vs Gen-8.2's 142/157).

## What is here

| Path | What | State |
| --- | --- | --- |
| `gen82-35b-a3b/` | Pinned Gen-8.2 35B-A3B baseline bundle (`gen83-eval-receipt/1`, generation 8.2): adapter `66988b61…`, full-157 evaluator outputs | final, validated with `load_eval_run` (v4 50/60, v5h 38/42); 157/157 per-task match to HF tag `gen-8.2` |
| `gen83-35b-a3b-8b05dcf9/` | Gen-8.3 35B-A3B 6-layer mid+late candidate (`8b05dcf9…`, corpus `939c157d…`, 87 verified rows) + full-157 evaluator outputs + 9-bench holdout audit | final, validated with `load_eval_run` and `_audit` (0 prefix leaks, v4 54/60, v5h 37/42, canary 48/50, General-5 5/5) |
| `gate-run/receipt.json`, `gate-run/comparison.md` | Verbatim output of `scripts/gen83_compare_and_promote.py` on `8b05dcf9…` vs `66988b61…` | final: `HOLD` (`optbench_v5h: solve-count regression vs Gen-8.2 (-1)`) |
| `gate-run/ci_gate_35b.json` | Verbatim `scripts/gen83_ci_gate.py` `evaluate_family` output under `configs/gen83-promotion-ci.json` policy (`min_optbench_delta_passes=1`, `min_coding_canary_50=48`) | final: `hold` (`optbench_v5h: solve-count regression vs Gen-8.2 (-1)`) |

## Gen-8.2 baseline provenance

- Adapter `adapter_model.safetensors` sha256
  `66988b61393bedce077d7ab8e21dadd51f09f1d30c7e1026bc65d9cc32de2617`
  (`r6_70_15_15_d35` soup), base `Qwen/Qwen4-35B-A3B` @
  `c93e56b88723044caa5fb44d752795e41f7a0cc8`, full-attention layers
  `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]` (`q/k/v/o`), r 32 / alpha 64, seed
  `20261228`.
- Produced by the Gen-8.2 full-157 evaluator (`run_colab_surgical_fa.eval_bf16_full_157`,
  harness bundle `sf82.tar` sha256 `e5775db3…`, toolkit `1fe9e6fb`) on an
  NVIDIA RTX PRO 6000 Blackwell (586.2 s), 2026-12-28.
- Cross-checked against the published release: all 157 per-task outcomes
  (`passed`) are identical to `joshuaswarren/SelfForge-35B` at tag `gen-8.2`,
  `gen8.2/eval_receipt.json` (sha256
  `c8ffcc84e4a490f5bcfa791cffd5c64db9622d30ea74428184f292e83dc3e1c7`, pinned in
  that release's `gen8.2/SHA256SUMS`): General-5 4/5 (`summary_bound` failed),
  Canary-50 50/50, OptBench-v4 50/60, OptBench-v5h 38/42, Combined-157 142/157
  (`pass_at_1` 136).

## Candidate 1: Gen-8.3 6-layer mid+late (`8b05dcf9…`)

- Trained 2026-12-29 in `int8-experts/bf16-ple` on `Qwen/Qwen4-35B-A3B` @
  `c93e56b88723044caa5fb44d752795e41f7a0cc8`, 6 mid+late full-attention layers
  `[19, 23, 27, 31, 35, 39]` (`q/k/v/o`), r 32 / alpha 64, lr `2e-5`, 44 steps,
  seed `20261228`, corpus sha256
  `939c157dbf3c59920a170c277baf75757cd4755b8b19627421fd720e8c63a7f0` (87 verified
  rows, 0 hits on all 9 holdout benches, 0 rejections).
- Evaluated 2026-12-29 on an NVIDIA RTX PRO 6000 Blackwell (97,887 MiB, Colab
  G4) with the matched Gen-8.2 full-157 harness
  (`run_colab_surgical_fa.eval_bf16_full_157`, batch 3):
  - **General-5:** 5/5 (PASS; recovers `summary_bound` over Gen-8.2's 4/5)
  - **Coding Canary-50:** 48/50 (PASS, meets floor >= 48/50): failed `canary-12`
    (`"yth|>|\n"`) and `canary-41` (`"3.14|return 3.14||\n"`).
  - **OptBench-v4:** 54/60 vs 50/60 (**+4 strict win**, +6.67 pp, McNemar
    p = 0.125; won `opt-003`, `opt-004`, `opt-030`, `opt-032`; 0 losses).
  - **OptBench-v5h:** 37/42 vs 38/42 (**-1 regression**, -2.38 pp, McNemar
    p = 1.0; won `v5-hld-026`, `v5-hld-031`, `v5-hld-032`; lost `v5-hld-013`,
    `v5-hld-020`, `v5-hld-021`, `v5-hld-027`).
  - **Combined OptBench:** 91/102 vs 88/102 (+3); **Combined-157:** 144/157 vs
    142/157 (+2).
  - **Prefix leaks / Holdout audit:** 0 contaminated rows, 0 hits on all 9
    benches, 0 rejections (`_audit` PASS).

## Candidate 2: Gen-8.3 Forge (`dh-57db786d…`, `ac7eedc8…`)

- Trained 2027-01-01 via Darkhorse Forge (`data/receipts/gen83_35b_a3b_forge_receipt.json`,
  `checkpoint_tar_sha256` `092caca1c5310f61d9648d417f84681e9b402d4fe5744008f4f6bf30e9991bb1`,
  adapter `ac7eedc81d350155cc7ce0148cfa599de9446f25075d10a1216b81eb11770bf9`) on
  the first build of the shared corpus (`c60cd5fe…`, 729 rows).
- Screened with the Gen-8.2 harness (`data/receipts/gen83-12b-dense-evidence/holdout-audit/c60cd5fe-first-build.json`,
  9-bench 13-gram `sf82.tar`): 0 contamination hits across all 9 benches (0
  prefix leaks), **19 exact-duplicate `general/capital-*` rows** (710 clean of
  729 input). The gate's `_audit` refuses any corpus with rejections, so
  `dh-57db786d…` holds unconditionally regardless of benchmark scores. A retrain
  on the deduped shared corpus (`91768e0d…`, 729/729 clean, 0 hits) is pending.

## What is needed to promote 35B-A3B

1. Produce a clean, zero-duplicate, zero-hit Gen-8.3 35B-A3B candidate that
   strictly beats Gen-8.2 on **both** paired OptBench suites (`optbench_v4` >=
   51/60 and `optbench_v5h` >= 39/42) while keeping `coding_canary_50` >= 48/50
   and `general_5` = 5/5.
2. Run the matched full-157 evaluation on a >= 73 GiB CUDA GPU (Colab G4, A100,
   and H100 allocation attempts failed on 2027-01-02 and local GB10 capacity was
   occupied at 92% GPU / 59 GiB available RAM; no paid cloud spend was
   authorized).
3. Re-run `scripts/gen83_compare_and_promote.py` and land all three sizes at
   `data/receipts/gen83/<size>/receipt.json` + `data/receipts/gen82/<size>/receipt.json`
   together once every size passes `scripts/gen83_ci_gate.py check --base origin/main`.
