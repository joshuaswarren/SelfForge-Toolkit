# Gen-8.3 30B-Dense promotion evidence (G54)

Evidence and promotion-gate receipts for **SelfForge-30B-Dense** (`scripts/gen83_compare_and_promote.py`
and `scripts/gen83_ci_gate.py`), staged outside the publishing surface (`data/receipts/gen83/`,
`data/receipts/gen82/`, `docs/model_cards/gen8.3/`) so the CI batch gate stays vacuous while
30B-Dense remains on **HOLD** (see `docs/gen83-promotion-ci.md`). Nothing here promotes or publishes
Gen-8.3.

## Summary verdict: HOLD

Neither existing Gen-8.3 30B-Dense checkpoint clears every promotion gate today:

| Artifact | General-5 | Canary-50 | OptBench-v4 (vs 51/60) | OptBench-v5h (vs 41/42) | Prefix leaks / Holdout | Gate verdict |
| --- | ---: | ---: | --- | --- | --- | --- |
| Gen-8.2 baseline (`3cb5b42e…`) | 5/5 | 47/50 | 51/60 | 41/42 | — | Baseline |
| Gen-8.3 late-only Q/O (`c95ec56b…`, BF16) | 5/5 | **47/50** (floor 48) | **51/60** (+0 tie) | **42/42** (+1 win) | 0 hits / 0 contaminated / 87 clean | **HOLD** (canary 47/50 < 48/50; CI strict v4 tie) |
| Gen-8.3 Forge L4 (`dh-7e03c742…`, `6eaea6b0…`) | not eval'd | not eval'd | not eval'd | not eval'd | 0 hits / 0 contaminated, **18 exact duplicates** | **HOLD** (`_audit` rejects duplicate corpus rows) |

## What is here

| Path | What | State |
| --- | --- | --- |
| `gen82-30b-dense/` | Pinned Gen-8.2 30B-Dense baseline bundle (`gen83-eval-receipt/1`, generation 8.2): adapter `3cb5b42e…`, full-157 BF16 evaluator outputs | final, validated with `load_eval_run` (v4 51/60, v5h 41/42); 157/157 per-task match to HF tag `gen-8.2` |
| `gen83-30b-dense-c95ec56b/` | Gen-8.3 30B-Dense late-only Q/O BF16 candidate (`c95ec56b…`, corpus `939c157d…`, 87 verified rows) + full-157 BF16 evaluator outputs + 9-bench holdout audit | final, validated with `load_eval_run` and `_audit` (0 prefix leaks, v5h 42/42, v4 51/60, canary 47/50, General-5 5/5) |
| `holdout-audit/b54b32c1-first-build.json` | 9-bench 13-gram holdout audit of `data/gen83_30b_dense_corpus.jsonl` (`b54b32c1…`, trained on by Forge job `dh-7e03c742…`) | final: 0 contamination hits across all 9 benches, 18 exact-duplicate `general/capital-*` rows → `_audit` **holds** |
| `gate-run/receipt.json`, `gate-run/comparison.md` | Verbatim output of `scripts/gen83_compare_and_promote.py` on `c95ec56b…` vs `3cb5b42e…` | final: `HOLD` (`coding_canary_50: 47/50 below 48/50`) |
| `gate-run/ci_gate_30b.json` | Verbatim `scripts/gen83_ci_gate.py` `evaluate_family` output under `configs/gen83-promotion-ci.json` policy (`min_optbench_delta_passes=1`, `min_coding_canary_50=48`) | final: `hold` (`coding_canary_50: 47/50 below 48/50`, `optbench_v4: +0 vs Gen-8.2 is not a strict win`) |

## Gen-8.2 baseline provenance

- Adapter `adapter_model.safetensors` sha256
  `3cb5b42e9280c21b5078b28ec5550cb8803c7a2ec68f9c0a90cbc59a087eea34`, base
  `joshuaswarren/Muse-Glimmer-1.5-30B-Heretic` @
  `fdafc22b83f1f66c0e238e76bdf3e1133d45b666`, r 32 / alpha 64, bf16, seed
  `20261228`.
- Produced by the Gen-8.2 full-157 evaluator (`run_colab_surgical_fa.eval_bf16_full_157`,
  harness bundle `sf82.tar` sha256 `e5775db3…`, toolkit `1fe9e6fb`) on an
  NVIDIA RTX PRO 6000 Blackwell in bf16, 2026-12-28.
- Cross-checked against the published release: all 157 per-task outcomes
  (`passed` and `pass_at_1`) are identical to `joshuaswarren/SelfForge-30B-Dense`
  at tag `gen-8.2`, `gen8.2/eval_receipt.json` (sha256
  `5feaa99f4a3c5b51bea5fdc0f03026a27836165f9b17fa43f6dab4a386500501`, pinned in
  that release's `gen8.2/SHA256SUMS`): General-5 5/5, Canary-50 47/50,
  OptBench-v4 51/60, OptBench-v5h 41/42, Combined-157 144/157 (`pass_at_1` 139).

## Candidate 1: Gen-8.3 late-only Q/O BF16 (`c95ec56b…`)

- Trained 2026-12-31 in bf16 on `joshuaswarren/Muse-Glimmer-1.5-30B-Heretic` @
  `fdafc22b83f1f66c0e238e76bdf3e1133d45b666`, late full-attention layers
  `[39, 43, 47, 51]` (`q_proj`, `o_proj`), r 32 / alpha 64, lr `5e-5`, 44 steps,
  seed `20261228`, corpus sha256 `939c157dbf3c59920a170c277baf75757cd4755b8b19627421fd720e8c63a7f0`
  (87 verified rows, 0 hits on all 9 holdout benches, 0 rejections).
- Evaluated 2026-12-31 in bf16 on an NVIDIA RTX PRO 6000 Blackwell with the
  matched Gen-8.2 full-157 harness (`run_colab_surgical_fa.eval_bf16_full_157`,
  batch 3, Harmony assistant prompt):
  - **General-5:** 5/5 (PASS)
  - **OptBench-v5h:** 42/42 vs 41/42 (**+1 strict win**, solved `v5-hld-022`, 0 losses)
  - **OptBench-v4:** 51/60 vs 51/60 (**+0 tie**: won `opt-003`, `opt-028`; lost `opt-022`, `opt-023`)
  - **Combined OptBench:** 93/102 vs 92/102 (+1)
  - **Coding Canary-50:** 47/50 (**HOLD**, floor >= 48/50): failed `canary-16`
    (`"hello".replace("l", "L")` → `"hello"`), `canary-23` (`min("zebra")` → `"z"`),
    and `canary-37` (`6 ^ 3` → `"6"`) — the exact same 3 base-model direct-reply
    failures as Gen-8.2.
  - **Prefix leaks / Holdout audit:** 0 contaminated rows, 0 hits on all 9 benches,
    0 rejections (`_audit` PASS).

## Candidate 2: Gen-8.3 Forge L4 (`dh-7e03c742…`, `6eaea6b0…`)

- Trained 2027-01-01 on `data/gen83_30b_dense_corpus.jsonl` (`b54b32c1…`, 769 rows;
  receipt `data/receipts/gen83_30b_dense_forge_receipt.json`).
- Screened with the Gen-8.2 harness (`sf82.tar`, `gate.benches()` +
  `gen8_dataset_hygiene.run_hygiene(..., near_dedup_workers=4)`): 0 contamination
  hits across all 9 benches (0 prefix leaks), **18 exact-duplicate
  `general/capital-*` rows** (751 clean of 769 input). The gate's `_audit` refuses
  any corpus with rejections, so `dh-7e03c742…` holds unconditionally regardless
  of benchmark scores.

## What is needed to promote 30B-Dense

1. Produce a clean, zero-duplicate, zero-hit Gen-8.3 30B-Dense candidate that
   raises `coding_canary_50` from 47/50 to >= 48/50 (addressing the pretrained
   direct-reply Python tracing misses without training on any canary item) and
   raises `optbench_v4` from 51/60 to >= 52/60 while keeping `optbench_v5h` at
   42/42 and `general_5` at 5/5.
2. Run the matched full-157 BF16 evaluation on a >= 73 GiB CUDA GPU (Colab
   A100/G4/H100 tiers were returning HTTP 503 during this run and local GB10
   capacity was occupied; no paid cloud spend was authorized).
3. Re-run `scripts/gen83_compare_and_promote.py` and land all three sizes at
   `data/receipts/gen83/<size>/receipt.json` + `data/receipts/gen82/<size>/receipt.json`
   together once every size passes `scripts/gen83_ci_gate.py check --base origin/main`.
