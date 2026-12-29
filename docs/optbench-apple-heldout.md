# OptBench-Apple held-out split: the Apple Silicon leg of the Gen-8 promotion gate

Two modules are called OptBench-Apple:

| | `scripts/optbench_apple.py` (#15987) | `scripts/optbench_apple_heldout.py` (#15978, this document) |
|---|---|---|
| role | public PyTorch/MPS speedup benchmark, the v5 sibling | **held-out** split, the `optbench_v5h` sibling |
| content | 93 tasks / 31 `apple_*` families, `oa-pub-*` ids | 20 MSL / GLSL / Core ML builder tasks (`apl-hld-*`) + 24 knowledge items (`apl-knw-*`) |
| graded by | CPU parity + MPS ABBA timing | static architecture rules + pure-Python twin oracle, on any host |
| training | safe to train on; published to `joshuaswarren/OptBench-Apple` | never exported, never trained on (`--bench-apple-heldout`) |
| gate | - | leg `optbench_apple_heldout` of `scripts/gen8_promotion_gate.py` |

The held-out split is pinned by `APPLE_MANIFEST_SHA256`, kept out of every
Gen-8 training corpus by `gen8_dataset_hygiene --bench-apple-heldout`, and
`scripts/gen8_promotion_gate.py` composes it with OptBench-v5h, Coding
Canary-50 and General-5 into one promotion decision.

## Why a separate split - and why it is disjoint from the public benchmark

The Gen-8 fleet ships Apple Silicon legs that nothing graded: omarchy-mlx's
Honeykrisp / Borealis Vulkan compute shaders, Metal and MLX kernels, and Core
ML programs that must land on the Neural Engine. The RSI-3 Apple harvests of
the production kernels (`PRODUCTION_TARGETS`, vulkan/metal) are already Gen-8
training data, so none of the 20 tasks reuses a production op:
`validate_apple_disjointness` refuses any task whose op or family collides with
`gemv`, `rmsnorm`, `layernorm`, `softmax`, `rope`, `silu_mul`,
`dequantize_g64`, `gelu_tanh`, `causal_attn` or `kv_append`, and every task is
original (clean-room: no KernelBench, GPUMODE or specialist-corpus content).
It also refuses any op that restates a kernel concept the **public**
OptBench-Apple benchmark publishes (`PUBLIC_FAMILY_STEMS`: router top-k,
decay-scan linear attention, SwiGLU, RMSNorm, quantized GEMV/GEMM, RoPE, KV
quantization, cross-entropy, GDN/SSD/RWKV scans, MoE permute/scatter, ...),
and when the public module is importable it checks the exact family names
too. A model trained on the public benchmark's reference solutions has
therefore not seen any held-out task. The test suite runs the hygiene gate in
reverse over `data/applesilicon_m5m6_specialist_pairs.jsonl` to prove the
shipped Apple specialist corpus does not overlap the split.

## The 20 tasks (`apl-hld-001` .. `apl-hld-020`)

| domain | backend | tasks |
|---|---|---|
| `metal_mlx` (7) | `mlx` | no-repeat n-gram logits mask (windowed `mx.arange` indexing), block-table page gather, ragged-batch packing from `cu_seqlens`, symmetric int8 per-channel quantize |
| | `metal` | SIMD-group ballot stream compaction (`simd_prefix_exclusive_sum` + one atomic reservation per group), SIMD-group row argmax (`simd_shuffle_xor` tournament), 32x32 tiled transpose through threadgroup memory |
| `vulkan_borealis_honeykrisp` (7) | `vulkan` | shared-memory inclusive scan, subgroup shuffle reverse (two XOR-shuffles), specialization-constant affine clamp, radix-sort histogram (shared 256 bins, `atomicAdd`, specialization-constant byte shift), segmented argmax, bitonic sort of 32-element blocks, causal soft-capped attention scores |
| `ane_mil_coreml` (6) | `ane_mil` | fp16 linear with bias, depthwise conv, causal conv1d short convolution (left-pad K-1, constant weights), constant-table embedding lookup, bounded `RangeDim` batch, static-tile LayerNorm prefill chunking |

## Verification is layered and host-independent

A candidate submits its kernel **and** a pure-Python `twin` of the kernel's
semantics (plain lists and `math`, no numpy/torch). `verify_apple_candidate`
requires every layer:

1. **Static architecture rules** on the kernel source, per task: required and
   forbidden constructs plus numeric limits - Metal threadgroup memory
   <= 32 KB, `local_size_x` <= 1024 (the rsi3 dispatch clamp), one 32-lane
   subgroup per row for the subgroup tasks, 256 lanes for the 256 radix bins,
   a bounds guard, no `return` before
   the first `barrier()` (uniform control flow), fp16 / `mlprogram` /
   `CPU_AND_NE` for the Core ML builders, no `precision.FLOAT32`, static
   shapes where the task demands them, no dynamic weight table.
2. **Numeric oracle**: the twin runs on seeded inputs and on the task's golden
   vectors and must match the pinned reference within `1e-5`. A golden vector
   also pins the reference itself, so a wrong reference cannot ship.
3. **Live runner** (optional, injected): on an Apple host `live_runner(task,
   source)` compiles and times the real shader. A live failure is final; a
   live pass never waives layers 1-2.

Every reference in the module passes its own rules, oracle and vectors
(`--selfcheck`), and the test suite checks 40 mutations (dropped guard, early
return before a barrier, 64 KB threadgroup tile, a non-atomic bin increment,
`FLOAT32` precision, a dropped causal pad, lut as a model input, unbounded
`RangeDim`, ...) are each caught.

## Knowledge suite (`apl-knw-001` .. `apl-knw-024`)

Eight multiple-choice items per domain, graded deterministically from the
pinned key (SIMD width 32, 1024 threads / 32 KB threadgroup memory / 31
buffers, lazy MLX and `mx.fast.metal_kernel`, Honeykrisp as Mesa's AGX Vulkan
driver, Vulkan spec minimums of 16 KB shared memory and 128 invocations,
`barrier()` in uniform control flow, fp16 / `CPU_AND_NE` / `mlprogram` /
constant weights / bounded shapes on the ANE, `ComputeUnit.ALL` as the
default). The items test architecture constraints, not fleet measurements, so
they do not restate the Apple specialist corpus.

## Wiring

| consumer | what it does with the split |
|---|---|
| `scripts/gen8_promotion_gate.py` | composes `optbench_v5h` (42), `coding_canary_50` (50), `general_5` (5) and `optbench_apple_heldout` (20 tasks + 24 items) into one `gen8-promotion-gate/1` decision: every leg present, coverage complete, floors met, paired exact McNemar never a significant loss |
| `scripts/gen8_dataset_hygiene.py --bench-apple-heldout` | every task id, spec, reference, prompt, question and explanation is firewall surface next to `--bench-v5h` and `canary-50` |
| `scripts/bench_gen7_dense_vs_moe.py` | `optbench_apple_heldout` leg in the matched head-to-head sweep beside `coding_canary` and `general_battery` (`--apple-min-pass`, `--apple-min-knowledge`) |
| `scripts/optbench_v5_confirm.py --apple-leg` | paired holdout confirmation over the 44 items with the leg floors (`--apple-min-pass`, `--apple-min-knowledge`) folded into the decision |

Floors default to 16 of 20 tasks and 0.8 of the knowledge suite
(`optbench_apple_heldout.DEFAULT_MIN_PASS` / `DEFAULT_MIN_KNOWLEDGE`).

## Usage

```bash
python3 scripts/optbench_apple_heldout.py --verify-manifest   # pin + disjointness (public + production)
python3 scripts/optbench_apple_heldout.py --list
python3 scripts/optbench_apple_heldout.py --selfcheck         # references pass everything

# against an OpenAI-compatible endpoint (rows + <out>.summary.json)
python3 scripts/optbench_apple_heldout.py --endpoint http://127.0.0.1:8220/v1 \
    --model gen8-candidate --out receipts/optbench-apple-heldout.jsonl

# offline: grade a submission {"apl-hld-001": {"source", "python_twin"}, "knowledge": {...}}
python3 scripts/optbench_apple_heldout.py --grade submission.json --out rows.jsonl

# the four-leg gate
python3 scripts/gen8_promotion_gate.py \
    --candidate optbench_v5h=receipts/cand-v5h.jsonl \
    --candidate coding_canary_50=receipts/cand-eval.json \
    --candidate general_5=receipts/cand-general.json \
    --candidate optbench_apple_heldout=receipts/optbench-apple-heldout.rows.jsonl \
    --baseline optbench_v5h=receipts/base-v5h.jsonl \
    --out-json gate.json --out-md gate.md

# keep the split out of a training corpus
python3 scripts/gen8_dataset_hygiene.py --traces harvest.jsonl \
    --bench-v5 --bench-v5h --bench-apple-heldout --out-dir hygiene/gen8
```

Exit codes: `optbench_apple_heldout` returns 0 when both floors are met, 1 otherwise,
2 on an input or endpoint error (never a traceback, never a partial receipt).
`gen8_promotion_gate` returns 0 when promoted, 1 otherwise, 2 on bad input.

## Choose a repair before opening the holdout

Run `python3 scripts/route_repairs.py census.jsonl` on **one cluster of failed public
OptBench-v5 tasks**. Start with one row per failure and an empty `repairs` object.
After each practice replay, record the boolean outcome on every row, for example:

```json
{"task_id":"v5-pub-001","solved":false,"repairs":{"harness":false,"rewrite":true}}
```

Try a harness or prompt change first, then a training-free rewrite, then training.
The first arm to solve every failure goes to verification. Three failures stop the
cluster. The router never launches training or edits weights.

Freeze that arm before using `--verify DIR`. As in the example above, put the
paired OptBench-v5h baseline in `DIR/baseline-v5h.jsonl` and the selected arm
in `DIR/harness/`, `DIR/rewrite/` or `DIR/training/`. For a rewrite, include
the accepted `patch.gguf` (under 100 KB). The selected arm needs one
`<leg>.jsonl` per leg named above. Use only `task_id` and boolean `solved`
on each row, including the baseline. Use `canary-01` through `canary-50`
for the rsi3-print-50 suite. The standard four-leg gate checks for a
significant paired OptBench-v5h win and applies all three guardrail floors.
A rejection ends the run; do not use holdout
results to select another tier. Exit 1 means rejection or exhausted tiers;
exit 2 means invalid evidence. A practice result alone never promotes a repair.

## Screen a Gen-8.2 training mix

The hygiene CLI always checks OptBench-v5h and OptBench-Apple, including the Apple knowledge questions.
`--bench-v5` adds the public registry. The shard packager and the ablation pool check both holdouts too.

```sh
python3 scripts/gen8_dataset_hygiene.py --traces harvest.jsonl retries.jsonl \
    --fp8-parity m6.jsonl blackwell.jsonl --out-dir hygiene/gen82
```

Use only `clean.jsonl` for training. The first copy wins across files. `quarantine.jsonl` records each
duplicate or leak. `report.json` lists the matches. Exit 1 means the gate found contamination.
`--no-near-dedup` skips renamed and near-duplicate removal but keeps all holdout checks.

The gate checks IDs, split tags, text and nested replies. It parses Python without executing it.
It normalizes local names and compares token sequences after removing layout and comments.
Shader comparisons use tokens. A reference matches on an exact fingerprint or a Jaccard score
of at least 0.85 over sets of five consecutive tokens. This does not establish semantic equivalence.

Omit `--fp8-parity` when there are no paired captures. Otherwise supply one JSONL file per device.
Each row needs a unique `task_id`, `device` (`m6` or `blackwell`), the lowercase `input_sha256`,
`format`, `shape`, `codes_hex` (E4M3FN bytes) and `scales_hex`. Use the `quant_bilateral_codecs`
layout: `mxfp8` has one UE8M0 scale per 32 values; `block_fp8` has one little-endian FP32
scale per 32 by 32 tile. Both files must cover the same tasks. Input hashes, formats, shapes,
codes and scales must agree exactly. Invalid pairs stop the command with exit 2 before it writes
the mix. The gate also protects the paired task IDs and any supplied prompts or reference code.

## Tests

```sh
pytest tests/test_optbench_apple_heldout.py tests/test_gen8_promotion_gate.py \
       tests/test_optbench_apple_wiring.py -q
ruff check scripts tests
```
