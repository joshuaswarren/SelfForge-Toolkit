# OptBench-v5 Benchmark Specification

**OptBench-v5** (`scripts/optbench_v5.py`) extends OptBench-v4 (60 single-op kernel tasks across 15 families) to **180 production GPU kernel optimization tasks** across **5 architectural tiers** and **30 operator families** (6 shape variants per family, with variant 5 always using unaligned/odd dimensions).

## Architectural Tiers (5 Tiers x 6 Families x 6 Variants = 180 Tasks)

| Tier | Families | Tasks | Focus |
|---|---|---:|---|
| `multi_pass_fused` | `fused_residual_rmsnorm`, `fused_rmsnorm_linear`, `fused_swiglu_proj`, `fused_layernorm_gelu_bias`, `fused_rope_qk`, `fused_chunked_cross_entropy` | 36 | Eliminating intermediate HBM round-trips across multi-op inference blocks |
| `attention_gqa_mla` | `flash_causal_online_softmax`, `gqa_causal_attn`, `mla_compressed_kv_attn`, `mla_decoupled_rope_attn`, `sliding_window_sink_attn`, `speculative_tree_attn` | 36 | Modern attention topologies (FlashAttention, GQA, DeepSeek MLA, sinks, speculative trees) |
| `gdn_linear_recurrence` | `gdn_recurrent_step`, `gdn_chunk_scan`, `linear_attn_decay_scan`, `rwkv_wkv_recurrence`, `ssd_state_space_scan`, `short_depthwise_conv1d_silu` | 36 | Hybrid linear-attention & state-space blocks (Qwen4 Gated DeltaNet, GLA, RWKV, Mamba-2 SSD) |
| `moe_routed_combine` | `moe_router_topk_renorm`, `moe_token_permute_gather`, `moe_routed_grouped_gemm`, `moe_det_scatter_combine`, `moe_fused_swiglu_expert`, `moe_shared_plus_routed_combine` | 36 | Sparse MoE routing, deterministic batch-invariant scatter/combine, and grouped expert GEMMs |
| `quant_kv_nvfp4_mxfp4` | `kv_cache_int8_quant_append`, `kv_cache_fp8_dequant_attn`, `nvfp4_block16_dequant_gemv`, `nvfp4_block16_dequant_gemm`, `mxfp4_block32_dequant_gemm`, `int4_g128_pack_dequant_gemv` | 36 | Low-bit KV cache quantization and NVFP4/MXFP4/INT4 fused dequantization + matmul |

## Contamination-Proof Split Architecture

OptBench-v5 enforces a structural firewall between two splits:

1. **`public_benchmark` (`v5-pub-001` through `v5-pub-180`):** Frozen in `scripts/optbench_v5.py` and pinned by `PUBLIC_MANIFEST_SHA256`. Safe to publish on Hugging Face and share publicly.
2. **`private_confirm_manifest` (`v5-cfm-*`):** Never stored in this repository or on Hugging Face. Loaded exclusively at release-gate time via `load_private_confirm_manifest(path, expected_sha256=...)`, which hard-enforces:
   - Strict `v5-cfm-` ID prefix and `split == "private_confirm"` tag.
   - Zero `task_id` overlap with `public_benchmark`.
   - Zero `(family, shapes)` duplicate overlap with `public_benchmark`.
   - Coverage across all 5 architectural tiers.
   - `export_public_jsonl()` raises `PermissionError` if handed any non-public task, preventing accidental leaks.

## Primary Metrics (Including Total Tokens Needed to Solve)

Every OptBench-v5 evaluation summary (`summarize_v5_run`) reports:
- Per-tier and overall pass rate (parity across `uniform`, `sparse`, and `unaligned` distributions + real-GPU speedup `>= 1.5x`).
- **`total_tokens_to_solve`** (`scripts/token_accounting.py`): `prompt_tokens`, `completion_tokens`, `reasoning_tokens`, `total_tokens`, `tokens_per_solved_task`, `median_tokens_solved`, `total_wall_s`, `total_gen_s`, and `effective_solve_tps`.

## Verification worker

`verify_v5_pair` runs compilation, parity and ABBA timing in a fresh Python subprocess for
each candidate, including OptBench-v5h tasks. A device-side assertion, crash or timeout fails
that candidate without reusing its CUDA context on the next task. ABBA medians measure the
kernels inside the worker; the process startup is not included in those medians.

The default deadline is 180 seconds per candidate, including startup and teardown. Set
`--verify-timeout SECONDS` on `optbench_v5_eval.py` or `optbench_v5_confirm.py` to adjust it.
Process isolation is for CUDA-context and crash containment, not a sandbox for untrusted code.

## Quick Commands

```bash
python3 scripts/optbench_v5.py --verify-manifest
python3 scripts/optbench_v5.py --smoke-parity
python3 scripts/optbench_v5.py --export-public /tmp/optbench_v5_public.jsonl
```
