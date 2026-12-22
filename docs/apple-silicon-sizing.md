# Apple Silicon RAM-tier sizing: SelfForge-30B-Dense, SelfForge-35B, DFlash-2

Which Apple Silicon memory tier runs which SelfForge serving shape, and how
much context each tier buys. Sizes are the published artifacts on
`joshuaswarren/SelfForge-30B-Dense` and `joshuaswarren/SelfForge-35B`
(Hugging Face tree sizes, December 2026); KV figures are computed from the
`config.json` architectures below. Treat every number as a planning bound,
not a benchmark — measure on the target machine before committing.

## Models and artifacts

### SelfForge-30B-Dense (MuseGlimmer text stack)

52 layers, hidden 6656, 32 attention heads / **2 KV heads**, head_dim 128,
`max_position_embeddings` 1,048,576. Hybrid attention: **13 full-attention
layers + 39 sliding-attention layers** (window 2048).

| Artifact | Size |
|---|---|
| `gguf/SelfForge-30B-Dense-Gen7-Q4_K_M.gguf` | 16.94 GB |
| `gguf/SelfForge-30B-Dense-Gen7-IQ3_XXS.gguf` | 11.14 GB |
| `mlx-4bit/` (safetensors) | ~15.7 GB |
| `eval/gguf-sizes.txt` F16 reference (`soup-f16.gguf`) | 55.73 GB |

### SelfForge-35B Gen-6 (256-expert MoE, 8 active + shared)

40 layers, hidden 2048, 16 heads / **2 KV heads**, head_dim 256.
Hybrid: **30 linear-attention + 10 indexed-attention** layers — the
linear layers hold a fixed-size recurrent state, so only the 10 indexed
layers grow KV with context.

| Artifact | Size |
|---|---|
| `SelfForge-35B-Gen6-MLX-4bit/` (safetensors) | 31.26 GB |
| `SelfForge-35B-Gen6-Q4_K_M.gguf` | 35.52 GB |
| `SelfForge-35B-Gen6-Q8_0.gguf` | 59.08 GB |
| `SelfForge-35B-gen3.2-IQ1_S.gguf` | 21.70 GB |
| `SelfForge-35B-gen3.2-IQ1_M.gguf` | 22.45 GB |
| `SelfForge-35B-gen3.2-IQ2_XS.gguf` | 23.14 GB |
| `SelfForge-35B-gen3.2-Q4_K_M.gguf` | 36.08 GB |

(`gen3.2`/`gen4` GGUFs predate the Gen-6 MLX build; `Swift-g32-heretic-*`
mirrors the gen3.2 quant ladder. `SelfForge-35B-Gen6-F16-LoRA.gguf` is a
0.26 GB adapter, not a standalone model.)

### DFlash-2 speculator

3-layer draft head, ~385M params budget, FP8_BLOCK quantization with a
BF16 keep-list (`docs/dflash2-speculator-recipe.md`). Expect **~0.4–0.8 GB**
of weights plus a small draft-side KV; it rides alongside whichever target
model it verifies. On Apple Silicon it is optional — the M5 >130 tok/s
result came through the Vulkan DFlash2 path on Linux, and MLX speculative
verify is a separate decision per serving stack.

## Memory model

Apple Silicon is unified memory: weights, KV cache, draft model, runtime,
and the OS share one pool. Planning rules used below:

- **Usable GPU budget ≈ 0.75 × RAM.** macOS keeps a wired/compositor
  reserve; on 16–32 GB machines the practical ceiling is lower still.
  Numbers below use `0.75 × tier` and round down.
- **KV cache is bf16**: 2 bytes per element.
  - 30B-Dense: 13 full layers × 2 KV heads × 128 dim × 2 (K+V) × 2 B =
    **13.3 KB/token**; 39 sliding layers are capped at the 2048-token
    window → fixed **~80 MB** once context ≥ 2K.
  - 35B Gen-6: 10 indexed layers × 2 KV heads × 256 dim × 2 (K+V) × 2 B =
    **20.5 KB/token**; 30 linear layers hold constant state regardless of
    context length.
- **Runtime headroom** ~2–4 GB for the serving process, tokenizer, graphs,
  and OS jitter — already inside the 0.75 factor, but keep 1–2 GB slack.

## Per-tier fit

| Tier | Usable (~0.75×) | SelfForge-30B-Dense | SelfForge-35B + DFlash-2 |
|---|---|---|---|
| **16 GB** | ~12 GB | IQ3_XXS (11.1 GB) only, ~0 ctx — **not viable** | — |
| **24 GB** | ~18 GB | IQ3_XXS comfortable to ~512K ctx; Q4_K_M does not fit | — (smallest GGUF 21.7 GB > budget) |
| **32 GB** | ~24 GB | Q4_K_M + DFlash-2 to ~256K ctx; IQ3_XXS to ~1M | gen3.2 IQ1_S/IQ1_M via llama.cpp CPU-offload experts only; **no MLX** |
| **48 GB** | ~36 GB | Q4_K_M + DFlash-2 to full 1M ctx | MLX-4bit to ~32K ctx; GGUF IQ2_XS/IQ1_M to ~256K ctx |
| **64 GB** | ~48 GB | Everything incl. Q8-class GGUFs to 1M ctx | MLX-4bit + DFlash-2 to ~512K ctx; Q4_K_M GGUF to ~256K |
| **128 GB** | ~96 GB | Everything incl. F16 GGUF (55.7 GB) | Everything: MLX-4bit or Q4_K_M/Q8_0 GGUF to full 1M ctx |

### Worked examples

**30B-Dense Q4_K_M + DFlash-2 on 32 GB** (~24 GB usable):
16.9 (weights) + 0.6 (draft) + 3.3 (KV @240K) + ~2 (runtime) ≈ **23 GB** →
fits with ~1 GB slack. At 512K ctx KV ≈ 7 GB → ~27 GB, marginal; cap
context at 256K for comfort.

**35B MLX-4bit + DFlash-2 on 64 GB** (~48 GB usable):
31.3 + 0.6 + 4.9 (KV @240K) + ~2 ≈ **38.8 GB** → comfortable to ~512K
ctx (KV ≈ 10.5 GB → ~44 GB). At 1M ctx KV ≈ 20.5 GB → ~54 GB, over budget.

**35B MLX-4bit on 48 GB** (~36 GB usable): weights + draft ≈ 32 GB leaves
~4 GB → KV budget ~2 GB ≈ **~100K ctx**. Usable for chat, not long-context.

## Recommendations

- **16–24 GB:** do not serve either model. 24 GB runs 30B-Dense IQ3_XXS
  only if you accept the quality step down.
- **32 GB:** 30B-Dense Q4_K_M is the sweet spot; 35B only via GGUF with
  expert CPU-offload (slow decode — see the IQ1 low-VRAM recipe for the
  llama.cpp flag pattern) or not at all.
- **48 GB:** 30B-Dense at full context; 35B Gen-6 GGUF IQ2_XS-class at
  moderate context, or MLX-4bit for ≤100K ctx.
- **64 GB:** 35B MLX-4bit becomes practical to ~512K ctx — the first tier
  where the MoE is a real daily driver with DFlash-2.
- **128 GB:** no compromises; both models at full advertised context,
  Q8_0/F16 artifacts included.

## Caveats

- KV math assumes bf16 caches and no prefix-cache eviction; MLA/quantized
  KV formats shrink it further where supported.
- The 0.75 usable factor is conservative for macOS 15+ on ≥48 GB parts;
  verify with `sysctl iogpu.wired_limit_mb` on the target.
- DFlash-2 acceptance rate, not just footprint, decides whether the draft
  pays for itself — see the ABBA decode receipts referenced from
  `docs/dflash2-speculator-recipe.md`.
- 35B `linear_attention` state is per-stream and constant-size but not
  free; budget ~100–200 MB per concurrent stream.
