# SelfForge-35B on 64 GB RAM + a 6 GB VRAM budget

SelfForge-35B is a 256-expert MoE: each token activates 8 experts, so ~97%
of the weights sit idle for any given token. The IQ1_S and IQ1_M GGUFs in
`joshuaswarren/SelfForge-35B` push only the routed expert FFN weights to
1.5-bit; attention, router, norms, embeddings, the output head, and the
integer PLE n-gram tables stay at high precision.

## Files

| File | Size | Use |
|---|---|---|
| `SelfForge-35B-gen3.2-IQ1_M.gguf` | 22.45 GB | Smallest workable quality |
| `SelfForge-35B-gen3.2-IQ1_S.gguf` | 21.70 GB | Smallest footprint |
| `SelfForge-35B-gen3.2-IQ2_XS.gguf` | 23.1 GB | Higher quality |
| `SelfForge-35B-gen3.2-Q4_K_M.gguf` | 36.1 GB | Best quality |

## Serve command (llama.cpp)

```bash
llama-server \
  -m SelfForge-35B-gen3.2-IQ1_M.gguf \
  -ngl 99 -ot ".ffn_.*_exps.=CPU" \
  -c 8192 --parallel 1 -fa on \
  --jinja --port 8080
```

Flag meanings:

- `-ngl 99` — offer every layer to the GPU; tensor overrides decide what
  actually lands in VRAM.
- `-ot ".ffn_.*_exps.=CPU"` — every routed expert FFN weight stays in CPU
  RAM. Only the dense always-on weights (attention, shared expert, router,
  norms, output head, PLE table) plus the KV cache occupy VRAM.
- `-c 8192 --parallel 1` — one 8K slot keeps the KV cache small.

## Measured (RTX 3090 + 62 GB RAM, llama.cpp fb8774a-era build)

| Quant | Peak VRAM | Decode tok/s (tg) | Prefill tok/s (pp512) |
|---|---|---|---|
| IQ1_M | ~5.3 GiB | 0.68 | 470.6 |
| IQ1_S | ~5.3 GiB | 0.65 | 735.0 |

Measured on an RTX 3090 (24 GB) + 62 GB RAM under a loaded host (load ~35);
decode is CPU-expert-bound, so tok/s is a floor, not a ceiling. Peak VRAM
was sampled during load + generation with `nvidia-smi`.

Decode is CPU-bound with all experts on CPU — expect low single-digit
tok/s. For more speed on a bigger card, drop `-ot` and let MoE-aware
placement keep hot experts in VRAM (`-cmoe --moe-cache-mib 3072`), or run
the IQ2_XS/Q4_K_M files fully resident.

## Honest expectations

IQ1 quants trade coherence for size. They are for machines that cannot
fit IQ2_XS — a 6 GB card with 64 GB of system RAM. If you have 24 GB of
VRAM, IQ2_XS is the better model.
