# SelfForge-35B on 64 GB RAM + a 6 GB VRAM budget

SelfForge-35B is a 256-expert MoE: each token activates 8 experts, so ~97%
of the routed-expert weights sit idle for any given token. The IQ1_S and
IQ1_M GGUFs in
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

## Measured (RTX 3090 + 62 GB RAM, llama.cpp build 08c00f2, CUDA)

Single-shot runs on a shared host at load ~35; treat tok/s as a floor,
not a ceiling — decode is CPU-expert-bound.

| Quant | Decode tok/s (tg128) | Prefill tok/s (pp512) |
|---|---|---|
| IQ1_M | 0.68 ± 0.01 | 470.6 ± 30.5 |
| IQ1_S | 0.65 ± 0.03 | 735.0 ± 52.4 |

Receipt — llama-bench, `-r 3`:

```bash
llama-bench -m SelfForge-35B-gen3.2-IQ1_M.gguf \
  -ngl 99 -ot ".ffn_.*_exps.=CPU" -p 512 -n 128 -r 3
# -> pp512 470.55, tg128 0.68, build: 08c00f2

llama-bench -m SelfForge-35B-gen3.2-IQ1_S.gguf \
  -ngl 99 -ot ".ffn_.*_exps.=CPU" -p 512 -n 128 -r 3
# -> pp512 734.95, tg128 0.65, build: 08c00f2
```

A llama-server smoke test (`-c 8192 --parallel 1 -fa on`, 8-token
completion, temp 0) measured 0.69 tok/s (IQ1_M) and 0.65 tok/s (IQ1_S)
predicted.

Peak GPU `memory.used` sampled at 1 Hz during the IQ1_M server run
reached 5307 MiB total, with a ~2.2 GiB co-tenant baseline already
present — so the model-side footprint is roughly 3 GiB plus KV cache.
The IQ1_S sample is contaminated by co-tenant activity (peak total
16.6 GiB) and is not usable. **These numbers come from a 24 GB card;
nothing here was validated on a 6 GB card.** The CUDA context, display,
and any co-resident process add on top of the model footprint — verify
on the target card before relying on the budget.

Decode is CPU-bound with all experts on CPU — measured ~0.65–0.69 tok/s
on this host. For more speed on a bigger card, drop `-ot` and let
MoE-aware placement keep hot experts in VRAM (`-cmoe --moe-cache-mib
3072`), or run the IQ2_XS/Q4_K_M files fully resident.

## Honest expectations

IQ1 quants trade coherence for size. They are for machines that cannot
fit IQ2_XS — a 6 GB card with 64 GB of system RAM. If you have 24 GB of
VRAM, IQ2_XS is the better model.
