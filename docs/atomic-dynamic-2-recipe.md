# Atomic Dynamic 2.0 recipe for SelfForge-35B (Qwen4-35B-A3B family)

Source inspected: `AtomicChat/Qwen4-35B-A3B-GGUF` @ `91379ee79ca1`, file
`Qwen4-35B-A3B-AD-25.49GB-NoMTP.gguf` — header read via HTTP Range (16 MB,
weights untouched; nothing was downloaded to Spark NVMe to inspect it).
Donor's own numbers: mean KLD 0.120067 vs BF16 over 87 multilingual
4096-token windows (llama.cpp 279ba5e, H100, MTP off), **-25.78% vs Unsloth
UD-IQ2_S at the same download size**; imatrix recorded in the file as
`calib_train.txt` (9,412 chunks, 633 entries).

## The extracted per-tensor allocation

Parsed straight from the donor GGUF header (882 tensors):

| Class | Tensors | Type |
|---|---|---|
| Router | `ffn_gate_inp`, `ffn_gate_inp_shexp` | **F32** |
| Shared experts | `ffn_{gate,up,down}_shexp` | Q5_0 |
| Attention (10 full layers) | `attn_{q,k,v,output}` | Q5_0 |
| Attention norms | `attn_{q,k}_norm` | F32 |
| GDN out (30 SSM layers) | `ssm_out`, `ssm_beta_alpha` | Q5_0 |
| GDN state | `ssm_a`, `ssm_conv1d`, `ssm_dt.bias`, `ssm_norm` | F32 |
| Hyper-connections | `hc_{attn,ffn}_{up,down_inject}` | Q5_0 |
| HC norms | `hc_{attn,ffn}_norm` | F32 |
| Indexer | `indexer.{q,k}_proj` BF16; norms F32 | BF16/F32 |
| PLE int64 buffer | `per_layer_token_embd` (type 42) | **kept native** |
| PLE weights | `ple_{conv1d,key,value}` BF16; `ple_norm_*` F32 | BF16/F32 |
| Embedding | `token_embd` | IQ2_XS |
| Output head | `output.weight`, `output_hc_{up,down}` Q5_0; `output_hc_norm` F32 | Q5_0/F32 |

Expert bands (exact donor layer ranges, 0-indexed):

```
ffn_gate_exps  L0-15 Q3_K_M | L16-18 Q3_K_XXS | L19 Q3_K_M | L20-23 Q3_K_XXS
               L24 Q3_K_M | L25-28 Q3_K_XXS | L29-30 IQ4_NL | L31 Q3_K_XXS
               L32-38 IQ4_NL | L39 Q3_K_L
ffn_up_exps    L0-14 Q3_K_M | L15-23 Q3_K_XXS | L24 Q3_K_M | L25-32 Q3_K_XXS
               L33-39 IQ4_NL
ffn_down_exps  L0-1 Q3_K_L | L2 Q3_K_M | L3-18 IQ4_NL | L19-23 Q3_K_M
               L24-32 IQ4_NL | L33-38 Q3_K_M | L39 Q3_K_L
```

The banding is imatrix-sensitivity-driven and deliberately non-monotonic:
gate takes the lowest mid-layer quants (Q3_K_XXS), down-projects stay
higher (IQ4_NL), first-2 and last down-projects get Q3_K_L. Everything
unmatched defaults to Q5_0 — the donor's dominant type (413 tensors) — so
an unknown future tensor can never fall below the donor's floor silently.

## Artifacts

- `configs/atomic-dynamic2-ad25-recipe.json` — the machine-readable recipe
  (provenance, fixed rules, exact bands, imatrix notes).
- `scripts/gen_ad_tensor_types.py` — source GGUF header → `--tensor-type-file`
  map. Validates architecture match, full coverage, protection hits, and
  that `per_layer_token_embd` stays non-float (int64 PLE buffer is excluded
  from the map: llama-quantize preserves non-float tensors as-is; the
  `verify_export.py` gate checks its integrity separately).
- `scripts/build_ad_quant.sh` — the whole pipeline on Spark: corpora fetch,
  type map, fresh imatrix on SelfForge weights, quantize (recipe + stock
  IQ2_XS + stock Q4_K_M comparators), `verify_export.py` PLE gate, then
  `llama-perplexity --kl-divergence` against the BF16 reference on the
  donor's own eval corpus. Idempotent stages, RAM-gated (waits for ≥80 GB
  free before any model-resident stage — Spark shares memory with live
  serving jobs).
- `tests/test_gen_ad_tensor_types.py` — headless pins: protections win over
  defaults, int64 PLE never enters the map, band map matches the donor
  exactly, fallback floor, float-as-integer-keep refusal, arch refusal,
  full coverage.

## Runbook

```bash
LLAMA_BIN=/mnt/offload/llama-build-ergo/bin \
SRC=/mnt/offload/wB2-selfforge/sf35b-g32-bf16.gguf \
WORK=/mnt/offload/repos/selfforge-ad-quant \
TOOLKIT=/mnt/offload/repos/selfforge-ad-quant/SelfForge-Toolkit \
MIN_FREE_GB=80 nohup bash $TOOLKIT/scripts/build_ad_quant.sh \
    > $WORK/build.log 2>&1 &
```

## Calibration-corpus note

The donor's `calib_train.txt` is not published for qwen4-35b-a3b (the
`builds/` tree stops before qwen4). We compute our own imatrix on
SelfForge weights — the grids then fit our weights, which is the point of
an equivalent recipe rather than a file transplant. Default calibration
input is a sample of the donor's `pool/multilingual` files (capped at
10 MB); the KLD evaluation uses their `eval/neutral/eval_neutral.txt`
unchanged, so our mean-KLD numbers stay comparable to the donor's
protocol. `builds/qwen4-35b-a3b/calib_train.txt` should be swapped in if
Atomic publishes it.

## Verification status

- **Unit-proven:** `tests/test_gen_ad_tensor_types.py` (7 tests, headless).
- **Pipeline:** stages are idempotent; see `$WORK/build.log` on Spark for
  live progress and the KLD summary line (`Final estimate` per model) at
  the end of stage 6.
- **Not yet measured:** mean KLD of our AD25 build vs stock IQ2_XS/Q4_K_M
  — produced by stage 6 once imatrix + quantization finish on Spark.
