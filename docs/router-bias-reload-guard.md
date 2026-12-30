# Router-bias / aux-free load-balance reload guard (Halo T1-11)

`scripts/router_bias_reload_guard.py` refuses a checkpoint, LoRA merge or GGUF/MLX export that
silently lost or zeroed its MoE router-bias / aux-free load-balance tensors. Those tensors are tiny
(`[num_experts]`) and easy to drop in a conversion: the model still loads and runs, and every eval
quietly loses points because the load-balance correction is gone (the +3.78 pp win from
ilhamfp@d9022977 depends on it surviving).

## What it recognises

| Variant | Typical names |
| --- | --- |
| `e_score_correction_bias` | `model.layers.N.mlp.gate.e_score_correction_bias`, `...router.e_score_correction_bias` |
| `exp_probs_b` | `blk.N.exp_probs_b.bias` (llama.cpp DeepSeek-V3 `noaux_tc`) |
| `ffn_gate_inp_bias` | `blk.N.ffn_gate_inp_bias`, `blk.N.ffn_gate_inp.bias`, `blk.N.ffn_gate_inp_b` |
| `router_bias` | `model.layers.N.mlp.router.bias`, `...router_bias`, `...router_gate.bias` |
| `gate_bias` | MoE `gate.bias` (`...mlp.gate.bias`, `...block_sparse_moe.gate.bias`, `...feed_forward.gate.bias`) |
| `load_balance_bias` | `...router.load_balance_bias` |

Non-router biases (`lm_head.bias`, `q_proj.bias`, `shared_expert_gate.bias`, `gate_proj.bias`,
`ffn_gate_inp.weight`) are ignored.

## Formats

Parsed directly with stdlib + `mmap` (no torch / safetensors / gguf import); tensor data is only
read for the small router-bias tensors, in chunks:

* **safetensors** — single file or a sharded directory (`*.safetensors` union; duplicate tensor
  names across shards are refused). Data offsets come from the header JSON.
* **npz** (MLX exports) — `.npy` members parsed from the zip; zero checks stream the member.
* **GGUF** — GGUF v2/v3 header + metadata + tensor infos, GGML type table for byte lengths.

A router-bias tensor whose byte span does not match dtype × shape, and any truncated header, is
refused. Big-endian `.npy` members are byte-swapped before comparison.

## Modes

* `check CHECKPOINT [--baseline SOURCE] [--require-router-bias] [--allow-changed]`
  — refuses when a router-bias tensor is zeroed (`ZEROED`), malformed (`BAD SHAPE`), holds NaN/inf
  (`NON-FINITE`), or is missing when
  `config.json` declares aux-free balancing (`topk_method: noaux_tc`, or an explicit
  `aux_free` / `router_bias` / `e_score_correction_bias` flag). `--baseline` runs the diff below.
* `diff SOURCE TARGET [--allow-changed]` — matches router-bias tensors across naming conventions by
  layer (`model.layers.N` / `blk.N` / `h.N` / `blocks.N`); refuses `MISSING`, `ZEROED`, `SHAPE` and
  `CHANGED` (float compare `max_abs_diff > atol + rtol * max|source|`, default `1e-6` / `1e-5`;
  `atol`/`rtol` are validated as finite non-negative numbers before comparison and the CLI refuses
  NaN/negative tolerances with a 44 JSON receipt; `--allow-changed` downgrades changed to a
  warning, but a `NON-FINITE` target is always refused). Extra zeroed router-bias tensors in the
  target are refused too, including on a layer whose other tensor matched.
* Python hook: `assert_router_bias_preserved(source, target)` raises `RouterBiasError` before an
  export or eval runs; `check_checkpoint` / `diff_checkpoints` return the JSON receipt.

Exit codes follow the repo convention: `0` pass, `44` refuse, `2` usage. Every receipt is
`selfforge-router-bias-reload-guard/1`; `--json` output is strict JSON (`allow_nan=False`).

## Tests

`tests/test_router_bias_reload_guard.py` — synthetic, deterministic, CPU-only cases: name
classification (router spellings vs non-router biases), layer extraction, zeroed/shaped/bad safetensors
(single + sharded), duplicate shard tensors, config-driven aux-free expectation, npz (MLX) and GGUF
checks, identical/missing/zeroed/changed/shape/extra diffs, finite/negative tolerance validation,
cross-format safetensors→GGUF and safetensors→npz diffs, non-finite values surviving strict JSON,
`assert_router_bias_preserved`, and CLI exit codes / receipts.

```sh
python3 -m pytest tests/test_router_bias_reload_guard.py -q
```

## Limits

Zeroed means every value is zero, `-0.0` included (exact for every float/int dtype). Value
diffs decode only F32/F16/F64/BF16 and fall back to byte equality for equal dtypes; quantized GGUF
types are checked for presence/zeroed/shape but their values are not dequantised for tolerance
comparison.
