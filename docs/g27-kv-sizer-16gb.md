# G27: zero-OOM KV sizing for 16 GB machines (lightweight-model profile)

Goal G27 ships a CI-verifiable calculator that answers one question exactly:
*for a 16 GB RAM target, how much KV cache — and therefore how much context —
can a given SelfForge-family artifact hold without ever hitting OOM?* The
lightweight-model profile it computes against is
`configs/g27-lightweight-profile.json`; the committed receipt is
`data/receipts/g27_kv_sizer_receipt.json`; the calculator is
`scripts/kv_sizer_16gb.py` (stdlib only).

This automates the 16 GB row of the tier table in
`docs/apple-silicon-sizing.md` and keeps it honest: the tier table was a
hand-written planning bound, the calculator recomputes it from pinned
geometry, and CI fails if the two ever disagree.

## Budget model

All math is exact integer bytes; nothing is rounded until the final
"context tokens" floor.

- **Usable** = `ram_bytes × usable_factor` = 16 GiB × 0.75 = **12 GiB
  (12884901888 B)**. Same 0.75 unified-memory reserve as the sizing doc.
- **KV budget** = usable − weights − `runtime_overhead_bytes` (1.5 GiB) −
  `kv_reserve_bytes` (0.5 GiB). The reserve is fragmentation/allocator
  headroom; a plan that ends inside it can still OOM, so plans may not.
- **KV per token** (growing layers) = `full_layers × kv_heads × head_dim ×
  2 (K+V) × kv_elem_bytes`.
- **Sliding layers** hold `kv_heads × head_dim × 2 × kv_elem_bytes ×
  min(ctx, window)` each — constant once context passes the window.
- **Fixed state** (`fixed_state_bytes`) is context-independent (the 35B
  Gen-6 linear-attention layers, ~150 MiB per stream).

`safe_context_tokens` is the largest context whose exact KV footprint fits
the KV budget, capped by the artifact's `max_context_tokens`. The footprint
is piecewise linear (below/at the sliding window), so both segments are
solved in closed form; `tests/test_kv_sizer_16gb.py` proves optimality by
checking the footprint at `safe` fits and at `safe + 1` does not, and
cross-checks a synthetic model against brute force.

## What the profile says about 16 GB

| Artifact | Weights | Verdict | Safe ctx | Recommended (4096-granular) | KV at rec |
|---|---|---|---|---|---|
| `selfforge-9b-q4-k-m` | 5.53 GiB | **viable** | 46776 | 45056 (44K) | 4.31 GiB |
| `selfforge-9b-q8-0` | 9.77 GiB | not-viable | 1658 | — | — |
| `dflash2-fp8-block` standalone | 0.60 GB | **viable** | 131072 (capped) | 131072 | 192 MiB |
| `selfforge-30b-dense-iq3-xxs` | 11.14 GB | not-viable | 0 | — | — |
| `selfforge-30b-dense-q4-k-m` | 16.94 GB | not-viable | 0 | — | — |
| `selfforge-35b-gen6-mlx-4bit` | 31.26 GB | not-viable | 0 | — | — |

A model is only **viable** when its recommended context — the safe context
floored to the 4096-token granularity — reaches `min_usable_context_tokens`
(2048). The floor matters: a safe context of 2048-4095 floors to a 0-token
plan, so such a row reads not-viable instead of "viable" next to a plan that
serves nothing. That gate is what turns "the 30B/35B
artifacts don't run on 16 GB" from the doc's prose into a computed, tested
fact — the 30B-Dense IQ3_XXS artifact leaves a *negative* KV budget after
weights and overhead, exactly the "~0 ctx — not viable" tier entry.

Zero-OOM contract: for every **viable** model the recommended context is a
multiple of 4096 and `weights + overhead + reserve + KV(recommended)` fits
inside the usable budget with the reserve untouched. The receipt records
this per model as `plan_fits` and overall as `all_plans_zero_oom`, and CI
asserts both.

## Usage

```bash
# CI gate: the committed receipt must recompute byte-for-byte from the profile
python3 scripts/kv_sizer_16gb.py --verify

# regenerate the receipt after an explicit, reviewable profile bump
python3 scripts/kv_sizer_16gb.py emit --out data/receipts/g27_kv_sizer_receipt.json

# zero-OOM check for one concrete serving plan (exit 0 fits, 1 would OOM)
python3 scripts/kv_sizer_16gb.py plan --model selfforge-9b-q4-k-m --context 45056
```

`.github/workflows/ci.yml` runs the gate as the `g27-kv-sizer` job on every
PR and push — always, not via Squeal selection, because Squeal's Python
selection never sees `configs/*.json` or `data/receipts/*.json` edits. The
receipt carries the profile's SHA-256, so a profile edit without a matching
`emit` fails `--verify`, as does a hand-edited receipt: every number in it
recomputes from the profile bytes.

## Extending the profile

Add a model entry with its real geometry (`full_attention_layers`,
`sliding_attention_layers` + `sliding_window_tokens`, `kv_heads`, `head_dim`,
`kv_elem_bytes`, `weights_bytes`, `max_context_tokens`, and
`fixed_state_bytes` when linear-attention state applies), then re-run `emit`
and commit both together. The loader refuses invalid geometry (duplicate
ids, non-positive sizes, sliding layers without a window, KV element widths
outside 1/2/4 bytes), so a typo fails CI instead of quietly resizing a
cache.

## Caveats

- Planning bounds, not benchmarks — same caveat as the sizing doc. The 0.75
  usable factor is conservative; measure on the target machine before
  committing (`sysctl iogpu.wired_limit_mb` on macOS).
- The model covers one KV cache for one stream. Concurrent streams multiply
  KV (and the 35B's fixed state) by the stream count — divide the safe
  context accordingly.
- Quantized-KV formats and prefix-cache eviction shrink the real footprint
  further; treat the calculator's numbers as the zero-OOM upper bound.
