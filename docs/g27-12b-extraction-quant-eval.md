# G27: compact 12B quantizations on small-business extraction

Receipt: `data/receipts/g27_12b_extraction_quant_eval.json` ·
Held-out set: `data/evals/g27_smb_extraction_holdout.jsonl` ·
Harness: `scripts/g27_12b_extraction_eval.py`

## Question

Do the compact quantizations of the Gen-8.3 12B-Dense stack still do the
boring work — reading invoices and purchase orders into strict JSON — at
reference quality, and how much room do they leave on a 16 GB machine?

## Held-out set (identical for every quantization)

Eight documents a small business actually handles — five invoices, three
purchase orders, 15 line items — written for this eval and never shown to any
training run. Each document is plain text with printed dates (`March 14,
2026`), money (`$1,437.50`), percentages (`8.25%`) and ALL-CAPS letterheads;
the model must normalize into the canonical gold schema (ISO-8601, plain
decimals, decimal tax rate) while copying names and descriptions exactly as
printed. 151 gold leaves in total.

The same prompt bytes go to every model: `build_prompt()` is deterministic and
temperature is 0 (greedy, top-k 1), so the only variable between runs is the
quantization.

## Scoring

- A reply must parse as one JSON object with the full schema; any missing or
  empty leaf, wrong line-item count, or unparseable/truncated reply is
  **rejected** — it earns nothing rather than partial credit.
- Everything else is graded leaf-by-leaf with value-exact comparison
  (`"1437.50"`, `"1437.5"` and `1437.5` are the same field value; names and
  descriptions must match the printed text after whitespace strip).
- A quantization **passes the quality gate** only with zero rejected outputs
  AND aggregate exact-field accuracy ≥ **0.95**.
- `degrade` applies deterministic corruptions to recorded replies — dropped
  leaf, digit-corrupted totals, truncated JSON, transposed quantities, format
  regressions (`"8.25%"`, `04/01/2026`) — and every degraded answer must fail
  the gate. `tests/test_g27_12b_extraction_eval.py` proves the same thing on
  fixtures in CI with no model present.

## Artifacts and memory

Fleet artifacts (from `data/receipts/gen83_12b_dense_quant_smoke.json`,
forge job `dh-3de9aac8acc644fb844ba32e0d0ad1f8`):

| quant | backend | weights bytes | bundle bytes | runnable on x86 |
|---|---|---|---|---|
| mlx-4bit-g64 | mlx | 6,803,923,520 | 6,836,245,257 (9 files) | no (Metal) |
| gguf-q4-k-m | gguf | 7,381,391,200 | 7,381,391,200 (1 file) | yes |

KV-cache estimate at the 16,384-token target context, pinned text
architecture (40 sliding layers × 8 KV heads × 256 dim capped at the 1,024
window, 8 full layers × 1 KV head × 512 dim, K+V, bf16 — formula reproduces
`data/receipts/g27_12b_quant_profile_16gb.json` exactly):

| kv dtype | bytes @ 16k | bytes @ 8k |
|---|---|---|
| bf16 | 603,979,776 | 469,762,048 |
| q8_0 | 320,864,256 | 249,561,088 |

## Run environment and reference choice

This receipt's scoring runs happened on the jarvis x86_64 host (AMD EPYC
7443P, 6 vCPU, 24 GB RAM, CPU-only, llama.cpp `7b923e6` — the same commit as
the fleet smoke) with `llama-server`, greedy sampling. The MLX bundle cannot
execute here, and the fleet's GGUF lives on the Mac Studio, so the scored
GGUFs are reproduction quantizations of the same pinned base revision
(`google/gemma-4-12B-it` @ `43c9d01`) from the public unsloth build:

| quant | bytes | sha256 |
|---|---|---|
| gguf-q8-0 (reference proxy) | 12,669,647,680 | recorded in receipt manifest |
| gguf-q4-k-m (compact) | 7,121,861,440 | recorded in receipt manifest |

Q8_0 is a near-lossless quantization and stands in for the unquantized
reference, which does not fit this host. The reproduction Q4_K_M is 7.12 GB
vs the fleet artifact's 7.38 GB (different build pipeline), so accuracy here
is a *recipe-level* comparison, and the fleet artifact bytes above remain the
authoritative sizing numbers.

## Results

Both runs executed the same eight documents with the same greedy sampler on
the same host and llama.cpp build (`7b923e6`). Token-for-token both models
emitted the same shape of answer (2,329 predicted tokens each); every record
stopped on `<end_of_turn>` with complete, parseable JSON.

| quantization | artifact bytes | KV bytes @ 16k (bf16) | exact-field accuracy | rejected | gate (≥0.95) |
|---|---|---|---|---|---|
| gguf-q8-0 (reference proxy) | 12,669,647,680 | 603,979,776 | **1.000** (151/151) | 0 | PASS |
| gguf-q4-k-m (compact) | 7,121,861,440 | 603,979,776 | **1.000** (151/151) | 0 | PASS |

Per-document accuracy is 1.0 for every invoice and purchase order under both
quantizations — dates normalized to ISO-8601, money to plain decimals, names
and line-item descriptions copied exactly, all 15 line items at the printed
quantities and prices.

Degraded-answer proof: 40 deterministic degradations (dropped leaves, digit-
corrupted totals, truncated JSON, transposed quantities, percent/non-ISO
format regressions) were applied to the recorded replies of each run —
**all 80 degraded answers failed the quality gate** (the two degradation
classes that drop or truncate are rejected as incomplete; the value and
format corruptions score below threshold at single-document granularity).

16 GB fit, from the same numbers as `g27_12b_quant_profile_16gb.json`: the
compact Q4_K_M needs 7.38 GB (fleet artifact) + 604 MB KV + 256 MB workspace
≈ 8.16 GB against the 12 GB unified budget — 4.72 GB headroom; the Q8_0
reference would leave ~2.5 GB. The compact quantization is the right serving
shape, and this eval shows it costs nothing on the extraction task class.

## Verdict

PASS — both the near-lossless reference proxy and the compact Q4_K_M clear
the 0.95 exact-field gate with zero rejections on identical held-out invoices
and purchase orders, and every deliberately degraded answer fails the gate.
On small-business extraction the compact 12B quantization is quality-neutral
at this task difficulty: pick it for the memory, not despite the quality.
Raw records, manifests (sha256-verified GGUFs) and per-run verdicts live in
the receipt; the scorer and degrade controls are re-runnable from
`scripts/g27_12b_extraction_eval.py`.
