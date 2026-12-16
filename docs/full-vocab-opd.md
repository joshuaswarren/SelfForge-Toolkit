# Full-Vocab On-Policy Distillation (OPD) for Free

Implementation of Brandon Amos's *"Full-vocab OPD for free!"*
(Dec 16, 2026, `https://bamos.github.io/2026/12/16/full-vocab-opd`) in
`scripts/full_vocab_opd.py`, wired alongside Delightful Policy Gradient
(`scripts/delight.py`) in `scripts/train_qlora.py`.

## Why this unlocks SelfForge Gen-5 on Qwen4-35B-A3B (`V = 248,320`)

Materializing full-vocabulary logits `[N, V]` for both student and teacher
turns on-policy distillation into an immediate OOM on 24–128 GB GPUs and
saturates inter-node links:

- **Transport:** One 8,192-token rollout at `V = 248,320` in `bf16` is
  **`3,880 MiB` (`3.79 GiB`)** of teacher logits. Transmitting pre-LM-head
  hidden states `[N, d_T]` alongside an integrity-checked reference to the
  frozen teacher LM head `W_T` cuts wire payload to **`32.0 MiB`**
  (`d_T = 2048`, **`121.25x`** smaller) or **`64.0 MiB`** (`d_T = 4096`,
  **`60.625x`** smaller). Mask compaction strips prompt/padding tokens off
  the wire for an additional `N / N_active` reduction.
- **Trainer activation memory:** Chunking over token blocks of size `C`
  with two-pass online softmax statistics (Milakov & Gimelshein, 2018) over
  vocabulary tiles of size `B` and FlashAttention-style recomputed backward
  eliminates `[N, V]` logits, `[C, V]` `log_softmax` buffers, and saved
  forward logit activations:
  - Default mode (`tile_projection=False`, Beam Algorithm 1): **`O(C * V)`**
    working memory, 1 projection GEMM in forward and 1 in backward.
  - Ultra-low-memory mode (`tile_projection=True`): projects `W[V_b]` per
    vocabulary tile for **`O(C * B)`** working memory, independent of both
    `N` and `V`.
- **Async OPD without importance weighting:** Computing the exact sum over
  all `V` tokens with the trainer's current student weights eliminates
  single-sample KL variance, top-`k` truncation bias, and divergence-level
  importance weights under stale rollout policies.

## Supported Divergences (Exact Forward + Analytic Backward)

For student $p = \operatorname{softmax}(z_S)$ and frozen teacher
$q = \operatorname{softmax}(z_T)$ where $z = \operatorname{softcap}(h W^\top + b) / \tau$:

| Divergence | Forward $K_i$ | Analytic logit gradient $\partial K_i / \partial z_{S,v}$ |
|---|---|---|
| `reverse_kl` | $\sum_v p_v (\log p_v - \log q_v)$ | $p_v (\log p_v - \log q_v - K_i)$ |
| `forward_kl` | $\sum_v q_v (\log q_v - \log p_v)$ | $p_v - q_v$ |
| `jsd` ($\beta \in (0,1)$) | $\beta D_{\mathrm{KL}}(q \| m) + (1-\beta) D_{\mathrm{KL}}(p \| m)$, $m = \beta q + (1-\beta) p$ | $(1-\beta) p_v (\log p_v - \log m_v - D_{\mathrm{KL}}(p \| m))$ |

All softmax statistics $(m_S, \lambda_S, m_T, \lambda_T)$ and divergences
accumulate in `float32` (or `float64` for `gradcheck`), using `logaddexp`
for $\log m_v$ so JSD never underflows to `log(0)`. Forward saves only
per-token scalars (`O(N)`) and hidden states (`O(N * d)`); backward
recomputes chunk logits on the fly and accumulates `dH_S`, `dW_S`, and
`db_S` tile-by-tile without allocating a `[C, V]` gradient buffer.

## Zero-Logit-Materialization DPG + Full-Vocab OPD Fusion

`blockwise_per_example_logp` replaces `delight.per_example_logp(logits, labels)`
with a blockwise hidden-state autograd function (`d log p(y_i) / d z_{i,v} = 1[v == y_i] - p_{i,v}`).
`opd_delight_combined_loss` and `FullVocabOPDTrainer` combine Delightful
Policy Gradient (`--delight-gate`) and Full-Vocab OPD (`--opd`) directly
from backbone hidden states — never materializing `[B, T, V]` logits.

## Measured Parity & Peak Memory (`V = 248,320`, Qwen4 vocab)

Command:

```bash
python3 scripts/full_vocab_opd.py bench \
    --n-tokens 256 --vocab-size 248320 --hidden-size 32 \
    --token-chunk 16 --vocab-tile 16384 --threads 4
```

| Mode | Loss abs diff vs naive | `dH_S` max abs diff vs naive | Peak live tensor memory (`N=256, V=248,320`) | Reduction vs naive |
|---|---:|---:|---:|---:|
| Naive materialized `[N, V]` | — | — | `1,697.50 MiB` | `1.00x` |
| Blockwise `O(C * V)` (`C=16, B=16384`) | `1.05e-07` | `7.09e-11` | `40.35 MiB` | **`42.07x`** |
| Blockwise `O(C * B)` (`tile_projection=True`) | `1.05e-07` | `7.09e-11` | `10.04 MiB` | **`169.09x`** |

At `N = 2048` or `N = 8192`, blockwise peak activation memory stays flat
at `O(C * V)` / `O(C * B)` while naive `[N, V]` grows linearly into
`13.6–54.3 GiB` and OOMs.

## Usage

### 1. Teacher-side hidden-state packing (with frozen head SHA-256)

```python
from full_vocab_opd import (
    LMHeadRef, pack_teacher_hidden, serialize_hidden_packet,
    chunk_hidden_packet,
)

head_ref = LMHeadRef.from_module(teacher_model.get_output_embeddings(), head_id="qwen4-teacher")
packet = pack_teacher_hidden(teacher_hidden, head_ref, trainable_mask=completion_mask)
wire_bytes = serialize_hidden_packet(packet)          # single SHA-256-checked frame
stream_frames = chunk_hidden_packet(packet, 16 << 20) # or 16 MiB streaming chunks
```

### 2. Trainer-side QLoRA + Full-Vocab OPD (+ optional DPG delight gate)

```bash
python3 scripts/train_qlora.py \
    --model /path/to/base \
    --corpus data/run/train.jsonl \
    --out runs/selfforge-gen5-opd \
    --opd --opd-divergence reverse_kl \
    --opd-token-chunk 128 --opd-vocab-tile 32768 \
    --opd-teacher-head /path/to/teacher_lm_head.safetensors \
    --opd-teacher-packets /path/to/teacher_packets_dir \
    --delight-gate --delight-eta 1.0
```
