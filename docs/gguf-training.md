# SelfForge-35B LoRA on a GGUF with an 8–32 GB NVIDIA GPU

`scripts/train_gguf_unsloth.py` trains a LoRA directly on a quantized
Qwen4-35B-A3B GGUF using
[Unsloth GGUF training](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/gguf-training).
The base stays packed and frozen, only the adapter trains, and the result
is a small llama.cpp LoRA file served on the same GGUF. No rented
A100/H200, no BF16 checkpoint, no merge step.

## Status (2026-12-15)

- The script is Unsloth's published
  [Qwen4 recipe](https://unsloth.ai/docs/models/qwen4/train) wired to this
  toolkit's corpus formats. Its keyword arguments were checked against
  `unslothai/unsloth` `main` at `ff5a7a6` (`unsloth/models/loader.py`,
  `unsloth/save.py`). The newest PyPI release that day was `2026.12.9`.
- `tests/test_train_gguf_unsloth.py` covers the wiring against fakes.
- **SelfForge has not run it on a GPU yet.** Every memory and step-time
  figure on this page is Unsloth's published measurement, quoted with its
  conditions. None is ours.

## What you need

| Piece | Requirement | Source |
|---|---|---|
| GPU | NVIDIA, 8 GB VRAM or more | Unsloth: `UD-Q4_K_XL` "fits on 8GB VRAM + 32GB RAM with attention LoRA and Auto offload" |
| System RAM | 32 GB or more | same line; Unsloth: "The key is to have more RAM" |
| SSD | 33.8 GiB for `UD-Q4_K_XL` (23.0 + 10.7 GiB shards), 21.8 GiB for `UD-IQ2_XXS` (11.1 + 10.7 GiB) | file sizes on `unsloth/Qwen4-35B-A3B-GGUF` |
| Software | Linux or WSL, `transformers>=5.18`, `gguf>=0.17.0` | Unsloth GGUF guide |

```bash
# a fresh venv keeps Unsloth's pins apart from requirements.txt (NF4 path)
python -m pip install -U unsloth unsloth_zoo "transformers>=5.18" "gguf>=0.17.0" tiktoken
```

## Steps

```bash
# 1. corpus (the trainer also reads raw corpus rows directly)
python3 scripts/prepare_corpus.py --corpus /path/to/shards --out data/run

# 2. smoke run: 30 optimizer steps
python3 scripts/train_gguf_unsloth.py \
    --corpus data/run/train.jsonl --out runs/sf35b-gguf-smoke --max-steps 30

# 3. full run: one epoch unless --epochs says otherwise
python3 scripts/train_gguf_unsloth.py \
    --corpus data/run/train.jsonl --out runs/sf35b-gguf

# 4. serve the adapter on the GGUF it was trained on, then run the gates
llama-server -m /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    --lora runs/sf35b-gguf/lora-gguf/<adapter>.gguf \
    --jinja --port 8115 --alias selfforge-35b
python3 scripts/verify_model.py \
    --endpoint http://127.0.0.1:8115/v1 --model selfforge-35b
```

`eval_heldout.py` then scores the served adapter exactly as it does for
the 9B.

Things to watch in the log:

- `cache check: hashing 2 shards`. The run stops here when a shard on disk
  is from before Qwen's MTP update of 2026-12-07, or is damaged.
  [`docs/wb338-gguf-delta-graft.md`](wb338-gguf-delta-graft.md) has the
  594 MB fix; `--skip-cache-check` trains on the file as it is.
- `row N is malformed`, `line N is not JSON`, or a missing shard of a local
  `--model` directory. The run stops here too, before the 36 GB are read.
  Numbers that train nothing (`--epochs 0`, `--lr 0`, `--max-steps 0`) are
  refused with exit status 2.
- `N/M conversations fit 1024 tokens`. A conversation longer than
  `--seq-len` is dropped whole, never truncated. If N is far below M,
  raise `--seq-len` (more VRAM) or shorten the corpus.
- Unsloth: the first step compiles the kernels and runs 1 to 4 minutes
  longer than the rest.
- The trainer keeps Hugging Face checkpoints under `OUT/trainer`.
  `OUT/adapter` (safetensors) is written before `OUT/lora-gguf`, so a
  failed GGUF conversion does not cost the run.

## Settings the script fixes

| Setting | Value | Why |
|---|---|---|
| Load | `gguf_packed=True`, `offload_layers="auto"` | packed blocks, no 16-bit copy; VRAM first, then system RAM, then SSD |
| LoRA targets | `q_proj k_proj v_proj o_proj` in checkpoint-declared full-attention layers | Gated DeltaNet, routed experts, vision tower and engram table stay frozen |
| LoRA | r 32, alpha 64, dropout 0 | default WB #125 recipe; `--lora-mode all` restores r 16 / alpha 16 and the legacy attention + Gated DeltaNet scope |
| Batch | 1, gradient accumulation 4, `--seq-len 1024` | Unsloth's recommended first run |
| Optimizer | `adamw_8bit`, lr 2e-4, warmup 5, weight decay 0.001 | Unsloth Qwen4 recipe |
| Export | `save_method="lora"`, `q8_0` | adapter only; the base GGUF is never rewritten |

## Going on in Gen-7

The default `--lora-mode attention` matches the Gen-7 `qwen4_lora` preset:
rank 32, alpha 64, on the full-attention projections. `gen7_qwen4.load`
takes `OUT/adapter` of such a run as the policy to go on from. It refuses
an adapter trained with legacy `--lora-mode all`, which has another rank
and targets other layers.
`tests/test_wb330_338_cross_module.py` checks this on a tiny Qwen4 with
Unsloth replaced by a stand-in. On the real model the module names that
Unsloth saves have not been compared; `load` refuses names it does not
expect.

## Published measurements, by VRAM class

All from Unsloth's GGUF training and Qwen4 pages. Step times depend on how
many layers stream from RAM or SSD, so they do not transfer between
machines.

| VRAM | Cards | What Unsloth has published |
|---|---|---|
| 8 GB | RTX 5060 Ti 8 GB | `UD-Q4_K_XL` fits with 32 GB RAM. About 5 to 6 GB VRAM for attention LoRA at 1024 tokens. No step time published. |
| 16 GB | RTX 5060 Ti 16 GB | No 5060 Ti run published. Free Colab T4 16 GB, `UD-IQ1_S`, attention + GDN LoRA: 12.4 GB peak, 14.5 s/step. |
| 24 GB | RTX 3090, RTX 4090 | A100 capped at 22 GiB, `UD-Q4_K_XL`: 8.8 s/step. RTX 3090 is in the GPU compatibility table for Qwen4 `UD-IQ1_S`. No 4090 run published. |
| 32 GB | RTX 5090 | In the GPU compatibility table for Qwen4 `UD-IQ1_S`, Linux and Windows 11. |

## Picking a quant

| `--gguf-file` | Loss gap vs BF16 | Use the adapter on |
|---|---|---|
| `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (default) | 0.009 | that file, or `Q8_0` / `BF16` of the same model |
| `UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` | 0.044 | that file only |

The gap is Unsloth's mean absolute training-loss difference per step over
40 steps of 1024 tokens; two BF16 runs differed by 0.005. Unsloth notes a
LoRA trained on a 2-bit file "mostly fixes that file's rounding error".

If VRAM runs out: lower `--seq-len`, or use the smaller quant. If steps are
slow: more system RAM keeps layers off the SSD.

## Measuring your own card

`scripts/bench_gguf_packed_lora.py` wall-clocks the same packed-GGUF +
attention-LoRA path on your hardware and writes a `bench-gguf-packed/1`
receipt — load seconds, LoRA-attach seconds, per-step times, peak VRAM and
RSS. GPU identity is read from `torch`, not from a flag, so a receipt is
self-describing.

```bash
# the 16 GB profile (seq_len 1024, grad_accum 4, 12 steps)
python3 scripts/bench_gguf_packed_lora.py --gpu-profile 16gb \
    --corpus data/run/train.jsonl --out runs/bench-16gb

# the 128 GB profile (seq_len 2048)
python3 scripts/bench_gguf_packed_lora.py --gpu-profile 128gb \
    --corpus data/run/train.jsonl --out runs/bench-128gb

# what it would do, without a GPU or any unsloth install
python3 scripts/bench_gguf_packed_lora.py --plan --gpu-profile 16gb
```

License rule: the script calls the stock `unsloth` PyPI package's public
`FastLanguageModel` API only — the same call surface
`train_gguf_unsloth.py` uses. Nothing is vendored from unsloth-zoo
(LGPL-3.0); `--install` runs the unmodified `pip install` line.

## Limits

- **Base model.** The default is stock `unsloth/Qwen4-35B-A3B-GGUF`, the
  only Qwen4 GGUF Unsloth documents. To extend a SelfForge-35B release,
  pass that GGUF with `--model` (HF repo or local dir) and `--gguf-file`.
  Untested here.
- **Attention + GDN LoRA only.** Unsloth measured LoRA including the MoE
  experts on `UD-Q4_K_XL` at 44 GB peak VRAM, so the script does not
  expose it.
- **SFT only.** No DPO leg and no Delightful Policy Gradient gate; those
  stay in `train_qlora.py` and the cloud path.
- **Ship the adapter, not a merged requant.** Unsloth: re-quantizing a
  merged model to a low-bit type "can round a small LoRA away", and merged
  Qwen4 GGUF export has an open PLE/ngram tensor-mapping bug
  ([unsloth#22973](https://github.com/unslothai/unsloth/issues/22973)).
  The adapter path never rewrites the base file, so its integer PLE tables
  are untouched. If you do merge, `verify_export.py` still applies.
