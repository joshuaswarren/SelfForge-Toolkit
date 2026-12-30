#!/usr/bin/env bash
# SelfForge-9B LoRA SFT on a 32 GB Apple Silicon Mac (mlx-lm).
#
# The abliterated base is a Qwen3.5-9B hybrid (full-attention + gated
# delta-net + vision tower + MTP head). mlx-lm trains the language-model
# stack; the vision tower and MTP head are not needed for text SFT —
# use a text-only MLX conversion (see below).
#
# Estimated footprint on 32 GB: 4-bit 9B ~= 5.5 GB weights + LoRA
# adapters + activations ~= 9-12 GB total. seq_len 2048 batch 1 is
# comfortable; raise --batch-size only if you watch unified memory.
#
#   ./train_mac.sh /path/to/base-heretic /path/to/corpus/mlx /path/to/run
#   MASK_PROMPT=1  loss on the final assistant turn only
#   FUSE=0         keep the adapter separate, to serve it next to the base
set -euo pipefail

MODEL=${1:?base model dir (HF safetensors or MLX 4-bit)}
DATA=${2:?dir produced by prepare_corpus.py containing mlx/{train,valid}.jsonl}
OUT=${3:?run dir}
ITERS=${ITERS:-800}
SEQ_LEN=${SEQ_LEN:-2048}
LR=${LR:-1e-5}
LORA_LAYERS=${LORA_LAYERS:-16}

command -v mlx_lm.lora >/dev/null || {
  echo "mlx-lm not found. Install once: pip install 'mlx-lm>=0.26'" >&2
  exit 2
}

mkdir -p "$OUT"

# If MODEL is an HF safetensors dir, convert to MLX 4-bit first.
if [[ -f "$MODEL/model.safetensors.index.json" || -f "$MODEL/config.json" && ! -f "$MODEL/weights.safetensors" ]]; then
  MLX_MODEL="$OUT/base-4bit-mlx"
  if [[ ! -f "$MLX_MODEL/weights.safetensors.index.json" && ! -f "$MLX_MODEL/model.safetensors.index.json" ]]; then
    echo "[mac] converting $MODEL -> $MLX_MODEL (4-bit)"
    mlx_lm.convert --hf-path "$MODEL" --mlx-path "$MLX_MODEL" -q --q-bits 4
  fi
  MODEL="$MLX_MODEL"
fi

echo "[mac] LoRA SFT: $MODEL on $DATA -> $OUT/adapters"
mlx_lm.lora \
  --model "$MODEL" \
  --train \
  --data "$DATA" \
  --fine-tune-type lora \
  --num-layers "$LORA_LAYERS" \
  --batch-size 1 \
  --iters "$ITERS" \
  --learning-rate "$LR" \
  --max-seq-length "$SEQ_LEN" \
  --adapter-path "$OUT/adapters" \
  --seed 10815 \
  ${MASK_PROMPT:+--mask-prompt}

if [[ "${FUSE:-1}" == 0 ]]; then
  echo "[mac] done, adapter not fused: $OUT/adapters"
  exit 0
fi

echo "[mac] fusing adapter -> $OUT/fused"
mlx_lm.fuse \
  --model "$MODEL" \
  --adapter-path "$OUT/adapters" \
  --save-path "$OUT/fused" \
  --de-quantize

echo "[mac] done. Serve a smoke test:"
echo "  mlx_lm.generate --model $OUT/fused --prompt 'Write a Python rmsnorm.' --max-tokens 128"
