#!/usr/bin/env bash
# gen5_train.sh - the fast local SelfForge training runner.
#
# One entry point for LoRA/RL fine-tuning on the two sanctioned local hosts:
#
#   Apple Silicon (MLX):  delegates to train_mac.sh (mlx-lm LoRA SFT +
#                         fuse), the proven 32 GB unified-memory flow.
#   24 GB CUDA GPU:       delegates to train_qlora.py (NF4 QLoRA) or
#                         train_gguf_unsloth.py (--gguf), after a VRAM
#                         preflight of the same shape as Spark's
#                         spark-gpu-preflight.sh (Joshua #13459): hard-refuse
#                         when free VRAM is under the requirement, and
#                         hard-refuse CPU-fallback invocations (-ngl 0,
#                         --cpu-moe) before anything launches. On a Spark
#                         host with spark_eval.sh + spark-gpu-preflight.sh
#                         installed, every llama.cpp-style launch is routed
#                         through them unchanged.
#
#   --dryrun: run the Gen-5 multi-harness RL smoke (gen5_rl_dryrun.py) on
#             CPU instead -- no GPU, no downloads. Run this first.
#
# Usage:
#   gen5_train.sh --dryrun
#   gen5_train.sh --backend auto --model /path/to/base --corpus data/train.jsonl --out runs/g5
#   gen5_train.sh --backend cuda --gguf /path/to/base.gguf --corpus data/train.jsonl --out runs/g5 --max-steps 30
set -euo pipefail

BACKEND=auto
MODEL=""
GGUF=""
CORPUS=""
OUT=""
MAX_STEPS=30
DRYRUN=0

while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --gguf) GGUF=$2; shift 2 ;;
    --corpus) CORPUS=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --max-steps) MAX_STEPS=$2; shift 2 ;;
    --dryrun) DRYRUN=1; shift ;;
    *) echo "gen5_train: unknown arg $1" >&2; exit 44 ;;
  esac
done

HERE="$(cd "$(dirname "$0")" && pwd)"

if [ "$DRYRUN" -eq 1 ]; then
  exec python3 "$HERE/gen5_rl_dryrun.py"
fi

[ -n "$CORPUS" ] || { echo "gen5_train: --corpus is required" >&2; exit 44; }
[ -n "$OUT" ] || { echo "gen5_train: --out is required" >&2; exit 44; }

detect_backend() {
  if [ -n "$GGUF" ]; then
    echo cuda; return
  fi
  [ -n "$MODEL" ] || { echo "gen5_train: --model or --gguf is required" >&2; exit 44; }
  case "$(uname -s)/$(uname -m)" in
    Darwin/arm64|Darwin/arm) echo mlx ;;
    Linux/x86_64) echo cuda ;;
    *) echo "gen5_train: no sanctioned backend for $(uname -s)/$(uname -m)" >&2; exit 44 ;;
  esac
}

[ "$BACKEND" = auto ] && BACKEND=$(detect_backend)

# ---- CUDA preflight (same contract as spark-gpu-preflight.sh, GPU-shaped) --

# Refuse CPU-fallback invocations before any launch. This scans the args this
# runner will pass downstream; the deep per-flag guard for llama.cpp jobs is
# gen5_rl_dryrun.assert_no_cpu_fallback, which Spark hosts additionally back
# with spark-gpu-preflight.sh through spark_eval.sh.
for a in "$@" "$MODEL" "$GGUF"; do
  case "$a" in
    *-ngl\ 0*|*--n-gpu-layers\ 0*|*--cpu-moe*)
      echo "gen5_train: refusing CPU-fallback invocation: $a" >&2; exit 44 ;;
  esac
done

cuda_vram_preflight() { # REQ_MB
  local req=$1 free=0
  if command -v nvidia-smi >/dev/null 2>&1; then
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  else
    echo "gen5_train: nvidia-smi not found - refusing an unverified GPU launch" >&2
    exit 44
  fi
  if [ "$free" -lt "$req" ]; then
    echo "gen5_train: free VRAM ${free} MiB < required ${req} MiB - refusing" \
         "(no swap, no CPU fallback)" >&2
    exit 44
  fi
  echo "gen5_train: preflight OK (${free} MiB free >= ${req} MiB)"
}

run_cuda() {
  # NF4 QLoRA fits seq 2048 batch 1 in ~14 GiB; the GGUF/Unsloth path with
  # offload_layers=auto is the documented low-VRAM recipe. Requirement is
  # conservative: refuse below 16 GiB free so a busy GPU never silently swaps.
  cuda_vram_preflight 16000
  if [ -n "$GGUF" ]; then
    python3 "$HERE/train_gguf_unsloth.py" --gguf "$GGUF" --corpus "$CORPUS" \
      --out "$OUT" --max-steps "$MAX_STEPS"
  else
    python3 "$HERE/train_qlora.py" --model "$MODEL" --corpus "$CORPUS" --out "$OUT"
  fi
}

case "$BACKEND" in
  mlx)
    [ -f "$HERE/train_mac.sh" ] || { echo "gen5_train: train_mac.sh missing" >&2; exit 44; }
    exec "$HERE/train_mac.sh" "$MODEL" "$CORPUS" "$OUT"
    ;;
  cuda)
    run_cuda
    ;;
  *)
    echo "gen5_train: unknown backend $BACKEND" >&2; exit 44 ;;
esac
