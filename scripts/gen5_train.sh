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
#                         through them unchanged. The GGUF path trains with
#                         Unsloth offload_layers="auto", which may page layers
#                         to system RAM and then the SSD; the VRAM preflight
#                         gates the launch, it does not prevent that paging.
#
#   --corpus is a prepare_corpus.py output directory for every backend; each
#   backend takes its own input from it: <corpus>/mlx (train.jsonl +
#   valid.jsonl) for MLX, <corpus>/train.jsonl for CUDA.
#
#   --ttsp-gate FILE: Stage-0 test-time self-pretraining pre-RL gate
#             (ttsp.py gate -> ttsp-gate/1). Checked before ANYTHING else
#             launches (dry-run or backend): the run is refused with 44 unless
#             FILE is a readable, self-consistent PASS receipt. With --dryrun it
#             also drives gen5_recipe.rl_step with require_ttsp_gate on.
#
#   --dryrun: run the Gen-5 multi-harness RL smoke (gen5_rl_dryrun.py) on
#             CPU instead -- no GPU, no downloads. Run this first.
#
# Usage:
#   gen5_train.sh --dryrun
#   gen5_train.sh --dryrun --ttsp-gate gate.json
#   gen5_train.sh --backend auto --model /path/to/base --corpus data/run --out runs/g5
#   gen5_train.sh --backend cuda --gguf /path/to/base.gguf --corpus data/run --out runs/g5 --max-steps 30
#
# --max-steps: GGUF forwards it (default 30), MLX maps it to ITERS, the NF4
# QLoRA path has no step cap and refuses it rather than ignoring it.
#
# --no-overfit-guard: skips the sft_overfit_guard.py corpus gate and the
# in-train early-stop probes (token-acc cap + replay-drift canary). The
# guard is on by default; Gen-5 run 5 without it scored canary 13/50 and
# 0/240 OptBench wins on a zero-replay corpus.
#
# --min-replay-frac F: forwards F to the corpus gate's replay floor
# (default 0.10). Gen-6 Stage-1 launches pass 0.30 (docs/gen6-recipe.md).
set -euo pipefail

# The CPU-fallback scan below reads what the caller typed; the parser shifts
# every argument away, so keep a copy first.
ARGV=("$@")

BACKEND=auto
MODEL=""
GGUF=""
CORPUS=""
OUT=""
MAX_STEPS=""
SEQ_LEN=""
DRYRUN=0
TTSP_GATE=""
TTSP_GATE_SET=0
OVERFIT_GUARD=1
TOKEN_ACC_CAP=""
ACC_WINDOW=""
MIN_REPLAY=""

while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --gguf) GGUF=$2; shift 2 ;;
    --corpus) CORPUS=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --max-steps) MAX_STEPS=$2; shift 2 ;;
    --seq-len) SEQ_LEN=$2; shift 2 ;;
    --dryrun) DRYRUN=1; shift ;;
    --ttsp-gate) TTSP_GATE=$2; TTSP_GATE_SET=1; shift 2 ;;
    --no-overfit-guard) OVERFIT_GUARD=0; shift ;;
    --token-acc-cap) TOKEN_ACC_CAP=$2; shift 2 ;;
    --acc-cap-window) ACC_WINDOW=$2; shift 2 ;;
    --min-replay-frac) MIN_REPLAY=$2; shift 2 ;;
    *) echo "gen5_train: unknown arg $1" >&2; exit 44 ;;
  esac
done

HERE="$(cd "$(dirname "$0")" && pwd)"

# Stage-0 TTSP pre-RL gate: refuse before any launch, same exit code as every
# other preflight here. (--ttsp-gate with an empty value is a typo, not "off".)
if [ "$TTSP_GATE_SET" = 1 ]; then
  python3 "$HERE/ttsp.py" check-gate "$TTSP_GATE" >&2 \
    || { echo "gen5_train: refusing - TTSP pre-RL gate not passed ($TTSP_GATE)" >&2; exit 44; }
fi

if [ "$DRYRUN" -eq 1 ]; then
  DRY_ARGS=()
  [ "$TTSP_GATE_SET" = 1 ] && DRY_ARGS=(--ttsp-gate "$TTSP_GATE")
  # ${arr[@]+...}: an empty array is an unbound variable under set -u on bash 3.2 (macOS).
  exec python3 "$HERE/gen5_rl_dryrun.py" ${DRY_ARGS[@]+"${DRY_ARGS[@]}"}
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

# Overfit pre-flight (sft_overfit_guard.py): refuses a corpus whose replay
# fraction or banned-op share predicts the Gen-5 forgetting failure. The
# in-process early-stop probes run inside train_qlora.py on the QLoRA path.
NQG=""
if [ "$OVERFIT_GUARD" = 1 ]; then
  python3 "$HERE/sft_overfit_guard.py" check-corpus "$CORPUS" \
    ${MIN_REPLAY:+--min-replay-frac "$MIN_REPLAY"} >&2 || {
    echo "gen5_train: refusing - overfit guard rejected corpus $CORPUS" >&2
    exit 44; }
else
  NQG="--no-overfit-guard"
fi

# ---- CUDA preflight (same contract as spark-gpu-preflight.sh, GPU-shaped) --

# Refuse CPU-fallback invocations before any launch. This scans the original
# argv (saved before parsing) plus the resolved model paths; the deep per-flag
# guard for llama.cpp jobs is gen5_rl_dryrun.assert_no_cpu_fallback, which
# Spark hosts additionally back with spark-gpu-preflight.sh through
# spark_eval.sh.
for a in "${ARGV[@]}" "$MODEL" "$GGUF"; do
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
         "(no CPU-fallback launch)" >&2
    exit 44
  fi
  echo "gen5_train: preflight OK (${free} MiB free >= ${req} MiB)"
}

# --corpus is a prepare_corpus.py output directory; echo the file or dir one
# backend takes from it, or refuse (44) when the layout is not there.
corpus_input() { # train | mlx
  [ -d "$CORPUS" ] || {
    echo "gen5_train: --corpus must be a prepare_corpus.py output dir, got: $CORPUS" >&2; exit 44; }
  case "$1" in
    train)
      [ -f "$CORPUS/train.jsonl" ] || {
        echo "gen5_train: $CORPUS/train.jsonl missing (run prepare_corpus.py first)" >&2; exit 44; }
      echo "$CORPUS/train.jsonl" ;;
    mlx)
      [ -f "$CORPUS/mlx/train.jsonl" ] && [ -f "$CORPUS/mlx/valid.jsonl" ] || {
        echo "gen5_train: $CORPUS/mlx/{train,valid}.jsonl missing (run prepare_corpus.py first)" >&2; exit 44; }
      echo "$CORPUS/mlx" ;;
  esac
}

run_cuda() {
  # NF4 QLoRA fits seq 2048 batch 1 in ~14 GiB. The GGUF/Unsloth path uses
  # offload_layers="auto" (the documented low-VRAM recipe, see
  # docs/gguf-training.md), which streams layers that do not fit from system
  # RAM and then the SSD: Unsloth documents no VRAM-only setting, so the
  # runner says so instead of claiming otherwise. The 16 GiB free-VRAM
  # preflight gates the launch so a busy GPU is refused up front.
  local input
  if [ -n "$GGUF" ]; then
    [ -f "$GGUF" ] || { echo "gen5_train: --gguf is not a file: $GGUF" >&2; exit 44; }
    [ -z "$SEQ_LEN" ] || {
      echo "gen5_train: --seq-len is only supported on the NF4 QLoRA path (train_gguf_unsloth.py fixes its own)" >&2
      exit 44; }
    input=$(corpus_input train)
    cuda_vram_preflight 16000
    echo "gen5_train: note: the GGUF path uses offload_layers=auto and may page to system RAM and then the SSD" >&2
    # Spelled out: --model is the dir holding the GGUF, --gguf-file its name
    # (the script has no --gguf; argparse would silently abbreviate it).
    python3 "$HERE/train_gguf_unsloth.py" --model "$(dirname -- "$GGUF")" \
      --gguf-file "$(basename -- "$GGUF")" --corpus "$input" \
      --out "$OUT" --max-steps "${MAX_STEPS:-30}"
  else
    [ -z "$MAX_STEPS" ] || {
      echo "gen5_train: --max-steps is only supported on the GGUF and MLX paths (train_qlora.py has no step cap)" >&2
      exit 44; }
    input=$(corpus_input train)
    cuda_vram_preflight 16000
    python3 "$HERE/train_qlora.py" --model "$MODEL" --corpus "$input" --out "$OUT" \
      ${SEQ_LEN:+--seq-len "$SEQ_LEN"} ${NQG:+$NQG} \
      ${TOKEN_ACC_CAP:+--token-acc-cap "$TOKEN_ACC_CAP"} \
      ${ACC_WINDOW:+--acc-cap-window "$ACC_WINDOW"}
  fi
}

case "$BACKEND" in
  mlx)
    [ -f "$HERE/train_mac.sh" ] || { echo "gen5_train: train_mac.sh missing" >&2; exit 44; }
    [ -z "$SEQ_LEN" ] || {
      echo "gen5_train: --seq-len is only supported on the NF4 QLoRA path (train_mac.sh fixes its own)" >&2
      exit 44; }
    DATA=$(corpus_input mlx)
    # train_mac.sh reads ITERS from the environment (optimizer steps at batch 1).
    [ -z "$MAX_STEPS" ] || export ITERS="$MAX_STEPS"
    exec "$HERE/train_mac.sh" "$MODEL" "$DATA" "$OUT"
    ;;
  cuda)
    run_cuda
    ;;
  *)
    echo "gen5_train: unknown backend $BACKEND" >&2; exit 44 ;;
esac
