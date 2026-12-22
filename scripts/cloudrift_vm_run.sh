#!/usr/bin/env bash
# Gen-5 CloudRift VM-side pipeline. NOT run locally: cloudrift_gen5.sh
# pushes this file to the rented VM and executes it there. Reads its
# configuration from the environment (see cloudrift_gen5.sh for what is
# exported):
#
#   SF_MODEL        base model HF id (e.g. Qwen/Qwen4-35B-A3B)
#   SF_REF          git ref cloned into /root/SelfForge-Toolkit
#   SF_STAGES       comma list: dataset,train,rl,eval,upload (default all)
#   SF_HF_REPO      HF destination repo (upload stage only)
#   HF_TOKEN        HF token (upload stage only; never logged)
#   SF_EXTRA_CMD    optional RL command run after train, before eval.
#                   Contract: write the RL product to $RUN/g5/rl-merged
#                   (eval'd on the VM — $RUN/$VENV expand THERE, so callers
#                   must single-quote them locally or they expand empty;
#                   failures are non-fatal and never abort eval/upload)
#                   and the eval stage serves it instead of g5/merged.
#   SF_VERIFY_MIN   held-out score gate (default 0.8)
#   SF_RUN_NAME     run label for receipts
#   SF_REPLAY_POOL  optional path ON THE VM to a general/coding replay pool
#                   (.jsonl or dir of them). When set, the dataset stage uses
#                   gen6_dataset.py and enforces the replay anchor floor —
#                   the plain gen5 recipe has no anchor and caused the
#                   Gen-5 general-coding forgetting regression.
#   SF_REPLAY_FRAC  replay anchor share when SF_REPLAY_POOL is set
#                   (default 0.30, the Gen-6 floor)
#
# Stages write under $RUN (default /root/gen5-run). A stage that fails
# aborts the run; the launcher terminates the VM either way.
set -euo pipefail

CLONE=/root/SelfForge-Toolkit
RUN=${SF_RUN_DIR:-/root/gen5-run}
SF_MODEL=${SF_MODEL:?SF_MODEL required}
SF_REF=${SF_REF:-main}
SF_STAGES=${SF_STAGES:-dataset,train,rl,eval,upload}
SF_VERIFY_MIN=${SF_VERIFY_MIN:-0.8}
SF_RUN_NAME=${SF_RUN_NAME:-gen5}
VENV=/root/venv

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
die() { echo "FATAL: $*" >&2; exit 44; }
stage_on() { case ",$SF_STAGES," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
ts0=$(date +%s)

# --- 0. sanity -------------------------------------------------------------
nvidia-smi -L || die "no NVIDIA GPU on this instance -- refusing to train"
NGPU=$(nvidia-smi -L | wc -l)
log "GPUs: $NGPU"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git python3-venv python3-pip jq curl >/dev/null

# --- 1. clone at ref -------------------------------------------------------
if [ ! -d "$CLONE/.git" ]; then
  git clone --quiet https://github.com/joshuaswarren/SelfForge-Toolkit "$CLONE"
fi
cd "$CLONE"
git fetch --quiet --depth 1 origin "$SF_REF" && git checkout --quiet FETCH_HEAD
GIT_SHA=$(git rev-parse HEAD)
log "repo @ $GIT_SHA (ref $SF_REF)"

python3 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -r requirements.txt huggingface_hub
# Training stages shell out to `python3` (gen5_train.sh), which must
# resolve to this venv -- the system python has no torch.
export PATH="$VENV/bin:$PATH"
"$VENV/bin/python" -c 'import torch; assert torch.cuda.is_available(), "torch has no CUDA"' \
  || die "venv torch/CUDA preflight failed"
# Catch missing tokenizer backends here (seconds) instead of at step 0.
"$VENV/bin/python" -c '
import os
from transformers import AutoTokenizer
m = os.environ["SF_MODEL"]
try:
    AutoTokenizer.from_pretrained(m)
except (ValueError, OSError):
    AutoTokenizer.from_pretrained(m, subfolder="tokenizer-compat")
print("tokenizer preflight ok:", m)' || die "tokenizer preflight failed for $SF_MODEL"

# Corpus produced by the dataset stage: gen6 layout when a replay pool is
# configured, legacy gen5 layout otherwise.
CORPUS_SRC=data/gen5
[ -n "${SF_REPLAY_POOL:-}" ] && CORPUS_SRC=data/gen6

mkdir -p "$RUN"
RECEIPT=$RUN/receipt.json
printf '{"run":"%s","git_sha":"%s","model":"%s","gpus":%s,"stages":"%s","started":"%s"}\n' \
  "$SF_RUN_NAME" "$GIT_SHA" "$SF_MODEL" "$NGPU" "$SF_STAGES" \
  "$(date -u +%FT%TZ)" > "$RECEIPT"

# --- 2. dataset ------------------------------------------------------------
if stage_on dataset; then
  log "stage dataset: FineEnvs 4-harness fetch"
  "$VENV/bin/python" scripts/fineenvs.py \
    --root /root/fineenvs-src --out data/fineenvs
  if [ -n "${SF_REPLAY_POOL:-}" ]; then
    awk -v f="${SF_REPLAY_FRAC:-0.30}" \
      'BEGIN{exit !(f+0==f && f>=0.30 && f<1.0)}' \
      || die "SF_REPLAY_FRAC must be a finite fraction in [0.30,1.0): ${SF_REPLAY_FRAC:-0.30}"
    log "dataset: gen6_dataset pool=$SF_REPLAY_POOL frac=${SF_REPLAY_FRAC:-0.30}"
    "$VENV/bin/python" scripts/gen6_dataset.py \
      --fineenvs data/fineenvs --replay "$SF_REPLAY_POOL" \
      --replay-frac "${SF_REPLAY_FRAC:-0.30}" \
      --out "$CORPUS_SRC" --base "$SF_MODEL"
  else
    "$VENV/bin/python" scripts/gen5_dataset.py \
      --fineenvs data/fineenvs --out "$CORPUS_SRC" --base "$SF_MODEL"
  fi
  "$VENV/bin/python" scripts/prepare_corpus.py \
    --corpus "$CORPUS_SRC/train.jsonl" --out data/corpus
  if [ -n "${SF_REPLAY_POOL:-}" ]; then
    "$VENV/bin/python" scripts/sft_overfit_guard.py check-corpus \
      data/corpus/train.jsonl \
      --min-replay-frac "${SF_REPLAY_FRAC:-0.30}" --strict \
      || die "prepared corpus replay anchor below floor ${SF_REPLAY_FRAC:-0.30}"
  fi
  wc -l data/corpus/train.jsonl data/fineenvs/tasks.jsonl | tee "$RUN/dataset.counts"
fi

# --- 3. train --------------------------------------------------------------
if stage_on train; then
  log "stage train: NF4 QLoRA on $SF_MODEL"
  bash scripts/gen5_train.sh --backend cuda \
    --model "$SF_MODEL" --corpus data/corpus --out "$RUN/g5" \
    ${SF_TRAIN_ARGS:-}
  # Ship the adapter (~500MB) to HF BEFORE merge/rl/probe stages — the one
  # artifact a crashed later stage can never lose.
  if [ -n "${SF_HF_REPO:-}" ] && [ -n "${HF_TOKEN:-}" ]; then
    HF=$VENV/bin/hf; [ -x "$HF" ] || HF="$VENV/bin/huggingface-cli"
    "$HF" upload "$SF_HF_REPO" "$RUN/g5/adapter" "$SF_RUN_NAME/adapter" \
      || log "warn: adapter upload failed (continuing)"
  else
    log "warn: SF_HF_REPO/HF_TOKEN unset — adapter not backed up"
  fi
  "$VENV/bin/python" scripts/merge_adapter.py \
    --adapter "$RUN/g5/adapter" --out "$RUN/g5/merged"
  log "adapter + merged under $RUN/g5"
fi

# --- 3b. RL stage ------------------------------------------------------------
# Explicit command wins (SF_EXTRA_CMD); otherwise auto-detect the RL entry
# point on the cloned ref so the CHORUS-GRAD + Nibbling + ICVL wiring runs
# as a first-class stage the moment it lands on main.
RL_CMD=${SF_EXTRA_CMD:-}
if [ -z "$RL_CMD" ]; then
  if [ -f scripts/gen5_rl.sh ]; then
    RL_CMD="bash scripts/gen5_rl.sh"
  elif [ -f scripts/gen5_rl.py ]; then
    RL_CMD="\"$VENV/bin/python\" scripts/gen5_rl.py"
  fi
fi
if [ -n "$RL_CMD" ] && stage_on rl; then
  log "stage rl: $RL_CMD"
  ( eval "$RL_CMD" ) || log "stage rl failed (non-fatal; eval/upload continue)"
fi

# --- 4. eval: serve merged, held-out verify ---------------------------------
if stage_on eval; then
  log "stage eval: vllm serve + gen5_verify held-out"
  SERVE=$RUN/g5/rl-merged
  [ -d "$SERVE" ] || SERVE=$RUN/g5/merged
  [ -d "$SERVE" ] || die "eval: no merged model at $SERVE (train/rl stage first)"
  log "serving $SERVE"
  "$VENV/bin/pip" install -q "vllm>=0.9"
  "$VENV/bin/vllm" serve "$SERVE" \
    --tensor-parallel-size "$NGPU" --port 8100 \
    --max-model-len "${SF_EVAL_MAX_LEN:-8192}" >"$RUN/vllm.log" 2>&1 &
  VLLM_PID=$!
  for i in $(seq 1 120); do
    curl -fsS http://127.0.0.1:8100/health >/dev/null 2>&1 && break
    kill -0 $VLLM_PID 2>/dev/null || { tail -20 "$RUN/vllm.log"; die "vllm serve died"; }
    sleep 10
    [ "$i" = 120 ] && die "vllm never became healthy"
  done
  "$VENV/bin/python" scripts/gen5_verify.py \
    --tasks data/fineenvs/tasks.jsonl \
    --endpoint http://127.0.0.1:8100/v1 --model "$SERVE" \
    --audit data/corpus/train.jsonl \
    --audit "$CORPUS_SRC/rl_prompts.jsonl" \
    --audit data/fineenvs/trajectories.jsonl \
    --min-score "$SF_VERIFY_MIN" --out "$RUN/verify.json"
  kill $VLLM_PID 2>/dev/null || true
  log "held-out verdict: $(jq -r '.verdict // .score // "?"' "$RUN/verify.json" 2>/dev/null)"
fi

# --- 5. upload --------------------------------------------------------------
if stage_on upload; then
  [ -n "${SF_HF_REPO:-}" ] || die "upload stage needs SF_HF_REPO"
  [ -n "${HF_TOKEN:-}" ] || die "upload stage needs HF_TOKEN"
  log "stage upload: $RUN/g5 -> $SF_HF_REPO"
  HF=$VENV/bin/hf; [ -x "$HF" ] || HF="$VENV/bin/huggingface-cli"
  "$HF" upload "$SF_HF_REPO" "$RUN/g5" "$SF_RUN_NAME"
fi

elapsed=$(( $(date +%s) - ts0 ))
printf '{"run":"%s","git_sha":"%s","model":"%s","elapsed_s":%s,"finished":"%s"}\n' \
  "$SF_RUN_NAME" "$GIT_SHA" "$SF_MODEL" "$elapsed" \
  "$(date -u +%FT%TZ)" >> "$RECEIPT"
log "DONE in ${elapsed}s -- artifacts under $RUN"
