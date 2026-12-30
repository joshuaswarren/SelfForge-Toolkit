#!/usr/bin/env bash
# Serve Muse-Glimmer-1.5 INT4 on spark and run #14216 matched evals.
set -euo pipefail
OFFLOAD=/mnt/offload/muse-glimmer-1.5
GGUF=$OFFLOAD/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
LLAMA=${LLAMA:-$HOME/llama.cpp/build/bin/llama-server}
PORT=${PORT:-8220}
ALIAS=${ALIAS:-muse-glimmer-1.5}
TOOLKIT=${TOOLKIT:-$HOME/scratch/wD/SelfForge-Toolkit}
OMARCHY=${OMARCHY:-$HOME/src/omarchy-mplus-private}
RECEIPTS=${RECEIPTS:-$OFFLOAD/receipts}
V4P=$HOME/scratch/speed-leg/v4p
EXP=15686273440
DRAIN_OWNER=${DRAIN_OWNER:-wD-muse-glimmer-14216}

die() { echo "FATAL: $*" >&2; exit 1; }
[[ -f "$GGUF" ]] || die "missing $GGUF"
sz=$(stat -c%s "$GGUF")
[[ "$sz" == "$EXP" ]] || die "GGUF size $sz != $EXP"

mkdir -p "$RECEIPTS"

if ! curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  if [[ -x "$HOME/yukon/spark-pool-ctl" ]]; then
  if sudo -n systemctl stop spark-remnic-core.service 2>/dev/null; then
    printf "%s\n%s\n" "$DRAIN_OWNER" "$(date -u +%FT%TZ)" > /tmp/yukon-gpu.owner
  else
    "$HOME/yukon/spark-pool-ctl" drain "$DRAIN_OWNER" || true
  fi
  fi
  pid=$(lsof -ti :"$PORT" 2>/dev/null || true)
  [[ -n "$pid" ]] && kill "$pid" || true
  sleep 2
  # Text-only eval: mmproj needs newer llama.cpp muse-glimmer projector support.
  # Exact launch flags are stamped into the eval summary (eval integrity).
  SERVER_FLAGS="-m $GGUF -c 16384 --parallel 1 -ngl 999 -fa on --jinja --reasoning off --reasoning-budget 0 --host 127.0.0.1 --port $PORT --alias $ALIAS"
  nohup "$LLAMA" $SERVER_FLAGS \
    >"$RECEIPTS/llama-server-$PORT.log" 2>&1 &
  echo $! >"$RECEIPTS/llama-server-$PORT.pid"
  for _ in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    sleep 5
  done
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || die "llama-server not healthy on $PORT"
fi

EP="http://127.0.0.1:$PORT/v1"
export PYTHONUNBUFFERED=1
# One client only: --parallel 1 on llama-server; do not run verify_model.py in parallel.
python3 "$TOOLKIT/scripts/muse_glimmer_base_candidate_eval.py" \
  --endpoint "$EP" --model "$ALIAS" --omarchy-root "$OMARCHY" \
  --out "$RECEIPTS/muse-glimmer-stock-eval.json" \
  | tee "$RECEIPTS/muse-glimmer-stock-eval.log"

python3 "$TOOLKIT/scripts/muse_glimmer_optbench_v4_endpoint.py" \
  --v4p "$V4P" --endpoint "$EP" --model "$ALIAS" --device cuda \
  --llama-server-flags "${SERVER_FLAGS:-}" \
  --out "$RECEIPTS/muse-glimmer-optbench-v4.jsonl" \
  | tee "$RECEIPTS/muse-glimmer-optbench-v4.log"

echo "DONE receipts in $RECEIPTS"