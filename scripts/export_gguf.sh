#!/usr/bin/env bash
# Merge a SelfForge LoRA adapter into BF16 and quantize to GGUF Q4_K_M
# via a local llama.cpp build. Produces the two artifacts the HF repo
# publishes: adapter dir (already on disk) + merged Q4_K_M .gguf.
#
#   ./export_gguf.sh /path/to/run /path/to/llama.cpp/build/bin
#
# The run dir is the --out dir of train_qlora.py and must contain
# adapter/ and merged/ (pass --merge at train time, or re-run merge
# with scripts/merge_adapter.py on CPU).
set -euo pipefail

RUN=${1:?run dir containing adapter/ (and merged/ if already built)}
LLAMA_BIN=${2:-$(dirname "$(command -v llama-server)")}
RUN=$(cd "$RUN" && pwd)

if [[ ! -d "$RUN/merged" ]]; then
  echo "[gguf] no merged/ dir — merging adapter on CPU first"
  python3 "$(dirname "$0")/merge_adapter.py" \
    --adapter "$RUN/adapter" --out "$RUN/merged"
fi

BASE_NAME=$(basename "$RUN")
OUT_GGUF="$RUN/${BASE_NAME}-Q4_K_M.gguf"
F16_GGUF="$RUN/${BASE_NAME}-f16.gguf"

echo "[gguf] BF16/HF merged -> f16 GGUF"
"$LLAMA_BIN/convert_hf_to_gguf.py" "$RUN/merged" \
  --outfile "$F16_GGUF" --outtype f16

echo "[gguf] f16 -> Q4_K_M"
"$LLAMA_BIN/llama-quantize" "$F16_GGUF" "$OUT_GGUF" Q4_K_M
rm -f "$F16_GGUF"

sha256sum "$OUT_GGUF" | tee "$OUT_GGUF.sha256"
echo "[gguf] done: $OUT_GGUF"
