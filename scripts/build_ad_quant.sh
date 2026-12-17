#!/usr/bin/env bash
# Atomic Dynamic 2.0 mixed-precision build for SelfForge-35B (C-#13381).
#
# Reproduces the AtomicChat AD-25.49GB-NoMTP per-tensor allocation
# (configs/atomic-dynamic2-ad25-recipe.json) on our merged BF16 export:
# fresh imatrix on SelfForge weights, llama-quantize --tensor-type-file,
# PLE integrity gate, then the KLD comparison against stock IQ2_XS/Q4_K_M
# on the donor's own eval corpus (87 x 4096-token multilingual windows).
#
# Every stage is idempotent: existing outputs are skipped, so the chain can
# be re-run after an interruption. The RAM gate holds the chain until the
# host has MIN_FREE_GB free (imatrix/quantize/KLD each need the full model
# resident; the DGX Spark shares its 128 GB with live serving jobs).
#
#   MIN_FREE_GB=80 LLAMA_BIN=/mnt/offload/llama-build-ergo/bin \
#   SRC=/mnt/offload/wB2-selfforge/sf35b-g32-bf16.gguf \
#   WORK=/mnt/offload/repos/selfforge-ad-quant \
#   TOOLKIT=/mnt/offload/repos/selfforge-ad-quant/SelfForge-Toolkit \
#   bash scripts/build_ad_quant.sh
set -uo pipefail

LLAMA_BIN=${LLAMA_BIN:-/mnt/offload/llama-build-ergo/bin}
SRC=${SRC:?set SRC to the merged BF16 GGUF}
WORK=${WORK:?set WORK to a directory with >= 120 GB free}
TOOLKIT=${TOOLKIT:?set TOOLKIT to the SelfForge-Toolkit checkout}
MIN_FREE_GB=${MIN_FREE_GB:-80}
THREADS=${THREADS:-16}
RECIPE=$TOOLKIT/configs/atomic-dynamic2-ad25-recipe.json
GEN=$TOOLKIT/scripts/gen_ad_tensor_types.py
EVAL_CORPUS=${EVAL_CORPUS:-$WORK/corpora/eval_neutral.txt}
CALIB_CORPUS=${CALIB_CORPUS:-$WORK/corpora/calib_train_selfforge.txt}
IMX=$WORK/selfforge-ad25.imatrix
TTS=$WORK/tensor_types.txt
AD_OUT=$WORK/SelfForge-35B-AD25.gguf
# every stage must abort the run on failure (w71: a dead gen_types left the
# pipeline waiting at the RAM gate for hours with no map to quantize from)
set -e
STOCK_IQ2=$WORK/SelfForge-35B-stock-IQ2_XS.gguf
STOCK_Q4=$WORK/SelfForge-35B-stock-Q4_K_M.gguf
REF_LOGITS=$WORK/kld-ref-bf16.gz
CORPORA_REPO="AtomicChat/calib-corpora"

log() { printf '[ad-quant %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

free_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }

wait_ram() {
  while [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; do
    log "RAM gate: $(free_gb) GB free < $MIN_FREE_GB; sleeping 300s"
    sleep 300
  done
  # Mandatory Spark GPU preflight (Joshua #13459): hard-refuse CPU-only
  # (-ngl 0) launches and insufficient UMA headroom. No-op on hosts that
  # do not ship the guard.
  if command -v spark-gpu-preflight.sh >/dev/null 2>&1; then
    spark-gpu-preflight.sh "$MIN_FREE_GB" || {
      log "spark GPU preflight refused the stage (rc $?)"
      exit $?
    }
  fi
}

stage_done() { [ -s "$1" ]; }

fetch_corpora() {
  mkdir -p "$WORK/corpora"
  if ! stage_done "$EVAL_CORPUS"; then
    log "fetching donor KLD eval corpus"
    curl -fsSL -o "$EVAL_CORPUS" \
      "https://huggingface.co/datasets/$CORPORA_REPO/resolve/main/eval/neutral/eval_neutral.txt"
  fi
  if ! stage_done "$CALIB_CORPUS"; then
    log "assembling calibration corpus from the multilingual pool"
    python3 - "$CALIB_CORPUS.part" <<'PY'
import json, sys, urllib.request
api = "https://huggingface.co/api/datasets/AtomicChat/calib-corpora/tree/main/pool/multilingual"
raw = "https://huggingface.co/datasets/AtomicChat/calib-corpora/resolve/main/"
listing = json.load(urllib.request.urlopen(api))
cap, got, junk = 10 * 1024 * 1024, 0, 0
with open(sys.argv[1], "wb") as out:
    for item in listing:
        if got >= cap or not item["path"].endswith((".txt", ".jsonl")):
            continue
        data = urllib.request.urlopen(raw + item["path"]).read()
        if item["path"].endswith(".jsonl"):
            # pool jsonl: one record per line, prose lives in the text field
            lines = []
            for line in data.decode("utf-8", "replace").splitlines():
                try:
                    text = json.loads(line).get("text", "")
                except json.JSONDecodeError:
                    junk += 1
                    continue
                if text:
                    lines.append(text)
            data = ("\n".join(lines) + "\n").encode("utf-8")
        out.write(data if data.endswith(b"\n") else data + b"\n")
        got += len(data)
        print(f"  + {item['path']} ({len(data)} B)")
print(f"calib corpus: {got} bytes ({junk} unparsable lines skipped)")
PY
  mv "$CALIB_CORPUS.part" "$CALIB_CORPUS"
  fi
}

gen_types() {
  if stage_done "$TTS"; then return; fi
  log "generating tensor_types.txt from the source header"
  python3 "$GEN" --gguf "$SRC" --recipe "$RECIPE" --out "$TTS.part" && mv "$TTS.part" "$TTS"
}

build_imatrix() {
  if stage_done "$IMX"; then return; fi
  wait_ram
  log "imatrix over the calibration corpus (hours; progress is in the log)"
  "$LLAMA_BIN/llama-imatrix" -m "$SRC" -f "$CALIB_CORPUS" -o "$IMX.part" \
      -c 4096 -t "$THREADS" && mv "$IMX.part" "$IMX"
}

quantize_one() { # out type
  if stage_done "$1"; then return; fi
  wait_ram
  log "quantizing $2 -> $(basename "$1")"
  "$LLAMA_BIN/llama-quantize" --imatrix "$IMX" --tensor-type-file "$TTS" \
      --threads "$THREADS" "$SRC" "$1.part" && mv "$1.part" "$1"
}

quantize_all() {
  quantize_one "$AD_OUT" recipe || return 1
  # stock comparators: same BF16, same imatrix, classic single target type
  if ! stage_done "$STOCK_IQ2"; then
    wait_ram
    "$LLAMA_BIN/llama-quantize" --imatrix "$IMX" \
        --token-embedding-type IQ2_XS --threads "$THREADS" \
        "$SRC" "$STOCK_IQ2.part" IQ2_XS && mv "$STOCK_IQ2.part" "$STOCK_IQ2"
  fi
  if ! stage_done "$STOCK_Q4"; then
    wait_ram
    "$LLAMA_BIN/llama-quantize" --imatrix "$IMX" \
        --threads "$THREADS" \
        "$SRC" "$STOCK_Q4.part" Q4_K_M && mv "$STOCK_Q4.part" "$STOCK_Q4"
  fi
}

ple_gate() {
  log "PLE integer-tensor integrity gate (verify_export.py)"
  python3 "$TOOLKIT/scripts/verify_export.py" --base "$SRC" --export "$AD_OUT"
}

kld_one() { # model
  "$LLAMA_BIN/llama-perplexity" -m "$1" -f "$EVAL_CORPUS" \
      --kl-divergence "$REF_LOGITS" 2>&1 | tee "$1.kld.log" | tail -3
}

kld_compare() {
  if ! stage_done "$REF_LOGITS"; then
    wait_ram
    log "BF16 reference logits base for KLD (heavy; runs once)"
    "$LLAMA_BIN/llama-perplexity" -m "$SRC" -f "$EVAL_CORPUS" \
        --kl-divergence-base "$REF_LOGITS" || return 1
  fi
  for m in "$AD_OUT" "$STOCK_IQ2" "$STOCK_Q4"; do
    if [ ! -s "$m.kld.log" ]; then
      wait_ram
      log "KLD: $(basename "$m")"
      kld_one "$m" || exit 1
    fi
  done
  log "KLD summary (mean per model):"
  grep -H "Final estimate" "$AD_OUT.kld.log" "$STOCK_IQ2.kld.log" "$STOCK_Q4.kld.log" 2>/dev/null || \
    grep -H "mean" "$AD_OUT.kld.log" "$STOCK_IQ2.kld.log" "$STOCK_Q4.kld.log"
}

mkdir -p "$WORK"
log "stage 1: corpora"; fetch_corpora
log "stage 2: tensor type map"; gen_types
log "stage 3: imatrix"; build_imatrix || exit 1
log "stage 4: quantize (AD recipe + stock IQ2_XS + stock Q4_K_M)"; quantize_all || exit 1
log "stage 5: PLE integrity gate"; ple_gate || exit 1
log "stage 6: KLD comparison"; kld_compare || exit 1
log "done"
