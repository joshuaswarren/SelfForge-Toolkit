#!/usr/bin/env bash
# Build both quants on a trusted Mac Studio and keep only logs/manifests in evidence.
# Usage: gen83_12b_dense_quant_ci.sh ADAPTER_DIR WORK_PARENT EVIDENCE_DIR
set -euo pipefail
umask 077

if [[ $# != 3 ]]; then
    echo "usage: $0 ADAPTER_DIR WORK_PARENT EVIDENCE_DIR" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
adapter=$(cd "$1" && pwd)
parent=$(cd "$2" && pwd)
mkdir -p "$3"
evidence=$(cd "$3" && pwd)
[[ -z $(ls -A "$evidence") ]] || { echo 'Evidence directory must be empty' >&2; exit 2; }
export PATH="/opt/homebrew/bin:$PATH"

python=/opt/homebrew/bin/python3.13
llama_commit=7b923e60af99239b876f33c192b736623ab573cf
receipt="$root/data/receipts/gen83_12b_dense_forge_receipt.json"
[[ -f "$adapter/adapter_model.safetensors" && -f "$adapter/adapter_config.json" ]]
PYTHONPATH="$root/scripts" "$python" -c 'from gen83_12b_dense_smoke import studio_model; print(studio_model())'
llama-server --version >"$evidence/llama-version.log" 2>&1
grep -Fq "commit ${llama_commit:0:9})" "$evidence/llama-version.log"
# Base and fused BF16 weights coexist, then base space is reused for GGUF conversion.
available_kib=$(df -Pk "$parent" | awk 'NR == 2 {print $4}')
if (( available_kib < 51 * 1024 * 1024 )); then
    echo "At least 51 GiB free is required (available: $available_kib KiB)" >&2
    exit 1
fi
work=$(mktemp -d "$parent/g54-quant.XXXXXXXX")
# The runner owns and cleans RUNNER_TEMP; free bulky intermediate files early.
cd "$work"
export HF_HOME="$work/hf-cache"
export TOKENIZERS_PARALLELISM=false

log_run() {
    local step=$1
    shift
    echo "==> $step"
    if ! "$@" >"$evidence/$step.log" 2>&1; then
        tail -c 12000 "$evidence/$step.log" >&2
        exit 1
    fi
}

uv venv --python "$python" .venv
py="$work/.venv/bin/python"
log_run dependencies uv pip install --python "$py" 'mlx==0.33.0' 'mlx-vlm==0.8.6' \
    'torch==2.16.0' 'transformers==5.27.1' 'peft==0.22.0' 'huggingface-hub==2.9.0'
mkdir llama
curl --fail --silent --show-error --location --retry 3 \
    "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$llama_commit" | tar -xz --strip-components=1 -C llama
log_run gguf-dependency uv pip install --python "$py" ./llama/gguf-py
uv pip freeze --python "$py" >"$evidence/python-versions.log"
repo=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["base_model"]["repo"])' "$receipt")
revision=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["base_model"]["revision"])' "$receipt")
log_run base-download .venv/bin/hf download "$repo" --revision "$revision" --local-dir base \
    --include '*.safetensors' --include '*.json' --include '*.jinja' --max-workers 4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
log_run merge "$py" "$root/scripts/gen83_12b_dense_merge.py" \
    --receipt "$receipt" --base base --adapter "$adapter" --output fused
rm -- base/*.safetensors
log_run mlx-build .venv/bin/mlx_vlm.convert --hf-path fused --mlx-path mlx-4bit \
    --quantize --q-bits 4 --q-group-size 64
log_run mlx-smoke "$py" "$root/scripts/gen83_12b_dense_smoke.py" mlx mlx-4bit \
    --receipt "$evidence/mlx-inference.json"
log_run gguf-convert "$py" llama/convert_hf_to_gguf.py fused --outfile model-bf16.gguf \
    --outtype bf16 --model-name SelfForge-12B-Dense-Gen8.3
rm -- fused/*.safetensors
log_run gguf-build llama-quantize model-bf16.gguf model-Q4_K_M.gguf Q4_K_M 4
rm -- model-bf16.gguf
log_run gguf-smoke "$py" "$root/scripts/gen83_12b_dense_smoke.py" gguf model-Q4_K_M.gguf \
    --receipt "$evidence/gguf-inference.json"

# Hash the exact model files exercised above, without publishing model weights.
PYTHONPATH="$root/scripts" "$py" - "$receipt" "$evidence" "$llama_commit" <<'PY'
import json
import os
import sys
from pathlib import Path

from gen83_12b_dense_merge import sha256

source, evidence, commit = sys.argv[1:]
forge = json.loads(Path(source).read_text())
out = Path(evidence)


def manifest(paths):
    return [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in paths]


mlx_files = sorted(p for p in Path("mlx-4bit").iterdir() if p.is_file() and p.name != "README.md")
receipt = {
    "schema": "selfforge-gen83-12b-dense-quant-smoke/1",
    "forge_job_id": forge["forge_job_id"],
    "adapter_sha256": forge["checkpoint"]["adapter_model_safetensors_sha256"],
    "base_model": forge["base_model"],
    "forge_receipt_sha256": sha256(Path(source)),
    "toolkit_commit": os.getenv("TOOLKIT_REF"),
    "llama_cpp_commit": commit,
    "actions_run": os.getenv("GITHUB_RUN_ID"),
    "actions_repository": os.getenv("GITHUB_REPOSITORY"),
    "quants": {
        "mlx": {"recipe": "4-bit affine, group size 64", "files": manifest(mlx_files)},
        "gguf": {"recipe": "BF16 to Q4_K_M (text)", "files": manifest([Path("model-Q4_K_M.gguf")])},
    },
}
for backend, quant in receipt["quants"].items():
    quant["inference"] = json.loads((out / f"{backend}-inference.json").read_text())
    quant["build_exit_code"] = 0
(out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
PY
