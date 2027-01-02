#!/usr/bin/env bash
# Build both Gen-8.3 35B-A3B quants on a trusted Mac Studio and keep only
# logs/manifests in evidence. The fused BF16 checkpoint never fits beside the
# base twice, so base and fused weights are freed as soon as each step no
# longer needs them. Usage:
# gen83_35b_a3b_quant_ci.sh ADAPTER_DIR WORK_PARENT EVIDENCE_DIR EXPECTED_CHECKPOINT_TAG
set -euo pipefail
umask 077

if [[ $# != 4 ]]; then
    echo "usage: $0 ADAPTER_DIR WORK_PARENT EVIDENCE_DIR EXPECTED_CHECKPOINT_TAG" >&2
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
receipt="$root/data/receipts/gen83_35b_a3b_forge_receipt.json"
# Compare the independently pinned tag and check the staged checkpoint before
# downloading a base model, fusing weights, or invoking either quantizer.
version_tag=$("$python" "$root/scripts/gen83_35b_a3b_manifest.py" preflight \
    --forge-receipt "$receipt" --adapter-dir "$adapter" --expected-tag "$4")
PYTHONPATH="$root/scripts" "$python" -c 'from gen83_35b_a3b_smoke import studio_model; print(studio_model())'
llama-server --version >"$evidence/llama-version.log" 2>&1
grep -Fq "commit ${llama_commit:0:9})" "$evidence/llama-version.log"
# The download, the fused BF16 checkpoint and the BF16 GGUF are each ~106 GiB;
# every one is deleted the moment the next step no longer needs it, but the
# merge and the GGUF conversion each need base+fused (or fused+bf16) alive.
available_kib=$(df -Pk "$parent" | awk 'NR == 2 {print $4}')
if (( available_kib < 230 * 1024 * 1024 )); then
    echo "At least 230 GiB free is required (available: $available_kib KiB)" >&2
    exit 1
fi
work=$(mktemp -d "$parent/g54-quant.XXXXXXXX")
# The runner owns and cleans RUNNER_TEMP; free bulky intermediate files early.
cd "$work"
export HF_HOME="$work/hf-cache"
export TOKENIZERS_PARALLELISM=false
# uv's default hardlink mode silently drops files on some external volumes;
# the venvs must be complete wherever this runs.
export UV_LINK_MODE=copy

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
# mlx-vlm 0.7.1 is the last release with the native qwen4_exp stack the 35B
# checkpoint needs; the merge leg pins the Forge trainer's torch stack.
log_run dependencies uv pip install --python "$py" 'mlx==0.32.2' 'mlx-vlm==0.7.1' \
    'torch==2.16.0' 'transformers==5.27.1' 'peft==0.22.0' 'huggingface-hub==2.9.0'
mkdir llama
curl --fail --silent --show-error --location --retry 3 \
    "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$llama_commit" | tar -xz --strip-components=1 -C llama
log_run gguf-dependency uv pip install --python "$py" ./llama/gguf-py
uv pip freeze --python "$py" >"$evidence/python-versions.log"
log_run base-download .venv/bin/hf download Qwen/Qwen4-35B-A3B \
    --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 --local-dir base \
    --include '*.safetensors' --include '*.json' --max-workers 4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
log_run merge "$py" "$root/scripts/gen83_35b_a3b_merge.py" \
    --receipt "$receipt" --base base --adapter "$adapter" --output fused
# The base weights are only needed for the merge; free them before the quants.
rm -- base/*.safetensors
# The conversion runs on CPU: quantizing/saving the multi-GiB PLE shard issues
# one Metal command buffer longer than the GPU watchdog allows
# (kIOGPUCommandBufferCallbackErrorTimeout), and unified memory makes the CPU
# path free. The smoke loads the finished quant on GPU itself.
log_run mlx-build env PYTHONPATH="$root/scripts" "$py" -c '
import mlx.core as mx
mx.set_default_device(mx.cpu)
from gen83_35b_a3b_smoke import apply_qwen4_mlx_compat
apply_qwen4_mlx_compat()
from mlx_vlm.convert import convert
convert(hf_path="fused", mlx_path="mlx-4bit", quantize=True, q_group_size=64, q_bits=4)
'
log_run mlx-smoke "$py" "$root/scripts/gen83_35b_a3b_smoke.py" mlx mlx-4bit \
    --receipt "$evidence/mlx-inference.json"
log_run gguf-convert "$py" llama/convert_hf_to_gguf.py fused --outfile model-bf16.gguf \
    --outtype bf16 --model-name "SelfForge-${version_tag}"
# The fused BF16 shards are only needed for the GGUF conversion.
rm -- fused/*.safetensors
log_run gguf-build llama-quantize model-bf16.gguf model-Q4_K_M.gguf Q4_K_M 4
rm -- model-bf16.gguf
log_run gguf-smoke "$py" "$root/scripts/gen83_35b_a3b_smoke.py" gguf model-Q4_K_M.gguf \
    --expected-model-name "SelfForge-${version_tag}" \
    --receipt "$evidence/gguf-inference.json"

# Hash the exact model files exercised above, bind checkpoint version tags,
# emit SHA256SUMS + VERSION_TAG + receipt.json, and verify all digests.
"$py" "$root/scripts/gen83_35b_a3b_manifest.py" build \
    --forge-receipt "$receipt" \
    --mlx-dir "$work/mlx-4bit" \
    --gguf-file "$work/model-Q4_K_M.gguf" \
    --mlx-inference "$evidence/mlx-inference.json" \
    --gguf-inference "$evidence/gguf-inference.json" \
    --evidence-dir "$evidence" \
    --llama-commit "$llama_commit" \
    --work-root "$work"
