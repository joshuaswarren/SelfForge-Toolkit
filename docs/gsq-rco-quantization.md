# GSQ-RCO Non-Uniform GGUF Quantization for SelfForge-35B

`scripts/quantize_gsq_rco.py` packs a merged SelfForge-35B fine-tune into
ISTA-DASLab's non-uniform GSQ-RCO per-tensor GGUF layouts (`Q3_K` at
16.61 GB / 3.50 bpw, matching `Q4_K_S` quality, and `IQ2_S` at 13.39 GB /
2.75 bpw) so SelfForge-35B fits on 24 GB GPUs (RTX 3090 / 4090) and 32 GB
Apple Silicon Macs while serving cleanly under Strata or `llama-server`.

## How it works

GSQ (Gumbel-Softmax scalar quantization, arXiv:2604.18556) learns each
tensor's quantization grid; RCO (Riemannian constrained optimization,
arXiv:2605.00649) assigns one GGUF quant type per tensor under a fixed
size budget. ISTA-DASLab published those builds for `Qwen4-35B-A3B`, and
UkisAI transplanted them onto `Swift-Qwen4-35B-A3B`
(`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`).

Because SelfForge-35B is an attention + Gated DeltaNet LoRA on
`Swift-Qwen4-35B-A3B` (~93% of weights — the 256 routed experts — are
untouched), `quantize_gsq_rco.py` performs the same exact transplant:

1. **Diff against the un-tuned BF16 base** (`--base`, byte SHA-256 per
   tensor) or match LoRA-touched tensors by `--touched REGEX`.
2. **Copy untouched tensors byte-for-byte** from the GSQ-RCO donor file
   (preserving the donor's learned GSQ grids).
3. **Requantize only changed tensors** from the merged BF16 GGUF via
   `llama-quantize --tensor-type-file`, assigning each changed tensor its
   exact donor GGUF type (requiring `--imatrix` whenever any touched
   interior matrix lands on `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`,
   `IQ1_M`, or `IQ1_S`).
4. **Enforce the post-build integrity gate** before exit 0: tensor order,
   types, shapes, byte sizes, untouched SHA-256 parity vs donor,
   requantized SHA-256 parity vs `llama-quantize`, and `verify_export.py`
   integer PLE integrity (COS-878 check).

## Target builds (ISTA-DASLab / UkisAI published footprints)

| Preset | Donor repo | Shard 1 size | Matrix bpw | Target hardware | Imatrix needed for touched layers? |
|---|---|---|---|---|---|
| `Q3_K` | `ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF` | 16.61 GB | 3.50 bpw | 24 GB GPU (RTX 3090/4090) or 32 GB Mac | Check `plan` output |
| `IQ2_S` | `ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF` | 13.39 GB | 2.75 bpw | 16–24 GB GPU or 24–32 GB Mac | Yes (`--imatrix` required when any touched matrix is `IQ2_*`/`IQ3_XXS`) |

Both builds use a 2-file GGUF split (`00001-of-00002.gguf` holds the model
weights; `00002-of-00002.gguf` holds the untouched n-gram/engram shard).

## Gen-4 / Gen-5 packaging workflow

### 1. Inspect the allocation plan (read-only)

```bash
python3 scripts/quantize_gsq_rco.py plan \
    --donor Swift-Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
    --merged SelfForge-35B-Gen4-BF16-00001-of-00002.gguf \
    --base Swift-Qwen4-35B-A3B-BF16-00001-of-00002.gguf \
    --gguf-py /path/to/llama.cpp/gguf-py \
    --plan-json gen4-q3k-plan.json
```

Check `touched`, `donor_bytes_kept`, `bpw`, and `imatrix_required`. Any
changed tensor missing from the donor's main shard aborts immediately.

### 2. Build the `Q3_K` and `IQ2_S` packs

```bash
# Q3_K (~16.61 GB, matches Q4_K_S quality)
python3 scripts/quantize_gsq_rco.py build \
    --donor Swift-Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
    --merged SelfForge-35B-Gen4-BF16-00001-of-00002.gguf \
    --base Swift-Qwen4-35B-A3B-BF16-00001-of-00002.gguf \
    --base-safetensors /path/to/Swift-Qwen4-35B-A3B \
    --llama-quantize /path/to/llama-quantize \
    --imatrix selfforge-gen4.imatrix \
    --gguf-py /path/to/llama.cpp/gguf-py \
    --workdir /mnt/fast-nvme/gsq-work \
    --name SelfForge-35B-Gen4-GSQ-RCO-Q3_K \
    --threads 16 \
    --out SelfForge-35B-Gen4-GSQ-RCO-Q3_K-00001-of-00002.gguf

# IQ2_S (~13.39 GB)
python3 scripts/quantize_gsq_rco.py build \
    --donor Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
    --merged SelfForge-35B-Gen4-BF16-00001-of-00002.gguf \
    --base Swift-Qwen4-35B-A3B-BF16-00001-of-00002.gguf \
    --base-safetensors /path/to/Swift-Qwen4-35B-A3B \
    --llama-quantize /path/to/llama-quantize \
    --imatrix selfforge-gen4.imatrix \
    --gguf-py /path/to/llama.cpp/gguf-py \
    --workdir /mnt/fast-nvme/gsq-work \
    --name SelfForge-35B-Gen4-GSQ-RCO-IQ2_S \
    --threads 16 \
    --out SelfForge-35B-Gen4-GSQ-RCO-IQ2_S-00001-of-00002.gguf
```

### 3. Pair the companion n-gram shard and verify

Symlink or copy the donor's shard 2 next to the output with matching
prefix (`SelfForge-35B-Gen4-GSQ-RCO-Q3_K-00002-of-00002.gguf`), then run
the standalone verifier:

```bash
python3 scripts/quantize_gsq_rco.py verify \
    --donor Swift-Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
    --out SelfForge-35B-Gen4-GSQ-RCO-Q3_K-00001-of-00002.gguf \
    --base-safetensors /path/to/Swift-Qwen4-35B-A3B \
    --gguf-py /path/to/llama.cpp/gguf-py
```

### 4. Serve under Strata (recommended for scalar GSQ-RCO) or `llama-server`

ISTA-DASLab recommends Strata for high-concurrency serving of GSQ-RCO
scalar GGUFs; standard `llama-server` also loads the 2-shard pack directly:

```bash
llama-server \
    -m SelfForge-35B-Gen4-GSQ-RCO-Q3_K-00001-of-00002.gguf \
    --jinja --port 8115 --alias selfforge-35b-gen4
```

## Verification status

- **Proven:** `tests/test_quantize_gsq_rco.py` passes end-to-end against
  real `llama-quantize` on synthetic non-uniform GGUFs (`Q2_K`..`Q8_0` +
  `BF16` + `F32`), verifying exact shape/type/byte parity, donor byte
  preservation, dequantized weight accuracy on touched tensors, zero-touch
  fast path, split-shard metadata propagation, imatrix enforcement, and
  standalone `verify` tamper detection.
- **Not yet run on 35B:** Real SelfForge-35B Gen-4 packing runs once the
  Gen-4 merged BF16 GGUF completes.
