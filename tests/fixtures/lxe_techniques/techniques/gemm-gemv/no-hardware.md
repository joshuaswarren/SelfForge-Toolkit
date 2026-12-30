---
id: no-hardware
name: Fused bias epilogue
category: gemm-gemv
summary: Apply the bias add inside the GEMM epilogue instead of a separate elementwise pass.
---

## How it works

The accumulator is still in registers when the bias is added, so the output is written once.
