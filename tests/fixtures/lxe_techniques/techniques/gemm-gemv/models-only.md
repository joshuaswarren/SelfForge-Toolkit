---
id: models-only
name: Row-split GEMV for narrow outputs
category: gemm-gemv
summary: Split output rows across workgroups when the matrix is too narrow to fill the device.
models:
  - Example-7B
---

## What it does

Uses one workgroup per row group so narrow projections still occupy every compute unit.
