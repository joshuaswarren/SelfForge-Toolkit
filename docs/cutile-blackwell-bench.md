# cuTile-rs Blackwell reference-kernel benchmark stub (Workbook #246)

`scripts/cutile_blackwell_bench.py` pins the contract for a future
[NVIDIA/cuda-rust](https://github.com/NVIDIA/cuda-rust) `cutile-rs` runner on
`sm_120` and `sm_121`. It is deliberately weight-free: no model download,
checkpoint, or inference server is involved.

```bash
python3 scripts/cutile_blackwell_bench.py --emit-plan
python3 scripts/cutile_blackwell_bench.py --arch sm_121 --selfcheck
```

The JSON plan fixes the reference kernel and acceptance gates:

- `safe_gemm_sol`, tile shape `128 x 128 x 64`;
- zero spill stores/loads (the `LOCAL:0` contract);
- cuBLASLt parity with absolute and relative tolerance `0.01`;
- per-target cubin / Tile IR visibility for both `sm_120` and `sm_121`.

A real GPU runner must emit the coreglass receipt kinds
`cuda-xray-tile-ir/1` and `cuda-xray-safe-kernel/1`. The stub itself reports
`status: stub` and `runner.implemented: false`; it does not claim a compile,
parity result, GFLOP/s, or percentage of cuBLASLt.
