# modelopt-fast-moe

- Upstream: https://github.com/AEON-7/modelopt-fast-moe
- Vendored at commit: 9ded885 (main, 2026-12-19)
- License: Apache-2.0 (LICENSE in this directory; full text also at data/apache-2.0.txt)
- Why vendored: VRAM-adaptive batched `forward_loop` for
  `modelopt.torch.quantization` — batches calibration samples under a
  fitted VRAM model and halves the batch on OOM. SelfForge uses it for
  NVFP4/AWQ calibration of MoE builds (see `scripts/calibrate_nvfp4_moe.py`).
- Local edits: none. Files under `src/` and `test_adaptive_bs.py` are
  byte-identical to the upstream commit.
