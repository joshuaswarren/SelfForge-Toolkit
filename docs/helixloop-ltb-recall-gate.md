# HelixLoop Local-LTB + Multi-Needle NTK-4k recall gate

Workbook Entry #71 / HelixLoop (arXiv:2612.24497) scaffolding for Gen-6
LoopRes and LT2 eval loops.

## Local-LTB residual gate

`scripts/helixloop_ltb.py`:

- `LocalLTBResidualGate` — per-channel cross-loop gate with zero-init `proj`,
  so `out == loop_out` before training (`out = loop_out + proj([prev, out]) * delta`).
- `HelixLoopedLayer` — wraps `lt2.TransformerBlock` with a gate after each loop.
- `HelixLoopedTransformerHybrid` — stem/head hybrid matching `lt2.py`.
- `GlmLoopDampGate` — GLM-5.4's scalar gate over a parameterless RMSNorm.
  `HelixLoopedLayer(..., damp=True, residual=False)` has one per cycle, as the
  checkpoint does, and starts each at a `1/n_loops` mix.
- `two_bank_view` — GLM-5.4's single softmax over two banks: the first cycle's
  KV, and the current cycle's KV cut to the last `window` tokens, the current one
  included (`HelixLoopedLayer(..., window=128)`). Both banks keep the causal mask.

## 4-key Multi-Needle / NTK-4k regression gate

`scripts/loopres_recall_gate.py`:

- Builds a **4096-token** fixture with **four** keyed slots (`build_multi_needle_ntk4k_fixture`).
- `recall_regression_gate` — fail-closed receipt (`loopres-recall-gate/1`) if any
  per-key hit regresses vs baseline.
- No Hugging Face downloads; synthetic ids only.
- In the default prompt every value is its key plus 10, so a model that has
  learned the pattern scores 4 of 4 without reading the context.
  `shuffle_values=True` closes that. It is not the default because saved
  receipts are compared by the hash of the default prompt.

```bash
python3 scripts/loopres_recall_gate.py demo
python3 scripts/loopres_recall_gate.py check \
  --baseline baseline.json --candidate candidate.json
```

Wire into Gen-6 LoopRes/LT2 eval: run probe on incumbent + candidate, attach
receipt from `check` before merging adapter checkpoints.
