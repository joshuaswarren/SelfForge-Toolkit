# WaveMuon wave-damped spectral-orthogonal optimizer (workbook #286)

`scripts/wave_muon.py` is a clean-room PyTorch optimizer adapter for the LoRA
and full-parameter post-training loops (`scripts/preference_train.py
--optimizer wave-muon`). No reference code copied.

## Mechanism

Every 2D non-embed parameter takes a Muon-style step with a wave-damping
filter on the update signal:

```
m       = beta * m + (1 - beta) * g      # EMA momentum        (beta = 0.95)
x       = beta * m + (1 - beta) * g      # Nesterov lookahead
O       = ns5(x)                         # quintic Newton-Schulz polar factor
kappa   = <O, c_prev>_F / ||c_prev||_F   # amplitude along the pre-step carrier
u       = kappa_+ * c_hat + (1 - zeta) * (perp + kappa_- * c_hat)
carrier = rho * carrier + (1 - rho) * O  # wave EMA            (rho = 0.9)
W      *= 1 - lr * alpha_asp * wd        # decoupled weight decay
W      -= lr * alpha_asp * u             # alpha_asp = sqrt(max(1, rows/cols))
```

The sequence of orthogonalized steps `O_t` behaves like a sampled wave. The
carrier `c` is its low-frequency component; each step splits `O` against the
carrier from *before* this step:

- **Carrier-aligned component** (`kappa_+`) — coherent gradient progress —
  survives whole.
- **Oscillatory residual** (`perp`) and **carrier reversals** (`kappa_-`,
  e.g. alternating gradients where `O_t ≈ -O_{t-1}`) are damped by
  `1 - zeta` (`zeta = 0.5` default).

The split is an orthogonal decomposition, so `||u||_F <= ||O||_F` for every
`zeta` in `[0, 1]`: damping can only shrink a step, never amplify one.
`zeta = 0` recovers undamped Muon exactly (early return, bitwise).

## Companion 1D parameters

1D parameters plus `embed_tokens` / `lm_head` stay on a step-clocked AdamW
companion (`betas=(0.90, 0.95)`, bias-corrected, decoupled `companion_wd`),
matching the `rc_muon.py` partition.

## Checkpointing

`state_dict()` / `load_state_dict()` are keyed by parameter name, so
optimizer state round-trips through `torch.save` without `id()` addresses
leaking into the file. Loading a checkpoint with unknown names or mismatched
shapes raises `ValueError`; managed params missing from a non-empty group
warn and start fresh.

## Tests

`tests/test_wave_muon.py` (19 tests, ~40 s CPU): spectral flattening bounds,
the contraction invariant, alternating-gradient damping vs. coherent
full-step, degenerate-gradient finiteness (zero / ±1e30), bitwise
determinism, `torch.save` checkpoint round-trip, the LoRA/full-param/embed
partition, and quadratic + LoRA-factorization convergence. Wiring is covered
in `tests/test_preference_train.py` (`--optimizer wave-muon` with LoRA and
`--lora 0` full-param end-to-end).
