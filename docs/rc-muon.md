# RC-Muon data-clocked optimizer wrapper (workbook #190)

`scripts/rc_muon.py` is a clean-room Python/PyTorch wrapper for the RC-Muon
clock of *RC-Muon: Submodule Data-Clocked Spectral Orthogonal Optimization for
Non-Stationary Dynamic-Token Models* (mikan-919, Zenodo
[10.5281/zenodo.25423793](https://doi.org/10.5281/zenodo.25423793); reference
implementation [mikan-919/galois](https://github.com/mikan-919/galois),
MIT/Apache-2.0). It is written from the paper's equations, not a port of the
Rust/CUDA kernels.

## Clock

For every 2D polar matrix `k` with `M[k]` active supervision tokens this step:

```
dtau_k   = clamp(M[k] / M_ref, 1e-3, 64)       # 0 when M[k] == 0
tau_k   += dtau_k
beta_1,t = beta_2,t = beta_ref ** dtau_k       # beta_ref = 0.95
b_c,t    = 1 - beta_ref ** tau_k               # telescoping denominator
mu_k     = sqrt(dtau_k)  [adaptation]  or  1.0 [retention]
W_k     *= 1 - lr * alpha_asp * wd * dtau_k    # per-token decoupled WD
```

- The clock is driven by active tokens, so variable-length SFT / RLVR steps
  keep the same token horizon and bias correction regardless of how the
  batch is partitioned (`beta_a * beta_b == beta_{a+b}`).
- `M[k] == 0` is an idle MoE expert: the matrix is skipped outright — no
  momentum, no Newton-Schulz, no weight decay (0 FLOPs, 0 WD).
- `mu="one"` keeps the polar update magnitude constant (continual retention);
  `mu="sqrt"` scales it by `sqrt(dtau_k)` (adaptation).

## Companion 1D parameters

1D parameters, plus `embed_tokens` / `lm_head` (a 2D table whose rows are the
vocabulary), are never data-clocked. They stay on the step-clocked companion:
`beta_1D = beta_ref_1D ** kappa_1D`, `b_c = 1 - beta_ref_1D ** (kappa_1D * t)`,
`lr * sqrt(kappa_1D)`, `wd * kappa_1D`, with the causal running mean
`kappa_1D = tau_1D / t`. At `kappa_1D == 1` the companion is plain AdamW
(`betas=(0.90, 0.95)`). Passing a token count for one raises `ValueError`.

## M_ref calibration

`M_ref` is the calibration anchor: `calibrated_m_ref(B_cal, L_cal)` (dense),
or `top_k=K, num_experts=E` for one of `E` Top-K MoE experts (`K/E` of that).
Passing no `m_ref` warns `MRefCalibrationWarning` (a mis-anchored `M_ref`
degrades BPB), and the first step anchors it to the first batch (dtau = 1).

## Usage

```python
from rc_muon import RCMuon, calibrated_m_ref

opt = RCMuon(model.named_parameters(), m_ref=calibrated_m_ref(batch=8, seq=4096),
             lr=2e-2, wd=0.05, mu="sqrt")
for step_batch in loader:
    loss.backward()
    opt.step(active_tokens={"layers.0.attn_q.weight": 32768, "experts.3.w": 0})
```
