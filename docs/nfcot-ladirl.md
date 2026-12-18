# NF-CoT + LaDi-RL: KV-cache-native latent reasoning RL

Audit of the two ICLR 2027 submissions fused in `scripts/nfcot.py`
(CROSS-POLLINATION-WORKBOOK Entry #56).

- **NF-CoT** (Tu, Fu, Yu, Tang, Kang, Qin, Zhang, Gu — UPenn/UCSD/Meta,
  [arXiv:2606.06447](https://arxiv.org/abs/2606.06447)): a TARFlow/STARFlow
  normalizing flow inside the LLM. Continuous thoughts are modeled by an
  autoregressive diagonal Gaussian on the backbone's own causal stream —
  exact likelihood, probabilistic sampling, standard KV cache. Reports pass@k
  gains over explicit CoT and diffusion-latent baselines on code generation,
  with latent GRPO that does not collapse pass@k.
- **LaDi-RL** (Kang, Zhang, Kuang, Ma, Qin — UCSD,
  [arXiv:2602.01705](https://arxiv.org/abs/2602.01705)): GRPO over a latent
  diffusion reasoner plus a complementary text policy, with N×M rollouts and
  repulsive-KDE diversity guidance. Prevents the entropy collapse of
  token-level RL.

## Ported

All pure tensor math, covered by `tests/test_nfcot.py`.

| Pattern | Source | Function |
|---|---|---|
| Causal affine MetaBlock, `u_i = e_i·exp(a_i) + b_i`, `(a_i,b_i)=g(e_{<i},ctx)` — dim 0 gets `(a_0,b_0)=g(ctx)` from a dedicated ctx head (MADE degrees ≥ 0 leave it no hidden inputs), triangular Jacobian, zero-init identity map | NF-CoT Method/Architecture | `CausalAffineBlock` |
| Stack of blocks `u = F_θ(e; q)` | NF-CoT Architecture | `MetaFlow` |
| Diagonal-Gaussian head on the causal hidden stream, exact `log p(u_i|q,u_{<i})`, stochastic left-to-right sampling | NF-CoT Eq. 1, Inference | `NFHead` |
| Exact change-of-variables `log p(e|q) = log p(u|q) + log|det J|` | NF-CoT Eq. 2 | `thought_log_likelihood` |
| Unified supervised objective + TarFlow target jitter | NF-CoT Eq. 4, Learning | `supervised_loss` |
| Decoder-marginalized mean reward `R̄_n` → latent advantage; within-latent `A_{n,m}` → text advantage | LaDi-RL Latent Diffusion Policy, Text Policy | `ladi_advantages` |
| Latent GRPO clip over positions (= diffusion steps in the fused map) | LaDi-RL Eq. (grpo) | `ladi_latent_loss` |
| Text GRPO clip, asymmetric `ε_x^l/ε_x^h` | LaDi-RL Text Policy | `ladi_text_loss` |
| Joint loss `α·L_latent + (1-α)·L_text` | LaDi-RL final objective | `ladi_joint_loss` |
| Repulsive-KDE kernel-gradient force `F = Σ 2(1−d²/2σ²)e^{−d²/2σ²}(z_n−z_n')`: repulsive below √2·σ, sign flips beyond it; median bandwidth, pairwise-antisymmetric | LaDi-RL Diversity Guidance | `repulsion_force` |
| Time anneal `γ_t = γ_max·t/K` | LaDi-RL Diversity Guidance | `anneal_gamma` |
| Group sampling + annealed repulsion per position | fused mapping | `repulsive_nf_sample` |

## The fusion map

LaDi-RL runs its RL on diffusion transitions `t = K … 0`; NF-CoT has no
diffusion — a thought of length K is generated autoregressively in K steps.
The module maps denoising step `t` to latent position `i` via `t = K - i`,
which keeps both the GRPO-per-step structure and the anneal direction
(early positions repel hardest) exactly as LaDi-RL specifies.

## Not ported

- **The CoT encoder** that produces the `e` target: NF-CoT pretrains and
  freezes it; that's a training-pipeline piece, not module math.
- **The two-stage curriculum** (freeze backbone, align `e→u`, unfreeze):
  scheduler policy, belongs to the trainer.
- **ODE→SDE conversion and CPS sampling** (FlowGRPO): only needed when the
  latent policy is a diffusion model. The NF head's per-position Gaussian is
  already a stochastic policy step — the fusion's point.
- **Dual-path variant**: ablation-only in the paper; the unified single
  backbone stream is the architecture worth porting.
- **KV-cache reuse** is a design property, not code here: the head maps the
  per-position hidden state to `(μ, σ)`, so any backbone that produces those
  states causally reuses its standard decode loop and cache.
  `test_head_reads_only_its_own_position` pins the head's per-position read;
  the causal contract itself lives in the backbone, outside this module.
