# Offline A/B Receipt: Delightful Policy Gradient vs Standard PG

Reproducible offline evaluation of `scripts/delight.py` (Osband,
arXiv:2603.14608) against both unscaled Standard Policy Gradient
(`pg_loss`, $w = 1.0$) and a scale-matched Standard PG control
(`dg_pg_loss` at the hedonic limit $\eta = 10^6$, $w = 0.5$) on **960
real recorded SelfForge OptBench-v4 kernel rollouts** across 60 tasks
and 15 kernel families (`Gen-3.2`, `Gen-3.3`, `Gen-3.3.1`, `Gen-3.4`).

## Protocol (zero synthetic shortcuts, zero held-out leakage)

- **Reward:** Every recorded rollout is scored with
  `scripts/speedup_coverage_reward.py` (`0.1 * C + clip(log10(speedup), 0, 4)`),
  then converted to per-group GRPO advantages via
  `delight.group_advantages`. Zero-variance groups (`flat == True`) are
  dropped identically across all three arms.
- **Policy:** `TinyCodeLM` (`scripts/eval_dpg_ab.py`) — a 2-layer causal
  Transformer (`d_model=96`, 4 heads, `dim_ff=256`, `max_len=192`) over
  a Python-code vocabulary fit strictly on the training split. Warm-started
  from SFT (`6` epochs, `lr=3e-3`) so initial log-probabilities
  (`delight.per_example_logp`) reflect real kernel token surprisals.
- **Matched arms:** Identical $\theta_0$ cloned per seed (`seeds = [0, 1, 2, 3, 4]`),
  identical group ordering, `AdamW(lr=5e-4)`, `3` RL epochs, CPU
  `--threads 1` (deterministic).
- **Two leak-free splits:**
  1. **Temporal split:** Train on `Gen-3.2 + Gen-3.3 + Gen-3.3.1`
     (719 non-empty rollouts, 180 groups), evaluate strictly on
     `Gen-3.4` (237 rollouts).
  2. **Task-disjoint split:** All 4 generations split deterministically
     by `task_id` into 45 train tasks (718 rollouts, 180 groups) and 15
     strictly unseen held-out tasks (238 rollouts).

## 1. Temporal Split (`Gen-3.2/3.3/3.3.1` -> `Gen-3.4` held-out, 5 seeds)

| Metric | Base SFT ($\pi_0$) | Standard PG ($w=1$) | Standard PG/2 ($\eta=10^6$) | Delightful PG ($\eta=1.0$) | DPG vs PG (W/T/L) | DPG vs PG/2 (W/T/L) |
|---|---:|---:|---:|---:|---:|---:|
| **Held-out Win@1** | `0.8118 ± 0.0235` | `0.6000 ± 0.1200` | `0.4941 ± 0.0956` | **`0.8471 ± 0.0288`** | **5/0/0** (`+24.7 pp`) | **5/0/0** (`+35.3 pp`) |
| **Held-out Selected Reward** | `0.8742 ± 0.0177` | `0.8435 ± 0.0366` | `0.8120 ± 0.0356` | **`0.8932 ± 0.0227`** | **5/0/0** (`+0.050`) | **5/0/0** (`+0.081`) |
| **Held-out Softmax E[R]** | `0.8471 ± 0.0022` | `0.8379 ± 0.0257` | `0.8151 ± 0.0184` | **`0.8559 ± 0.0041`** | **5/0/0** (`+0.018`) | **5/0/0** (`+0.041`) |
| **Held-out Pairwise Win > Loss** | `0.6943 ± 0.0075` | `0.4302 ± 0.1347` | `0.3698 ± 0.0898` | **`0.7170 ± 0.0169`** | **5/0/0** (`+28.7 pp`) | **5/0/0** (`+34.7 pp`) |
| **Held-out Log-Prob Margin** | `+1.4669 ± 0.1822` | `-2.6233 ± 1.3314` | `-2.8548 ± 1.2513` | **`+1.8059 ± 0.2071`** | — | — |
| **Held-out Winner NLL (lower=better)** | `0.7340 ± 0.0466` | `40.7730 ± 9.8490` | `37.5882 ± 8.3195` | **`0.7719 ± 0.0201`** | **5/0/0** (`-40.00`) | **5/0/0** (`-36.82`) |
| **Mean $\|\Delta \log \pi\|$ Drift (lower)** | `0.0000` | `36.8314 ± 8.6921` | `34.0522 ± 7.4017` | **`0.2246 ± 0.0205`** | **5/0/0** (`164x` less) | **5/0/0** (`152x` less) |
| **Trajectory Grad Variance (lower)** | — | `186.71 ± 129.62` | `62.00 ± 51.21` | **`0.796 ± 0.047`** | **5/0/0** (`234x` less) | **5/0/0** (`78x` less) |
| **Fixed-$\theta_0$ Grad SNR (seed 0, $n=159$)** | — | `0.009188` | `0.009188` | **`0.032739`** | **`3.56x` higher** | **`3.56x` higher** |
| **Trajectory Grad SNR (higher)** | — | `0.00242 ± 0.00027` | `0.00244 ± 0.00020` | `0.00125 ± 0.00012` | 0/0/5 (see note) | 0/0/5 (see note) |
| **Gate Telemetry ($w_+ / w_-$ / mass)** | — | — | `0.500 / 0.500` (`50/50%`) | `0.661 / 0.316` (`69.6/30.4%`) | ESS `0.865` | — |

## 2. Task-Disjoint Split (`45` train tasks -> `15` strictly unseen tasks, 5 seeds)

| Metric | Base SFT ($\pi_0$) | Standard PG ($w=1$) | Standard PG/2 ($\eta=10^6$) | Delightful PG ($\eta=1.0$) | DPG vs PG (W/T/L) | DPG vs PG/2 (W/T/L) |
|---|---:|---:|---:|---:|---:|---:|
| **Held-out Win@1** | `0.7280 ± 0.0000` | `0.7040 ± 0.0898` | `0.6800 ± 0.0669` | **`0.7840 ± 0.0196`** | **4/0/1** (`+8.0 pp`) | **5/0/0** (`+10.4 pp`) |
| **Held-out Selected Reward** | `0.7909 ± 0.0000` | `0.7913 ± 0.0666` | `0.7755 ± 0.0319` | **`0.7915 ± 0.0199`** | — | — |
| **Held-out Softmax E[R]** | `0.7137 ± 0.0000` | `0.7638 ± 0.0382` | `0.7456 ± 0.0264` | `0.7232 ± 0.0042` | 1/0/4 (see note) | 1/0/4 (see note) |
| **Held-out Pairwise Win > Loss** | `0.6071 ± 0.0000` | `0.6167 ± 0.0618` | `0.6095 ± 0.0645` | **`0.6333 ± 0.0205`** | 2/0/3 (`+1.7 pp`, 3x lower std) | 3/0/2 (`+2.4 pp`) |
| **Held-out Winner NLL (lower=better)** | `0.7359 ± 0.0000` | `20.9386 ± 4.5437` | `25.4457 ± 4.9484` | **`0.7591 ± 0.0428`** | **5/0/0** (`-20.18`) | **5/0/0** (`-24.69`) |
| **Mean $\|\Delta \log \pi\|$ Drift (lower)** | `0.0000` | `21.1596 ± 4.7146` | `25.1155 ± 4.6636` | **`0.2163 ± 0.0208`** | **5/0/0** (`98x` less) | **5/0/0** (`116x` less) |
| **Trajectory Grad Variance (lower)** | — | `174.28 ± 218.04` | `64.40 ± 84.82` | **`0.763 ± 0.069`** | **5/0/0** (`228x` less) | **5/0/0** (`84x` less) |
| **Fixed-$\theta_0$ Grad SNR (seed 0, $n=155$)** | — | `0.008549` | `0.008549` | **`0.063416`** | **`7.42x` higher** | **`7.42x` higher** |
| **Trajectory Grad SNR (higher)** | — | `0.00232 ± 0.00038` | `0.00238 ± 0.00032` | `0.00138 ± 0.00010` | 0/0/5 (see note) | 0/0/5 (see note) |
| **Gate Telemetry ($w_+ / w_-$ / mass)** | — | — | `0.500 / 0.500` (`50/50%`) | `0.659 / 0.310` (`70.2/29.8%`) | ESS `0.863` | — |

## Honest Diagnostic Notes (including every loss & nuance)

1. **Why both PG controls collapsed while DPG improved over SFT:** Without
   a delight gate (or KL penalty), high-surprisal negative-advantage crashes
   push $\log \pi \to -\infty$ unboundedly (`winner_nll` exploded from
   `0.73` to `37.6–40.8` on temporal and `20.9–25.4` on task-disjoint).
   Crucially, `standard_pg_half` ($w = 0.5$ everywhere) collapsed just as
   severely as `standard_pg` ($w = 1.0$), proving the stability win comes
   from the **asymmetric delight gate** (`w_pos ≈ 0.66`, `w_neg ≈ 0.31`,
   ~70% positive / 30% negative gradient mass), not merely a 0.5x step size.
2. **Fixed-$\theta_0$ Gradient SNR vs Trajectory Gradient SNR:** At identical
   $\theta_0$ before any optimization drift, `standard_pg` and
   `standard_pg_half` produce **bit-identical scale-invariant SNR**
   (`0.009188` temporal, `0.008549` task-disjoint), while `delight_pg` lifts
   fixed-$\theta_0$ SNR **`3.56x`** (`0.032739`) on temporal and **`7.42x`**
   (`0.063416`) on task-disjoint. Over the full RL trajectory, however,
   trajectory-level SNR is higher for the collapsing PG arms (`0.0024` vs
   `0.0013`, `0/5` seeds for DPG) because runaway logit collapse creates a
   large coherent unidirectional drift vector across steps. Both metrics are
   reported so this distinction is explicit.
3. **Task-disjoint `softmax_expected_reward` loss (`1/0/4`):** On the
   task-disjoint split, `standard_pg` scores higher on unnormalized
   `softmax(logp)` expected reward (`0.7638` vs `0.7232`) despite losing
   `-8.0 pp` on actual `Win@1` (`70.4%` vs `78.4%`) and exploding
   `winner_nll` (`20.94` vs `0.76`). The cause is softmax temperature
   sharpening from `standard_pg`'s runaway log-prob scale (`logp_margin =
   +2.92` vs `+0.62`).
4. **Scope limit:** This is an offline A/B over a small causal Transformer
   scoring real recorded OptBench-v4 rollouts (`TinyCodeLM`, CPU); it
   validates `scripts/delight.py`'s gating math and anti-collapse behavior
   on real kernel traces, not a live 35B on-policy H200 RL run.

## 3. Companion Diagnostics on the Same 960 Real OptBench-v4 Rollouts

- **Whole-program speedup coverage (`scripts/speedup_coverage_reward.py coverage`):**
  - `Gen-3.2`: `pass_rate = 78.8%`, yet `F_1.5 = 31.7%`, `F_10 = 5.0%`,
    `speedup_median_valid = 1.30x`, `score_mean = 0.2211`.
  - `Gen-3.4`: `pass_rate = 75.8%`, yet `F_1.5 = 73.8%`, `F_10 = 32.9%`,
    `speedup_median_valid = 8.64x`, `score_mean = 0.7391` (`6.6x` higher
    `F_10` coverage hidden by flat correctness pass rate).
- **ArtRL zero-variance recovery (`scripts/artrl_rewriter.py`, target `1.5x`):**
  - `Gen-3.2`: `61.7%` zero-variance -> `20.0%` (`mixed` `38.3% -> 80.0%`,
    `26` accepted, `0` rejected by RSI-Audit).
  - `Gen-3.3`: `60.0%` zero-variance -> `28.3%` (`mixed` `40.0% -> 71.7%`,
    `20` accepted, `0` rejected).
  - `Gen-3.3.1`: `73.3%` zero-variance -> `41.7%` (`mixed` `26.7% -> 58.3%`,
    `20` accepted, `0` rejected).
  - `Gen-3.4`: `71.7%` zero-variance -> `35.0%` (`mixed` `28.3% -> 65.0%`,
    `22` accepted, `0` rejected).

## Reproduce

```bash
python3 scripts/eval_dpg_ab.py \
    --train-jsonl evalg32_v4_all.jsonl g33-eval-all.jsonl g331-eval-all.jsonl \
    --eval-jsonl g34-eval-all.jsonl \
    --seeds 0 1 2 3 4 --eta 1.0 --sft-epochs 6 --rl-epochs 3 \
    --sft-lr 3e-3 --rl-lr 5e-4 --max-len 192 --threads 1 \
    --out-json temporal.json

python3 scripts/eval_dpg_ab.py \
    --jsonl evalg32_v4_all.jsonl g33-eval-all.jsonl g331-eval-all.jsonl g34-eval-all.jsonl \
    --split-by-task --eval-frac 0.25 \
    --seeds 0 1 2 3 4 --eta 1.0 --sft-epochs 6 --rl-epochs 3 \
    --sft-lr 3e-3 --rl-lr 5e-4 --max-len 192 --threads 1 \
    --out-json task_disjoint.json
```
