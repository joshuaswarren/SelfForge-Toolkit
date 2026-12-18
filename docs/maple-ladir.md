# MAPLE + Uni-LaDiR: dependency-structured latent thought generation

Audit of the two ICLR 2027 submissions fused in `scripts/maple_ladir.py`
(CROSS-POLLINATION-WORKBOOK Entry #56, ICLR 2027 #7/#8).

- **MAPLE** (ICLR 2027 submission, OpenReview `ZZnPPrOTIA`, "Dependency-
  Structured Generation with Masked Diffusion Language Models"): a frozen
  teacher extracts a dependency DAG per target sequence, inducing a
  normalized distribution over reveal orders — several tokens ready
  concurrently instead of one left-to-right chain. Training minimizes an
  exact negative ELBO jointly modeling the next reveal position and the
  revealed token value; every global minimizer recovers the data
  distribution under realizability. AR decoding is the chain-DAG boundary,
  standard MDLM is the empty-DAG boundary, and the inference decoder is
  unchanged. Validated by continued pretraining of LLaDA 2 and
  DreamReasoner on math reasoning and code.
- **Uni-LaDiR** (Kang, Zhang, Kuang, Gu, Ma, Qin,
  [arXiv:2609.19878](https://arxiv.org/abs/2609.19878)): a unified encoder
  maps teacher reasoning steps from different modalities into shared latent
  thought tokens; a diffusion reasoner, trained jointly with the encoder,
  generates those tokens at inference without teacher steps. Relative gains
  of 7.3% on math/logic VLM benchmarks and 6.1% on RLBench manipulation,
  growing as more teacher modalities are unified.

## Ported

All pure tensor math, covered by `tests/test_maple_ladir.py`.

| Pattern | Source | Function |
|---|---|---|
| Teacher prerequisite scores → DAG: asymmetric threshold keeps the stronger direction; Kahn peel + weakest-edge drop inside the cyclic core breaks longer cycles deterministically | MAPLE Method (teacher DAG extraction) | `extract_dag`, `break_cycles` |
| Ready set = unrevealed positions whose prereqs are all revealed — the concurrency that replaces the AR chain | MAPLE (reveal-order definition) | `ready_mask` |
| Normalized distribution over reveal orders: uniform (or weighted) draws over the ready set; `log P(order|DAG)` exact | MAPLE (order distribution) | `sample_reveal_order`, `reveal_logprob` |
| Chain DAG → forced left-to-right order (AR boundary); empty DAG → uniform permutation (MDLM boundary) | MAPLE (boundary cases) | `chain_dag`, `empty_dag` |
| Exact negative ELBO: per-step softmax over the DAG-ready support for the position term + value log-prob at the revealed position | MAPLE Eq. (ELBO) | `maple_elbo` |
| Teacher-dependency violation rate of a sampled order — the eval metric the paper reports | MAPLE Evaluation | `dag_violations`, `order_positions` |
| Per-modality adapter into a shared thought space; next-step head measures forward information each thought carries | Uni-LaDiR Method (unified encoder) | `ModalityAdapter`, `UnifiedEncoder` |
| Denoiser over K latent positions: bidirectional attention, adaLN-Zero on (step, pooled ctx), sinusoidal t-embedding | Uni-LaDiR (diffusion reasoner) | `LatentDenoiser`, `_AdaBlock` |
| Linear-beta DDPM corruption, eps-prediction loss, ancestral sampling | Uni-LaDiR (latent diffusion) | `LatentDiffusion` |
| Fused (position, latent-value) ELBO: value term as diagonal-Gaussian NLL on predicted clean latent — the continuous analogue of MAPLE's token CE | fusion map | `MapleLaDiR`, `maple_ladir_elbo`, `gaussian_logprob` |
| Model-sampled reveal order as the violation probe (teacher-forced, no free-running) | fusion map | `model_reveal_order` |

## The fusion map

MAPLE is defined over discrete tokens under masked diffusion; Uni-LaDiR
generates continuous latent thoughts. The lift is direct: positions in
MAPLE's DAG become latent thought positions in Uni-LaDiR's sequence, the
position head is a per-position readiness logit over the DAG-ready support,
and the token-value term becomes a fixed-sigma diagonal Gaussian NLL on the
predicted clean latent. The decoder-invariance claim carries over too —
`LatentDiffusion.sample` does not consume the order head, exactly as
MAPLE's inference keeps the parallel MDLM decoder unchanged.

## Not ported

- **The frozen-teacher DAG extraction prompt**: MAPLE queries an LLM for
  pairwise prerequisite relations. The module consumes per-pair scores,
  however produced — the teacher is a pipeline piece.
- **The real modality front-ends** (VLM projectors, VLA state encoders):
  `modality_dims` adapters are MLPs standing in for learned encoders; the
  shared-space contract is what matters.
- **LLaDA 2 / DreamReasoner continued pretraining**: scale training
  belongs to the trainer, not the module.
- **The ELBO derivation plumbing**: the paper's bound manipulations are
  theory; the objective itself is exact and implemented.
- **Value-distribution learning for latents** beyond fixed-σ mean
  regression: a learned σ or flow value head is a follow-up if the
  fixed-sigma assumption binds.
