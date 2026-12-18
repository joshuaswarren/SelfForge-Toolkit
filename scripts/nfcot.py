"""Fused KV-cache-native NF-CoT + LaDi-RL latent-reasoning RL module.

Ports the parts of two ICLR 2027 submissions that are pure tensor math, so a
Gen-5/6 trainer can plug a latent chain-of-thought policy into any backbone:

  * NF-CoT (Tu et al., arXiv:2606.06447): a TARFlow/STARFlow-style normalizing
    flow inside the LLM. Shallow causal-affine MetaBlocks reparameterize the
    encoder's continuous-CoT target e into the LLM-facing thought space u
    (identity init; the Jacobian is triangular, so the log-det is exact). A
    diagonal-Gaussian NF head on the same causal hidden stream gives
    p(u_i | q, u_{<i}) = N(mu_i, diag(sigma_i^2)) -- thoughts are sampled
    left-to-right and scored exactly, sharing the backbone's standard KV
    cache with the LM head. No denoising pass exists in this model: the
    "diffusion overhead" of prior latent reasoners is zero by construction.
  * LaDi-RL (Kang et al., arXiv:2602.01705): hierarchical uncoupled rollout
    credit. For each prompt, N latent trajectories each decode M text
    answers, rewards land on text, and the two policies get separate
    advantages: the latent policy uses the decoder-marginalized mean
    reward R_bar_n = (1/M) sum_m R(x_{n,m}) standardized across latents,
    and the text decoder uses A_{n,m} standardized strictly within the M
    answers of the same latent. Plus the time-annealed repulsive-KDE
    diversity term that pushes same-prompt latents apart.

The fusion maps LaDi-RL's diffusion transition steps onto NF-CoT's
autoregressive latent positions: position i of a length-K thought plays the
role of denoising step t = K - i, so the repulsion anneal
gamma_i = gamma_max * (K - i) / K still hits early positions hardest, and the
GRPO ratio per step is just the Gaussian density ratio at that position.

Not ported here, with reasons, in docs/nfcot-ladirl.md: the CoT encoder that
produces the e target, the two-stage frozen-backbone curriculum, classifier-
free-guidance handling (not needed -- there is no diffusion sampler), and
the ODE-to-SDE conversion of FlowGRPO (again no diffusion sampler).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG2PI = math.log(2.0 * math.pi)

# LaDi-RL rollout defaults (Sec. Rollout Design): N latents x M answers.
LADI_N, LADI_M = 4, 4
# Joint objective alpha (Sec. Text Policy and Joint Optimization): the
# latent space is the primary optimization target.
LADI_ALPHA = 0.5
# Latent-policy clip and the text policy's asymmetric clip.
LADI_EPS_Z = 0.2
LADI_EPS_X_LOW, LADI_EPS_X_HIGH = 0.2, 0.28
# Repulsive-KDE diversity guidance scale and bandwidth floor.
GAMMA_MAX = 0.1


# ---------------- NF-CoT: causal-affine MetaBlocks ----------------


class CausalAffineBlock(nn.Module):
    """One causal-affine MetaBlock mapping e -> u position-wise.

    ``u_i = e_i * exp(a_i) + b_i`` where ``(a_i, b_i)`` is a masked MLP of
    ``(e_{<i}, ctx)``: affine in the current element, autoregressive in the
    block dim. Output weights start at zero, so a fresh block is the
    identity map, matching NF-CoT's identity initialization. The Jacobian
    is triangular; log|det J| = sum_i a_i.

    Output 0 sees no hidden unit (every unit's degree is >= 0), so its
    ``(a_0, b_0)`` comes from a dedicated ctx head: ``(a_0, b_0) = g(ctx)``
    as NF-CoT specifies, zero-init like the rest.
    """

    def __init__(self, dim: int, cond_dim: int, hidden: int = 128):
        super().__init__()
        self.dim, self.cond_dim = dim, cond_dim
        # MADE-style degrees: e_j has degree j; ctx has degree -1 (context is
        # always in the past). Hidden units draw degrees 0..dim-1.
        hdeg = torch.randint(0, dim, (hidden,))
        self.register_buffer("_hdeg", hdeg)
        self.in_e = nn.Linear(dim, hidden)
        self.in_c = nn.Linear(cond_dim, hidden, bias=False)
        self.out = nn.Linear(hidden, 2 * dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.ctx0 = nn.Linear(cond_dim, 2)
        nn.init.zeros_(self.ctx0.weight)
        nn.init.zeros_(self.ctx0.bias)
        # mask1[l, j] = 1 iff e_j feeds hidden unit l (j <= hdeg_l).
        self.register_buffer("_m1", (torch.arange(dim)[None, :] <= hdeg[:, None]).float())
        # mask2[i, l] = 1 iff hidden unit l feeds output dim i (hdeg_l < i).
        self.register_buffer("_m2", (hdeg[None, :] < torch.arange(dim)[:, None]).float())

    def _ab(self, e: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """(a, b) stacked, shape e.shape[:-1] + (dim, 2). Row i depends only on
        e_{<i} and ctx, by the masks; row 0 depends only on ctx."""
        w1 = self.in_e.weight * self._m1
        h = F.relu(F.linear(e, w1, self.in_e.bias) + self.in_c(ctx))
        ab = F.linear(h, self.out.weight * self._m2.repeat_interleave(2, 0), self.out.bias)
        ab = ab.unflatten(-1, (self.dim, 2))
        first = ab[..., 0, :] + self.ctx0(ctx)
        return torch.cat([first.unsqueeze(-2), ab[..., 1:, :]], dim=-2)

    def forward(self, e: torch.Tensor, ctx: torch.Tensor):
        """e -> (u, log|det J|), log-det summed over the block dim."""
        ab = self._ab(e, ctx)
        a, b = torch.tanh(ab[..., 0] * 0.5) * 2.0, ab[..., 1]  # |a| < 2 keeps exp(a) sane
        u = e * torch.exp(a) + b
        return u, a.sum(dim=-1)

    def inverse(self, u: torch.Tensor, ctx: torch.Tensor):
        """u -> (e, -log|det J|). Sequential: e_i needs e_{<i}, which the mask
        guarantees is already filled once reached. Column accumulation keeps
        it differentiable (no in-place writes into a read tensor)."""
        e_parts = []
        logdet = torch.zeros(u.shape[:-1], dtype=u.dtype, device=u.device)
        for i in range(self.dim):
            rest = torch.zeros_like(u[..., i:])
            e = torch.cat(e_parts + [rest], dim=-1) if e_parts else rest
            ab = self._ab(e, ctx)
            a_i = torch.tanh(ab[..., i, 0] * 0.5) * 2.0
            e_parts.append((u[..., i:i + 1] - ab[..., i:i + 1, 1])
                           * torch.exp(-a_i.unsqueeze(-1)))
            logdet = logdet - a_i
        return torch.cat(e_parts, dim=-1), logdet


class MetaFlow(nn.Module):
    """A stack of CausalAffineBlocks: u_{1:K} = F_theta(e_{1:K}; q)."""

    def __init__(self, dim: int, cond_dim: int, blocks: int = 4, hidden: int = 128):
        super().__init__()
        self.blocks = nn.ModuleList(
            CausalAffineBlock(dim, cond_dim, hidden) for _ in range(blocks)
        )

    def forward(self, e: torch.Tensor, ctx: torch.Tensor):
        logdet = torch.zeros(e.shape[:-1], dtype=e.dtype, device=e.device)
        u = e
        for blk in self.blocks:
            u, ld = blk(u, ctx)
            logdet = logdet + ld
        return u, logdet

    def inverse(self, u: torch.Tensor, ctx: torch.Tensor):
        logdet = torch.zeros(u.shape[:-1], dtype=u.dtype, device=u.device)
        e = u
        for blk in reversed(self.blocks):
            e, ld = blk.inverse(e, ctx)
            logdet = logdet + ld
        return e, logdet


# ---------------- NF-CoT: diagonal-Gaussian NF head ----------------


class NFHead(nn.Module):
    """Maps one hidden state to a diagonal Gaussian over a thought vector.

    At continuous-thought positions this replaces the LM head on the same
    causal stream; because scoring and sampling only read the per-position
    hidden state, rollout reuse of the backbone KV cache is exactly the
    LLM's normal left-to-right decode (NF-CoT Sec. Architecture/Inference).
    """

    def __init__(self, hidden_dim: int, dim: int, log_sigma_bounds=(-5.0, 2.0)):
        super().__init__()
        self.dim = dim
        self.lo, self.hi = log_sigma_bounds
        self.proj = nn.Linear(hidden_dim, 2 * dim)

    def params(self, h: torch.Tensor):
        """h: [..., hidden_dim] -> (mu, sigma), each [..., dim]."""
        mu, ls = self.proj(h).chunk(2, dim=-1)
        return mu, torch.exp(ls.clamp(self.lo, self.hi))

    def log_prob(self, u: torch.Tensor, h: torch.Tensor):
        """Exact log p(u_i | q, u_{<i}) per position: [..., dim] -> [...]."""
        mu, sigma = self.params(h)
        z = (u - mu) / sigma
        return -0.5 * (z.square() + LOG2PI).sum(-1) - sigma.log().sum(-1)

    def sample(self, h: torch.Tensor, generator=None):
        """Stochastic left-to-right thought sampling (not a deterministic
        hidden-state recycle), NF-CoT Sec. Inference."""
        mu, sigma = self.params(h)
        eps = torch.randn(mu.shape, dtype=mu.dtype, device=mu.device, generator=generator)
        return mu + sigma * eps


def thought_log_likelihood(flow: MetaFlow, head: NFHead, e: torch.Tensor,
                           ctx: torch.Tensor, h: torch.Tensor):
    """Eq. (e-likelihood-through-u): log p(e | q) = log p(u | q) + log|det J|.

    e: [B, K, D] continuous-CoT target; ctx, h: [B, K, C] / [B, K, H]."""
    u, logdet = flow(e, ctx)
    return head.log_prob(u, h) + logdet, u


def supervised_loss(flow: MetaFlow, head: NFHead, e: torch.Tensor, ctx: torch.Tensor,
                    h: torch.Tensor, token_logp: torch.Tensor,
                    lambda_flow: float = 1.0, lambda_text: float = 1.0,
                    target_noise: float = 0.01):
    """Eq. (sup-loss): lambda_flow * L_flow + lambda_text * L_text.

    token_logp: [B, N] per-answer-token log-probs from the LM head (already
    conditioned on u through the shared stream). target_noise is TarFlow's
    small Gaussian jitter on e for robustness to deterministic targets."""
    e_noisy = e + target_noise * torch.randn_like(e)
    logp_e, _ = thought_log_likelihood(flow, head, e_noisy, ctx, h)
    l_flow = -logp_e.sum(-1).mean()
    l_text = -token_logp.sum(-1).mean()
    return lambda_flow * l_flow + lambda_text * l_text


# ---------------- LaDi-RL: hierarchical uncoupled credit ----------------


def ladi_advantages(rewards: torch.Tensor, eps: float = 1e-6):
    """The N x M rollout's two advantages.

    rewards: [N, M] answer rewards; n indexes latent trajectories, m indexes
    text answers decoded from the same latent. Returns
    (A_latent [N], A_text [N, M], flat_latent [], flat_text [N]):

      * A_latent: standardize_N(R_bar_n), R_bar_n = mean_m rewards -- the
        decoder is marginalized out so the latent policy is graded on the
        expected quality of the reasoning path, not the surface sample.
      * A_text: within each n, standardize_M rewards -- the text policy is
        never penalized for a poor latent, only for a poor decode of it.

    Zero-variance groups carry advantage 0 and are flagged in the flat masks:
    flat_latent is a scalar (the latent group shares one standardizer) and
    flat_text is per-latent.
    """
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if r.dim() != 2:
        raise ValueError("rewards must be [N, M]")
    r_bar = r.mean(dim=-1)                                   # [N]
    mu_l, sd_l = r_bar.mean(), r_bar.std(unbiased=False)
    flat_lat = sd_l <= eps
    a_lat = torch.where(flat_lat, torch.zeros_like(r_bar),
                        (r_bar - mu_l) / (sd_l + eps))
    mu_t = r.mean(dim=-1, keepdim=True)                      # [N, 1]
    sd_t = r.std(dim=-1, unbiased=False, keepdim=True)
    flat_txt = sd_t.squeeze(-1) <= eps                       # [N]
    a_txt = (r - mu_t) / (sd_t + eps)
    a_txt = torch.where(flat_txt.unsqueeze(-1), torch.zeros_like(r), a_txt)
    return a_lat, a_txt, flat_lat, flat_txt


def grpo_clip(ratio: torch.Tensor, advantage: torch.Tensor,
              eps_lo: float, eps_hi: float):
    """min(ratio * A, clip(ratio, 1-eps_lo, 1+eps_hi) * A), elementwise."""
    clipped = ratio.clamp(1.0 - eps_lo, 1.0 + eps_hi) * advantage
    return torch.minimum(ratio * advantage, clipped)


def ladi_latent_loss(logp_new: torch.Tensor, logp_old: torch.Tensor,
                     a_latent: torch.Tensor, eps_z: float = LADI_EPS_Z):
    """Latent-policy GRPO clip loss, Eq. (grpo) adapted to AR positions.

    logp_new/logp_old: [N, K] per-position log p_phi(u_i | q, u_{<i}) from the
    NF head under the new and the rollout-time (old) head; a_latent [N]. The
    position index plays the role of LaDi-RL's denoising step t."""
    if logp_new.shape != logp_old.shape or logp_new.dim() != 2:
        raise ValueError("logp tensors must be [N, K] and equal shape")
    ratio = torch.exp(logp_new - logp_old)
    adv = a_latent[:, None].expand_as(ratio)
    return -grpo_clip(ratio, adv, eps_z, eps_z).mean()


def ladi_text_loss(logp_new: torch.Tensor, logp_old: torch.Tensor,
                   a_text: torch.Tensor,
                   eps_lo: float = LADI_EPS_X_LOW, eps_hi: float = LADI_EPS_X_HIGH):
    """Text-policy GRPO clip loss with the paper's asymmetric clip.

    logp_new/logp_old: [N, M, L] per-token log-probs; a_text [N, M]."""
    if logp_new.shape != logp_old.shape or logp_new.dim() != 3:
        raise ValueError("logp tensors must be [N, M, L] and equal shape")
    if a_text.shape != logp_new.shape[:2]:
        raise ValueError("a_text must be [N, M]")
    ratio = torch.exp(logp_new - logp_old)
    adv = a_text[:, :, None].expand_as(ratio)
    return -grpo_clip(ratio, adv, eps_lo, eps_hi).mean()


def ladi_joint_loss(latent_loss: torch.Tensor, text_loss: torch.Tensor,
                    alpha: float = LADI_ALPHA):
    """Eq. (L_RL): alpha * L_latent + (1 - alpha) * L_text."""
    return alpha * latent_loss + (1.0 - alpha) * text_loss


# ---------------- LaDi-RL: repulsive-KDE diversity guidance ----------------


def repulsion_force(z: torch.Tensor, eps: float = 1e-8):
    """Repulsive force F(z_n) on a group of latents, Sec. Diversity Guidance.

    z: [N, D] the group's latents at one step (for the fused sampler, the
    group's samples at one thought position). Bandwidth sigma is the median
    pairwise distance; F_n = sum_{n' != n} 2(1 - d^2/2s^2) exp(-d^2/2s^2)
    (z_n - z_n'). This is the kernel-gradient force of the Gaussian KDE: a
    pair repels while d < sqrt(2)*sigma, the weight peaks around sigma, and
    the term flips sign beyond sqrt(2)*sigma (a far member pulls the group
    weakly rather than pushing it). Degenerate (identical) groups get zero
    force, never NaN. Returns [N, D]."""
    if z.dim() != 2:
        raise ValueError("z must be [N, D]")
    diff = z[:, None, :] - z[None, :, :]                    # [N, N, D]
    d2 = diff.square().sum(-1)                              # [N, N]
    n = z.shape[0]
    if n < 2:
        return torch.zeros_like(z)
    iu = torch.triu_indices(n, n, offset=1, device=z.device)
    pair_d = d2[iu[0], iu[1]].sqrt()
    sigma = pair_d.median()
    if sigma <= eps:
        return torch.zeros_like(z)
    w = 2.0 * (1.0 - d2 / (2.0 * sigma * sigma)) * torch.exp(-d2 / (2.0 * sigma * sigma))
    w.fill_diagonal_(0.0)
    return (w[:, :, None] * diff).sum(dim=1)


def anneal_gamma(position: int, total: int, gamma_max: float = GAMMA_MAX):
    """gamma_t = gamma_max * t / K with t = K - i for AR position i (0-based):
    early latent positions repel hardest, late ones converge."""
    t = max(total - position, 0)
    return gamma_max * t / max(total, 1)


def repulsive_nf_sample(head: NFHead, h: torch.Tensor, position: int,
                        total_positions: int, gamma_max: float = GAMMA_MAX,
                        generator=None):
    """One fused-sample step: sample the group's position-i thoughts from the
    NF head, then push them apart with the annealed repulsive force.

    h: [N, H] per-member hidden states at thought position i. Returns
    [N, D] guided samples. gamma_max = 0 gives plain NF-head sampling."""
    u = head.sample(h, generator=generator)
    return u + anneal_gamma(position, total_positions, gamma_max) * repulsion_force(u)
