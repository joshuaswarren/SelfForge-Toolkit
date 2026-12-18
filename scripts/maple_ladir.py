"""Dependency-structured latent reasoning: MAPLE + Uni-LaDiR (ICLR 2027 #7/#8).

Ports the training-side math of two ICLR 2027 submissions so a Gen-5/6
trainer can teach a latent reasoner *which order* to generate thoughts in,
not just what they contain:

  * MAPLE (OpenReview ZZnPPrOTIA, "Dependency-Structured Generation with
    Masked Diffusion Language Models"): a frozen teacher extracts a
    dependency DAG over the positions of each target sequence, and that DAG
    induces a normalized distribution over reveal orders -- several tokens
    ready concurrently instead of one left-to-right chain. Training
    minimizes an exact negative ELBO that jointly models the next reveal
    position and the revealed value. The autoregressive order is the
    chain-DAG boundary and standard MDLM is the empty-DAG boundary, so both
    fall out of the same objective. The inference decoder is untouched:
    everything here is training-side order structure.
  * Uni-LaDiR (Kang et al., arXiv:2609.19878): a unified encoder maps
    teacher reasoning steps from different modalities into shared latent
    thought tokens; a diffusion reasoner, trained jointly with the encoder,
    generates those tokens at inference without teacher steps.

The fusion lifts MAPLE's per-step (position, value) ELBO onto Uni-LaDiR's
latent thought positions: the position term stays a softmax over the
DAG-ready set, and the token-value term becomes a diagonal-Gaussian NLL on
the predicted clean latent (the continuous analogue of the token CE).
Teacher dependency violations become a measurable eval metric on orders the
trained model samples.

Not ported here, with reasons, in docs/maple-ladir.md: the frozen-teacher
DAG extraction prompt (we consume per-pair prerequisite scores, however
produced), the real modality front-ends, LLaDA/DreamReasoner continued
pretraining, and the ELBO's variational-bound derivation plumbing (the
objective itself is exact and implemented).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG2PI = math.log(2.0 * math.pi)

# Teacher prerequisite-score cutoff for a dependency edge.
DEP_THRESHOLD = 0.5
# Uni-LaDiR latent-diffusion schedule defaults.
DIFFUSION_STEPS = 1000
BETA_LO, BETA_HI = 1e-4, 0.02


# ---------------- MAPLE: dependency DAGs over positions ----------------


def chain_dag(k: int, device=None) -> torch.Tensor:
    """Autoregressive boundary: dep[j, i] for all j < i. [K, K] bool."""
    idx = torch.arange(k, device=device)
    return idx[:, None] < idx[None, :]


def empty_dag(k: int, device=None) -> torch.Tensor:
    """MDLM boundary: no dependencies, every order legal. [K, K] bool."""
    return torch.zeros(k, k, dtype=torch.bool, device=device)


def _peel(d: torch.Tensor) -> torch.Tensor:
    """Kahn-peel a copy of one adjacency; returns the still-cyclic nodes."""
    work = d.clone()
    k = d.shape[0]
    removed = torch.zeros(k, dtype=torch.bool, device=d.device)
    progress = True
    while progress:
        zero_in = (~removed) & (work.sum(0) == 0)
        progress = bool(zero_in.any())
        if progress:
            removed[zero_in] = True
            work[zero_in, :] = False
            work[:, zero_in] = False
    return ~removed


def break_cycles(dep: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Drop the lowest-scoring edge in each remaining cycle until acyclic.

    Teacher scores can emit cycles; a reveal order cannot. Each stall of
    Kahn's algorithm removes the weakest surviving edge, which keeps the
    strongest teacher beliefs and stays deterministic. [B, K, K] -> [B, K, K].
    """
    dep = dep.clone()
    for b in range(dep.shape[0]):
        d = dep[b]
        while True:
            cyclic = _peel(d)
            if not cyclic.any():
                break
            # Only edges inside the cyclic core can be on a cycle.
            core = cyclic[:, None] & cyclic[None, :]
            edge_scores = torch.where(d & core, scores[b],
                                      torch.full_like(scores[b], math.inf))
            flat = int(edge_scores.argmin())
            d[flat // d.shape[1], flat % d.shape[1]] = False
    return dep


def extract_dag(scores: torch.Tensor, threshold: float = DEP_THRESHOLD) -> torch.Tensor:
    """Frozen-teacher prerequisite scores -> dependency DAG.

    scores [B, K, K]: scores[b, j, i] = P(position j must precede i).
    A pair keeps only the stronger direction, so no 2-cycles survive;
    longer cycles are resolved by break_cycles. Returns bool [B, K, K].
    """
    dep = (scores > threshold) & (scores > scores.transpose(-1, -2))
    return break_cycles(dep, scores)


def ready_mask(dag: torch.Tensor, revealed: torch.Tensor) -> torch.Tensor:
    """Positions whose prerequisites are all revealed and not yet revealed.

    MAPLE's concurrency: several positions can be ready at once. ready[i] =
    not revealed[i] and for every j with dep[j, i], revealed[j].
    dag [B, K, K], revealed [B, K] -> [B, K] bool.
    """
    unmet = (dag & ~revealed.unsqueeze(-1)).any(-2)
    return ~revealed & ~unmet


def sample_reveal_order(dag: torch.Tensor, generator: torch.Generator | None = None,
                        weights: torch.Tensor | None = None) -> torch.Tensor:
    """Sample an order from the DAG-induced distribution: at each step a
    position is drawn (optionally proportional to ``weights``) from the
    ready set. Chain DAG -> the unique left-to-right order; empty DAG ->
    a uniform permutation (MDLM). Returns order [B, K] of position ids.
    """
    B, K = dag.shape[:2]
    revealed = torch.zeros(B, K, dtype=torch.bool, device=dag.device)
    order = torch.empty(B, K, dtype=torch.long, device=dag.device)
    for t in range(K):
        ready = ready_mask(dag, revealed)
        w = ready.float() if weights is None else ready.float() * weights
        # No epsilon smoothing: only ready positions may carry mass, else a
        # re-picked (already revealed) position corrupts the order. Zero-mass
        # rows (empty ready set or zeroed caller weights) fall back to
        # ready-uniform, then to unrevealed-uniform.
        fallback = torch.where(ready.any(-1, keepdim=True), ready.float(),
                               (~revealed).float())
        w = torch.where(w.sum(-1, keepdim=True) > 0, w, fallback)
        pick = torch.multinomial(w, 1, generator=generator).squeeze(-1)
        order[:, t] = pick
        revealed.scatter_(1, pick.unsqueeze(1), True)
    return order


def reveal_logprob(dag: torch.Tensor, order: torch.Tensor,
                   weights: torch.Tensor | None = None) -> torch.Tensor:
    """log P(order | dag) under the ready-set sampler. [B, K] -> [B].

    Needed to score the induced order distribution; under a chain DAG it is
    exactly 0 and under an empty DAG it is -log(K!).
    """
    B, K = order.shape
    revealed = torch.zeros(B, K, dtype=torch.bool, device=dag.device)
    logp = torch.zeros(B, device=dag.device)
    for t in range(K):
        ready = ready_mask(dag, revealed)
        w = ready.float() if weights is None else ready.float() * weights
        total = w.sum(-1).clamp(min=1e-9)
        pw = torch.gather(w, 1, order[:, t:t + 1]).squeeze(-1)
        logp = logp + torch.log(pw / total)
        revealed.scatter_(1, order[:, t:t + 1], True)
    return logp


def order_positions(order: torch.Tensor) -> torch.Tensor:
    """pos[b, i] = step at which position i is revealed. [B, K] -> [B, K]."""
    pos = torch.empty_like(order)
    pos.scatter_(1, order, torch.arange(order.shape[1], device=order.device)
                 .expand_as(order))
    return pos


def dag_violations(dag: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """Fraction of dependency edges the order inverts. [B].

    Edge j -> i is violated when i is revealed before j: pos[i] < pos[j].
    """
    pos = order_positions(order)
    # (j, i) entry: pos[j] > pos[i] means i came first -- a violation.
    viol = dag & (pos.unsqueeze(-1) > pos.unsqueeze(-2))
    edges = dag.float().sum((-1, -2)).clamp(min=1.0)
    return viol.float().sum((-1, -2)) / edges


def maple_elbo(pos_logits: torch.Tensor, value_logprob: torch.Tensor,
               dag: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """MAPLE's exact negative ELBO over one teacher reveal order. -> [B].

    At each step t the model predicts a categorical over the next revealed
    position (support restricted to the DAG-ready set) and a value
    distribution at that position (already evaluated at the target):

      loss_b = -(1/T) sum_t [ log p_theta(pos_t | ctx) + log p_theta(x_pos_t | ctx) ]

    pos_logits [B, T, K]: per-step logits over the position revealed next.
    value_logprob [B, T, K]: per-step log p(x_i | ctx) evaluated at targets.
    order [B, T]: the sampled teacher order (a valid linear extension).
    """
    B, T, K = pos_logits.shape
    revealed = torch.zeros(B, K, dtype=torch.bool, device=pos_logits.device)
    terms = []
    for t in range(T):
        ready = ready_mask(dag, revealed)
        logits = pos_logits[:, t].masked_fill(~ready, -math.inf)
        lp_pos = F.log_softmax(logits, -1).gather(-1, order[:, t:t + 1]).squeeze(-1)
        lp_val = value_logprob[:, t].gather(-1, order[:, t:t + 1]).squeeze(-1)
        terms.append(-(lp_pos + lp_val))
        revealed.scatter_(1, order[:, t:t + 1], True)
    return torch.stack(terms, -1).mean(-1)


def gaussian_logprob(mu: torch.Tensor, target: torch.Tensor,
                     sigma: torch.Tensor | float) -> torch.Tensor:
    """Diagonal-Gaussian log p(target | mu, sigma) summed over dims.

    The continuous analogue of the token CE term in MAPLE's ELBO -- used for
    Uni-LaDiR latent thoughts. mu/target [..., D], sigma scalar or [...].
    """
    sigma = torch.as_tensor(sigma, dtype=mu.dtype, device=mu.device)
    z = (target - mu) / sigma
    log_sig = sigma.log()
    logdet = log_sig.sum(-1) if log_sig.dim() > 0 else log_sig * mu.shape[-1]
    return -0.5 * (z.square() + LOG2PI).sum(-1) - logdet


# ---------------- Uni-LaDiR: shared latent thought space ----------------


class ModalityAdapter(nn.Module):
    """Per-modality teacher-step embedding -> shared thought space."""

    def __init__(self, in_dim: int, dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, dim), nn.LayerNorm(dim),
        )

    def forward(self, steps: torch.Tensor) -> torch.Tensor:
        return self.net(steps)


class UnifiedEncoder(nn.Module):
    """Uni-LaDiR's unified encoder: teacher reasoning steps from any
    modality -> shared latent thought tokens.

    Jointly trained with the reasoner; the next-step head measures -- and
    backprops -- how much forward information each thought carries
    ("extract the information needed for later reasoning steps").
    """

    def __init__(self, modality_dims: dict[str, int], dim: int, hidden: int = 128):
        super().__init__()
        self.adapters = nn.ModuleDict({
            m: ModalityAdapter(d, dim, hidden) for m, d in modality_dims.items()
        })
        self.next_head = nn.Linear(dim, dim)

    def forward(self, modality: str, steps: torch.Tensor) -> torch.Tensor:
        """steps [B, S, in_dim] -> shared thought latents [B, S, dim]."""
        return self.adapters[modality](steps)

    def predictive_loss(self, latents: torch.Tensor) -> torch.Tensor:
        """Next-thought prediction: MSE(next_head(z_i), z_{i+1})."""
        return F.mse_loss(self.next_head(latents[:, :-1]), latents[:, 1:].detach())


def _sinusoid(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    w = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    args = t.float()[..., None] * w
    return torch.cat([args.sin(), args.cos()], -1)


class _AdaBlock(nn.Module):
    """Pre-LN transformer block with adaLN-Zero conditioning on c."""

    def __init__(self, dim: int, heads: int, mlp: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ln2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp), nn.GELU(), nn.Linear(mlp, dim))
        self.ada = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s1, b1, g1, s2, b2, g2 = self.ada(c).chunk(6, -1)
        h = self.ln1(x) * (1 + s1.unsqueeze(1)) + b1.unsqueeze(1)
        x = x + g1.unsqueeze(1) * self.attn(h, h, h, need_weights=False)[0]
        h = self.ln2(x) * (1 + s2.unsqueeze(1)) + b2.unsqueeze(1)
        return x + g2.unsqueeze(1) * self.mlp(h)


class LatentDenoiser(nn.Module):
    """Uni-LaDiR's diffusion reasoner over K latent thought positions.

    Bidirectional self-attention (masked-diffusion style: positions attend
    to all revealed context, not just the past) with adaLN-Zero
    conditioning on the diffusion step and pooled task context. Both the
    adaLN modulators and the output projection are zero-init, so a fresh
    denoiser predicts exactly zero noise -- a neutral eps estimate.
    """

    def __init__(self, dim: int, ctx_dim: int, layers: int = 2,
                 heads: int = 4, mlp: int | None = None, max_k: int = 64):
        super().__init__()
        mlp = mlp or 4 * dim
        self.dim = dim
        self.mask_tok = nn.Parameter(torch.zeros(dim))
        self.pos_emb = nn.Embedding(max_k, dim)
        self.ctx_proj = nn.Linear(ctx_dim, dim)
        self.t_proj = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList(
            _AdaBlock(dim, heads, mlp) for _ in range(layers)
        )
        self.out = nn.Linear(dim, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def hidden(self, z: torch.Tensor, t: torch.Tensor,
               ctx: torch.Tensor) -> torch.Tensor:
        """Trunk output before the eps head. [B, K, D] (masked/noised),
        t [B] step ids, ctx [B, C] -> [B, K, D]."""
        c = self.ctx_proj(ctx) + self.t_proj(_sinusoid(t, self.dim))
        x = z + self.pos_emb.weight[:z.shape[1]]
        for blk in self.blocks:
            x = blk(x, c)
        return x

    def forward(self, z: torch.Tensor, t: torch.Tensor,
                ctx: torch.Tensor) -> torch.Tensor:
        """Predicted noise at z. Same signature as hidden, -> [B, K, D]."""
        return self.out(self.hidden(z, t, ctx))


class LatentDiffusion:
    """DDPM-style corruption/sampling over the shared thought latents.

    Standard linear-beta schedule; the denoiser predicts the noise (eps-
    parameterization). Kept separate from the module so the same
    corruption machinery can drive either the plain denoiser or the
    MAPLE-fused reveal head.
    """

    def __init__(self, steps: int = DIFFUSION_STEPS, device=None):
        betas = torch.linspace(BETA_LO, BETA_HI, steps, device=device)
        self.betas = betas
        self.alphas = 1.0 - betas
        self.alpha_bar = torch.cumprod(self.alphas, 0)
        self.steps = steps

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor,
                 noise: torch.Tensor) -> torch.Tensor:
        """Forward corruption x_t = sqrt(ab_t) x0 + sqrt(1 - ab_t) eps."""
        ab = self.alpha_bar.to(x0.device)[t][:, None, None]
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def loss(self, denoiser: LatentDenoiser, x0: torch.Tensor,
             ctx: torch.Tensor, t: torch.Tensor | None = None,
             generator: torch.Generator | None = None) -> torch.Tensor:
        """E_{t, eps} || eps - eps_theta(x_t, t, ctx) ||^2."""
        B = x0.shape[0]
        if t is None:
            t = torch.randint(0, self.steps, (B,), device=x0.device,
                              generator=generator)
        noise = torch.randn(x0.shape, device=x0.device, generator=generator)
        pred = denoiser(self.q_sample(x0, t, noise), t, ctx)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def sample(self, denoiser: LatentDenoiser, ctx: torch.Tensor, k: int,
               steps: int = 8,
               generator: torch.Generator | None = None) -> torch.Tensor:
        """Ancestral DDPM sampling of K latent thoughts -> [B, K, D]."""
        B, D = ctx.shape[0], denoiser.dim
        z = torch.randn(B, k, D, device=ctx.device, generator=generator)
        grid = torch.linspace(self.steps - 1, 0, steps, device=ctx.device).long()
        for i, ti in enumerate(grid):
            t = ti.expand(B)
            ab = self.alpha_bar.to(ctx.device)[ti]
            a = self.alphas.to(ctx.device)[ti]
            eps = denoiser(z, t, ctx)
            z = (z - (1 - a) / (1 - ab).sqrt() * eps) / a.sqrt()
            if i < steps - 1:
                ab_prev = self.alpha_bar.to(ctx.device)[grid[i + 1]]
                var = (1 - a) * (1 - ab_prev) / (1 - ab)
                z = z + var.sqrt() * torch.randn(
                    z.shape, device=z.device, generator=generator)
        return z


# ---------------- Fusion: MAPLE orders over Uni-LaDiR latents ----------------


class MapleLaDiR(nn.Module):
    """MAPLE's (position, value) ELBO lifted onto Uni-LaDiR latent thoughts.

    ``forward_step`` exposes the model's view at one reveal step: unrevealed
    positions carry the mask token, revealed positions carry the clean
    teacher latent (teacher forcing during training; the student's own
    samples at eval). Heads produce the next-position logits and a
    per-position Gaussian mean for the revealed value; the Gaussian sigma
    is a fixed scalar buffer, matching MAPLE's unchanged decoder -- the
    objective shapes training, not the sampler.
    """

    def __init__(self, modality_dims: dict[str, int], dim: int, ctx_dim: int,
                 layers: int = 2, heads: int = 4, value_sigma: float = 1.0):
        super().__init__()
        self.encoder = UnifiedEncoder(modality_dims, dim)
        self.backbone = LatentDenoiser(dim, ctx_dim, layers=layers, heads=heads)
        self.pos_head = nn.Linear(dim, 1)
        self.val_head = nn.Linear(dim, dim)
        self.register_buffer("value_sigma", torch.tensor(float(value_sigma)))

    def forward_step(self, x0: torch.Tensor, revealed: torch.Tensor,
                     t: torch.Tensor, ctx: torch.Tensor):
        """One reveal step -> (pos_logits [B, K], mu [B, K, D])."""
        inp = torch.where(revealed.unsqueeze(-1), x0,
                          self.backbone.mask_tok.expand_as(x0))
        h = self.backbone.hidden(inp, t, ctx)
        return self.pos_head(h).squeeze(-1), self.val_head(h)


def maple_ladir_elbo(model: MapleLaDiR, dag: torch.Tensor,
                     order: torch.Tensor, x0: torch.Tensor,
                     ctx: torch.Tensor) -> torch.Tensor:
    """The fused objective: exact negative ELBO over (reveal position,
    latent value) for Uni-LaDiR thoughts under a MAPLE teacher order.

    Runs K teacher-forced reveal steps -- one backbone pass per step --
    collecting per-step position logits and per-position Gaussian log-probs,
    then defers to maple_elbo for the support-restricted accumulation.
    x0 [B, K, D] clean teacher latents, ctx [B, C] -> loss [B].
    """
    B, K, _ = x0.shape
    revealed = torch.zeros(B, K, dtype=torch.bool, device=x0.device)
    ones = torch.ones(B, 1, dtype=torch.bool, device=x0.device)
    pos_steps, val_steps = [], []
    for t in range(K):
        pos_logits, mu = model.forward_step(
            x0, revealed, torch.full((B,), t, device=x0.device), ctx)
        pos_steps.append(pos_logits)
        # Per-dim mean keeps the value term on a categorical-CE scale like
        # MAPLE's token term; summed NLL would dwarf the position term.
        val_steps.append(gaussian_logprob(mu, x0, model.value_sigma) / x0.shape[-1])
        # Out-of-place: forward_step saved `revealed` for backward.
        revealed = revealed.scatter(1, order[:, t:t + 1], ones)
    return maple_elbo(torch.stack(pos_steps, 1), torch.stack(val_steps, 1),
                      dag, order)


@torch.no_grad()
def model_reveal_order(model: MapleLaDiR, x0: torch.Tensor, ctx: torch.Tensor,
                       generator: torch.Generator | None = None,
                       greedy: bool = False) -> torch.Tensor:
    """The order the trained student would reveal positions in: sample (or
    greedily decode) the model's own position head step by step
    (unrestricted -- violations vs the teacher DAG are the eval metric
    MAPLE reports). [B, K].
    """
    B, K, _ = x0.shape
    revealed = torch.zeros(B, K, dtype=torch.bool, device=x0.device)
    order = torch.empty(B, K, dtype=torch.long, device=x0.device)
    for t in range(K):
        pos_logits, mu = model.forward_step(
            x0, revealed, torch.full((B,), t, device=x0.device), ctx)
        logits = pos_logits.masked_fill(revealed, -math.inf)
        if greedy:
            pick = logits.argmax(-1)
        else:
            pick = torch.multinomial(logits.softmax(-1), 1,
                                     generator=generator).squeeze(-1)
        order[:, t] = pick
        # Teacher forcing stays: revealed positions expose x0, not the
        # student's own mu -- this is an order probe, not free-running.
        revealed.scatter_(1, pick.unsqueeze(1), True)
    return order
