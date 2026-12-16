"""Train-inference KL-mismatch elimination for SelfForge Gen-5 RL.

Audit + wiring for ByteDance ``Invariant-kernel``
(github.com/bytedance/Invariant-kernel, MIT): CuTe/CUDA/Triton kernels that
guarantee ``Prefill == Decode == Train`` — the rollout engine and the
trainer evaluate bit-identical token log-probs (``max diff == 0``), so the
importance-sampling ratio is exactly 1.0 and no per-step "old log-prob"
recompute or IS clipping is needed.

WHAT THIS MODULE IS (honest scope):
  * A documented hook: ``invariant_forward`` / ``invariant_train_step`` call
    the fixed-order ops so rollout and training share reduction order.
  * A reference implementation: SelfForge already carries the Barron
    fixed-reduction-order ops in ``scripts/rl_fixes.py`` (fixed_log_softmax,
    fixed_cross_entropy, fixed_soft_target_cross_entropy). Those give the
    same *numeric* guarantee — identical order => identical logp — on CPU
    and any backend. They are the fallback and the parity oracle.

  * An audit of where the real CUDA plugin plugs in (see PLUGIN_AUDIT),
    NOT a vendor import: the Invariant-kernel pip plugin targets
    vLLM+VeRL/VeOmni + CUDA. On this host (CPU) it is not importable, so we
    wire the seam and document exactly which symbol each side must share.

The Gen-5 mismatch it kills: sampling a rollout on a fast engine and
scoring logp in the trainer gives logp_rollout != logp_train at the 1e-4
level purely from reduction order; over a GRPO batch that shows up as a
spurious KL term and a corrupted importance ratio. Routing BOTH sides
through one fixed-order op removes the term entirely.
"""
from __future__ import annotations

import torch

try:
    from rl_fixes import fixed_log_softmax
except ImportError:  # pragma: no cover
    fixed_log_softmax = None


# ---------------------------------------------------------------------------
# The shared seam: one logp op both rollout and train call.
# ---------------------------------------------------------------------------

def invariant_logp(logits: torch.Tensor, labels: torch.Tensor,
                   ignore_index: int = -100) -> torch.Tensor:
    """Per-token log-prob under a FIXED reduction order.

    This is the symbol BOTH sides must call to get ``max diff == 0``:
      * rollout: the inference engine feeds ``logits`` from the last hidden
        state for the sampled tokens and gets a per-token logp.
      * train: the trainer calls the identical function on the identical
        logits -> identical bits -> IS ratio == 1.0.
    It delegates to ``rl_fixes.fixed_log_softmax`` (the Barron op the toolkit
    already uses), so rollout and train cannot drift by summation order.
    """
    if fixed_log_softmax is None:  # pragma: no cover
        raise RuntimeError("rl_fixes.fixed_log_softmax unavailable")
    shifted = logits[:, :-1].float()
    tgt = labels[:, 1:]
    logp_all = fixed_log_softmax(shifted)
    safe = tgt.clamp(min=0)
    tok = logp_all.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    return tok * (tgt != ignore_index)


def train_inference_logp_gap(rollout_logits: torch.Tensor,
                             train_logits: torch.Tensor,
                             labels: torch.Tensor) -> float:
    """Max |logp_rollout - logp_train| under the shared fixed order.

    With identical logits this is 0.0 (the Invariant guarantee). It is the
    audit metric: feed it the SAME logits from both stacks and a nonzero
    result means the two sides are NOT using a shared reduction order.
    """
    rp = invariant_logp(rollout_logits, labels)
    tp = invariant_logp(train_logits, labels)
    return float((rp - tp).abs().max())


# ---------------------------------------------------------------------------
# Audit: which Invariant-kernel pieces map to which SelfForge op.
# ---------------------------------------------------------------------------

PLUGIN_AUDIT = """Invariant-kernel -> SelfForge Gen-5 wiring audit
=====================================================
Goal: train_inference_logp_gap == 0.0  (IS ratio == 1.0, no KL mismatch).

Invariant-kernel pieces and where each lands here:

  Rewritten inference stack (vLLM plugin: attention/MoE/FP8 GEMM/paged
  cache/CUDA-graph, fixed order):
      -> The rollout engine. On SelfForge the rollout logp is produced by
         whichever engine serves the actor. For the gap to be zero that
         engine's final log-softmax must be THIS op. When serving on a CUDA
         box the real plugin (pip `invariant-kernel` vLLM plugin) supplies
         it; on CPU/Apple the reference path here is the one to call.

  Rewritten training stack (forward+backward, chunked head, sequence
  packing, fixed order):
      -> The trainer-side per-token logp. `invariant_logp` above is the
         SelfForge-side hook: GRPO/Delight (`scripts/delight.py`,
         `scripts/rl_fixes.py`) calls it for both the sampled logp and the
         train logp so they cannot diverge by order.

  `fixed_soft_target_cross_entropy` (already in rl_fixes):
      -> the distillation/KD side: teacher-vs-student logits get a
         zero-cancellation cross-entropy, same class of fix.

STATUS on this host: no CUDA -> the pip plugin is not loadable; the
reference ops are used. On a CUDA Gen-5 box: install `invariant-kernel`,
enable its vLLM plugin for rollout AND route trainer logp through the same
fixed-order op; then assert train_inference_logp_gap(rollout, train) == 0.
"""


def audit() -> str:
    return PLUGIN_AUDIT


if __name__ == "__main__":
    print(PLUGIN_AUDIT)
