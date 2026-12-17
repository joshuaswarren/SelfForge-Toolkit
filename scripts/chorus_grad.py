"""Generalized Sigsoftmax, the output-normalization part of CHORUS-GRAD.

    log p_v = z_v + log sigmoid(alpha * z_v + gamma) - log Z

Two learnable scalars for the whole head and no extra matrix multiply. The
sigmoid term is not linear in the hidden state, so the log-probabilities are
no longer limited to rank d + 1 over contexts (the softmax bottleneck).

Use on a pretrained model: wrap the logits, train the two scalars with the
adapter, and feed the result to any loss that takes logits::

    head = GeneralizedSigsoftmax()            # alpha = 0: exactly softmax
    logits = head(model(**batch).logits)
    loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())

``log_softmax(head(z))`` is the Sigsoftmax log-probability, so
``mopd.per_token_logp`` and the ``rl_fixes`` losses work on the output as is.

Differences from the reference head, which is trained from scratch with
alpha = 1 and alpha clamped to [0.1, 4]:
  * alpha starts at 0 so step 0 reproduces the base model exactly.
  * alpha may go negative, down to ``ALPHA_MIN``. The map stays increasing in
    z for every alpha > -1, so token ranking (greedy decoding, top-k
    membership) never changes; only the probabilities do.

Not here: the other three CHORUS-GRAD mechanisms (Chorus-PLE n-gram memory,
gradient-scaled residual tying, foldable byte-CNN prior). They change the
embedding tables during pretraining and do not apply to a frozen base.

shortcut: the transform is not foldable into the head weights, so a GGUF
served by llama.cpp samples from plain softmax. Greedy output is identical;
upgrade when a sampled-decoding run needs it (apply the two scalars in the
sampler).

Reference: Cheng Luo, "Escaping the Vocabulary Bottleneck at Zero LM-Head
Overhead" (2026), github.com/wdlctc/chorus-grad. That repository carries no
license, so this is written from the published formula, not from its code.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

ALPHA_MIN = -0.9
ALPHA_MAX = 4.0


def sigsoftmax_logits(logits: torch.Tensor, alpha, gamma) -> torch.Tensor:
    """``z + logsigmoid(alpha * z + gamma)`` in float32.

    The result is an unnormalized log-probability: ``log_softmax`` of it is
    the Sigsoftmax distribution.
    """
    z = logits.float()
    return z + F.logsigmoid(alpha * z + gamma)


class GeneralizedSigsoftmax(nn.Module):
    """The two-scalar Sigsoftmax head. ``alpha=0`` is plain softmax."""

    def __init__(self, alpha: float = 0.0, gamma: float = 0.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))
        self.gamma = nn.Parameter(torch.tensor(float(gamma)))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.clamp(ALPHA_MIN, ALPHA_MAX)
        return sigsoftmax_logits(logits, alpha, self.gamma)

    def log_probs(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(self(logits), dim=-1)
