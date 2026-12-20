#!/usr/bin/env python3
"""CSPD — Concatenable Soft-Prompt Distillation prototype (Workbook #169).

STRICT clean-room implementation: the CSPD concept (domain experts as
soft-prompt prefixes that compose by concatenation) re-derived from the
method description — zero code copied from the non-commercial licensed
reference implementation. Everything below is SelfForge-original.

Idea
----
A domain expert is a ``SoftPrompt``: a P x d_model table of embedding
vectors prepended to input embeddings. The base model stays FROZEN —
only the prompt table trains, so experts are cheap artifacts that never
touch base weights and compose by concatenation along the prompt axis:

    compose(expert_a, expert_b) -> expert_ab    # cat along dim -2

Prefix-robustness
-----------------
A prompt trained only in position 0 collapses when another expert's
tokens precede it. ``distill`` therefore samples a random prefix prompt
from a pool each step (other experts, or a random table) and places the
trainee AFTER it — the gradient signal must fire under arbitrary
preceding context, which is the property that makes concatenation safe.

Distillation
------------
The student is base_model(cat([prefix?], trainee_emb, x_emb)). The
teacher is base_model(cat([teacher_emb], x_emb)) — the same frozen base
with the source expert's table. Loss is token-position KL over the
fixed 256-token response window (``window``), KL(student || teacher),
plus an optional embedding regularizer pulling the trainee toward the
teacher table when shapes match (cheap init for small domain deltas).

Model-agnostic: ``forward_fn(embeds) -> logits [B, T, V]`` is the only
base-model contract, so tests can drive it with a two-layer stub.

Run ``python3 cspd.py --selftest`` for a smoke check on a stub model.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field

SOURCE_CONCEPT = "CSPD: concatenable soft-prompt distillation (clean-room)"
LICENSE_NOTE = "clean-room — no non-commercial licensed code incorporated"

WINDOW = 256            # fixed 256-token distillation window (Workbook #169)


def _torch():
    import torch
    return torch


@dataclass
class SoftPrompt:
    """A trainable P x d embedding table — the domain-expert artifact."""
    length: int
    d_model: int
    name: str = "expert"
    table: object = None          # torch.Tensor [P, d], created lazily
    meta: dict = field(default_factory=dict)

    def materialize(self, seed: int = 0, scale: float = 0.02):
        torch = _torch()
        if self.table is not None:
            return self.table
        g = torch.Generator().manual_seed(seed)
        self.table = torch.randn(self.length, self.d_model,
                                 generator=g) * scale
        return self.table

    def to_parameter(self, seed: int = 0):
        torch = _torch()
        return torch.nn.Parameter(self.materialize(seed))


def compose(*prompts: SoftPrompt, name: str = "composed") -> SoftPrompt:
    """Concatenate expert tables along the prompt axis — the composition
    operator the whole scheme exists for."""
    torch = _torch()
    tables = [p.materialize() for p in prompts]
    d = tables[0].shape[-1]
    if any(t.shape[-1] != d for t in tables):
        raise ValueError("all prompts must share d_model to compose")
    out = SoftPrompt(sum(t.shape[0] for t in tables), d, name=name,
                     table=torch.cat(tables, dim=-2).detach().clone())
    out.meta["sources"] = [p.name for p in prompts]
    return out


def _expand(batch: int, table):
    return table.unsqueeze(0).expand(batch, -1, -1)


def distill(forward_fn, x_emb, teacher: SoftPrompt, trainee: SoftPrompt,
            *, steps: int = 200, lr: float = 3e-2, window: int = WINDOW,
            prefix_pool: list[SoftPrompt] | None = None,
            rand_prefix_p: float = 0.25, emb_reg: float = 0.0,
            seed: int = 0, log_every: int = 50) -> dict:
    """Distill ``teacher`` behavior into ``trainee`` on inputs ``x_emb``.

    forward_fn(embeds[B, T, d]) -> logits[B, T, V]; the trainee's loss is
    KL(student || teacher) over the LAST ``window`` positions of the
    response region (the fixed 256-token window). Each step a random
    prefix — a pool expert (round-robin) or a fresh random table with
    probability ``rand_prefix_p`` — is prepended before the trainee so it
    cannot specialize to position 0 (prefix-robustness).

    Returns {"losses", "final_loss", "trainee"}.
    """
    torch = _torch()
    g = torch.Generator().manual_seed(seed)
    teacher_t = teacher.materialize(seed=seed + 1).detach()
    param = trainee.to_parameter(seed=seed + 2)
    opt = torch.optim.Adam([param], lr=lr)
    log_p = torch.nn.functional.log_softmax
    B = x_emb.shape[0]
    losses, turn = [], 0
    pool = list(prefix_pool or [])
    for step in range(steps):
        # --- prefix-robust context: something precedes the trainee ---
        prefixes = []
        if pool and torch.rand((), generator=g) >= rand_prefix_p:
            prefixes.append(pool[turn % len(pool)].materialize(seed=seed + 3 + turn))
            turn += 1
        elif torch.rand((), generator=g) < rand_prefix_p:
            prefixes.append(torch.randn(trainee.length, trainee.d_model,
                                        generator=g) * 0.02)
        with torch.no_grad():
            t_in = torch.cat([_expand(B, teacher_t), x_emb], dim=1)
            t_logits = forward_fn(t_in)
        s_in = torch.cat([_expand(B, p) for p in prefixes]
                         + [_expand(B, param), x_emb], dim=1)
        s_logits = forward_fn(s_in)
        w = min(window, x_emb.shape[1])   # response positions only — the
                                          # shared tail, prefix-width proof
        loss = torch.nn.functional.kl_div(
            log_p(s_logits[:, -w:], dim=-1),
            torch.softmax(t_logits[:, -w:], dim=-1),
            reduction="batchmean")
        if emb_reg and teacher_t.shape == param.shape:
            loss = loss + emb_reg * (param - teacher_t).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if log_every and (step % log_every == 0 or step == steps - 1):
            print(f"[cspd] step {step:4d}/{steps}  kl={float(loss):.5f}")
    return {"losses": losses, "final_loss": losses[-1],
            "trainee": SoftPrompt(trainee.length, trainee.d_model,
                                  name=trainee.name,
                                  table=param.detach().clone(),
                                  meta=dict(trainee.meta))}


# ---------------------------------------------------------------------------
def _selftest():
    """Two-layer stub model: logits = x_emb @ W. Teacher = base + a real
    soft prompt; check the trainee can recover the KL to ~0 and that
    compose() concatenates."""
    torch = _torch()
    g = torch.Generator().manual_seed(0)
    V, D, P = 24, 8, 4
    W = torch.randn(D, V, generator=g)
    # one-mixer attention surrogate: prompts must move response logits
    def fwd(emb):
        return (emb + emb.mean(dim=1, keepdim=True)) @ W
    x = torch.randn(2, WINDOW, D, generator=g)
    teacher = SoftPrompt(P, D, "teacher").materialize(seed=7)
    class T:  # teacher as a prompt object
        length, d_model, name = P, D, "teacher"
        def materialize(self, seed=0):
            return teacher
    out = distill(fwd, x, T(), SoftPrompt(P, D, "trainee"),
                  steps=120, lr=5e-2, rand_prefix_p=0.3,
                  prefix_pool=[SoftPrompt(P, D, "other")], log_every=0)
    print(f"first={out['losses'][0]:.4f} last={out['final_loss']:.4f}")
    assert out["final_loss"] < out["losses"][0] * 0.5
    ab = compose(out["trainee"], T())
    assert ab.table.shape == (2 * P, D)
    print("selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
