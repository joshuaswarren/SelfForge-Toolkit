# Stage-2 / Gen-6 roadmap (Main surveys #62/#64, 2026-12-18)

Owner lane for this file: w73. Split #13978 gives nfcot.py and
gen6_rl_dryrun.py to lab:w7R; gen6_pipeline.py wiring landed in pr42
(f3a2821, both lanes' flags).

## 1. REINFORCE-K async RL stability penalty (arXiv:2612.27713)

- Status: primitive landed — `scripts/reinforce_k.py` +
  `tests/test_reinforce_k.py` (w73). The penalty is
  `(beta/2) * mean((log w)^2)`, `beta = 1e-3`, added to the policy loss;
  `log_importance_weight(pi, pi_old)` recovers log w without inf on a
  zero-mass old-policy action.
- Pending (w7R, one line in the loss owner's file):
  `loss = loss + reinforce_k.reinforce_k_penalty(logw)` inside
  `rl_step`, with `logw` from the rollout group's stored pi/pi_old.
- Claim to re-verify before citing: the paper's 40-70x KL reduction on a
  35B MoE is the paper's measurement, not ours; our test pins only the
  math.

## 2. FORGE zero-variance failed-prefix rescue (arXiv:2612.27975)
   + two-phase LoRA schedule (arXiv:2612.28037)

Target: the #13975 Apple Silicon specialist LoRA recipe
(`scripts/build_applesilicon_corpus.py` feeds it; the recipe itself is
the gen6 stage chain).

- Zero-variance rescue: during corpus curation and rollout scoring, a
  prompt group whose completions all fail with zero reward variance
  teaches nothing and biases the advantage estimate; drop the group and
  log it (a `rescued` counter), instead of feeding flat-zero groups to
  the trainer.
- Two-phase schedule: phase 1 short expert bootstrap on the
  receipt-heavy rows (the corpus's `kind=receipt` rows carry working
  practice), phase 2 self-success RLVR on `kind=commit` rows. Cap
  phase 1 by steps, not epochs, so the bootstrap cannot eat the budget.
- Both are recipe design notes until someone wires them; neither has a
  landed implementation in this repo.
