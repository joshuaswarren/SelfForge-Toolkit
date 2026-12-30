# Merge-Guided MOPD helpers (`scripts/mopd.py`)

Clean-room additions from arXiv:2612.28478 to the existing multi-teacher
on-policy distillation module. The existing `mopd_advantages` / `mopd_loss`
and the mandatory `teacher_reward_hack_audit` gate are unchanged.

## Proxy shift and its Step-0 held-out gate

`z_Q,d = z_Ed + rho_d * (z_M - z_B)` adds a fraction `rho_d` of the merged
model's logit change over the shared base to the domain expert's logits
(`proxy_shift_logits`).

`gate_proxy_shift(merged_heldout, expert_heldout)` sets the shift
automatically once at Step 0:

    rho_d = 0.5   if M >= 0.90 * E_d
            0.0   otherwise

where `M` is the merged model's held-out domain score and `E_d` the domain
expert's. Non-finite scores or a non-positive expert score fail closed
(`rho = 0.0`).

## 3-way prefix stop loss `L_stop`

`three_way_stop_probs(logits, think_id=..., eos_id=...)` turns logits into the
three-way stopping distribution `(p(k_think), p(k_eos), 1 - P_stop)`.

`stop_loss(student_logits, teacher_stop_probs, *, think_id, eos_id, mask=None)`
computes

    L_stop(theta) = (1/|B|) sum_i (1/T_i) sum_t KL(pbar_E(h_it) || pbar_theta(h_it))

The student distribution is read from `student_logits` - the logits of the
sampled-token forward pass - so no extra forward pass is needed. The teacher
side is either precomputed `[B, T, 3]` probabilities (the expert's, which the
proxy teacher `q_d` preserves by construction) or `teacher_logits`. `mask`
marks valid prefixes; truncated rollouts are included.

## Selective negative-advantage down-weighting

`selective_downweight(advantages, verified=..., content_mask=..., factor=0.5)`
halves negative advantages on content tokens of verifier-passing responses:

    w_it = 0.5   if J = 1, token in V_cont and A_it < 0
           1.0   otherwise

Signs are preserved and the token-level teacher signal is retained.

## Combined objective

`merge_guided_mopd_loss(...)` returns the weighted sampled-token loss plus
`L_stop`, keeping the mandatory `audits` reward-hack gate.

Tests: `tests/test_mopd_merge_guided.py`.
