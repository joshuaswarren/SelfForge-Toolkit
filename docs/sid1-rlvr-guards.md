# SID-1 RLVR collapse guards (workbook #81)

`scripts/sid1_rlvr_guards.py` implements two training traps from
[sid.ai SID-1](https://www.sid.ai/research/sid-1-technical-report):

## Tokens-In / Tokens-Out (TI/TO)

Multi-turn tool-call rollouts must train on the exact `prompt_ids` and
`gen_ids` sampled at rollout time. Never rebuild with
`tokenizer.apply_chat_template(parse(response))` between sample and loss.

- `validate_policy_rollout_tito` — refuses missing ids or label drift
- `labels_for_continuation_training` — canonical masked labels from ids only,
  aligned with `prompt_ids + gen_ids`: `-100` for each prompt id, then `gen_ids`.
  Do not shift them, because the losses do

Enable on Gen-5 RL: `RecipeConfig(tito_strict=True)`.

## Dr. GRPO watchdog

Mean-only group advantages (`advantage_norm="dr_grpo"`) plus per-step
logging of `corr(advantage, length)` and OOV tail logit mass. When
correlation turns sharply negative, a soft length penalty adjusts
advantages so long failed rollouts do not pump unallocated logits.

Enable: `RecipeConfig(advantage_norm="dr_grpo", sid1_watchdog=True,
valid_vocab_size=<in_vocab>)`.

## Hybrid SWA G*

Optional `HybridSwaConfig` / `configs/hybrid-swa-3l2g.example.yaml` for
`3L2G` local SWA + pinned terminal global layer (jina-reranker-v3.5).

`hybrid_swa_from_dict` refuses what it cannot apply: an unknown key, an
unsupported `pattern`, a `swa_window` that is not a positive int, or a
`pin_terminal_global_layer` that is not `true`/`false`. See
[wb335-swa-nax-audit.md](wb335-swa-nax-audit.md) for the audit, including how
MLX runs windowed layers during training.
