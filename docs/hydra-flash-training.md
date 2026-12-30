# Hydra 1 Flash training modules (#14082)

Pure-Python/Torch helpers in ``scripts/hydra_flash.py`` — no ``perplexity-ai/hydra-1-flash`` weights.

| Module | Role |
|--------|------|
| ``MoERoutingTape`` / ``apply_moe_routing_replay`` | Record expert choices at sample time; mask learner router logits to the replayed set |
| ``hydra_topk_score_centering_loss`` (k=32) | Training–inference drift correction (wraps ``rl_fixes.score_centering_loss``) |
| ``turn_level_credit_redistribute`` + ``balanced_anticheat_verifier`` | Hydra Eq. 6 turn credit with fail-closed cheat-signal checks |
| ``critical_path_seconds`` / ``critical_path_latency_shaping`` | Multi-agent critical-path latency penalty (group-relative, ``team_rl.shaped_rewards``) |

Tests: ``tests/test_hydra_flash.py``. See also ``docs/multi-agent-rl.md`` and ``scripts/team_rl.py``.
