# Multi-agent RL for Gen-5: Hydra and CoMO

Audit of two multi-agent RL systems, recording what `scripts/team_rl.py` ports and what it does not.

- **Hydra** (Perplexity Frontier Research, Dec 2026): [blog](https://www.perplexity.ai/hub/blog/hydra-multi-agent-rl-for-research), [paper](https://r2cdn.perplexity.ai/research/perplexity-hydra-1.pdf), [harness + CLI](https://github.com/perplexityai/hydra) (Apache-2.0). Teams of weight-sharing peers research the live web over a shared message board. Rewards are reference-free citation checks minus group-relative cost and latency penalties.
- **CoMO** (Wang & Yue, Caltech, [arXiv:2612.10834](https://arxiv.org/abs/2612.10834)): Counterfactual Message Optimization. Each message is credited with the task reward it helps the other agents earn. The credit is estimated from the swarm rollouts GRPO already samples, with no replay. Trained at 4 agents, it was evaluated zero-shot at 512 agents and on 4M-token inputs.

The 321B `perplexity-ai/hydra-1-flash` weights were not downloaded (standing rule #13450). Nothing here needs them.

## Ported

All of these are pure functions of rewards, costs and log-probs, covered by `tests/test_team_rl.py`.

| Pattern | Source | Function |
|---|---|---|
| Counterfactual message reward + task advantage + optional board-gain residual; separate advantages for message tokens and final-answer tokens | CoMO Algorithm 1 | `como_advantages` |
| Group-relative dollar-cost penalty: cost divided by the group mean, gated off for all-zero groups, zero when the mean is zero | Hydra Eq. 2 | `shaped_rewards` with one term |
| Team penalty: web-tool cost plus modeled latency, both group-relative | Hydra Eq. 5 | `shaped_rewards` with two terms |
| Effort-dependent weights (low > high > max = 0) | Hydra App. B, Table 7 | `SINGLE_AGENT_COST`, `TEAM_TOOL_COST`, `TEAM_LATENCY` |
| Drop groups whose shaped rewards tie | Hydra Sec. 4.2 | existing `delight.group_advantages` → `flat` |
| Modeled call latency `a + b·P/1000 + c·N/1000`; team latency is the max over peers' finish times | Hydra Eq. 3, 4 | `modeled_call_seconds` |
| Turn-level credit redistribution: marked turns (language drift, repetition, tool error) give advantage to unmarked turns; total and sign preserved | Hydra Eq. 6 | `redistribute_marked` |
| Groundedness cell reward `0.5 ± 1/(2MN)`, with an "unverified" option that leaves the score unchanged | Hydra Sec. 3.1 | `groundedness_reward` |
| CISPO weight `min(p/μ, c)`, c = 6: every token keeps its gradient | Hydra Sec. 2.1 | `cispo_pg_loss` |

Two notes on CoMO:

- The paper's default is ω = δ = 1. Here `delta` defaults to 0 ("zero-decode CoMO"), because δ > 0 needs an extra board-free answer per agent, which the paper measured at 1.56× decoded training tokens. Zero-decode kept most of the gain in the paper's Table 2.
- Training CoMO needs tasks split into disjoint partial inputs, one per agent. None of the FineEnvs sources loaded by `scripts/fineenvs.py` are split that way. A Gen-5 CoMO run needs a partitioned task family, such as the paper's word counting, LongMemEval or GraphWalks shards.


## Hydra Flash extensions (#14082)

``scripts/hydra_flash.py`` adds MoE routing replay, top-k score centering at *k=32*, turn-level credit with a balanced anti-cheat verifier, and critical-path latency shaping. Unit tests in ``tests/test_hydra_flash.py``; operator notes in ``docs/hydra-flash-training.md``.

## Not ported, and why

| Pattern | Why it is not here |
|---|---|
| Top-k score centering (k = 32) | **In** ``hydra_flash.hydra_topk_score_centering_loss`` — still needs sampler top-k logprobs in rollouts. |'s top-k distribution at every position. Our samplers, and the FineEnvs rollouts, record only the sampled token's log-prob. |
| Async sampler/learner, G + S spare attempts, straggler cancellation, scheduler simulator | Infrastructure for a streaming learner. The toolkit trains from recorded groups. |
| Staleness mask (drop tokens more than 4 updates old) | A one-line mask once a trainer records the policy version per token. No trainer here does yet. |
| MoE routing replay | **Tape + replay mask** in ``hydra_flash``; engine still records experts at sample time. | (record and replay chosen experts), not a loss term. |
| Code Mode harness, message board (`send_message` / `wait_messages`), virtual compaction | Use the Apache-2.0 harness as is: `cargo install --locked --git https://github.com/perplexityai/hydra.git hydra-harness`. One lesson applies to any harness that compacts: return the summary as the result of a virtual `compact_conversation` tool call, not as text after the task. Hydra measured about +4 points on WANDR from that change. |
| Agentic citation grader (live web or offline sandbox) | Needs an LLM grader and web access. Only the cell-scoring rule is a pure function (`groundedness_reward`). |
| Exclude the whole team attempt when any peer hits an infrastructure failure | A filter in the trainer's rollout collection: drop the team row before grouping. |
| Mixed-effort training (one effort per group) | Sampling policy, not a function. Use one effort per group and the matching λ table above. |
