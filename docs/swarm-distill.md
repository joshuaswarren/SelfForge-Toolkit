# Collaborative self-distillation for Gen-5/Gen-6: SmolSwarm and Pi Swarm

Audit of Hugging Face's SmolSwarm recipe ([blog](https://huggingface.co/blog/smolswarm),
Dec 2026) and its [Pi Swarm](https://github.com/huggingface/pi-swarm) runner extension
(Apache-2.0), recording what `scripts/swarm_traj.py` ports and what it does not.
SmolSwarm-9B weights were not downloaded (standing rule #13450). Nothing here needs them.

## The recipe, and why it matters to SelfForge

SmolSwarm fine-tuned Qwen3.5-9B on **4,119 trajectories from its own successful
collaborations** — 4-agent teams over a shared message board, no hierarchy. Measured
outcomes:

- Team@4 on AoPS: 69.8% (base) → 76.0% (trained), using 75.6k output tokens vs 360k
  for a 16-agent base team at lower accuracy. Trained on teams of 4, gains grow at
  teams of 8–16 (+11.2 points on the hardest problems).
- **The counterfactual is the lesson for us.** A Solo-SFT control trained on
  *individual* solutions with 25% more supervised tokens raised solo accuracy
  (50.5→54.2%) but cut Team@4 to 60.6% — silent agents rose to 79%. Solo SFT teaches
  agents to ignore the board. Collaborative SFT improved *both* axes.
- Collaboration beat both token-matched serial reasoning (76% vs 65%) and majority
  voting at the same budget, with >2.4x derived-latency speedup.

Gen-5 already has the RL half (`scripts/team_rl.py`: CoMO message credit + Hydra
reward shaping). What it lacked is the **data half**: how to capture a board session
and decide which member trajectories are worth an SFT row. That is this script.

## Ported

All pure functions over one normalized record, covered by `tests/test_swarm_traj.py`.

| Pattern | Source | Function |
|---|---|---|
| Collaboration dynamics: posts/team, silent agents, silent teams, reply rate on mentions, coordination share | SmolSwarm "Collaboration dynamics" | `board_stats` |
| Team interaction test: a reply, a mention, or an answer revision after reading the board | SmolSwarm "Collaboration" filter | `team_interactions` |
| Member must have posted its own final answer on the board (this alone dropped ~1/3 of correct trajectories) | Same | `_shared_answer` |
| Quality drops: broken tool calls, repetitive loops, empty agreements, unverified answer changes, context overflow | Same | `quality_problems` |
| Three-axis keep/drop per member (correctness, quality, collaboration), reasons named | Same | `trajectory_verdict` |
| Per-member perspective row, loss masked to the member's own turns only | SmolSwarm "Self-distillation" (52.6M of 102.4M tokens in the loss) | `sft_row` |
| Batch run with per-reason drop counts | — | `build` / CLI |

## Input contract: `swarm-session/1`

One JSON object per line, as a runner adapter writes it (a Pi Swarm `.pi/swarms/<run>/`
directory or a Legion run both have the parts):

- `schema`, `session`, `problem_id` (the split-by-task key `gen5_dataset.py` uses),
  `goal`, `team_correct`, `context_window`.
- `board`: posts `{seq, ts, from, to[], kind, text, ref?}` — the same shape as Pi
  Swarm's `BoardEntry`.
- `members[]`: `id`, `role`, `final_answer`, `correct` (the verifier's per-member
  verdict — math/string match, test suite pass, whatever the task's checker says),
  `context_tokens`, and `events[]` — **the member's own view in the order it saw
  it**: `assistant`, `tool_call`, `tool_result` (with `is_error`), `board_post`
  (a teammate's post at the point it was delivered), `answer` (declared-answer
  marker, analysis-only).

Writing the adapter is the runner's job: for Pi Swarm, fold `board.jsonl` into each
member's transcript at its `readCursor` positions. The filter does not care how the
board was delivered — mention-wake, poll, or channel.

## Output contract: `swarm-sft/1`

`build` writes `swarm_train.jsonl` rows `{"schema", "problem_id", "session",
"member", "messages"}` where every message is `gen5_dataset.py`-compatible
(`role`, `content`, `tool_calls`, `tool_call_id`, `name`) plus a `loss` flag:
**1 on the member's own turns, 0 on the goal, tool results, and teammates'
posts** (delivered as `[board #seq @id] text` user messages). A trainer that
ignores `loss` trains on everything — legal but wrong for this data: it would
imitate teammates' text wholesale. A trainer that honors it reproduces the
recipe's masking. `prepare_corpus.py`/`gen5_train.sh` accept the rows as-is
once `loss` is consumed or stripped upstream; split is still by `problem_id`.

`report.json` counts drops per named reason so a run reads like the recipe's
funnel (e.g. "answer never shared on board" should dominate on base-model runs;
silent-team share falls after training).

## Checking a teammate's claim: `dissent_evidence_flip.py` (Workbook #349)

`swarm_traj.py` drops trajectories that agree without checking. This script makes training
rows that teach the opposite habit: doubt the claim, run a test that can tell the two answers
apart, then follow the result. The pattern comes from Snorkel's
[Swarms4Sci](https://research.snorkel.ai/thoughts/swarms4sci-agent-swarms-scientific-tasks/)
study, where 259 of 631 peer-claim adoptions were never checked. Snorkel published no traces,
so episodes must come from our own runs. The input format is in the script's docstring.

- `dpo` writes two pairs per episode: test before adopting, then follow the result. The wording
  is a fixed template around the episode's own text, so mix these rows with recorded data.
- `grpo` scores sibling rollouts. Only an answer that follows a discriminating test earns its
  task score. Adopting the claim untested costs 0.5, or 1.0 when the claim is a guess about how
  the benchmark was built. That holds even when the claim was right.
- An episode with a non-finite number, or a test that does not settle the dispute, refuses the
  whole batch.
- The `dpo` summary counts rows by outcome: `flip` when the result contradicts the claim,
  `confirm` when it supports it. Keep both: flips alone would teach a model to disagree by reflex.

The penalties are starting values and have not been tuned in a training run.

## Not ported, and why

| Pattern | Why it is not here |
|---|---|
| The swarm runner (board, wake rules, workspaces) | Pi Swarm already ships it for Pi sessions; Legion for training-scale runs. Recorders emit `swarm-session/1`, which is all the filter needs. |
| Derived-latency replay (15k prefill / 50 decode tok/s, per-agent clocks) | An eval metric, not a data filter. `team_rl.modeled_call_seconds` is the training-side equivalent. |
| Team prompts that elicit collaboration ("share early, verify independently, no blind agreement") | Prompt text belongs to the runner config (Pi Swarm's SWARM.md), not the data layer. The recipe's +12.6-point prompt iteration is worth mirroring there, not here. |
| GRPO with shared team reward (their "what's next") | `scripts/team_rl.py` already covers the credit machinery (CoMO, Hydra Eq. 2/5/6); a Gen-6 swarm-GRPO run wires these trajectories' per-member rewards into `como_advantages`. |
| Answer-equivalence checking (is "42" the same answer as "42.0"?) | Task-verifier territory. `final_answer`/`correct` arrive already judged; the board-share test is literal containment, which is what the recipe's board shows. |

## Gen-5/Gen-6 wiring

1. Run 4-agent teams on a verifiable task family (FineEnvs shards with a checker, or
   the `gen5-task/1` prompt set) with collaboration-eliciting prompts; record
   `swarm-session/1` per run.
2. `python3 scripts/swarm_traj.py sessions.jsonl -o data/swarm` → `swarm_train.jsonl`
   + drop report. Expect the base model to lose ~half its rows to silence; that is
   the dataset's shape, not a bug.
3. SFT warm start per `gen5_train.sh`, trainer masking loss to `loss: 1` messages.
4. Gate: Team@4 and silent-agent share on held-out problems, not just solo accuracy —
   the Solo-SFT failure mode is invisible in a solo eval.
