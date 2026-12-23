# Pedagogical RL

`scripts/pedagogical_rl.py` holds the parts of Pedagogical RL that are pure functions: the trajectory format, the
reward and the imitation loss. The method is from [Pedagogical RL: Teaching Models to Teach Themselves with
Privileged Information](https://oasys-lab.org/papers/pedagogical-rl.pdf) (Chakraborty, Ziems, Huang, Jiang, Bedi and
Khattab, 2026). The code was written from the paper's equations.

No trainer calls it yet. It does not sample rollouts, load a model or include the teacher prompt (the paper's
Appendix D).

## One step

A teacher sees the problem `x` and the answer `c`. The student sees only `x`.

1. The teacher writes `<think> plan </think> <student_thinking> demonstration </student_thinking> answer`.
   `parse_teacher` refuses any other layout. Give a refused rollout a reward of 0.
2. Render `student_target()` and run the current student on it twice, with and without `c`.
   `next_token_logprobs` gives the log-probabilities. `span_mask` picks the reasoning tokens for the leak score.
3. `pedagogical_reward(R, jump=g_jump(...), leak=g_leak(...))` scores the rollout, and `centered_advantages` centers a
   prompt's rollouts. The advantage applies to the whole teacher rollout, plan included.
4. `sft_example` keeps demonstrations that succeed and do not leak. Train the student on them with `assimilation_loss`.

## What the scores mean

Both scores are between 0 and 1, and higher is better. They multiply the task reward, so neither can make up for a wrong
answer.

| Score | Falls when | Tokens | Paper setting |
| --- | --- | --- | --- |
| `g_jump` | the student would have written something else | demonstration and answer | `beta` 0.25 to 1.5, `lam` 1 |
| `g_leak` | knowing the answer makes the words much likelier | reasoning only | `window` 10, `gamma` 0.3 |

`g_jump` does not measure progress. A rollout made only of the student's own first choices scores 1.

A rollout can raise `g_jump` by adding easy tokens. A larger `beta` limits that. The paper also skips repeated 4-grams in
its molecule task, and this module does not.

## Choices that are not in the paper

- `leak_flags` finds phrases such as "the given answer", and an opening sentence that announces the answer. It is a
  filter on training pairs and does not change the reward. It misses other wordings, which `g_leak` is for.
- Log-probabilities are floored at -100, so an impossible token gives a finite loss.
- The gate's weights are normalized in log space. The result is the paper's `sum(w * nll) / sum(w)`, and it holds when
  every weight is too small for a float.
- `GateConfig` has no defaults. The paper tunes `kappa` and the threshold per task and does not publish them.

If every token of a demonstration is surprising, the normalized loss still trains on it at full strength. The gate only
chooses between tokens of one demonstration, so filter weak demonstrations by reward first.
