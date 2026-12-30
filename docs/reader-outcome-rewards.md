# Reader Outcome Rewards and stable RL on Qwen4-35B-A3B (Workbook #317)

Some engineering answers have no unit test: which kernel strategy will win, what a
refactor will cost, whether a training run will stall. The answer is prose, and the truth
is known only later. This page covers a reward for such prose and the settings that keep
full-parameter RL on Qwen4-35B-A3B stable.

The method is from *Decision Assistants* (Chandra, Goel, Pal et al., 2026,
[paper](https://decision-assistants.com/paper.pdf)). The code here was written from the
paper. The authors' repository has no license, so none of its code or prompts was used.

**Status:** tested on CPU with fake readers and a tiny random Qwen4. No training run and
no real reader model has been used with this code yet.

## The reward (`scripts/reader_outcome_rewards.py`)

1. The policy gets a background and an open question, and writes a forecast.
2. A reader model gets the forecast and multiple-choice questions the policy never saw,
   and gives a probability for every option.
3. Each question scores `2 * p_true - sum(p_k ** 2)` against what happened. The mean is
   the outcome reward.
4. In a second turn the reader flags writing faults. Each costs 0.01 (the paper's value for
   Qwen4-35B) to 0.02. The authors stopped a run at 0.03 on Inkling 2 Mini, because it
   optimized style over being right.

```python
from reader_outcome_rewards import MCQ, Reader, Task, evaluate, group_rewards, score_forecast

task = Task(  # invented example
    id="tile-size",
    background="A kernel reads its weights in tiles of 32 rows. Memory bandwidth is the limit.",
    question="What happens to speed and memory if we move to tiles of 64 rows?",
    mcqs=(MCQ("speed", "How does the median step time change?",
              ("Faster by 2% or more", "Within 2%", "Slower by 2% or more"), 0),),
)
reader = Reader("my-reader", family="anthropic", chat=call_my_api)  # messages -> text
scores = [None if truncated else score_forecast(task, text, reader, policy_family="qwen")
          for text, truncated in rollouts]
rewards = group_rewards(scores)   # None: no valid forecast, skip this group
```

| Rule | Why |
|---|---|
| The reader must be of another model family than the policy. `evaluate` also refuses the family of the reader used in training. | Models grade their own kind leniently, and a policy learns what its reader likes. |
| A task whose text contains a hidden question, or an option of five words or more, is refused. | The policy would be trained on the exam. |
| Options are shown in a fixed random order. | The position of an option must not hint at the truth. |
| An empty or truncated forecast gets 0.25 less than the worst valid one in its group. | Breaking off must never beat a bad answer. |
| A reader that gives no usable answer raises `ReaderError`. | That is not the policy's fault. |
| `evaluate` counts a missing forecast as an even guess and reports it. | Dropping it would flatter the model. |

The seven faults are `passive_voice`, `wordy`, `vague`, `unexplained`, `jargon`,
`incoherent` and `off_topic`. Two are also checked in code, whatever the reader says:

- `jargon`: Chinese, Japanese or Korean characters when the prompt has none.
- `wordy`: more than 10% of the six-word runs repeat earlier ones. The 10% is our choice.

Invented compound words are left to the reader, because real engineering terms look the same.

**Reading the numbers.** The paper calls `2 * p_true - sum(p_k ** 2)` the Brier skill score,
and `brier_reward` is that formula. An even guess scores 1/K there, not 0. Use
`skill_over_chance` for the usual meaning: 0 at chance, 1 when perfect.

Pass only the visible answer as the forecast. Removing reasoning text is the caller's job.

## Stable RL (`scripts/qwen4_rl_stability.py`)

```python
guard = FreezeGuard(model)                             # before the optimizer
optimizer = torch.optim.AdamW(guard.trainable(), lr=recipe.lr(0))
...
loss, metrics = ipo_loss(trainer_logprobs, sampler_logprobs, advantages, loss_mask)
...
guard.verify(optimizer)                                # after a step, and before saving
```

**Freeze guard.** It freezes the expert routers (`mlp.gate`) and the engram table
(`ple.ple_embedding.ngram_embedding`). In the published checkpoint that is 41 router
tensors, one of them in the MTP head, and 128 table shards. It raises if it finds no such
parameter, so a renamed module cannot turn it off. `verify` raises if a frozen parameter
can train, has a gradient, is in the optimizer, or changed. Tensors above about a million
values are compared at evenly spaced places only.

The paper says "expert routers", so `shared_expert_gate` stays trainable: it scales one
expert and chooses none.

**IPO loss.** A token gives a policy gradient only while its probability under the trainer
and the sampler differ by at most `eps`. The difference is computed as
`exp(max(p, s)) * -expm1(-|p - s|)`, because subtracting two nearly equal exponentials loses
all digits. The importance ratio is clipped in log space, and clipped tokens still learn.

| Setting | Here | Prime-RL default |
|---|---|---|
| `eps` | 0.2 | 0.3 |
| ratio limits | 0.1 to 10 | at most 1e4 |
| `kl_tau * (p - s) ** 2` | 0.001 | none |

The paper names the loss but not these three values. They come from our notes on the
published training setup. With Prime-RL's settings, `ipo_loss` matches its `IPOLoss`
(@ c55ee5ba49, Apache-2.0).

`Qwen4RLRecipe` holds the published optimizer settings: AdamW at 1e-5, ten updates of
warmup from a tenth of that, gradient norm 1, and 32 prompts with 16 rollouts each.

**Known risk.** RL on forecasts alone can weaken other skills. The paper reports "some
regression in general capabilities" away from its training data, and suggests mixing in other
data. Test those skills before and after a run. This code does neither.

## Tests

```sh
python3 -m pytest tests/test_reader_outcome_rewards.py tests/test_qwen4_rl_stability.py
```
