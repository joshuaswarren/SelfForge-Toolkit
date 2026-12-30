# Verifiable RLVR toolkit — T1-06 (Reasoning Compression & Verifiable RLVR)

## Multi-turn online RLVR

`train_qlora.py --online-rlvr` switches the trainer from supervised training
to online reinforcement learning. Supply one task per JSONL line:

```json
{"prompt":"What is 6 multiplied by 7? Reply with just the number.","answer":"42"}
```

```bash
python3 scripts/train_qlora.py --online-rlvr \
    --model /path/to/base --corpus tasks.jsonl --out runs/online-rlvr
```

By default each step samples four independent trajectories from the current
policy. Each trajectory gets up to three attempts; a miss receives fixed
retry feedback without the expected answer. A stripped exact match ends
the trajectory and earns reward 1. The group-relative update scores only
assistant-generated tokens, not the original prompt or retry instructions.
Groups with identical rewards provide no learning signal and are skipped.
The output includes `adapter/` and `rlvr_receipt.json`, which records
rollout outcomes and optimizer steps. This mode uses the same default
hybrid full-attention LoRA policy as supervised training.

Use `--rlvr-steps`, `--rlvr-group-size`, `--rlvr-turns`,
`--rlvr-turn-tokens`, and `--seq-len` to bound the work. This is a local
text-only verifier: it does not execute completions, call tools, or use the
offline program verifiers below.

## Offline primitives

Three clean-room, stdlib-only pieces for the Gen-8 offline-RL path:

## `scripts/prob_weighted_grpo.py` — self-damping prob-weighted GRPO

Reshapes GRPO advantages from rollout metadata (`reward`, `n_tokens`,
`mean_log_prob`) to compress reasoning length:

- `adv = (r − mean r)/(std r + ε)` — the group-relative baseline.
- **Self-damping gate**: `gate = clamp((acc − accuracy_floor)/(1 − accuracy_floor))`
  — zero compression pressure below `accuracy_floor` (0.20); hard problems
  keep every reasoning token.
- **Prob-weighted**: each correct rollout's length boost is scaled by the
  policy's own trajectory probability, floored at `exp(min_log_prob)`
  (−1.0 → e⁻¹). A lucky low-probability pass is not evidence its reasoning
  was wasteful.
- Only correct rollouts earn the boost; a wrong answer never profits from
  being short. The boost favors the shortest confident correct sibling.
- `n_tokens` must be an explicit non-negative integer; a missing count is
  refused, never read as 0. Shaping parameters must be finite.

Receipt schema: `prob-weighted-grpo/1`.

## `scripts/mutant_killing_reward.py` — zero-FP unit-test reward

Rewards a proposed unit test by the mutants it kills:

1. The test must pass on the reference — any failure is a false positive
   → reward 0.0 (the zero-FP contract).
2. Mutants must be *distinguishable* (different output than the reference
   on ≥1 input case); equivalent mutants leave the denominator. Without
   input cases nothing is proven and the reward is 0.0.
3. `reward = killed / n_distinguishing`.

`make_python_mutants` generates deterministic single-site flips (arithmetic,
each operator of a comparison chain, constants); `load_fn` compiles source/AST into a fresh
namespace. Receipt schema: `mutant-killing-reward/1`.

## `scripts/miss_only_distill.py` — execution-verified distillation filter

A distillation row is kept only when:

1. **Miss-only** — the student's own answer fails execution verification
   (crash, or output ≠ consensus). Distilling hits teaches nothing. A row
   with no student program is dropped as `missing_student`.
2. **Multi-teacher consensus** — ≥ `quorum` (2) distinct teachers each
   execute successfully AND agree on the modal output; when `expected` is
   pinned the consensus must equal it. One confident teacher error never
   enters the corpus. Each non-blank string id has one vote, and none if its
   own verified outputs disagree. Outputs of different types never agree
   (`[1]` is not `"[1]"`, `1` is not `1.0`).

Kept rows carry the shortest agreeing teacher trace (compression-aligned).
Receipt schema: `miss-only-distill/1`.

## Tests

`tests/test_prob_weighted_grpo.py`, `tests/test_mutant_killing_reward.py`,
`tests/test_miss_only_distill.py` — synthetic CPU tests (~1 s): gate
ramp + floor semantics, confidence flooring, no-short-wrong, FP rejection,
equivalent-mutant exclusion, consensus/quorum rules, deterministic replays,
selftests.
