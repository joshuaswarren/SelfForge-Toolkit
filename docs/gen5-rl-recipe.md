# Gen-5 RL recipe + held-out verification

`scripts/gen5_recipe.py` is the orchestration layer that runs one Gen-5 RL
update end to end on CPU-testable tensors. It composes the pieces that
already exist in this repo:

1. **Records** — `fineenvs.py` `gen5-task/1` + `gen5-traj/1` JSONL
   (`load_records`), or the fixture loaders for tests.
2. **Grouping** — `group_trajectories` buckets published trajectories by
   task and harness. Trajectories on held-out tasks are dropped and
   counted; they are teacher demonstrations (success-only), never RL
   gradient.
3. **Reward** — `reward_fn_for` / `score_responses`. harbor `answer`
   tasks grade exact_short; verifier kinds that need a real grader
   (lean-comparator, repo2rlenv suites) require an explicit `verify`
   callable and raise without one.
4. **Advantage** — `delight.group_advantages` (Delightful Policy
   Gradient). Zero-variance groups get advantage 0 and are flagged in the
   receipt for the ArtRL stage.
5. **Invariant kernel** — every rollout logp goes through
   `invariant_kernel.invariant_logp`, the single fixed-order op shared by
   rollout and train. `_invariant_audit` compares rollout logits vs
   trainer-recomputed logits; a nonzero gap (IS ratio != 1) fails the
   step receipt.
   `RecipeConfig(parity_check=True, parity_engine=...)` adds the stage
   upstream of that op: each rollout's generated tokens are re-scored by
   prefill and by prefill+decode and must be bit-identical
   ([invariant-parity.md](invariant-parity.md)).
   Before any of this, `RecipeConfig(require_ttsp_gate=True, ttsp_gate=...)` refuses the step unless the Stage-0
   self-pretraining held-out-perplexity gate passed ([ttsp-stage0.md](ttsp-stage0.md)).
6. **Losses** — Delightful PG on per-rollout mean logp over the sampled
   tokens (masked prompt and padding positions do not count), plus the
   Full-Vocab OPD + DPG fused loss
   (`full_vocab_opd.opd_delight_combined_loss`) when a teacher packet is
   supplied.
7. **ArtRL** — zero-variance OptBench groups route through
   `artrl_rewriter.route_zero_variance_groups`; the rewriter refuses
   held-out ids and the recipe audits the same set.

`rl_step` returns a receipt whose `loss` field is the differentiable
combined loss — the caller runs `loss.backward()` and the optimizer step.
`losses.total` is the same value detached, for receipts. With
`invariant_check` on (the default), the audit is strict: a rollout that
carries logits but no `train_logits`, or a step with zero audited
rollouts, fails the receipt rather than passing vacuously. The PG/DPG
gradient flows through `train_logits` when it exists; with
`invariant_check` off a rollout may fall back to its engine logits (no
gradient guarantee — that is what the check is for). `receipt["loss"]`
is a tensor: drop it before serializing the receipt to JSON.

```python
cfg = RecipeConfig(opd_weight=0.5, invariant_check=True,
                   held_out_ids=held_ids)
rec = rl_step(task, policy_rollouts, cfg, teacher=teacher_packet,
              verify=grader, artrl_ctx=ctx)
assert rec["ok"] and rec["invariant_kernel"]["bitwise"]
rec["loss"].backward()
opt.step()
```

`scripts/gen5_recipe.py --demo` runs the CPU smoke over the committed
FineEnvs fixtures; `--records DIR` prints the group/drop counts for a
real `fineenvs.py` output directory.

## Held-out verification

`scripts/gen5_verify.py` grades a candidate on the `split == "heldout"`
slice and emits a `gen5-verify/1` receipt:

- `audit_isolation` proves no held-out task id appears in any training
  input (train tasks, RL prompts, trajectories). The CLI `--audit FILE`
  flag runs it before a single generation is spent and aborts on any
  leak.
- `grade_task` uses the task's own verifier. Ungradable verifier kinds
  are recorded as errors, never silently scored; the verdict is PASS
  only when `score >= --min-score` **and** `n_errors == 0`.

```bash
python3 scripts/gen5_verify.py --tasks heldout.jsonl \
    --endpoint http://127.0.0.1:8115/v1 --model selfforge-gen5 \
    --min-score 0.8 --out verify.json --audit train_tasks.jsonl
python3 scripts/gen5_verify.py --tasks heldout.jsonl \
    --responses recorded.jsonl --min-score 0.8   # offline replay
```

Tests: `tests/test_gen5_recipe.py`, `tests/test_gen5_verify.py` — all CPU,
no endpoints, no model downloads.
