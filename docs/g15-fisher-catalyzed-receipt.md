# G15 receipt: the fisher_catalyzed arm in the fixed-budget credit ablation

Adds the third mechanism to `scripts/sample_efficiency_ablation.py` (#206's
outcome-RL vs credit ablation): arms are now `sparse_outcome` (outcome RL),
`causal_localization`, `shuffled_localization` (control), and
`fisher_catalyzed`. Schema `selfforge-causal-sample-efficiency/3`.

## Mechanism

`fisher_catalyzed` keeps the outcome credit (+1/-1 per step, like
`sparse_outcome`) and scales it per trace by the fresh, untrained policy's
**Fisher engagement**: the squared gradient norm of that trace's summed action
log-probability over the update directions, mean-normalized over the cell. The
update concentrates on traces the current policy is most sensitive to, at one
extra backward per trace — reported per cell as `fisher_backward_used`, the
same cost honesty as causal's `verdicts_used`. The Sidak alpha widened to
cover the four new comparisons (2 mechanism arms x 2 controls per budget);
with the default 3 budgets and 3 seeds that is alpha = 0.004265 per
comparison, down from 0.00851.

Every other control is untouched: same nested traces, same policy seed, same
update schedule, same centering/scaling, same held-out graders (42
OptBench-v5h + 20 OptBench-Apple held-out tasks; the pool loader refuses
held-out contamination).

## Measured results

### Synthetic harness run (this host, CPU, 3 seeds)

`python3 scripts/sample_efficiency_ablation.py --synthetic --seeds 3`
(2,000-trace synthetic pool, 62 held-out synthetic tasks, exact-engagement toy
policy; solve rate over 3 seeds):

| budget | sparse_outcome | causal_localization | fisher_catalyzed | shuffled (control) |
|---|---|---|---|---|
| 100 | 54.3% | **100%** | **71.0%** | 33.3% |
| 500 | 95.2% | 100% | 95.2% | 86.6% |
| 2000 | 100% | 100% | 100% | 92.5% |

Comparisons at budget 100 (Sidak-corrected): causal vs sparse **+45.7 pp**
(p < 0.0001, significant), causal vs shuffled +66.7 pp (significant);
fisher vs sparse **+16.7 pp** (p = 0.0003, significant), fisher vs shuffled
+37.6 pp (significant). At budgets 500 and 2000 the toy task saturates and no
comparison is significant. Costs: fisher used 100/500/2000 outcome verdicts
(like sparse) plus 100/500/2000 Fisher backwards; causal used 192/945/3704
verdicts. `budget_to_match_sparse_max`: causal 100, fisher 2000, shuffled
never.

This is a **harness-detection result on the synthetic family, not an
OptBench result** — the report carries the same note.

### Real-policy runner verification (this host, CPU)

`scripts/ablation_lora_policy.py` executed end to end on CPU against a locally
built random-init 2-layer Llama (32 hidden, 2 layers, peft LoRA r=16) with a
60-trace pool (all with retries), budget 10, 1 seed, max-tokens 8: all four
arms trained through the clipped-PPO path, the fisher cell ran the new
`sensitivity` pass (10 backwards for 10 traces, reported as
`fisher_backward_used: 10`), and every cell was graded on all 62 real held-out
tasks through the benchmarks' own verifiers. 0/62 solved — the correct outcome
for a random-init model, and exactly why this run verifies the runner, not a
benchmark score. Cells checkpointed to `<output>.cells.jsonl` and a rerun
resumed without recomputation.

## What is still open (for a CUDA lane)

The real fixed-budget run the goal points at — the real trace pool
(`all-attempts-*.jsonl`, 1,324 usable traces) through
`ablation_lora_policy.py --budgets 100 500 2000` on a CUDA GPU — is wired and
waiting: `--synthetic`/`--plan` validate any pool without training first.
This receipt's runs are host-local CPU runs of this worker; the GPU run
belongs to whichever lane owns that machine.
