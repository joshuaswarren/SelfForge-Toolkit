# Sample-Efficiency Breakthrough Lab (`selfforge/efficiency_lab/`)

A controlled, fixed-budget ablation harness for the question *how few verified
traces does a mechanism need?* (Joshua #16166). Budgets are **100, 500 and
2,000 verified traces**. At every budget each arm consumes exactly that many
traces and takes the same number of optimizer steps as the others, so the only
thing that differs between arms is the mechanism under test.

```bash
python3 -m selfforge.efficiency_lab --simulate --out-dir runs/efficiency-lab      # toy CPU student (4 epochs, lr 0.1)
python3 -m selfforge.efficiency_lab --plan --pool receipts/gen8-sft.jsonl \
    --budgets 100,500,2000                                                      # real pool, no training
```

## Controls (what the harness holds fixed)

| control | how |
|---|---|
| sample budget | `BudgetGuard` refuses the N+1'th trace an arm consumes; `traces_used` is reported per cell |
| same traces | every arm draws from one nested plan (`nested_plan`): the 100 are among the 500, among the 2,000 |
| same starting point | `cell_seed(cfg, budget)` carries no arm term: every arm at a budget starts from identical weights and batch order |
| same compute per sample | `LabConfig.steps_for(budget) = ceil(budget / batch) * epochs` for every arm (reported, asserted in tests) |
| same loss scale | the credit arm's weights are normalised to mean 1 |
| same scoring | one `holdout_eval(student) -> {name: score}` for all arms, evaluated on a fresh student per cell |
| reproducible | seeds derive from `(config.seed, budget, arm)`; two runs give byte-identical results (minus wall time) |

## The four arms (`arms.py`)

| arm | mechanism | differs from baseline in |
|---|---|---|
| `raw_sft` | plain SFT, uniform loss weight, fixed depth | nothing - the control |
| `coreglass_credit` | **Coreglass-diff causal credit.** A fix is worth the register spills it removed: `credit = 1 + 2 * spill_fraction * minimality`, where `spill_fraction` is the share of the reference kernel's spills the fix removed (from `CoreglassCounters`) and `minimality = minimal_diff_lines / diff_lines` within the group of fixes of the same task - the smallest diff that removes the spills gets 1, a bigger change that removed the same spills is discounted. Traces with no counter evidence keep weight 1. | loss weights |
| `fast_weight` | **Surprise-gated nightly fast-weight LoRA consolidation.** The budget arrives in nightly chunks; a fast LoRA (high learning rate, slow store frozen) is trained on the chunk and folded into the slow store only if (1) it lowered the chunk-probe NLL by more than `surprise_gain` nats - a model that was not surprised has nothing to consolidate - and (2) the consolidated student does not regress on any **unseen holdout** (OptBench-v5h + the OptBench-Apple held-out split in a real run). Either gate failing restores the pre-night snapshot. | optimizer trajectory |
| `looped_cluster` | **Looped depth + marginal-NLL halting + orthogonal clustering.** A weight-tied block loops up to `max_loops`; a sequence stops adopting loops once the marginal NLL gain of a loop falls below `halt_eps`. The budget is spread over `clusters` clusters whose centroids are re-orthogonalized every k-means iteration (`max |cos| < 1e-4`), allocated proportionally to cluster size, filled from the plan's order inside each cluster. | architecture, sample selection, halting |

## What a result carries

`LabResult` (`selfforge-efficiency-lab/1`): one `ArmResult` per (budget, arm)
with `traces_used`, `steps`, `tokens`, train NLL, every holdout score, and the
arm's own diagnostics - the nightly log (surprised / consolidated / rolled back,
holdout scores before and after), the halting histogram and mean loops, the
cluster sizes, quotas and `max_abs_cosine`. `metrics.arms[arm]` adds the
sample-efficiency view: score at every budget, `traces_to_target` (first
budget reaching `LabConfig.target`) and the AUC over log-budget.

## Running for real

The built-in student (`student.ToyStudent`: vocab 32, d_model 16) exists so the
harness, its guards and its report run end to end on CPU in tests and in
`--simulate`. **Simulated scores are dev-set fit measures, not benchmark
results.** A real run injects:

```python
from selfforge.efficiency_lab import LabConfig, run_ablation, render_markdown, to_json
from selfforge.efficiency_lab.traces import load_pool

pool = load_pool("receipts/gen8-sft.jsonl")          # selfforge-gen8-sft/1 rows + coreglass counters

def student_factory(arm, seed):
    return MyStudent(seed=seed, looped=(arm.value == "looped_cluster"))   # train_step / probe_nll /
                                                                         # snapshot / restore / consolidate
def holdout_eval(student):
    return {
        "optbench_v5h": grade_v5h(student),                    # scripts/optbench_v5h.py holdout pass rate
        "optbench_apple_heldout": grade_apple(student),        # scripts/optbench_apple_heldout.py floors
    }

result = run_ablation(LabConfig(budgets=(100, 500, 2000), target=0.8), pool,
                      student_factory, holdout_eval,
                      note="real student; holdouts = OptBench-v5h + OptBench-Apple held-out")
```

The fast-weight arm's guard then refuses any consolidation that would lower
either holdout score. `--plan --pool FILE` validates a real pool against the
budgets (nesting, cluster allocation) without training.

## Step credit vs outcome reward (`scripts/sample_efficiency_ablation.py`)

A separate, narrower question (Joshua #16160/#16167): does telling the policy
*which step* failed need fewer verified traces than telling it only whether the
task was solved? Every arm trains on the same 100, 500 or 2,000 traces with the
same seed. Only the credit of each step differs:

| arm | credit of a step |
|---|---|
| `sparse_outcome` | the final outcome, +1 or -1, copied to every step |
| `causal_localization` | the step's own verifier verdict, +1 or -1; 0 if it was not judged |
| `shuffled_localization` | control: the same verdicts, shuffled within the trace |

The score is the solve rate on all 42 OptBench-v5h and 20 OptBench-Apple
held-out tasks. A run that scores fewer tasks is refused, and so is a training
pool with a held-out or private task ID or a held-out task's spec or reference
code. Arms are compared with an exact McNemar test on one majority vote per
task, with alpha corrected for the number of comparisons.

**There is no real result yet.** A real run still needs:

1. A pool where the arms disagree more often. `--pool FILE` checks a pool without
   training. The best one so far is the RSI-3 runner's Gen-7 attempt log
   (`all-attempts-selfforge-30b-dense-gen7-jw16.jsonl`, real CUDA verdicts). On
   2026-12-23 it held 1,324 usable distinct traces of 30 tasks: enough for the
   100 and 500 budgets, not for 2,000. The arms credit only 49 of 802 steps
   differently at budget 500. The runner allows two attempts, and only a retry
   that succeeds separates the arms. With so little signal, "no difference" would
   prove nothing. More attempts per task would help.
   `optbench_apple_eval.py` samples at temperature 0, so repeat runs of one model
   add no new traces.
2. A CUDA GPU. `scripts/ablation_lora_policy.py` is the real policy: a fresh LoRA
   per run on one shared base model, trained with the clipped PPO objective and
   graded by the benchmarks' own verifiers:

```bash
python3 scripts/ablation_lora_policy.py --model Qwen/Qwen3-4B \
    --pool all-attempts.jsonl --budgets 100 500 --output report.json
```

It trains 3 arms x budgets x seeds (27 runs by default). Finished runs are saved
in `report.json.cells.jsonl`, and the same command resumes after a lost session.
"Solved" means correct output; speed is not graded. The learning rate and LoRA
size are untuned defaults.

`--synthetic` runs all of it on CPU with a toy policy and perfect verdicts:

| traces | sparse | shuffled | causal |
|---|---|---|---|
| 100 | 45% | 31% | 100% |
| 500 | 96% | 80% | 100% |
| 2,000 | 100% | 97% | 100% |

This only shows that the harness can detect a difference and that the control
works. The size of the gap comes from the toy's settings. It says nothing about
OptBench. The causal arm also reads more verdicts per trace (1.9 here against 1),
which each report lists as `verdicts_used`.

## Gen-8.2: three matched SFT arms (Joshua #16167)

```sh
python scripts/gen82_ablation.py --dry-run --output toy.json
python scripts/gen82_ablation.py --dry-run --pool scored.jsonl --output slices.json
python scripts/gen82_ablation.py --model Qwen/Qwen3-4B --pool scored.jsonl --output report.json
```

Without a pool, the dry run exercises the full comparison on synthetic tasks
with random verifier ranks. These are not benchmark results. With a pool it
returns only a validated manifest of trace IDs and counts. Use the same public
`--trace-out` or RSI-3 logs as above, adding a finite `forward_verifier_score`
(higher is better) to each row or the last attempt of each RSI-3 episode.
Supply scores from a frozen verifier without using the holdouts. The CUDA run
executes generated code via the existing graders; use an isolated machine.

`--seed` fixes one nested order stratified by final outcome and single vs
multiple attempts. The 100, 500 and 2,000 budgets count **all** verified
traces, including failures. Each arm uses the same order, initializations
(`--seeds 3`), and mean-one action weights for one pass of supervised training:

- `outcome_only_sft` imitates every attempt in solved trajectories.
- `causal_localization` imitates only individually verified passing steps.
- `forward_verifier_ranked` weights the first arm by ascending verifier rank
  among solved traces **inside the slice**, averaging ties. No extra candidates
  are screened. Slices with indistinguishable training signals are refused.

`solve_rate` is the fraction of held-out tasks solved by a majority of seeds.
The report gives per-seed rates and all three pairwise exact two-sided McNemar
tests per budget, with Bonferroni alpha across all comparisons (0.05/9 by default).

## Gen-8.2: what to learn from a verified repair (Joshua #16167)

```sh
python scripts/gen82_recovery_ablation.py --dry-run --output toy.json
python scripts/gen82_recovery_ablation.py --model Qwen/Qwen3-4B --output recovery.json
```

The dry run uses a binary-choice toy, not OptBench. The CUDA run samples
from the **frozen starting checkpoint**, not an offline teacher log. Run it
on an isolated machine: the graders execute generated code. `--seed` fixes
the sampling seed and shuffles the public OptBench-v5 tasks once per pass.
One trace is one clean draw plus, on failure, one retry with redacted
verifier feedback. Failures and repeated draws count. Each arm gets the
same first 100, 500, and 2,000 traces, without looking ahead or refilling.
Use `--budgets 100` for a smaller run.

| Arm | Supervised target | Context |
| --- | --- | --- |
| `causal_localization` | Only individually passing attempts | As sampled, including feedback for repairs |
| `hint_stripped_distillation` | Same passing attempts | Original prompt only, no failed turn or hint; known hint echoes abort the run |
| `on_policy_self_rejection` | Only passing **first** draws | Original prompt only |

Each budget needs both first-try successes and successful repairs. The
runner preserves masked attempt slots, normalizes weights to mean one,
and reports verified attempts and accepted targets separately. It fits
a fresh adapter per arm, budget and training seed (default three).
Grading is greedy and unassisted. Solve rates use one majority vote per
task; paired exact McNemar tests run separately on OptBench-v5h and
OptBench-Apple held out, with Bonferroni correction across all pairs,
budgets and benchmarks. No held-out score selects training examples.

## Tests

```sh
pytest tests/test_efficiency_lab.py tests/test_sample_efficiency_ablation.py \
    tests/test_ablation_lora_policy.py tests/test_gen82_ablation.py \
    tests/test_gen82_recovery_ablation.py -q
ruff check scripts tests selfforge
```

The 26 lab tests: nested budgets and the guard, identical initial weights across arms, Coreglass parsing and credit
monotonicity (spills removed, minimality, the minimal fix), pool loading,
LoRA exactness and truncation, snapshot/restore, halting bounds, the surprise
gate, the holdout-guard rollback (weights restored bit-exact), centroid
orthogonality and exact allocation, per-arm budget exactness and identical
steps, arm isolation, determinism, metrics, the report, and the CLI.
