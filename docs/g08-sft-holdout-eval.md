# G08: OptBench-v5h holdout evaluation of the trajectory SFT artifact (550 rows)

Goal G08 asks what the verified `selfforge-rd-trajectory/1` rows bought
over mining the same turns as static code pairs: does an SFT student trained
on the **measured** turns beat an SFT student trained on the **bare code
pairs** on the frozen OptBench-v5h holdout, by at least 5 percentage points?

`scripts/g08_sft_holdout_eval.py` is the instrument; the receipt it writes
(`data/receipts/g08_sft_holdout_eval.json`, schema
`selfforge-g08-sft-holdout-eval/1`) carries every checksum: the trajectory
artifact, both rendered corpora, all three trained students, and the
per-task selections and verdicts. CI recomputes all of it from the checkout
and byte-compares — a receipt edited after the fact fails the build.

## The two corpora (one source of truth)

Both arms render the same 550 rows (`data/receipts/g08_rsi3_trajectories.jsonl`,
pinned by SHA-256 in the receipt; `REQUIRED_ROWS` pins the count the receipt
was graded against and moves when a harvest re-grades the eval); the only
difference is which supervision
the arm's corpus carries:

| arm | prompt | completion | verdict supervision |
|---|---|---|---|
| `trajectory` | RSI-3 turn id, hardware, commit, hypothesis, Coreglass counters | patch + measured verdict block (bit parity, keep/revert, dead-end, matched ABBA medians) | yes — the measured verdicts |
| `static_pair` | the removed lines (baseline code) | the added lines (patched code) | none — static pairs carry nothing else |

This is the definition of the static code-pair baseline: the same edits,
stripped of the evidence that the loop paid GPU turns to measure.

## The holdout evaluation

Each arm trains a compact student on its own corpus (stdlib-only, fully
deterministic, checksummed):

* `trajectory` — a logistic parity gate over patch-delta features (structural
  edit classes + hashed token buckets), trained on `bit_parity.ok`.
* `static_pair` — a patch-token unigram model over its pairs' added tokens;
  its selection score is patch likelihood, because its corpus contains
  nothing verdict-shaped to supervise.
* `shuffled` (control) — the trajectory student trained with the labels
  randomly permuted (seed 0). If the real student's edge survived label
  shuffling, the edge would be construction, not measurement.

The benchmark is the real OptBench-v5h held-out split (`v5-hld-001..042`,
`held_out_expansion`, manifest-pinned by `scripts/optbench_v5h.py`) — tasks
no harvested row touches. For each task a deterministic pool of candidate
patches is derived from the task's committed baseline: parity-preserving
edits (comment / unused no-op / trailing comment) and pre-registered
parity-breaking edit families (scale drop, dtype change, axis change, bound
shift, constant swap, sign flip, index shift, order reversal, clamp drop,
exponent sign flip, index offset). Every candidate in every pool is graded
live by `optbench_v5.verify_v5_pair` (parity gate, CPU, `timing_iters=0`,
`min_speedup=0`, deterministic seeded inputs); the receipt records every
verdict, so pool composition is never assumed. A student solves a task by
selecting a parity-passing candidate; the solve rate is the holdout score.

**What this eval is not.** It does not grade generated kernels, and it does
not time anything: candidates are fixed deterministic edits of each task's
committed baseline, never model generations, and speedups are not graded on
CPU. The claim it tests is exactly the one the harvest paid for —
evidence-linked trajectory SFT teaches which edits the verifier accepts, and
static pairs do not — under a harness every CI run can reproduce.

## Results (committed receipt, re-graded on the 550-row artifact, 2027-01-01)

The receipt remains pinned to the byte-identical 550-row milestone
(`data/receipts/g08_rsi3_trajectories_550.jsonl`) as the rolling harvest reaches 600.
These results do not grade the 50 newer trajectories.

| arm | solve rate | solved |
|---|---:|---:|
| `trajectory` (verdict-supervised) | 0.429 | 18/42 |
| `static_pair` (patch-likelihood) | 0.429 | 18/42 |
| `shuffled` (control) | 1.000 | 42/42 |

Gain **+0.00 pp** (95% bootstrap CI -14.29..+16.67 pp), chance rate for a
uniform-random selector 0.543, paired wins 6/6. Five of the seven
hyperparameter variants of the trajectory student land on the same 0.429;
`epochs=100` and `lr=0.2` land at 0.571 (+14.3 pp) (`robustness.pointwise_variants`).

The control moved again, and this time to the ceiling: 0.143 on the 500-row
corpus, 0.286 on the 525-row one, 1.000 here. That is the control being noise,
not the student regressing: retraining the identical shuffled-label protocol
on the 525-row artifact reproduces 12/42 and on the 550-row artifact 42/42,
deterministically. The 550-row noise weights happen to rank the low-churn
parity-preserving cosmetic edits top on every pool (42/42 cosmetic picks,
zero first-pick fallbacks), and every pool always contains a passing cosmetic
candidate, so a scorer with that taste solves everything. Two consequences,
recorded honestly:

* the shuffled-control comparison no longer demonstrates the verdict
  supervision; across these three harvests the control swung 86 pp while the
  real arms never moved off 0.429, which is itself the strongest evidence the
  control measures nothing;
* it does not rescue the goal gate either - the gate compares the
  trajectory student with the *static-pair* baseline, and that comparison is
  an exact tie for the third harvest in a row.

The stable measurement is the tie: +0.0 pp over the static-pair baseline,
with a symmetric 6/6 paired split, on every re-grade so far. Both supervised
students sit *below* chance: each is actively drawn toward the
parity-breaking edits (they look like "real optimization work"), which is
precisely the failure mode the loop's 217 parity-mismatch reverts paid for.

The receipt's `robustness` section also records the pairwise-within-task
alternative and why it cannot supervise selection: only 14 of the corpus's
train tasks carry both a measured keep and a measured parity-fail - 253 pairs,
each pair differing by a whole kernel rather than by the micro-edits the
pools discriminate on.

## Determinism across platforms (why the checksum gate is honest)

The receipt pins every student as a sha256 over its saved weights and CI
reproduces the bytes exactly. That only works because the training path is
free of platform-varying float behaviour:

- float reductions use `math.fsum` (exactly rounded) rather than `sum()` -
  python 3.12 silently switched `sum()` to Neumaier compensated summation,
  which changed every float accumulation by ULPs and broke cross-version
  reproducibility of the first receipt;
- every intermediate in the SGD loop - the standardized inputs, the logit,
  the sigmoid output, the weight updates - is quantized to a fixed number of
  decimal digits, so the only libm-dependent operation left (`math.exp`)
  cannot amplify a one-ULP drift across 300 epochs;
- `random.Random(7)` shuffling, canonical-token hashing, and integer-count
  features are exact by construction.

The students trained on python 3.11 and on python 3.12 (the CI runner, and a
python-build-standalone 3.12.7 testbed) come out bit-identical; the stdlib
`verify --no-regrade` step in CI depends on it.

## What the measurement showed, and the honest limit

The verdict supervision is real but does not separate the arms on the
holdout pools:

* in-domain (the corpus's own rows, 5-fold), the structural features reach
  0.845 against a 0.605 majority on this 550-row corpus - the corpus carries
  real verdict signal;
* the signal is confounded with churn volume (parity-fail attempts rewrote
  more), and churn volume is exactly the wrong instrument for candidates
  that differ by one or two tokens;
* the shuffled-verdict control is noise whose picks swing wildly across
  harvests (0.143 -> 0.286 -> 1.000 on 500 -> 525 -> 550 rows) while the real
  arms stay at 0.429 - and what the real labels teach here is worth just as
  much as what static patch-likelihood teaches, so the arms tie.

So the G08 gate (`gain >= 5 pp`) is wired, real, and currently **short**:
the workflow step fails loudly with the shortfall while the job itself stays
green, the same arrangement the 500-row harvest gate used until the loop
closed it. Closing this gate needs a supervision source whose verdict signal
is not volume-confounded - e.g. graded micro-edit pairs harvested in-band
(the loop stamps them today), or a real-model eval on a GPU host, which the
harness's `evaluate` path is ready to drive once an endpoint exists.

## Commands

```bash
# render both corpora (deterministic; checksums printed)
python3 scripts/g08_sft_holdout_eval.py render --out-dir /tmp/g08eval

# train the three students (stdlib, deterministic, checksummed)
python3 scripts/g08_sft_holdout_eval.py train --out-dir data/receipts/g08_sft_models

# grade the holdout and write the receipt (needs torch CPU for the verifier)
python3 scripts/g08_sft_holdout_eval.py evaluate --out data/receipts/g08_sft_holdout_eval.json

# recompute everything from the checkout and byte-compare
python3 scripts/g08_sft_holdout_eval.py verify --receipt data/receipts/g08_sft_holdout_eval.json
python3 scripts/g08_sft_holdout_eval.py verify --receipt ... --no-regrade   # stdlib integrity
python3 scripts/g08_sft_holdout_eval.py verify --receipt ... --require-gain # the goal gate

# the CI report
python3 scripts/g08_sft_holdout_eval.py report --receipt data/receipts/g08_sft_holdout_eval.json
```

CI: `ci.yml` runs the stdlib receipt-integrity gate on every push; the
`g08-sft-holdout-benchmark` workflow re-grades every pool candidate with the
real verifier on CPU, recomputes the receipt byte-for-byte, uploads it, and
reports the goal gate in the job summary.
