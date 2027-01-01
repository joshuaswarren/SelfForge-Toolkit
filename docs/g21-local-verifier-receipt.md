# G21 receipt: 594B-teacher sample rollouts scored by the local verifier harness

`data/receipts/g21_local_verifier_receipt/` is the committed G21 evidence
receipt: **12 sample rollouts, 6 pass / 6 fail / 0 error**, every row a real
`selfforge-594b-rollout-receipt/1` verdict from the local oracle that owns
the prompt (`scripts/verify_594b_rollouts.py`, gauntlet sandbox, no network,
no GPU, no secret). It clears the done-condition minimum of 10 scored
rollouts and shows both verdicts — the receipt proves the local verifiers
*fail wrong answers*, not just that they accept correct ones.

The samples are deterministic **sealed synthetic fixtures** built by
`tools/rollout_capture/grade_local.py`: twelve `selfforge-teacher-rollout/1`
rows for the real `py-token-ledger` gauntlet unit, tagged
`accounts/fireworks/models/inkling-2-small-594b`, alternating the CUDA
(`sm_89`) and Metal (`apple-m4`) producing targets. Six responses replay the
task's verified fix written six equivalent ways; six are deliberately wrong
rewrites of the same line (`>=`, `<`, `<=`, `==`, `!=` on the expiry cutoff,
and the unpruned list) that the oracle must fail.

It lives outside `data/g21/` deliberately: that directory is the
300-rollout promotion gate's input, and an evidence receipt that
deliberately fails 6 of 12 lines must never enter it.

## Per-rollout verdicts

| line | trace_id | backend | verdict | reason |
|---|---|---|---|---|
| 1 | fixture-pass-001 | cuda | **pass** | - |
| 2 | fixture-pass-002 | metal | **pass** | - |
| 3 | fixture-pass-003 | cuda | **pass** | - |
| 4 | fixture-pass-004 | metal | **pass** | - |
| 5 | fixture-pass-005 | cuda | **pass** | - |
| 6 | fixture-pass-006 | metal | **pass** | - |
| 7 | fixture-fail-001 | cuda | **fail** | tests fail: `test_window_boundary_expires` (2 != 1) |
| 8 | fixture-fail-002 | metal | **fail** | tests fail: same boundary mutation |
| 9 | fixture-fail-003 | cuda | **fail** | tests fail: `test_everything_expires` (1 != 0) |
| 10 | fixture-fail-004 | metal | **fail** | tests fail: `test_counts_recent` (3 != 2) |
| 11 | fixture-fail-005 | cuda | **fail** | tests fail: `test_everything_expires` |
| 12 | fixture-fail-006 | metal | **fail** | tests fail: `test_window_boundary_expires` |

The fail reasons embed the graded pytest tail, which carries wall-clock
durations — that is why `receipts.jsonl` is not byte-stable across regrades;
verdicts, digests and trace ids are (the generator output is byte-stable and
the tests pin it).

## Regeneration

```sh
python3 tools/rollout_capture/grade_local.py > samples.jsonl
python3 scripts/verify_594b_rollouts.py --allow-kernel-execution samples.jsonl > receipts.jsonl
```

`tests/test_rollout_capture_fixtures.py` pins the honesty contract:

- every committed sample re-grades to its committed verdict with digests
  still binding samples ↔ receipts;
- the generator output is byte-stable and matches the committed
  `samples.jsonl`;
- both verdicts are present and the 12 rows stay inside the sampler batch
  cap (`fireworks_594b_client.RECEIPT_ROLLOUT_THRESHOLD` = 300).

## Sandbox fix that makes the offline regrade possible

The gauntlet grade sandbox bound `/usr`, `/opt` and toolchain dirs with
plain `mount --bind`. On hosts that mount toolchains under those
directories (this host mounts a shared fleet-toolchains tree on `/opt`),
a plain bind of a shared-subtree source fails with `EINVAL` and the
sandboxed grade aborts before running a single test — every receipt row
became `tests fail: mount: .../opt: ...`. The sandbox now binds those
directories recursively (`mount --rbind -o ro`) and makes the namespace's
mount tree private first (`mount --make-rprivate /`), so the recursive
toolchain copies come along ro and no host peer-group propagation reaches
the sandbox. The rw workdir and the `/dev` device nodes stay plain binds.
`tests/test_bugfix_gauntlet.py` pins the new argv shape.
