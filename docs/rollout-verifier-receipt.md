# G21 receipt: 594B-teacher sample rollouts scored by the local verifier harness

`scripts/rollout_verifier.py` (`rollout-verify/1`, see
[rollout-verifier.md](rollout-verifier.md)) re-scores recorded teacher
rollouts with the verifiers already pinned in this repo. This receipt is the
G21 evidence run: **13 sample rollouts, 7 pass / 6 fail / 0 error, verdict
PASS** — pass and fail both represented, nothing skipped, nothing silently
scored.

Run: `python3 scripts/rollout_verifier.py --rollouts
data/rollouts/teacher_594b_sample_rollouts.jsonl --out
data/receipts/rollout_verify_594b_samples_receipt.json` (committed receipt
matches byte-for-byte; `source.sha256 = 45b5a925940858599d685b7d123b4630f9d812c765d5fbf5730aa401d9495a7f`
pins the exact sample file scored).

## What was scored

`data/rollouts/teacher_594b_sample_rollouts.jsonl` — 13 sample rollouts
against the repo's three local verifier families:

- **cuda** — OptBench-v5 parity. Each rollout's torch `forward` is re-executed
  against the pinned reference on the frozen public task table
  (manifest `27d69a9a…fedb1`) across the uniform, sparse and unaligned input
  distributions.
- **metal** — OptBench-Apple held-out. Static architecture rules plus the
  rollout's pure-Python twin against the pinned reference and golden vectors
  (manifest `179a70a1…dd253`). No Apple hardware needed; the live-runner layer
  is exercised by tests (a live failure is final, a live pass never waives the
  rules).
- **unit** — pinned exact answers (`unit-*`, answers derived at call time from
  the pinned manifests so a record can never grade itself) and the
  `apl-knw-*` knowledge suite.

The samples are hand-built **known-good / known-bad pairs**: known-good
rollouts are correct rewrites or the pinned references themselves (every
reference in the task tables passes its own rule set and golden vectors, the
same property `--selfcheck` pins); known-bad rollouts are deliberately broken
mutations — realistic teacher mistakes — that each fail exactly the layer
they claim to.

## Per-rollout verdicts

| rollout_id | family | task_id | verdict | why |
|---|---|---|---|---|
| smp-cuda-001 | cuda | v5-pub-013 | **pass** | hand-rolled fused residual+RMSNorm; parity max_abs_err 4.8e-07 <= tol 1e-4 |
| smp-cuda-002 | cuda | v5-pub-031 | **pass** | `F.silu` formulation of SwiGLU; parity max_abs_err 3.1e-05 <= tol 1e-3 |
| smp-cuda-003 | cuda | v5-pub-007 | **fail** | exact-erf GELU instead of the pinned tanh approximation — uniform max_abs_err 4.7e-04 > tol 1e-4 |
| smp-cuda-004 | cuda | v5-pub-001 | **fail** | loss sign flipped (`picked - lse`) — uniform max_abs_err 2.2e+01 |
| smp-metal-001 | metal | apl-hld-004 | **pass** | q8 affine quantize: rules + oracle + golden vectors agree |
| smp-metal-002 | metal | apl-hld-001 | **pass** | no-repeat n-gram mask: rules + oracle + golden vectors agree |
| smp-metal-003 | metal | apl-hld-006 | **pass** | simdgroup row argmax: rules + oracle + golden vectors agree |
| smp-metal-004 | metal | apl-hld-008 | **fail** | oracle layer: the rollout's twin computes the exclusive scan (off by one) against the pinned inclusive reference |
| smp-metal-005 | metal | apl-hld-005 | **fail** | static rule layer: bounds guard dropped out of the MSL compaction kernel (oracle still passes) |
| smp-unit-001 | unit | unit-v5-manifest-sha256 | **pass** | reply quotes the pinned OptBench-v5 manifest digest |
| smp-unit-002 | unit | unit-v5-task-count | **pass** | reply quotes the frozen 180-task public table |
| smp-unit-003 | unit | unit-apple-task-count | **fail** | answered 24 (the knowledge-suite size) instead of the 20 held-out tasks |
| smp-unit-004 | unit | unit-apple-manifest-sha256 | **fail** | manifest digest with a corrupted final hex digit |

Per-family: cuda 2 pass / 2 fail, metal 3 pass / 2 fail, unit 2 pass / 2 fail;
pass_rate 0.5385; `n_error == 0` so every rollout was scored.

## Environment honesty

The receipt's `devices` block records what actually verified:

```json
{"torch": "2.16.0+cpu", "cuda_available": false, "mps_available": false,
 "cuda_verify_device": "cpu"}
```

This host has neither a CUDA GPU nor Apple Silicon, so the cuda family
verified **parity on CPU** (the timing gates stay off on CPU — a CPU host
verifies parity, it does not skip), and the metal family verified through the
static-rule + numeric-oracle layers, which are pure Python by design; the
live-runner layer is injected only on Apple hosts and is exercised in tests.
The harness fails closed in the other direction too: a host where a verifier
raises gets `error` rows that fail the receipt instead of a score, and the
committed `devices` block makes it impossible to mistake a CPU-parity run for
a GPU-verified one.

## Reproducibility

`tests/test_rollout_verifier.py` re-runs the harness on the committed sample
file with `--device cpu` and pins every per-rollout verdict
(`EXPECTED_SAMPLE_VERDICTS`), the 7/6/0 counts, and the receipt's
`source.sha256` against the committed sample file — any verifier that stops
scoring honestly shows up as a test failure before a shifted receipt can ship.
