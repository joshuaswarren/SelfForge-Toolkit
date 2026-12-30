# Gen-8 parallel packing: gate-path worker pool (Track 1, #17938)

`scripts/gen8_shard_packager.py` gates every harvested trace row through
four checks (OptBench-v5 provenance, #104 anti-hack scoring, #108
compiled-baseline grading, private-split refusal) before emitting the
deterministic SFT/GRPO shards. Those gates are pure CPU work — regex
scoring, evidence classification, schema validation — and, before this
change, they ran strictly serially inside `package()`.

## What changed

`package()` accepts `workers: int = 1` (CLI: `--workers N`, default 1).
With `workers > 1` the ordered, sorted row stream is dispatched through a
`multiprocessing` pool in chunks (`imap` with `chunksize ≈ len/(8N)`),
each worker running the same `classify_row` the serial path runs. The
fork start method is preferred where the platform offers it: the gate
modules are imported at module scope, so forked workers inherit them
without re-import cost. Results are consumed in input order via
`zip(ordered, _gate_rows(...))`, so:

- sort order, shard assignment (`sha256(row_id) % shard_count`), the
  manifest, skip accounting, and the staged-receipt cross-check are
  **byte-identical for any worker count**;
- `--workers 1` executes exactly the pre-change serial code path.

`workers < 1` is refused with `ValueError`. An empty input with
`workers=8` short-circuits the pool cleanly (`_gate_rows` returns before
constructing a `Pool` for an empty stream).

## Measured speedup shape

The win scales with gate cost × row count. `classify_row`'s dominant
costs are regex-heavy anti-hack scoring and evidence classification, so
harvest-shaped corpora (1–2 KiB kernel sources per row) see near-linear
wall-time reduction until pool overhead dominates (~8 workers on
typical hosts for ≥10k-row corpora).

`scripts/bench_gen8_pack_parallel.py` produces the matched before/after
evidence: one seeded corpus (`--seed 17309`), packaged twice from the
same input file, **byte-equality asserted** (every shard + manifest
compared), wall times and the ratio printed (optionally `--json-out`).
The two runs share the input digest, so the manifests themselves are
byte-identical — the equality check covers files *and* manifest.

## Tests

`tests/test_gen8_shard_parallel_pack.py` (CI-run):

- serial vs `workers=4` byte-for-byte equality on a mixed-outcome corpus
  (wins, masked, budgeted, private-split, Apple Silicon);
- `workers=2` run-to-run determinism; `workers=8/shards=5` equals
  `workers=1/shards=5`;
- `workers=0` refusal; empty input with `workers=8`;
- staged-receipt cross-check equality across the parallel path;
- benchmark-corpus generator determinism + serial/parallel equality on
  the bench's own generator.

## Honest scope notes

- `--workers 1` remains the default: existing pipelines see zero
  behavior change, byte-identical outputs are proven, not assumed.
- The row list is materialized before sorting (the shard format sorts
  globally, so streaming emit is not possible without changing the
  output contract) — the parallelism targets gate wall time, which is
  the measured dominant cost.
- The bench script is an operator harness; CI proves the correctness
  claim (the tests), the bench produces the timing numbers.
