# Local rollout verifier harness (`rollout-verify/1`)

`scripts/rollout_verifier.py` scores a JSONL of **recorded teacher rollouts**
(e.g. outputs distilled from the 594B teacher behind the Gen-8.1 corpora)
against the verifiers this repo already ships — locally, with no API, judge
model, or hosted service. One command produces a `rollout-verify/1` receipt
where every rollout is scored `pass`/`fail`, recorded as an `error`, or the
receipt fails: a rollout whose verifier raises is counted and listed, never
silently dropped.

## Verifier families

| family | task table | verifier | needs |
|---|---|---|---|
| `cuda`  | `v5-pub-001..180` (`optbench_v5.load_tasks_v5()`, manifest-pinned) | `verify_v5_pair` parity of the rollout's torch `forward` against the pinned reference across uniform/sparse/unaligned inputs | torch; the CUDA device when one is present, else CPU (timing gates stay off, so a CPU host verifies parity too, never skips) |
| `metal` | `apl-hld-001..020` (`optbench_apple_heldout.load_tasks_apple()`, manifest-pinned) | `verify_apple_candidate`: static architecture rules + the rollout's pure-Python twin against the pinned reference and golden vectors (+ optional live runner on an Apple host; a live failure is final and a live pass never waives the rules) | nothing (pure Python) |
| `unit`  | `unit-*` (answers derived at call time from the pinned manifests) + `apl-knw-001..024` | exact_short against the pinned answer, or the reply's JSON letter against the knowledge suite | nothing (pure Python) |

Unit answers are never carried in the rollout record: `unit-*` answers are
read from the pinned verifier manifests at call time (`PUBLIC_MANIFEST_SHA256`,
`APPLE_MANIFEST_SHA256`, frozen table sizes), so a record cannot grade itself.

## Record schema (`rollout-record/1`, one JSON object per line)

```json
{"rollout_id": "smp-cuda-001", "family": "cuda", "task_id": "v5-pub-013",
 "response": "def forward(x, residual, w): ...",
 "twin": "def forward(x, flags): ...",   // metal only (python_twin)
 "note": "provenance, carried into the receipt"}
```

`load_rollouts` fails closed on every malformed row — bad JSON, missing
fields, unknown family, duplicate `rollout_id` — naming the offending line.

## Receipt

`run_harness` (or the CLI) emits `rollout-verify/1`: per-rollout verdicts and
verifier detail (`max_abs_err`/failed dists for cuda, `oracle_ok`/`failed_rules`/`live_ok`
for metal, `answered`/`expected` for unit), per-family counts, a
`devices` block (torch version, `cuda_available`, `mps_available`, the device
parity actually ran on), and a `source` block pinning the exact rollouts file
by SHA-256. The receipt verdict is PASS only when nothing errored, at least
`--min-rollouts` rollouts were scored (default 10), and — when set —
`--min-pass-rate` clears. Errors never enter the pass-rate denominator.

```bash
python3 scripts/rollout_verifier.py --rollouts data/rollouts/teacher_594b_sample_rollouts.jsonl \
    --out data/receipts/rollout_verify_594b_samples_receipt.json
```

## Sample receipt (G21)

`data/receipts/rollout_verify_594b_samples_receipt.json` — the full run is in
[rollout-verifier-receipt.md](rollout-verifier-receipt.md): **13 sample
rollouts, 7 pass / 6 fail / 0 error, verdict PASS**, every sample's expected
verdict pinned by `tests/test_rollout_verifier.py` so the committed receipt
stays reproducible from the committed sample file.
