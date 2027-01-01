# G21: local rollout verifier sample receipt

The [receipt](../data/receipts/g21_local_verifier_receipt/receipts.jsonl) records **12 synthetic sample rollouts: 6 passed and 6 failed**. The existing `scripts/verify_594b_rollouts.py` CLI verified each sealed record, bound its prompt to `py-token-ledger`, and ran the real sandboxed unit tests. All six negative controls failed unit assertions, not grader setup.

| Receipt lines | Responses | Verdict |
|---|---|---|
| 1–6 | Six equivalent fixes for the sliding-window expiry check | Pass |
| 7–12 | Five incorrect comparisons and one rewrite that leaves the list unpruned | Fail |

The [samples](../data/receipts/g21_local_verifier_receipt/samples.jsonl) use the Inkling 2 Small (594B) trace schema and alternate CUDA and Metal **metadata**. They are not provider captures. This run exercised sealed-record validation and the unit oracle; it did not run kernels on CUDA or Metal hardware. The existing CUDA and Metal oracles still require their respective devices.

## Reproduce

On a Linux host with the gauntlet sandbox available:

```sh
python3 tools/rollout_capture/grade_local.py > samples.jsonl
python3 scripts/verify_594b_rollouts.py samples.jsonl > receipts.jsonl
# Expected verifier exit: 1, because six candidates fail.
```

If an inherited submount under `/opt` prevents the gauntlet's read-only bind, use a clean Linux worker for this Python-only fixture. The recorded run used a private outer mount namespace with an empty directory bound at `/opt`; the inner grading sandbox was unchanged.

CI regenerates the exact sample bytes and rechecks receipt bindings, verdicts and failure causes. The raw test-output tail can differ in elapsed time. This mixed-verdict control is intentionally outside `data/g21/`: it is not an all-pass batch eligible for training promotion.
