# Traceability gate and self-review ledger (WB #295)

Two stdlib-only tools for the step between "it seems to work" and "it is done":

- `scripts/trace_check.py` checks that every requirement leads to a criterion, a test and a commit.
- `scripts/self_review.py` records failures, decides which ideas are really closed, and runs a
  checklist against a claim before it is reported.

Both print one JSON report. Exit codes: `0` pass, `1` blocked, `2` usage.

## Traceability gate

`docs/REQUIREMENTS.md` lists what is needed. `docs/VERIFY.md` says how each item was proved.

```markdown
| ID | Requirement |
|---|---|
| R1 | Reject a checkpoint whose router bias is zero |

| ID | Criterion | Test | Commit | Verdict |
|---|---|---|---|---|
| R1 | exit 44 on a zeroed bias | tests/test_guard.py::test_zeroed_bias | 43cba14 | pass |
```

```sh
python3 -m pytest --junitxml=report.xml
python3 scripts/trace_check.py --junit report.xml
```

| Finding | Cause |
|---|---|
| `orphan_requirement` | a requirement has no verify row |
| `orphan_verify` | a verify row names an unknown requirement |
| `unverified` | no criterion, a verdict other than `pass`, or no pass in the JUnit report |
| `broken_test` | the test is not defined in the working tree and in the named commit |
| `broken_commit` | not a commit SHA, or not reachable from `HEAD` |
| `duplicate_id` | two requirements share an ID |
| `malformed` | a missing document, a damaged table row, or no table at all |

A requirement may have several verify rows, one per criterion. All of them must pass.

Only visible tables with an `ID` column are read. A table inside a code fence or an HTML comment
is an example, not a requirement, and a list item is not a requirement either.

Without `--junit`, the verdict column is only the author's statement. With it, a skipped, failed or
absent test overrules the column. The tool cannot tell whether a JUnit report is from the current
revision, so produce it in the same job.

This repository squash-merges. Record the SHA on `main`, because the branch SHA is not reachable
after the merge. In CI the checkout needs `fetch-depth: 0`.

## Failure ledger

The ledger uses the campaign directory of `scripts/campaign_state.py`. Each failure is one line:

```sh
python3 scripts/self_review.py log --campaign gen9-fp8-a1b2 \
    --hypothesis "split KV loads" \
    --entry "extra barrier per load -> fuse the loads -> open"
```

`close` also needs numbers:

```sh
python3 scripts/self_review.py log --campaign gen9-fp8-a1b2 \
    --hypothesis "transpose KV before quant" \
    --entry "transpose costs more than it saves -> quantize in place -> close" \
    --samples 396 394 397 395 --target 412 --better higher --unit tok/s \
    --condition "prefill, batch 1, 8k context" --evidence bench/kv.json
```

- **Measured** (`--samples`, four or more): the mean plus two sample standard deviations must still
  miss the target.
- **Physical** (`--limit`): the limit itself must miss the target.

No other reason closes an idea. Closed ideas go to the `deadends.jsonl` that `campaign_state.py`
already reads, with the proof attached. Every command recomputes the recorded proofs, so an edited
row fails the command.

## Search before a new variant

```sh
python3 scripts/self_review.py propose --hypothesis "KV transpose, then quantize"
```

The search compares word stems, so it finds an idea under another name. `log` runs the same search
on the next variant.

| Match | What clears it |
|---|---|
| Same idea, closed with a proof | `--new-evidence FILE` that the closure did not cite |
| Same idea, three open failures (`retry-exhausted`) | `--new-evidence FILE` that those failures did not cite |
| Similar idea, or a dead end without a proof | `--new-evidence FILE`, or `--distinct ID="one-line difference"` |
| The variant that a closed entry named as its next step | nothing needed |

The search is lexical. It does not find an idea that shares no words with the old entry.

## Checklist before a claim

```sh
python3 scripts/self_review.py claim --file claim.json
```

```json
{
  "claim": "Prefill is 12% faster on M4 Max",
  "hypothesis": "fuse the loads",
  "checks": {
    "counterexample": {"result": "held", "note": "looked for slow batches, found none",
                       "evidence": "bench/by-batch.json"},
    "recompute": {"result": "held", "note": "counted from raw timings", "evidence": "bench/raw.csv",
                  "claimed": 12.0, "recomputed": 11.8, "tolerance": 0.5},
    "distribution": {"result": "na", "note": "no classifier output"}
  }
}
```

The report lists every check that is missing, with its question. `held` needs an evidence file.
`na` needs a reason and is refused for `counterexample` and `recompute`. The tolerance must be
smaller than the claimed number, because a larger one would accept no effect at all. Evidence paths
are relative to the current directory.

## Negative controls

```sh
python3 scripts/trace_check.py --negative-control
python3 scripts/self_review.py negative-control
```

Each command feeds known-bad input through its gate and exits `1` unless all of it is refused and
the honest cases pass.

| Golden file | Use it for | What it carries |
|---|---|---|
| `scripts/trace_check.py` | a gate over documents and Git | one break per finding kind in `negative_control()` |
| `scripts/self_review.py` | a gate over a ledger | proof recomputed on read, retry bound of three |
| `tests/test_self_review.py` | tests for a new gate | a control that must fail when the gate is disabled |
