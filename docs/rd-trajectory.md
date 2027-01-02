# R&D optimization trajectory (`selfforge/rd_trajectory.py`)

One JSONL row per closed turn of the RSI-1 / RSI-3 loops. A turn runs six stages in order:

```
hypothesis -> coreglass_profile -> patch -> bit_parity -> matched_abba -> decision
```

A `selfforge-rd-trajectory/1` row records all six, with the hardware the turn was measured on
and the commit the patch applies to. Every field is required and no other field is allowed.

| field | type | rule |
|---|---|---|
| `schema` | string | `"selfforge-rd-trajectory/1"` |
| `trajectory_id` | string | one-line label, unique in a file |
| `loop` | string | `"rsi1"` or `"rsi3"` |
| `hardware_id` | string | one-line label of the measured device |
| `commit_sha` | string | full 40-character lowercase git SHA the patch applies to (the "before" side) |
| `hypothesis` | object | `text` non-empty; `fingerprint` equals `fingerprint(text)` |
| `coreglass_profile` | object | `report_sha256` of the report; `counters`: one or more name -> finite number |
| `patch` | object | `diff` non-empty; `sha256` of the diff text |
| `bit_parity` | object | `ok` boolean; `base_digest` and `patch_digest` (both or neither); `max_abs_err` >= 0 or null |
| `matched_abba` | object or null | `rounds` integer >= 1; `unit`; `higher_is_better` boolean; `before_median` and `after_median` finite and > 0 |
| `decision` | object | `verdict` `"keep"` or `"revert"`; `min_speedup` >= 1; `dead_end` null, `"parity_mismatch"` or `"no_gain"` |

Parity needs evidence: the two output digests (then `ok` must say whether they are equal),
or `max_abs_err`, or both. Numbers are JSON numbers; `true`, `NaN` and `Infinity` are not.

## The decision follows from the measurements

`decide` derives the decision, and a row that records a different one is invalid.

| measured | verdict | `dead_end` | `matched_abba` |
|---|---|---|---|
| parity failed | revert | `"parity_mismatch"` | null |
| speedup <= 1 | revert | `"no_gain"` | required |
| 1 < speedup < `min_speedup` | revert | null | required |
| speedup >= `min_speedup` | keep | null | required |

Speedup is `after_median / before_median` when higher is better, else
`before_median / after_median`, compared as exact decimals: 11.8 -> 12.036 tok/s meets a 1.02
bar although the float quotient is 1.0199999999999998. A gain under the bar is reverted but is
not a dead end: the idea was not falsified. A blocked turn (the patch did not apply, the build
failed, the host was down) measured nothing and is not a trajectory.

## Example

```json
{
  "schema": "selfforge-rd-trajectory/1",
  "trajectory_id": "rsi1:gen9-fp8-a1b2:0007",
  "loop": "rsi1",
  "hardware_id": "m4-max",
  "commit_sha": "0123456789abcdef0123456789abcdef01234567",
  "hypothesis": {"text": "Hoist the row stride out of the gemv inner loop", "fingerprint": "7f8641ea79c33e18"},
  "coreglass_profile": {
    "report_sha256": "bbd565b111ae3978ac153db249d4573a7e4e970e3567280722ce4a6ad877303c",
    "counters": {"gemv_share_pct": 61.5, "tok_s": 40.1}
  },
  "patch": {
    "diff": "--- a/gemv_f32.comp\n+++ b/gemv_f32.comp\n@@ -1 +1 @@\n-acc += a[r * stride + i] * x[i];\n+acc += a[row + i] * x[i];\n",
    "sha256": "5a27b4f6b73794b6a2cffc4099283597feb591e3a649534b471484f4d1e3f0e8"
  },
  "bit_parity": {"ok": true, "base_digest": "9f2c41aa", "patch_digest": "9f2c41aa", "max_abs_err": null},
  "matched_abba": {"rounds": 4, "unit": "decode_tok_s", "higher_is_better": true,
                   "before_median": 40.0, "after_median": 42.0},
  "decision": {"verdict": "keep", "min_speedup": 1.02, "dead_end": null}
}
```

## Library and command

```python
from selfforge import rd_trajectory as rd

row = rd.build(trajectory_id=..., loop="rsi1", hardware_id=..., commit_sha=..., hypothesis=...,
               coreglass_profile=..., patch_diff=..., bit_parity={"ok": True, "max_abs_err": 0.0},
               matched_abba=..., min_speedup=1.02)   # derives fingerprint, patch hash, decision
rd.validate(row)            # every problem as "field: reason"; [] when the row conforms
rd.append(path, row)        # refuses an invalid row, an invalid file or a repeated trajectory_id
rd.write(path, rows)        # atomic replace; nothing is written when any row is invalid
rd.load(path)               # TrajectoryError names the file and line
```

```bash
python3 -m selfforge.rd_trajectory validate trajectories.jsonl   # exit 0 when every row conforms, else 1
```

Files are written one canonical line per row (sorted keys, no spaces), so the same rows give
the same bytes. Reading refuses `NaN`, `Infinity` and an object that repeats a key.

## Harvester hooks

**RSI-1: the per-GPU campaign journal** (`scripts/campaign_state.py`)

```bash
python3 scripts/campaign_state.py trajectory --campaign gen9-fp8-a1b2 --row turn.json
```

The row must conform and its `hardware_id` must be the campaign's GPU. It is appended to
`trajectories/<cid>.jsonl`. A turn tagged a dead end also enters `deadends.jsonl` (the two
fingerprints are the same function), so `deadend check` finds the hypothesis however it is
re-phrased. Recording the same row again changes nothing; the same `trajectory_id` with other
content is refused. `resume` reports the campaign's keep / revert / dead-end counts.

**RSI-3: the verified-win stager** (`scripts/rsi3_stage_verified_wins.py`)

```bash
python3 scripts/rsi3_stage_verified_wins.py --traces traces.jsonl --out staged \
    --trajectory-out staged/trajectories.jsonl --loop-context loop-context.jsonl
```

Writes one row per harvested row that closed the whole loop, wins and dead ends alike, with
`trajectory_id` `rsi3:<trace_id>`. The patch, parity and ABBA medians come from the same
extractors the receipt uses. The stager fills in nothing the loop did not record:

- `hypothesis`, `commit_sha` and `coreglass_profile` are read from fields of those names on
  the harvested row, and the hardware from `hardware_id`, else `host` / `machine` / `hostname`
  / `box`. A GPU model name is not a hardware id.
- `--loop-context FILE` joins the loop's own turn journal (one JSON object per line, keyed by
  `trace_id`) for wins whose trace rows were harvested before those fields went in-band. Journal
  values are copied verbatim, fill only what the row lacks, and never override the row. A
  malformed journal line, or one `trace_id` recorded twice with different context, stops the run.
- A row still without them gets no trajectory, and `staging-manifest.json` lists it under
  `trajectories.skipped` with what it lacks. So does a row with no patch, no parity evidence
  or no matched medians, and one whose decision disagrees with the compiled-baseline grade.

The trace files harvested before this schema carry none of the four loop fields, so they yield
no trajectories unless the journal supplies them: `data/receipts/gen7_r6_triton_verified_traces_all.jsonl`
gives 0 of 56 on its own.

**Recording the fields in-band: the loop-field stamper** (`scripts/rsi3_loop_fields.py`)

The way forward is not a retrospective journal — it is the loop recording the turn while the
turn still exists. A loop runner calls `stamp()` on each trace row before writing it:

```python
from rsi3_loop_fields import stamp
row = stamp(row, hypothesis=claim_the_turn_tested, hardware_id="host-device-label",
            harness_repo=Path(__file__).parent, baseline_path="run_loop.py",
            baseline_text=task.baseline_source, coreglass_report=Path("coreglass-report.json"))
```

Every field is verified, never invented:

- `commit_sha` is the harness checkout's `HEAD`, and the stamper *proves the before side is
  there*: the baseline text must appear verbatim in the committed file `baseline_path`, and no
  tracked file may be dirty. A harness whose baselines are not committed cannot name a commit —
  the stamp is refused, so the fix is `git commit`, not a guess. This is what "the commit the
  patch applies to" means for a harness-defined baseline: checking out the commit gives back
  the exact text the patch diffs from.
- `coreglass_profile.report_sha256` is the SHA-256 of a real report file's bytes; `counters`
  are copied verbatim from it. The file must exist and carry at least one finite counter.
- `hypothesis` is the claim the turn actually tested; the fingerprint is derived at harvest time.
- `hardware_id` must name the measured host; a bare GPU model name is refused.

A refused stamp raises `LoopFieldError` with every problem. Loops should log the refusal and
write the row anyway — the harvester then skips it honestly — but never swallow the reason
silently. 2026-12-29: the live Apple Silicon Vulkan loop on jw16-linux
(`selfforge-apple-rsi3.service`) records its turns this way; its harness commit, capture file
and runner live in the loop's own git-tracked harness directory.

For repeated harvests, use `--trajectory-target 300` with `--trajectory-out` pointing at
the existing JSONL. Without a target the stager **replaces** that file. Target mode
validates the prior rows, preserves them, and adds only new IDs up to the target. A
replayed turn with different evidence is an error. Rerun with the same inputs and a
higher target to include deferred turns. Use a dedicated output file: the lock coordinates
incremental stagers, not other writers.

The log and `trajectories.progress` in the manifest count the rows that pass validation
on disk, not staged wins. Exit 1 means the target was not reached; valid additions are
retained. Profile validation checks the SHA-256 format and finite counters, not the
contents of an external report.

## Count gate (`scripts/g08_harvest_count_gate.py`)

Goal G08 is 500 verified `selfforge-rd-trajectory/1` rows (met 2026-12-31; the artifact
now grows in 25-row harvest increments past it). The committed receipt
(`data/receipts/g08_rsi3_harvest_receipt.json`) records the measured count over its
consolidated input (`g08_harvest_inputs.jsonl`). Turns recorded before the schema lack
the four loop fields and are skipped, never backfilled. In-band turns are exported only
when they satisfy the trajectory schema and the active harvest filter.
`g08_rsi3_trajectories.jsonl` now holds **600 verified rows against the original
500-row goal**. All 25 additions in the latest harvest matched 15 ABBA rounds, passed
bit parity and carried an in-band Coreglass profile; the first 575 rows are unchanged
(this increment re-exported previously deferred fully measured turns from the committed
inputs — no new rows and no reruns).

```bash
python3 scripts/g08_harvest_count_gate.py                 # honesty gate, runs in CI
python3 scripts/g08_harvest_count_gate.py --require-target  # the receipt's goal gate
python3 scripts/g08_harvest_count_gate.py --json
```

An incremental harvest resumes from recorded state: `--trajectory-target N` appends only
turns the file does not yet carry, `--trajectory-require-matched-abba` restricts the
additions to rows that closed all six stages (their matched ABBA medians measured — the
parity-failed dead ends stay deferred for an unfiltered harvest), and
`--trajectory-resume-from FILE` seeds the output from the previous committed artifact
when the output does not exist yet, so the receipt's reproduce command regenerates the
increment byte-for-byte from the committed inputs and the committed milestone alone
(`g08_rsi3_trajectories_500.jsonl`, `g08_rsi3_trajectories_525.jsonl`,
`g08_rsi3_trajectories_550.jsonl`, and `g08_rsi3_trajectories_575.jsonl` are the
byte-exact baselines for the 525-, 550-, 575-, and 600-row harvests).

The gate re-runs the receipt's own `reproduce` command on the committed inputs in a
scratch directory and compares every recorded number with the fresh output: the input
SHA-256 and loop-field counts, the manifest SHA-256, staged wins, matched ABBA receipts
and medians, bit parity, the trajectory count read back through the schema validator,
and the SHA-256 of the recomputed trajectory file. The committed
`g08_rsi3_trajectories.jsonl` must be byte-identical to that scratch output. The gate
also runs `scripts/g08_final_evidence_audit.py` over the scratch result: every row must
link back to the same harvested turn for its loop fields, exact patch source, parity
evidence, ABBA medians, and derived verdict, and every keep row must match its per-row
ABBA receipt. It exits 1 when the receipt disagrees with the recomputation or any row
fails that evidence audit, and 2 when the reproduce command is not
`scripts/rsi3_stage_verified_wins.py` or names a path outside the checkout.
CI runs the honesty gate on every push; `--require-target` exits 1 while the recomputed
count is short of the target, so the goal gate stays open until the loop's turn journal
(or traces re-harvested with the four loop fields in-band) closes the rows.
