# Frozen held-out math split (Goal G45)

`scripts/heldout_math.py` + `data/heldout_math_tasks.json` — **56 held-out math
tasks**, each a statement with its expected result, behind a loader that
refuses to let the benchmark move.

| | |
|---|---|
| tasks | 56, ids `hm-001` … `hm-056` |
| domains | 8 × 7: `series`, `modular`, `numbertheory`, `combinatorics`, `algebra`, `probability`, `geometry`, `word` |
| answer kinds | 47 integers, 9 fractions in lowest terms |
| fixture | `data/heldout_math_tasks.json`, `selfforge-heldout-math/1` |
| pin (bytes) | `HELDOUT_MATH_SHA256` — SHA-256 of the committed file |
| pin (content) | `HELDOUT_MANIFEST_SHA256` — SHA-256 of the canonical task table |
| graded by | `grade_answer` — exact rational equality, `\boxed{}`/`\frac{}{}` aware |
| firewall | leg `heldout-math` of `gen8_dataset_hygiene` (`--bench-heldout-math`) |

Every answer is exact and machine-checkable, so a candidate's score needs no
judge model and no GPU: `python3 scripts/heldout_math.py --verify` re-derives
the split from the pinned file in well under a second.

## Why two pins

The two pins answer different questions, and both fail closed with
`FixtureDrift`:

* **bytes** — `HELDOUT_MATH_SHA256` is the SHA-256 of the file exactly as
  committed. A single edited character — an answer, a statement, a re-indent, a
  trailing newline — raises `fixture drift` instead of quietly redefining the
  benchmark. This is the pin CI checks on every push (job `heldout-math`), and
  the reason that job exists: Squeal's python selection never sees `data/*`
  edits, exactly like the `lxe-corpus` byte-compare job next to it.
* **content** — `HELDOUT_MANIFEST_SHA256` is the SHA-256 over
  `[task_id, domain, statement, expected, answer_kind]` for every task, sorted
  by id. It is the semantic contract the firewall and eval receipts cite: a
  formatting-only rewrite of the fixture moves the byte pin but leaves the
  manifest pin alone, while a real content change moves both and must bump both
  constants in a reviewable diff.

## Structural rejects

A file that satisfies both pins can still not be a benchmark. The loader
refuses, in order:

* a wrong `schema` / `version` / `split` header;
* fewer than `MIN_TASKS` (50) tasks;
* a task that is not an object, or that has unknown or missing fields
  (so an added `"answer"` or `"solution"` key cannot ride along unread);
* a duplicate task id, or a set of ids that is not the contiguous
  `hm-001 … hm-N`;
* a domain from `DOMAINS` with no tasks left;
* a non-canonical answer: an integer with a leading `+`, leading zeros, a
  thousands comma, a decimal point or surrounding space; a fraction that is not
  lowest terms, has a zero or negative denominator, or is integral
  (`4/2` must be written as `2` with `answer_kind: integer`).

## Mutation is refused in memory too

The loaded split is a `MathSuite`: rows are frozen, slotted dataclasses inside a
tuple-backed `Sequence`. There is no in-place edit path — `suite[0] = …` and
`del suite[0]` raise `TypeError`, `task.expected = …` raises
`FrozenInstanceError`, and the mutating list API (`append`, `sort`, `clear`, …)
does not exist. So code that loads the split cannot rewrite the tasks it is
being scored against, and re-loading is always the same answer.

## Grading

`grade_answer(task, answer)` is deterministic and total — it returns `False`,
never raises, and never guesses:

* reads the last `\boxed{…}`, expands `\frac{a}{b}` / `\dfrac` / `\tfrac`;
* drops `$`, `%`, thousands commas, internal spaces and a trailing period;
* compares **exact rationals**, not strings.

So `5/16`, `10/32` and `\boxed{\frac{5}{16}}` all solve `hm-036`, while
`0.3125`, `5/15` and `16/5` do not. An answer with no readable number in it
scores zero rather than defaulting to anything.

## Usage

```bash
python3 scripts/heldout_math.py --verify                      # check both pins
python3 scripts/heldout_math.py --list                        # 56 statements
python3 scripts/heldout_math.py --list --domain geometry
python3 scripts/heldout_math.py --receipt                     # selfforge-heldout-math/1
```

```python
import sys; sys.path.insert(0, "scripts")
import heldout_math as hm

suite = hm.load_heldout_math()          # raises FixtureDrift on any drift
for task in suite:
    prompt = task.to_prompt()           # statement + required answer form
    ok = hm.grade_answer(task, candidate_reply)
```

Fence a training corpus off from the split — a trace that restates a held-out
statement, with or without its answer, lands in `quarantine.jsonl`:

```bash
python3 scripts/gen8_dataset_hygiene.py \
    --traces traces/*.jsonl --bench-heldout-math \
    --out-dir hygiene/gen8-traces
```

## Changing the split

The split is frozen, not immutable: adding a task is a normal reviewable change,
it just has to be an explicit one.

1. Edit `data/heldout_math_tasks.json` (keep ids contiguous and every domain
   covered, keep answers canonical).
2. `python3 scripts/heldout_math.py --verify` prints the new `fixture` and
   `manifest` digests; bump `HELDOUT_MATH_SHA256` and
   `HELDOUT_MANIFEST_SHA256` in `scripts/heldout_math.py` to exactly those.
3. Update the counts in the table above and the row count in the test suite.
4. A change to an *existing* answer is a benchmark change, not a fixture fix:
   say so in the PR body, because it invalidates every prior score on the split.

## Limits

These are short, self-contained problems with a single exact answer — a
deterministic arithmetic and reasoning check, not a substitute for a contest
suite such as MATH-500 or AIME, and not evidence of general mathematical
ability. They were written for this repo (no upstream dataset is vendored), so
every answer is recomputable from the statement; the test suite re-derives the
answers by an independent route (closed-form series sums, Euler products,
derangement recurrence, inclusion–exclusion, substitution back into the
equation) so a typo in the fixture cannot agree with itself.
