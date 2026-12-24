# Repo-as-curriculum slicer and joint long/short SFT mixing (WB #347, RIEMANN-8K)

`scripts/repo_curriculum.py` turns a git history into training rows and mixes
the long and short ones into one joint SFT set. Stdlib only, zero GPU; the
only external call is `git` on the source repository.

## Slices

```bash
python3 scripts/repo_curriculum.py slice --repo /path/repo \
    --range main~200..main --granularity all --out slices.jsonl
```

Every first-parent commit is one **pr** slice: for a merge commit the diff is
against the first parent, so a merged PR is one slice rather than one per
commit inside it. **kernel** granularity emits one slice per (commit, kernel
file); a file counts as kernel work by suffix (`.cu`, `.metal`, `.wgsl`, …) or
by kernel markers in the patch (`__global__`, `@triton.jit`, `[[kernel]]`).

A slice row (`selfforge-repo-slice/1`) carries the commit's title and body as
the task text, the per-file unified patches, and the file list of the parent
tree (the `discover` format's candidate set). Commits with no task text or an
empty diff are skipped with a counted reason, and so is a commit whose message,
diff or file names are not UTF-8. A patch is git's own text: a form feed, a
carriage return or U+2028 inside a line stays there. `--max-slices N` caps the
slices, so with `--granularity all` it can cut a commit after its `pr` slice.

## Five formats

```bash
python3 scripts/repo_curriculum.py emit --slices slices.jsonl --out curriculum.jsonl
```

Each slice emits up to five SFT rows (`selfforge-curriculum-row/1`), one per
format:

| Format | Prompt | Answer | Skipped when |
|---|---|---|---|
| `whole` | task | the complete unified diff | never |
| `resume` | task + first half of the change | the remaining half | the patch is one line |
| `plan` | task | numbered per-file plan with hunk counts | never |
| `discover` | task + repository file list | the paths the change touches | no candidate file list |
| `repair` | task + pre-change code | post-change code | pure addition (nothing broken) |

`--formats whole,repair` selects a subset. Skipped rows are counted with their
reason in the emit summary — nothing is fabricated to fill a slot. In an
imported slice, a file with no patch text is not part of the diff, and a slice
with no `slice_id`, or a file with no `path` or `patch`, is refused by name.

## Joint long/short mixing

```bash
python3 scripts/repo_curriculum.py mix --in curriculum.jsonl \
    --long-chars 8192 --long-share 0.25 --seed 0 --holdout 500 --outdir mixed/
```

Rows with at least `--long-chars` of message text are "long" (the 8K name in
RIEMANN-8K). The mixer interleaves the two pools with a credit schedule — every
position accrues `long_share` of credit and emits a long row whenever the
credit reaches one — so each batch neighbourhood carries both lengths instead
of a long phase followed by a short phase. Pools are shuffled with `--seed`;
the order is a pure function of (rows, seed, share).

When a pool is too small for the target share, the other pool drains in order
and `report.json` records `target_long_share` next to `achieved_long_share` —
the achieved value is the truth, never padded. `--holdout N` sends the last N
mixed rows to `valid.jsonl`; the report has the sha256 of each file the run
wrote. A holdout that leaves no training row is refused, and so is a run with no
holdout into a directory that already has a `valid.jsonl`.

## Reviewer notes

- The `discover` candidates are the parent tree's real `git ls-tree` listing,
  capped at 4000 paths; slices imported from JSONL without `repo_files` get no
  `discover` row.
- `repair` reconstructs the pre/post text from hunk bodies only (diff headers
  and `\ No newline` markers are not code).
- Mixing changes order, not content: every input row appears once in the
  output.
