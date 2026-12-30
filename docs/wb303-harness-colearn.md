# Harness co-learning: DAgger + PRM batches with snapshot provenance (WB #303)

`scripts/harness_colearn.py` turns rollouts from the self-refining harness into training
batches, with the provenance to undo a bad iteration. It implements the online co-learning
loop of Continual Harness (arXiv:2605.09998) as a dataset/trainer hook, written from the
paper alone:

1. the policy rolls out K steps through the refining harness;
2. a process reward model scores every transition (`step["prm"]`);
3. windows with the lowest PRM reward are relabeled by a teacher (DAgger) and become
   **soft-SFT rows**, weighted by how far the window sits below the iteration's median window
   reward (clamped to `w_min` so a relabel never weighs in at zero);
4. the policy steps that passed their verifier become **RLVR replay prompts** (`gen5-task/1`
   + `rollouts`, tagged `{"replay": true}`, grouped by task for GRPO).

Everything is stdlib Python; the emitted shapes are the Gen-5/Gen-6 contracts
(`fineenvs.check_task` accepts every RLVR prompt, and `sft_overfit_guard.is_replay` agrees
with the tags).

## What counts as verified

- an RLVR step only enters a prompt when its own `verified` is `true`;
- an SFT window only enters when a teacher relabeled it, the relabeled action is verified,
  and the window really sits below the iteration's median window reward — a teacher label on
  a good window is imitation, not DAgger;
- a step or window with no PRM score or verifier result is refused (44), never guessed.

## Snapshots

`SnapshotStore` keeps an append-only, content-addressed ledger: `snapshot(dir, kind,
iteration)` absorbs every file into `objects/<sha256>` and appends one row; an unchanged
re-snapshot returns the snapshot it names instead of duplicating the row. A snapshot id is
the first 16 hex digits of the manifest digest. `rollback(id, into)` restores an ancestor
snapshot into an empty directory and refuses anything that is not an ancestor of the current
head — a rollback can never fork the loop. Every batch row carries the snapshot ids it was
made from.

## Trainer hook

```python
hook = ColearnHook(SnapshotStore("snapshots"), Path("batches"))
receipt = hook.after_iteration(iteration=7, policy_rollouts=rows, labels=teacher_labels,
                               tasks=tasks, harness_dir=harness_dir, model_dir=model_dir)
...
hook.rollback_to(7, into=Path("restore"))
```

`after_iteration` snapshots the given state directories, distills the iteration, and writes
`batches/iteration-0007/{sft.jsonl,rlvr.jsonl,receipt.json}`. One build per iteration.

## CLI

```bash
python3 scripts/harness_colearn.py snapshot --dir harness/ --snapshots snapshots/ --kind harness --iteration 7
python3 scripts/harness_colearn.py build --rollouts r.jsonl --labels l.jsonl --tasks t.jsonl \
    --snapshots snapshots/ --sft-out sft.jsonl --rlvr-out rlvr.jsonl --iteration 7
python3 scripts/harness_colearn.py rollback --snapshots snapshots/ --to <id> --into restore/
```

Known limits: the PRM scores and verifier results are inputs, not a model here; the teacher
labels must come from a teacher run that the harness recorded; windows have a fixed size with
a scored tail window, so the last steps are never dropped.
