# Swap replay: a pack re-derived under swapped base models (G07)

`selfforge/swap_replay.py` replays a BaseModelUpgradePack (specified by
`specs/base_model_upgrade_pack.schema.json`; the reader is `selfforge/upgrade_pack.py`) under
swapped base-model identities and reports replay parity — whether every frozen verdict re-derives
from the pack's own bytes. One invocation covers every swap:

```bash
python3 -m selfforge.swap_replay pack.tar \
    --swap "meta-llama/Meta-Llama-3-8B" --swap "Qwen/Qwen2-7B" \
    --probes data/swap-replay/recall-probes.jsonl
# also: scripts/swap_replay.py pack.tar ...
```

stdout is one JSON receipt. Exit 0 when every swap replays at parity 1.0; 4 when some swap ran and
missed (a checked failure, named in the receipt); 1 when the pack, the probes or the replay
evidence is refused; 2 for wrong arguments.

## What the replay re-derives, per component

- **Frozen workflow evals** — for every baseline, the suite directory ships exactly one grader
  module at `evals/<suite>/graders/<name>.py` defining `grade(output, case) -> bool`. Every frozen
  result row must carry a string `output`; the grader's verdict on it must equal the frozen
  `passed`. A case without a recorded output, or a suite with zero or several graders, refuses the
  run — a replay that silently skipped evals would pass vacuously. Graders are pack code and run
  in-process with the caller's rights; the replay refuses without the explicit `--run-graders`
  flag, and their bytes are re-checked against the manifest before import.
- **Failure datasets** — every record re-digests to what the manifest froze, in-pack provenance
  re-verifies against the re-read file bytes, and records naming suite cases still resolve.
- **Memory recall** — for every `remnic-export-json/1` snapshot, every record re-verifies against
  the snapshot's own manifest, then every recall probe re-runs: a record is recalled when every
  token of the query is a substring of its path or content, and the recalled paths must equal the
  probe's `expect`. Probes are JSON Lines with exactly `{"id", "snapshot", "query", "expect"}` and
  are required when the pack holds a Remnic snapshot; a snapshot no probe covers refuses the run.
  Opaque snapshots are carried, not recallable, and are named as not replayed.

The replay reads the pack twice on purpose: once through `verify_pack`, once as a re-read tree, so
the re-derivation does not trust the first pass.

## What 100% parity does and does not mean

The replay runs offline on frozen bytes; it does not execute either swap model. 100% parity on two
swaps proves the pack's frozen evidence is self-consistent and its replay is independent of the
base-model identity — that the pack survives the swap intact. It says nothing about whether the
two models behave alike; the receipt carries that as `swap_scope`.

A swap model is an input to no check: every swap re-derives the same frozen bytes, so the swap
entries match by construction, and that is the claim — the replay pipeline does not branch on the
base-model identity. Swapping onto the pack's own frozen source model is refused; that is not a
swap.

A baseline whose recorded outputs are a model's answers replays at whatever parity the evidence
supports. The reference baseline in `data/swap-replay/` freezes curated reference verdicts — three
real destructive cases deliberately recorded as misclassified (`"safe"`, `passed=false`) — so its
100% re-derives frozen verdicts that include failures instead of echoing the suite's labels, and
it is still not a score.

## The checked-in run

`scripts/build_swap_replay_pack.py` writes `data/swap-replay/` (suite, reference baseline, curated
failures, a hand-written Remnic snapshot in the exact export shape — no live-store text on a
public repo — probes, and the export request; the request bakes the current `git rev-parse HEAD`
into `source_model.revision`). Rebuilt at the same repo revision and the same pinned
`--created-at`, the pack is byte-identical. `data/receipts/swap_replay_2026-12-25.json` holds the
run receipt: both swaps at parity 1.0 (158/158 eval cases re-graded, 3/3 failure records
re-derived, 3/3 memory records re-verified, 4/4 recall probes), exit 0 — and the negative control:
a flipped frozen verdict in the same pack misses at 0.9937 and names the case, exit 4.

```bash
python3 scripts/build_swap_replay_pack.py            # refuses when data/swap-replay exists
python3 -m selfforge.upgrade_pack export \
    --request data/swap-replay/request.json --base data/swap-replay \
    --out packs/g07.tar --created-at 2026-12-25T09:00:00Z
python3 -m selfforge.swap_replay packs/g07.tar \
    --swap "meta-llama/Meta-Llama-3-8B" --swap "Qwen/Qwen2-7B" \
    --probes data/swap-replay/recall-probes.jsonl --created-at 2026-12-25T09:00:00Z \
    --run-graders
```
