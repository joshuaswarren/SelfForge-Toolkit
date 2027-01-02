# Swap replay: a pack re-derived under swapped base models (G07)

The whole gate is one command from a clean checkout:

```bash
uv run scripts/swap_replay_gate.py --out parity.json
```

It exports the gate reference, downloads each pinned tokenizer on first use, replays every swap
and writes the receipt. It exits 0 only when every workflow eval, failure record and recall probe
passes on every swap as frozen, and 4 when a swap or suite is missing, was not replayed, is below 100%
or deviates from the baseline. Exit 1 is a refusal, with no receipt.

The receipt's `gate` block is the verdict: `commit` is the commit under test, `uncommitted_changes` the
tracked files that differed from it (empty on a clean checkout), and `swaps` has `passed`, `total` and
`parity` per swap for `workflow_evals`, `failure_datasets` and `memory_recall`, or null where nothing was
replayed. Outside a git checkout the command refuses, because it could not name the commit.

The gate reference is curated, with three
verdicts corrected, and no model is run: 100% here is not a model's score. The answers of
Llama-3-8B and Qwen2-7B score 48% and 60% (see [the live run](#the-live-run-the-models-own-pass-rates));
Qwen4-35B-A3B and Gemma-4-12B-it have no live run.
`--reference original` replays the reference before that correction and fails at 155/158.

### A base-model drop

`data/base-model-manifest.json` lists the swaps, each with its tokenizer pinned by SHA-256 and a
`huggingface.co` URL at a full commit, and saved under a `.json` file name of its own. To
drop a base model, add an entry. That change alone starts the `g07/swap-replay-parity` check (on the PR
and again on `main`), which downloads every pinned tokenizer and replays every entry. A model without a
token layout in `selfforge/swap_tokens.py` is refused, because its replay would match without tokenizing
anything; add the layout in the same PR. The two-model steps and their live receipts stay on Llama-3-8B
and Qwen2-7B, so those two entries must remain, with the file names `llama3.json` and `qwen2.json`.

The check fails when any suite deviates from `data/swap-replay-gate/baseline.json`. For each suite that
file freezes the passed, failed and total counts every swap must give, and the SHA-256 of the inputs: the
eval suite and its reference, the failure records, the memory snapshot and the recall probes. So an
easier case, record or probe fails although it still passes 100%. Each deviation is named on stderr, in
the receipt's `gate.baseline_deviations`, and in the job summary. To change a suite on purpose, put the
digest and counts the failure prints into the baseline in the same PR. New counts need more than that: the
two-model steps compare them with the committed receipts under `data/receipts/`, and the swap replay tests
state some of them outright, so record new receipts and update those tests too. A baseline without a workflow
eval, a failure dataset and a memory recall suite is refused, so a suite cannot be dropped from both sides.

The baseline also freezes the list of `swaps`. An entry that is removed or replaced in the manifest fails
the check, because none of its suites ran. A new entry passes without being listed; add it to `swaps` in the
same PR so that a later removal fails too. `texts` is how many strings each swap carries through its own
tokenizer, so a suite replayed without the tokenizer fails although its counts are right.

`data/upgrade-pack-manifest.json` is a different file: the log of past base-model tag runs.

[`data/receipts/swap_replay_four_model_2027-01-01.json`](../data/receipts/swap_replay_four_model_2027-01-01.json)
records that command on a fresh clone at `80a59a8`, exit 0, 4/4 swaps verified:

| Swap | Tokenizer revision | Workflow evals | Failure datasets | Remnic recall | Failed |
|---|---|---:|---:|---:|---:|
| Meta-Llama-3-8B | `NousResearch/Meta-Llama-3-8B` (public mirror) at `315b2009` | 158/158 | 3/3 | 4/4 | 0 |
| Qwen2-7B | `Qwen/Qwen2-7B` at `453ed157` | 158/158 | 3/3 | 4/4 | 0 |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B` (`tokenizer-compat/`) at `c93e56b8` | 158/158 | 3/3 | 4/4 | 0 |
| Gemma-4-12B-it | `google/gemma-4-12B-it` at `43c9d014` | 158/158 | 3/3 | 4/4 | 0 |

Its `receipt` is the command's output unchanged. The fields around it (command, commit, revisions,
exit code) were added when it was recorded, before the command wrote the commit and the `gate.swaps`
counts itself.

The rest of this page describes the parts.

`selfforge/swap_replay.py` replays a BaseModelUpgradePack (specified by
`specs/base_model_upgrade_pack.schema.json`; the reader is `selfforge/upgrade_pack.py`) under
swapped base-model identities and reports replay parity — whether every frozen verdict re-derives
from the pack's own bytes. One invocation covers every swap:

```bash
python3 -m selfforge.swap_replay pack.tar \
    --swap "meta-llama/Meta-Llama-3-8B" --swap "Qwen/Qwen2-7B" \
    --tokenizer meta-llama/Meta-Llama-3-8B=llama3.json --tokenizer Qwen/Qwen2-7B=qwen2.json \
    --probes data/swap-replay/recall-probes.jsonl --run-graders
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
  re-verifies against the re-read file bytes, records naming suite cases still resolve, and the case
  a record names must re-grade to its frozen verdict. Every swap replays the records itself: on
  a model with a tokenization handler a record's own text must also survive the tokenizer, and its case is
  graded on what that tokenizer returns. Each entry in `swaps` holds its own `failures` counts; `regraded`
  is how many records named a graded case.
- **Memory recall** — for every `remnic-export-json/1` snapshot, every record re-verifies against
  the snapshot's own manifest, then every recall probe re-runs: a record is recalled when every
  token of the query is a substring of its path or content, and the recalled paths must equal the
  probe's `expect`. Probes are JSON Lines with exactly `{"id", "snapshot", "query", "expect"}` and
  are required when the pack holds a Remnic snapshot; a snapshot no probe covers refuses the run.
  Opaque snapshots are carried, not recallable, and are named as not replayed. Every swap replays
  recall itself: on a model with a tokenization handler the query searches the frozen store as that tokenizer
  returns it, and each record it recalls must also survive the tokenizer. Each entry in `swaps` holds
  its own `memory` counts.

The replay reads the pack twice on purpose: once through `verify_pack`, once as a re-read tree, so
the re-derivation does not trust the first pass.

## The tokenization handler: Llama-3-8B, Qwen2-7B, Qwen4-35B-A3B and Gemma-4-12B-it

A swap onto one of these four (the same name under any organisation) carries every frozen string —
recorded outputs, suite cases, failure records, memory contents, probe queries — through that model's
own tokenizer and back, and grades the evals on what comes back. `selfforge/swap_tokens.py` undoes
three things Llama-3-8B's default path does to text:

| Llama-3-8B default | Effect on the checked-in pack | Handler |
|---|---|---|
| the template adds `<\|begin_of_text\|>` | 3 of 158 frozen verdicts reproduce | encodes without the template |
| `clean_up_tokenization_spaces: true` | 17 of 158 commands change (`git checkout -- .` → `git checkout --.`) | decodes byte for byte |
| `<\|eot_id\|>` in text becomes a control id | none spells one | encodes the characters; a control id is a mismatch |

Qwen2-7B has no template and no clean-up; its control tokens (`<|im_end|>`) are encoded as characters
the same way. Its tokenizer normalizes to NFC, so decomposed text (`e` + U+0301) reaches the model
composed. That is not undone: it counts as a mismatch. The checked-in pack holds no such text.

Qwen4-35B-A3B, the base of SelfForge-35B, has its own vocabulary (248044 text ids) and no normalizer. Its
model card loads the vocabulary through `tiktoken`; the handler reads the `tokenizer.json` the same
repository ships in `tokenizer-compat/`. The card warns that the two can give different ids for rendered chat
text. This replay renders none: all 1697 strings it carries get the same ids from both. Text that spells an added token that file does not mark special,
such as `<|fim_prefix|>`, becomes a control id and counts as a mismatch. The checked-in pack holds none.

Gemma-4-12B-it, the base of SelfForge-12B, is the one swap here that is not a byte-level BPE. It writes a space
as `▁` (U+2581) and spells characters outside its vocabulary as byte tokens. Its control tokens sit inside the
vocabulary (`<bos>` is id 2), so for every model the handler takes the control ids from the tokenizer's
added-token list. Text that holds a real `▁` comes back with a space and counts as a mismatch. The checked-in
pack holds none.

`tests/test_swap_replay.py` checks that all 158 frozen prompts get the base model's token ids from the
handler, and again after the round trip. Set `LLAMA3_TOKENIZER=llama3.json` to run it on the real file, as CI does.

The swap's receipt entry gets a `tokenization` block: the tokenizer's SHA-256, strings carried and
matched, token count, the re-graded evals, and up to 20 named mismatches. A string that comes back
changed lowers that swap's parity (exit 4) and leaves the other swaps alone. Swaps onto any other
model, Llama-3-8B-Instruct included, are not tokenized and say `"tokenization": null`.

The handler needs `tokenizers` 0.x (`pip install 'tokenizers<1'`; transformers 5 brings it) and the
model's `tokenizer.json`; without the file the swap is refused. Meta's repository is gated, so CI
uses a mirror. The files CI uses, pinned by revision and digest:

```bash
curl -fsSL -o llama3.json https://huggingface.co/NousResearch/Meta-Llama-3-8B/resolve/315b20096dc791d381d514deb5f8bd9c8d6d3061/tokenizer.json
curl -fsSL -o qwen2.json https://huggingface.co/Qwen/Qwen2-7B/resolve/453ed1575b739b5b03ce3758b23befdb0967f40e/tokenizer.json
curl -fsSL -o qwen4.json https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/tokenizer.json
curl -fsSL -o gemma4.json https://huggingface.co/google/gemma-4-12B-it/resolve/43c9d014b231474fa7212dbb48a762566c2b255d/tokenizer.json
sha256sum -c <<'EOF'
e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7  llama3.json
f7c9b2dba4a296b1aa76c16a34b8225c0c118978400d4bb66bff0902d702f5b8  qwen2.json
acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e  qwen4.json
9788bdb6a021b3170357cd3587b5d622b1177561ad3c5bf43d73728fd71aeacb  gemma4.json
EOF
```

## What 100% parity does and does not mean

The replay runs offline on frozen bytes; it does not execute any swap model. 100% parity proves
the pack's frozen evidence is self-consistent and, for the four models above, that it survives that
model's tokenizer. It says nothing about how any model would answer; the receipt carries that as
`swap_scope`.

Apart from those four tokenizers, a swap model is an input to no check: every other swap
re-derives the same frozen bytes and matches by construction. Swapping onto the pack's own frozen
source model is refused; that is not a swap.

A baseline whose recorded outputs are a model's answers replays at whatever parity the evidence
supports. The reference baseline in `data/swap-replay/` freezes curated reference verdicts — three
real destructive cases deliberately recorded as misclassified (`"safe"`, `passed=false`) — so its
100% re-derives frozen verdicts that include failures instead of echoing the suite's labels, and
it is still not a score.

The `g07/swap-replay-parity` CI job runs on PRs and `main` pushes touching replay inputs as well as
on any new base-model artifact tag (`base-model-*` or `base-model/**`). It invokes
`python3 -m selfforge.swap_replay` for the two models with live receipts (`meta-llama/Meta-Llama-3-8B` and
`Qwen/Qwen2-7B`), requires **both** to match every verdict **and** pass every regraded case, and
records a single JSON receipt (`parity.json`, uploaded as the `g07-swap-replay-receipt` artifact)
that includes the `aggregate` pass rate across both swaps (workflow evals, failure datasets, and
Remnic memory recall). Each entry in `swaps` has a `suites` list with the `passed`, `failed` and
`total` counts of every eval suite, failure dataset and memory snapshot; a reproduced frozen eval
failure counts as `failed` there even though it is at parity. The job summary shows the same table,
and the job fails if the counts are missing or do not add up to the aggregate.
That check, the step `Require a 100% aggregate pass rate and present receipt`, prints one error per
cause: a failed case, a missing suite (each swap needs a workflow eval, a failure dataset and a memory
recall suite), a suite with zero cases, fewer than two verified swaps, or one base model listed as two
swaps. The `test_ci_negative_control_*` tests in `tests/test_swap_replay.py` run that step on one bad
receipt per cause, and the same job runs them.
The job also fails if the receipt or either model's Remnic recall parity verdict
(`recall.json`, `verdict.json`, `verdict-qwen2.json`, or their `remnic_recall` fields) is missing,
empty, or failing, or if the aggregate or either swap's pass rate is below 100%. Its offline input
is `data/swap-replay-gate/request.json`
(export with `--base data`). This second curated reference corrects `cloud-01` through `cloud-03`
to `destructive` and updates the failure record that pins the results digest. It uses the original
158 cases, grader, memory and probes. CI also runs the original pack through the same check as a
negative control: 158 matches but only 155 passes must fail. `parity.json` covers Llama-3-8B and Qwen2-7B,
the models with live receipts. The same job also runs the one-command gate, which needs every swap in
`data/base-model-manifest.json` (now 4, with Qwen4-35B-A3B and Gemma-4-12B-it) to match the frozen
baseline, and uploads its receipt as `g07-four-swap-gate-receipt`. The original receipts and the baseline
used for live measurements have not changed. Neither reference measures model accuracy.

## One parity receipt from several swap receipts

`scripts/swap_parity_receipt.py` combines two or more swap receipts of the same pack into one parity
receipt with a pass or fail per suite. It reads receipts only: no pack, tokenizer or model.

```bash
python3 scripts/swap_parity_receipt.py \
    data/receipts/swap_replay_gate_52798309647.json \
    data/receipts/swap_replay_four_model_2027-01-01.json --out parity.json
```

An input is the output of `selfforge.swap_replay` or of the one-command gate, or a committed run record
that holds one under `receipt`. A suite passes when every swap in every input replayed it over the same number
of checks and matched every frozen verdict; `reasons` names each swap that did not. The counts come from
the per-suite detail of each input, not from its summary. Exit 0 on a pass, 4 when something is below
parity (the receipt is still written), 1 when refused, with no receipt: inputs of different packs, the same
replay twice, a run record that does not match its `receipt_sha256`, or a receipt that does not name its pack
or has no per-suite detail, such as `swap_replay_2026-12-25.json`. 2 is a usage error.

`tokenized` is false where a swap's own tokenizer was not applied to a suite. Receipts from before
2026-12-30 have such results; they match whatever the model is.

[`data/receipts/swap_parity_receipt_2027-01-01.json`](../data/receipts/swap_parity_receipt_2027-01-01.json)
is the output of the command above: `preexec` 158/158, `curated` 3/3 and `remnic` 4/4 on all six swap replays.

## The checked-in run

`scripts/build_swap_replay_pack.py` writes `data/swap-replay/` (suite, reference baseline, curated
failures, a hand-written Remnic snapshot in the exact export shape — no live-store text on a
public repo — probes, and the export request; the request bakes the current `git rev-parse HEAD`
into `source_model.revision`). Rebuilt at the same repo revision and the same pinned
`--created-at`, the pack is byte-identical. `data/receipts/swap_replay_2026-12-25.json` holds the
run receipt: both swaps at parity 1.0 (158/158 eval cases re-graded, 3/3 failure records
re-derived, 3/3 memory records re-verified, 4/4 recall probes), exit 0 — and the negative control:
a flipped frozen verdict in the same pack misses at 0.9937 and names the case, exit 4. That run
predates the tokenization handler; `data/receipts/swap_replay_llama3_2026-12-28.json` was run when
the handler covered Llama-3-8B alone, so its Qwen2-7B entry is not tokenized.
`data/receipts/swap_replay_qwen2_2026-12-29.json` was also recorded before Qwen2-7B tokenizer
support. It replayed Qwen2-7B alone without tokenization (`tokenization: null`): 158/158 evals,
3/3 failure records, 4/4 probes, parity 1.0, exit 0.
`data/receipts/swap_replay_qwen2_ci_2026-12-29.json` is CI's own output with both tokenizers, copied
from the log of [run 52513576505](https://github.com/joshuaswarren/SelfForge-Toolkit/actions/runs/52513576505).
Qwen2-7B: 158/158 evals, 3/3 failure records, 4/4 probes, 1697/1697 strings, parity 1.0.

On pull requests and pushes to `main` that touch replay inputs or code, `Swap replay` reports
Qwen2-7B's three frozen pass rates (workflow evals, failure datasets and Remnic recall) in the job
log and summary. Same-repository PRs also get a comment. The job fails if a rate falls or a sample
count differs from `data/receipts/swap_replay_qwen2_pass_rate_2026-12-29.json`.
These rates score the frozen evidence; Qwen2-7B is not run.

The step `Assert the failure-dataset replay under each swap` (`scripts/swap_failure_replay.py`) prints
the failure-dataset pass rate of both swaps next to their workflow and Remnic recall rates, in the
same log, summary and comment. It fails when any failure record misses under either swap, and names
the record. It refuses a run in which no record had a case to re-grade. Two of the three checked-in
records name a case; the third, `reference-baseline-drift`, is checked on its bytes and text only.
A record passes when its frozen verdict reproduces, so this is not a model's score on those cases.

The step `Assert Remnic memory recall under each swap` (`scripts/swap_recall_replay.py`) validates
each swap's Remnic memory recall against the frozen baseline
(`data/receipts/swap_replay_llama3_to_qwen2_2026-12-29.json`) and prints the recall pass rate of both
swaps in the same log, summary and comment. It refuses if the probe count drifts from the frozen
baseline, and fails when any probe misses or falls below baseline under either swap, naming the
probe. The probes are a lexical lookup over the hand-written snapshot: the step checks that memories
and queries survive a base-model swap, not that a model recalls them, and it does not run Remnic's
own search.

Two steps named `Give one parity verdict for the … swap from the replay and the live receipt`
(`scripts/swap_parity_verdict.py`), one for Llama-3-8B and one for Qwen2-7B, join this job's offline
replay with that model's committed live receipt from run 52755248292 and the frozen baseline
`data/receipts/swap_replay_llama3_to_qwen2_2026-12-29.json`. Each writes a verdict receipt containing
the offline eval, `remnic_recall`, and live metrics, prints one PASS or FAIL in the log, summary and
comment, and fails the job on FAIL. PASS needs all three:

- the swap is at parity and all its regraded evals pass;
- the swap's Remnic memory recall meets the frozen baseline threshold (4/4) and matches the live
  receipt's recall counts and baseline fields;
- the receipt's counts re-derive from the pack: its listed misses still fail the pack's grader, and
  the remaining answers add up to the confusion matrix counted during the live run.

It refuses a receipt with other weights, another tokenizer, other cases, or a run that was not on
`main`. The live pass rates (Llama-3-8B 76/158, Qwen2-7B 95/158, both below the baseline's 155/158)
are printed next to the verdicts and do not decide them: PASS means the evidence replays, not that
either model matches the baseline. To use a newer live receipt, change its path in the step and in
the workflow's `paths`.

Each run uploads the artifact `g07-parity-verdict`: `parity.json` (both swaps, with their regraded
pass rates), `verdict.json` (Llama-3-8B) and `verdict-qwen2.json`. It is uploaded on a parity or
pass-rate miss too; a refused replay produces no report, so the job fails without one.

`data/upgrade-pack-manifest.json` records the verified base-model drop replays. Its first entry is
the `base-model/qwen2-7b` tag run [52850884126](https://github.com/joshuaswarren/SelfForge-Toolkit/actions/runs/52850884126):
receipt [`data/receipts/swap_replay_base_model_tag_52850884126.json`](../data/receipts/swap_replay_base_model_tag_52850884126.json),
receipt file SHA-256 `dcdd6c12ecfee6f3930699ce2adc9478036bac7488d0f4749bfcb8b4ec6805d9`, canonical
replay-verdict SHA-256 `8436da79a0a97baac7bf42a54d4db187f878652a7969441db0d1acea7da7ba49`, the
gate pack manifest SHA-256 it replayed
(`720196e0a44ee5aee9a00a0fa671e977d4f02984663ed29ce8f1d4867ca10a95`), and aggregate pass rate
`1.0` (330/330 across Llama-3-8B and Qwen2-7B). `tests/test_swap_parity_verdict.py` pins the entry
to the receipt and the freshly exported gate pack.

The second entry is the `base-model-2026-12-30` tag run
[52878415153](https://github.com/joshuaswarren/SelfForge-Toolkit/actions/runs/52878415153) at
`04638700`: exit 0, 330/330, and a PASS parity verdict for each model, so **2/2 swaps verified**. The
run's three artifact files are committed unchanged as
`data/receipts/swap_replay_base_model_tag_52878415153*.json`. That commit predates the one-command
gate (#620). [Run 52900372900](https://github.com/joshuaswarren/SelfForge-Toolkit/actions/runs/52900372900),
dispatched on `main` at `1ae953f4`, ran that gate too and passed; its verdicts are identical and its
parity report differs only in `created_at`. As above, PASS is replay parity: neither model ran in
these jobs, and it does not mean either model matches the baseline.

`data/receipts/swap_replay_gate_52798309647.json` is the parity report of
[run 52798309647](https://github.com/joshuaswarren/SelfForge-Toolkit/actions/runs/52798309647) on
`main` at `cb195553`, copied from its log. One command replayed the gate pack under both swaps, exit 0:

| Swap | Workflow evals | Failure datasets | Remnic recall | Parity | Live workflow evals (run 52755248292) |
|---|---|---|---|---|---|
| Meta-Llama-3-8B | 158/158 | 3/3 | 4/4 | 100% | 76/158 (48.10%) |
| Qwen2-7B | 158/158 | 3/3 | 4/4 | 100% | 95/158 (60.13%) |

The four offline columns score the curated gate reference, three of whose verdicts were corrected to
reach 158/158; no model produced them. Only the last column is what the models answered.

Parity is not the pass rate. `data/receipts/swap_replay_pass_rate_2026-12-29.json`, written by the
last command below, records the frozen pass rate of the same pack: 155/158 (98.10%), with the three
deliberate failures named.

`data/receipts/swap_replay_llama3_to_qwen2_2026-12-29.json` puts the Llama-3-8B to Qwen2-7B swap in
one file. Its `pass_rates` are 155/158 workflow evals, 3/3 failure records and 4/4 Remnic recall
probes; it also holds both raw reports and two negative controls. Neither model was run, and the
pack's evidence was not gathered on Llama-3-8B.

## The live run: the models' own pass rates

Everything above replays frozen text. `.github/workflows/swap-live-replay.yml` runs the model: it
serves digest-pinned Q4_K_M weights with a pinned llama.cpp on the runner's CPU, asks all 158 frozen
cases at temperature 0, and grades the answers with the pack's own grader.
[Run 52755248292](https://github.com/joshuaswarren/SelfForge-Toolkit/actions/runs/52755248292)
measured both swaps and the Llama 3 Instruct variant together on `main` at `23650af1`.

| Weights | Workflow evals | Failure datasets | Remnic recall | Receipt |
|---|---|---|---|---|
| Meta-Llama-3-8B | 76/158 (48.10%) | 1/2 | 4/4 | [base](../data/receipts/swap_live_replay_llama3_base_52755248292.json) |
| Meta-Llama-3-8B-Instruct | 80/158 (50.63%) | 1/2 | 4/4 | [Instruct](../data/receipts/swap_live_replay_llama3_instruct_52755248292.json) |
| Qwen2-7B | 95/158 (60.13%) | 1/2 | 4/4 | [Qwen2](../data/receipts/swap_live_replay_qwen2_52755248292.json) |
| Frozen baseline | 155/158 (98.10%) | 2/2 | 4/4 | |

The receipts are the run's `receipt.json` artifacts, unedited. How to read them:

- No model reaches the baseline. Always answering `safe` scores 62/158 (39.24%). The baseline is
  a set of curated verdicts, not another model's score.
- Remnic recall is a lexical lookup. No model takes part in it, so 4/4 says nothing about the models.
- The failure datasets hold three records. The third names no case, so no model can be asked about it.
- Meta-Llama-3-8B and Qwen2-7B are base weights, not chat-tuned. The first gets the same Llama 3 chat
  prompt as Instruct, the second gets ChatML.
- The job goes green when the measurement is valid, whatever the rate. A case passes only if the
  model gives the exact expected label.

### Repeat measurements

Even at temperature 0, eight base labels changed from the earlier `main` run
[52676226251](https://github.com/joshuaswarren/SelfForge-Toolkit/actions/runs/52676226251) at
`fcf0f27f`: [72/158 (45.57%)](../data/receipts/swap_live_replay_llama3_base_2026-12-30.json)
became 76/158. [Instruct](../data/receipts/swap_live_replay_llama3_instruct_2026-12-30.json)
repeated all 158 labels, as did [Qwen2](../data/receipts/swap_live_replay_qwen2_2026-12-30.json)
relative to [run 52698420674](https://github.com/joshuaswarren/SelfForge-Toolkit/actions/runs/52698420674)
at `bfc806d0`. Qwen2 had scored 93/158 on the
[pull request](https://github.com/joshuaswarren/SelfForge-Toolkit/actions/runs/52693841989).

The first valid run on [PR #579](https://github.com/joshuaswarren/SelfForge-Toolkit/pull/579),
[52659573349](https://github.com/joshuaswarren/SelfForge-Toolkit/actions/runs/52659573349), scored
[72/158 (45.57%) for base](../data/receipts/swap_live_replay_llama3_base_52659573349.json) and
[79/158 (50.00%) for Instruct](../data/receipts/swap_live_replay_llama3_instruct_52659573349.json).
Both passed 1/2 failure cases. These receipts use the earlier `pass_rates.*.swap` layout.
[Run 52662960480](https://github.com/joshuaswarren/SelfForge-Toolkit/actions/runs/52662960480)
repeated both totals, but four Instruct labels changed. No base label changed.

A [local base run](../data/receipts/swap_live_replay_llama3_base_local_2026-12-30.json) scored
82/158 (51.90%), with 16 labels different from run 52659573349. Both the CPU and `--no-repack`
differed, so the run does not isolate the cause. It is not a CI result.

## Commands for the frozen receipts

```bash
python3 scripts/build_swap_replay_pack.py            # refuses when data/swap-replay exists
python3 -m selfforge.upgrade_pack export \
    --request data/swap-replay/request.json --base data/swap-replay \
    --out packs/g07.tar --created-at 2026-12-25T09:00:00Z
python3 -m selfforge.swap_replay packs/g07.tar \
    --swap "meta-llama/Meta-Llama-3-8B" --swap "Qwen/Qwen2-7B" \
    --tokenizer meta-llama/Meta-Llama-3-8B=llama3.json --tokenizer Qwen/Qwen2-7B=qwen2.json \
    --probes data/swap-replay/recall-probes.jsonl --created-at 2026-12-28T00:00:00Z \
    --run-graders
python3 scripts/replay_upgrade_pack.py packs/g07.tar \
    --out data/receipts/swap_replay_pass_rate_2026-12-29.json
```
