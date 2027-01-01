# Kernel specification proof track (G14)

SelfForge's kernel-spec proof track turns small kernel contracts into solver-checked
training and verification signals. The contracts live in SMT-LIB v2 files under
`specs/kernel/`; `specs/kernel/manifest.json` assigns each file a proof id, curriculum
split, expected solver result and human-readable property.

The first obligations are quantifier-free bit-vector (`QF_BV`) contracts:

| Proof | Split | Property | Expected |
|---|---|---|---|
| `relu-zero-preserving` | training | signed 32-bit ReLU maps zero to zero | `unsat` |
| `bitwise-mux-zero-mask` | training | a zero mask selects the false operand | `unsat` |
| `relu-nonnegative` | verification | signed 32-bit ReLU never returns negative | `unsat` |
| `clamp-s32-bounds` | verification | signed clamp stays inside `[-5, 7]` | `unsat` |
| `uavg-exact-no-overflow` | verification | the overflow-safe unsigned average equals the widened exact average | `unsat` |
| `bitwise-mux-select` | verification | an all-zero/all-one mask selects the false/true operand | `unsat` |

For a correctness proof the `.smt2` file asserts the *negation* of the desired
property. `unsat` means the solver found no counterexample. SAT witness queries can be
added for curriculum generation, but they are not correctness proofs.

These are solver-defined **reference semantics** for the training track. They do not by
themselves prove that a pre-existing CUDA, Triton, Metal or Python kernel implements the
same behavior; connecting a concrete kernel to a spec requires the usual execution/parity
gate. Their role here is to provide a precise oracle and release obligation for generated
kernels and proof-producing training runs. The runner accepts only pure `QF_BV`
declarations, definitions and assertions: interactive commands such as `check-sat`,
`get-model`, `set-option`, `push` and `pop` are rejected before solving.

## Run the verification pass

```sh
python3 scripts/kernel_spec_prover.py verify \
  --out data/receipts/kernel_spec_proofs_receipt.json
```

Use `--split verification` for only the release-gating verification obligations. The
runner uses the `z3-solver` Python package and exits nonzero if any proof obligation is
missing, malformed, times out, or returns a status different from the manifest.

## Machine-check the receipt

```sh
python3 scripts/kernel_spec_prover.py check \
  --receipt data/receipts/kernel_spec_proofs_receipt.json
```

The check is not a string comparison against a blessed output. It recomputes:

1. the canonical `payload_sha256` over the receipt payload;
2. the solver and verifier provenance and split summaries;
3. the manifest SHA-256 named by the receipt;
4. every `.smt2` file's byte length and SHA-256;
5. every solver result against the manifest's expected result; and
6. the pass counts and verdict.

Timestamps, elapsed timings and solver diagnostic prose are metadata and are deliberately
excluded from that comparison. A receipt edited after the fact fails even if its editor
repairs the payload digest, because the solver-backed evidence is rerun from the current
spec bytes. The proof dependency is pinned (`z3-solver==5.5.0.0`) so the committed receipt's
solver provenance is reproducible; bumping the solver requires regenerating the receipt.

Paths passed to the CLI are resolved relative to the repository checkout that contains
`scripts/kernel_spec_prover.py`, not the caller's current directory, unless they are
absolute. This makes CI and training-runner invocation independent of their working
directory.

## Lean 4 kernel-proof benchmark

The `lean4-kernel-proofs` job in `.github/workflows/ci.yml` runs the same Lean 4
benchmark as Coreglass: its `tools/lean_proof_bench.py` and `proofs/lean/` suite from a
pinned commit, on the same pinned Lean 4.5.0 archive. `scripts/lean_kernel_proof_gate.py`
then prints PASS or FAIL for each proof file in the job summary. The job fails when a
proof fails, or when a proof file or theorem in the script's `REQUIRED` list is missing.

To run it locally with Lean 4.5.0 and a Coreglass checkout next to this one:

```sh
python3 ../coreglass/tools/lean_proof_bench.py --out /tmp/lean-proof-evidence.json
python3 scripts/lean_kernel_proof_gate.py /tmp/lean-proof-evidence.json
```

### The committed Lean 4 receipt

The job also keeps `data/receipts/lean_kernel_proofs_receipt.json`
(schema `lean-kernel-proof-receipt/1`) current. It records the pinned Coreglass
ref, the suite SHA-256, the pinned Lean version and one status per required
theorem, sealed by a canonical `payload_sha256` — the same tamper seal as
`kernel_spec_proofs_receipt.json`. After every benchmark run CI regenerates the
receipt from the measured evidence (`--write`), machine-checks it (`--check`),
and machine-checks the committed copy against the pinned `proofs/lean` bytes.
The job fails when the receipt is missing, stale (pinned ref or suite bytes
moved without regenerating), edited after the fact, or records a failed or
missing required theorem. The receipt is evidence to recompute, not the source
of truth: a training row that cites one of these Lean theorems is rewarded only
while this check exits 0 on the current checkout.

```sh
python3 scripts/lean_kernel_proof_gate.py --write /tmp/lean-proof-evidence.json \
  --out data/receipts/lean_kernel_proofs_receipt.json
python3 scripts/lean_kernel_proof_gate.py --check \
  data/receipts/lean_kernel_proofs_receipt.json --suite ../coreglass/proofs/lean
```

Bumping the pinned Coreglass ref means updating `REQUIRED` and `COREGLASS_REF`
in `scripts/lean_kernel_proof_gate.py`, rerunning the benchmark and committing
the regenerated receipt in the same change.

## Lean 4 kernel-spec proof track (SelfForge suite)

`specs/kernel/lean/` is the Lean 4 half of the same track: the kernel contracts
re-proved by the Lean kernel, with the same training/verification split, the same
machine-checkable-receipt discipline, and a CI job that gates every PR on it
(`lean4-kernel-spec-proofs` in `.github/workflows/ci.yml`).

`specs/kernel/lean/manifest.json` (schema `lean-kernel-spec-proof-manifest/1`) pins the
Lean version and archive SHA-256 and names, per proof file, its split, its required
theorems **and the exact statement each theorem must prove**, plus the `.smt2`
obligation it mirrors (`smt_spec`, which must exist). Every proof file is standalone —
no `import`, no Lake workspace — so the pinned toolchain alone checks it and the runner
hashes exactly the bytes it compiles. Signed 32-bit words are modelled as `Nat` below
`2 ^ 32` with a two's-complement `signedLt`; bitwise words as `Fin 32 → Bool`.

### Run it

```sh
python3 scripts/lean_kernel_spec_prover.py verify \
  --out data/receipts/lean_kernel_spec_proofs_receipt.json
python3 scripts/lean_kernel_spec_prover.py check \
  --receipt data/receipts/lean_kernel_spec_proofs_receipt.json
```

`verify` compiles every selected proof file, audits `#print axioms` for each required
theorem and writes a `lean-kernel-spec-proof-verify/1` receipt. `check` recomputes that
receipt — canonical `payload_sha256`, manifest hash, per-file hashes, per-theorem
statuses and verdict — **from a fresh kernel run**, so a receipt edited after the fact
fails even when its editor repairs the seal. Timestamps, timings and compiler prose are
metadata and are excluded from the comparison.

The receipt's own `manifest_path` and `split_filter` are evidence, not instructions:
`check` recomputes against the manifest and split given on the command line (the full
committed suite by default) and reports a receipt that names another manifest or a
narrower split as a finding. Otherwise a re-sealed receipt could aim the check at a
weaker slice of the suite.

A row is `proved` only when all of these hold:

1. the file declares the required theorem, audits its axioms exactly once and prints its
   type exactly once;
2. Lean exits 0;
3. the type Lean prints matches the statement the manifest pins (whitespace-insensitive);
4. every axiom the theorem depends on is in `{propext, Quot.sound, Classical.choice}`;
5. the kernel printed exactly one axiom report and one statement per theorem — a
   duplicated report fails rather than letting whichever line came first win.

Anything else is `failed`, `refused` or `error`. Refused statically, before the kernel
runs: `sorry`, `admit`, `axiom`, `opaque`, `unsafe`, `partial`, `implemented_by`,
`extern`, `native_decide`, `import`; anything that can print during elaboration (`IO`,
`eval`, `dbgTrace`, `dbg_trace`, `trace`, `logInfo`, `macro`, `macro_rules`, `syntax`,
`elab`, `elab_rules`, `run_cmd`, `initialize`) and the `#eval`, `#reduce`, `#whnf`,
`#synth` and `#guard_msgs` directives — otherwise a file could `#eval IO.println` the
exact reports this runner parses; and any `#print`/`#check` that is not
`#print axioms <required theorem>` / `#check @<required theorem>`. The scan blanks
comments, string literals and character literals (so `'"'` cannot smuggle a construct
past it) and treats an unterminated comment or string as a refusal. A missing Lean
binary is **inconclusive** (exit 3), never a pass; a toolchain that is not the pinned
version fails the run.

The manifest is the reviewable source of truth, exactly like `specs/kernel/manifest.json`
for the SMT track: weakening a pinned statement there and regenerating the receipt is a
reviewable diff, not something the runner can detect on its own.

### Coverage and the one deliberate gap

Five of the six SMT obligations are re-proved in Lean: `relu-zero-preserving`,
`bitwise-mux-zero-mask` (training) and `relu-nonnegative`, `clamp-s32-bounds`,
`bitwise-mux-select` (verification), the last two with an added word-range obligation.
`uavg-exact-no-overflow` is only partly covered: `uavg_widened_no_overflow.lean` proves
the widening premise (two 32-bit words sum inside 33 bits), while bit-exact equality with
the fast `(a & b) + ((a ^ b) >> 1)` path stays z3-verified, because the pinned core-only
toolchain ships no bit-vector library. Closing that gap means pinning a toolchain with
`BitVec` and regenerating the receipt — not weakening the obligation.

### Add a Lean proof

1. Add a `.lean` file under `specs/kernel/lean/` with no imports, and end it with
   `#print axioms <thm>` and `#check @<thm>` for every required theorem.
2. Add it to `specs/kernel/lean/manifest.json` with a unique id, split, the theorem
   names and their pinned statements, and the `smt_spec` it mirrors.
3. Run `verify` with the pinned Lean on PATH, then commit the regenerated
   `data/receipts/lean_kernel_spec_proofs_receipt.json` in the same change.
4. Run `check` on the committed receipt; CI re-runs both and fails on any drift.

The receipt seals the runner's own SHA-256 (`verifier.sha256`) alongside the manifest and
proof bytes, so editing `scripts/lean_kernel_spec_prover.py` also means regenerating the
receipt in the same change — the same rule as bumping the pinned Lean.

## Exporting kernel-checked proofs as an SFT dataset

`scripts/export_lean_spec_sft.py` is the one offline command that turns reviewed
Lean 4 proof files into chat SFT rows (`lean-spec-sft/1`):

```sh
python3 scripts/export_lean_spec_sft.py \
  --out /tmp/lean-spec-sft.jsonl
```

It runs no network, no Lake and no elan shim: `--lean` must resolve to an
installed Lean release whose `lean --version` is exactly the pinned build
(`Lean (version 4.5.0, commit 1a3021f98e55, Release)`), and each proof is
re-elaborated in a fresh directory with `-t0` (trust level 0, so the kernel
re-checks every proof term rather than trusting the elaborator), strict
warnings and a scrubbed environment. The default manifest is the repository's
kernel-spec suite; `--manifest` selects another reviewed manifest. The command
writes only accepted training proofs and prints a JSON summary with their count,
the dataset checksum, and the rejected entries. It exits 1 if no rows qualify.

Every exported row carries:

* `source_sha256` — SHA-256 of the exact proof bytes the kernel accepted (the
  same bytes as the row's assistant completion);
* `lean_version` — the pinned toolchain version string;
* `proof_receipt_sha256` — SHA-256 of the canonical per-row proof receipt,
  which binds the proof id, source hash, toolchain, verifier hash, exporter
  hash, holdout-index hash, candidate-manifest hash, kernel status, measured
  kernel statements and axiom lists. Editing any of those inputs changes every
  receipt that follows.

A candidate is refused or rejected when it:

* fails to compile or proves a statement different from the manifest pin;
* uses `sorry`, `admit`, an unapproved axiom (`native_decide`/`sorryAx`/user
  axioms — only `propext`, `Quot.sound`, `Classical.choice` may appear), an
  instance/attribute/deriving clause (which silently reinterpret the
  identifiers a pinned statement uses), or any printer or syntax change the
  verifier's reports depend on;
* duplicates an earlier row by source bytes, proved statement, or proof
  identity (id, file stem, theorem names, SMT spec);
* names or states any problem in the held-out Lean proof benchmark split —
  the pinned Coreglass suite (`specs/kernel/lean/benchmark_holdout.json`,
  statement-level, not just file-level) or the SelfForge `verification` split —
  or is itself split `verification`.

Text matching only catches verbatim copies, so after the kernel accepts a
proof the exporter appends one `example : (S) = (C) := rfl` per
(held-out statement, candidate statement) pair — and per earlier-row pair, for
deduplication — and lets the pinned kernel decide definitional equality in the
candidate's own environment. Alpha-renamed binders and whitespace agree there,
so a renamed restatement of a benchmark problem or of an earlier row is
rejected too; a holdout statement naming an identifier the candidate never
defines simply fails to elaborate and is not a match.

The held-out index itself is guarded against transcription drift:
`scripts/check_benchmark_holdout.py` regenerates every required theorem's type
from the pinned Coreglass checkout with the pinned kernel (`#check @name`,
`--fix` rewrites the index) and the `lean4-kernel-proofs` CI job fails on any
drift between the committed `benchmark_holdout.json` and that output.

The export is byte-deterministic: the `lean4-kernel-spec-proofs` CI job exports
the committed fixture twice and fails unless the two checksums agree, then
exports the repository's own kernel-spec suite and uploads the dataset and its
checksum summary as the `lean-spec-sft-dataset` artifact.
`tests/test_export_lean_spec_sft.py` and `tests/test_check_benchmark_holdout.py`
exercise every rejection class above against the real pinned kernel.

## Held-out benchmark

The export reserves the Coreglass benchmark split so it never trains on the
test. `scripts/run_lean_holdout_benchmark.py` is the matching measurement: one
offline command that scores the fixed held-out set against a configurable
local model endpoint.

```sh
python3 scripts/run_lean_holdout_benchmark.py \
  --endpoint http://127.0.0.1:8000/v1 --model my-model \
  --out data/receipts/lean_holdout_benchmark_receipt.json
```

The task set is always the committed held-out index — the scorer takes no task
list. `--candidates-dir DIR` replaces the endpoint with prepared candidate
files named `<theorem>.lean`, which is how CI scores fixtures without a model.
`--api-key-env` names an environment variable holding an optional bearer
token; the token itself is never an argument. `--only` scores a subset.

Every candidate is checked the same way as the export: the pinned Lean 4
kernel at trust level 0 in an isolated directory, the `#check` statement
compared against the pinned type, and the `#print axioms` audit limited to
`propext`, `Quot.sound` and `Classical.choice`. Nothing is scored by text
matching. Each theorem gets exactly one verdict:

* `pass` — the kernel proved the pinned statement, axiom audit clean.
* `failed` — a candidate was produced and rejected: wrong statement, compile
  error, `sorry`, or a user axiom.
* `error` — infrastructure: endpoint request failed, or the kernel timed out.
* `skipped` — not scored (`--only`, or no candidate file present).

The receipt (`lean-holdout-benchmark/1`) records per-theorem verdicts, the
pass rate over the whole fixed set — so an errored or skipped theorem never
counts as a pass — the exact Lean toolchain (build string, pinned version,
archive sha256), and a canonical payload digest. The command exits 0 only when
every theorem was scored; exit 1 means the run is incomplete (any `error` or
`skipped`), 2 a configuration or index error, 3 no usable pinned toolchain.

Two CI guards live beside the export in the `lean4-kernel-spec-proofs` job:

* `check_sft_holdout_leak.py` rescans both exported datasets (the committed
  fixture export and the canonical suite export) and fails if any row names a
  held-out theorem, states a held-out problem, or carries one in any chat
  message. The exporter already refuses such proofs; this belt fails CI if
  the exporter's own guard ever regresses.
* The scorer runs the `tests/fixtures/lean_holdout_benchmark/` fixtures: the
  `good/` set (one correct self-contained proof per holdout theorem) must pass
  10/10, while the `wrong/` (proves the mirrored statement), `sorry/` and
  `axiom/` sets must all fail with the pass rate at 0.0.
  `tests/test_lean_holdout_benchmark.py` covers the same contract against the
  real pinned kernel and, hermetically, the verdict arithmetic and receipt
  seal.

## Verification-gated proof SFT recipe

`scripts/lean_proof_sft_recipe.py` with `configs/lean-proof-sft-recipe.json`
composes the proof SFT export, holdout leak check, SFT training, and Lean 4
holdout validation into one runnable command:

```sh
# Production GPU QLoRA SFT (via scripts/train_qlora.py) validated against a local endpoint:
python3 scripts/lean_proof_sft_recipe.py \
  --model /path/to/base --trainer qlora \
  --eval-endpoint http://127.0.0.1:8000/v1 --eval-model my-lean-sft \
  --baseline-receipt data/receipts/lean_holdout_benchmark_receipt.json \
  --out runs/lean-proof-sft

# Self-contained local CPU/GPU PyTorch byte-LM SFT + holdout validation:
python3 scripts/lean_proof_sft_recipe.py \
  --trainer torch-sft --out /tmp/lean-proof-sft-local
```

Every run executes four gated stages in order:

1. **Preflight & data gate** — verifies the recipe config, committed holdout
   index, pinned Lean 4.5.0 toolchain, and any `--baseline-receipt` before
   training starts; exports fresh `lean-spec-sft/1` rows from `--manifest` (or
   loads `--dataset`), verifies every row's canonical `proof_receipt_sha256`,
   `source_sha256`, axiom allowlist, and static Lean rules, and runs
   `check_sft_holdout_leak` so zero holdout contamination reaches the trainer.
2. **SFT training** — trains on the verified rows using `qlora`
   (`scripts/train_qlora.py` with `--answer-only` and overfit guard),
   `torch-sft` (built-in PyTorch causal LM SFT with assistant-only loss
   masking), or `command` (`--train-cmd` for external trainers such as MLX).
3. **Holdout validation** — scores the trained model against the fixed
   10-theorem Lean 4 holdout at trust level 0 via
   `scripts/run_lean_holdout_benchmark.py` (`--eval-endpoint`,
   `--eval-candidates-dir`, or fresh greedy rollouts reloaded from the saved
   `torch-sft` checkpoint).
4. **Verification gate** — promotes (`PROMOTE`, exit 0) only when the holdout
   run is `COMPLETE` (zero errored/skipped theorems), clears `min_pass_rate`,
   and meets `min_gain_pp` against `--baseline-receipt` when supplied. Failures
   at holdout validation exit 1 (`REJECT`); data/leak/baseline/training
   refusals exit 44 (`REFUSED`); missing Lean toolchain exits 3
   (`INCONCLUSIVE`). Every completed or refused run writes a sealed
   `lean-proof-sft-recipe/1` receipt at `<out>/recipe_receipt.json`.

## Training use

Training rows may cite a proof id and receive a binary reward only after this runner
reproduces the expected solver status for the referenced spec bytes. The `training`
split is a curriculum of smaller obligations; the `verification` split is the release
gate. Do not train against the receipt text itself: the receipt is evidence to recompute,
not the source of truth. A reward for a generated concrete kernel must additionally pass
an execution/parity harness against these reference semantics; solver success on the spec
alone is not evidence that the generated kernel binary is correct.

## Add a proof

1. Add a new `.smt2` obligation under `specs/kernel/`.
2. Add it to `specs/kernel/manifest.json` with a unique id, split and expected status.
3. Run `verify`, inspect the failing/passing row, then commit the updated receipt.
4. Run `check` in the same job and keep its exit status in CI or the local run log.

For the Lean 4 half of the track, follow "Add a Lean proof" above: the receipt is
regenerated from a real kernel run and committed with the proof.
