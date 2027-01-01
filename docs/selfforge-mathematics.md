# SelfForge-Mathematics: goal definition and roadmap (G45, 2026-12-29)

Owner lane: G45. Scope decision, capability map and the milestone ladder
for a mathematics-focused member of the SelfForge family, built and
evaluated with this toolkit.

## 1. Scope: mathematics-specific, not general science

**Decision: `SelfForge-Mathematics`.** `SelfForge-Science` is deferred, not
rejected.

The reason is verification, not ambition. A training loop is only as good as
its reward, and the only reward in this repo's reach that cannot be argued
with is a Lean 4 kernel accepting a proof. That single property decides the
scope:

- mathematics has a large, public, machine-checkable target set
  (`FineEnvs/openai-math` is already a pinned source in `scripts/fineenvs.py`,
  graded by Comparator);
- general science does not. Physics, biology and materials claims are graded
  by simulation, experiment or an LLM judge -- none of which is a reward
  signal you can hill-climb on at 24 GB of VRAM without fooling yourself;
- "frontier autoresearch" is a claim about a *loop* (propose, verify, keep,
  retry). The loop is only meaningful where verification is cheap and
  unfakeable, so the first version of the loop should be built where that
  holds and then be carried outward.

Cryptographic research is in scope as mathematics the kernel can check (see §3).

## 2. What "done" means, and what may be claimed when

G45 is done when a **working prototype and an evaluation report exist**.
Claims are staged, and each stage is gated on an artifact, not on a
narrative:

| Stage | Artifact that licenses the claim | Claim allowed |
|---|---|---|
| M0 | gate + eval harness + tests in this repo | "we can grade Lean proofs honestly and reproducibly" |
| M1 | pinned Lean toolchain + digest-frozen train/heldout suite | "we have a frozen benchmark" |
| M2 | first `selfforge-math-eval/1` report on real local bases | "base X scores pass@k in [lower, upper] on this suite" |
| M3/M4 | trained candidate + held-out delta vs base | "training moved the held-out number by N" |
| M5 | red-teamed gate + independent re-check (Comparator) | "the loop can be trusted to reject unsound proofs" |

Not established by any stage above, and not to be claimed from them:
open-ended frontier autoresearch, prize-winning capability, or novelty of any
theorem produced. Every report carries its own `not_established` list for exactly this
reason.

## 3. Mathematical excellence

The scope is mathematical excellence: formal Lean 4 proof verification, and
mathematical and cryptographic research that the same kernel can check.

- **Lean 4 proofs.** A scored claim is a submission the pinned Lean 4 kernel
  accepts. Comparator is the independent re-check (M5).
- **Mathematical research.** Conjecture, proof, counterexample, and
  formalization, first on the frozen suite, then on new statements under the
  same kernel.
- **Cryptographic research.** Mathematical cryptanalysis of published
  primitives and protocols (distinguishers, reductions, hardness estimates),
  Lean-verified specifications, and protocol-level proof obligations.

The number that moves is held-out pass@k on kernel-checked proofs.

## 4. What the toolkit already provides

| Need | Existing piece | Status for a math track |
|---|---|---|
| Lean task loading | `scripts/fineenvs.py` (`FineEnvs/openai-math`, pinned rev, `verifier = {"kind": "harbor", "grader": "lean-comparator"}`) | usable as-is; **train-only** (no held-out split exists) |
| RL reward plug-in | `gen5_recipe.score_responses` / `gen5_verify.grade_task` take `verify(task, response) -> float` | usable; both refuse `lean-comparator` without an injected callable |
| Reward shaping | `scripts/delight.py` (Delightful PG), `verifiers_infra.prune_zero_signal_groups` | usable unchanged |
| Corpus front door | `scripts/prepare_corpus.py`, `scripts/gen5_dataset.py`, `scripts/train_qlora.py` | usable; row shapes already fit `messages` / contrastive pairs |
| Held-out discipline | `gen5_verify.audit_isolation`, `eval_signal_gate.py`, `eval_integrity_gate.py` | reusable; Lean-blind, so the math report has to carry its own bounds |
| Lean evidence gate (G14) | `scripts/lean_kernel_proof_gate.py` + CI job `lean4-kernel-proofs` (pinned Lean 4.5.0, Coreglass `tools/lean_proof_bench.py`) + `data/receipts/lean_kernel_proofs_receipt.json` | **precedent, not a grader**: it checks that a *fixed* internal proof suite still proves and that the committed receipt is current. No Mathlib, no model submissions, no statement-integrity or axiom-allowlist enforcement |

Gaps this goal has to close itself (confirmed by inventory, not assumed):
no Lean execution for *model submissions* -- the only Lean in CI is the G14
fixed-suite benchmark on Lean 4.5.0, while `openai-math` pins Lean `v4.34.1`
+ Mathlib `d13f23b`, which no job installs; no statement/axiom enforcement;
no `.lean` extraction or multi-file `Submission/` staging; no held-out Lean
split; no rollout sampler for Lean; no Lean-aware promotion gate; Lean
timeouts/memory budgets unspecified.

The G14 job is also the template for M1: it already pins a Lean archive by
sha256 and runs it in CI, so the missing piece is a Mathlib-bearing
workspace, not a new way to install Lean.

## 5. M0 -- landed here

- `scripts/lean_proof_gate.py` + `tests/test_lean_proof_gate.py`. Static
  pre-filter (layout, forbidden tokens with comments/strings stripped,
  import allowlist, statement integrity by fully-qualified name) plus a
  kernel stage (`lake build Submission`, then a `#print axioms` audit of
  every challenge theorem against `{propext, Quot.sound, Classical.choice}`).
  The statement rule is deliberately blunt, because the blunt version is
  the one that cannot be talked past: proofs must carry the challenge's
  statement text and must stay in `Submission.lean`; every other challenge
  declaration must be identical body included (a redefined `def` would make
  the theorems true for the wrong reason); no new declaration or
  elaboration context before the statements -- including the commands that
  can re-elaborate untouched text (`notation`/`infix`/`prefix`/`postfix`/
  `attribute`/`deriving`, with or without `local`/`scoped` or an `@[…]`
  attribute prefix, which a keyword-anchored scan otherwise never sees); no
  `instance` and no such command in a submodule.
  Fail-closed by construction: a missing toolchain, a dirty workspace, a
  timeout, an audit error or unparseable audit output is **inconclusive**
  (exit 3), never a pass and never a silent zero. `make_verify()` is the
  `verify=` plug-in the Gen-5 recipes expect; it raises `LeanUnavailable`
  rather than fabricating a reward.
  **The reward path needs a statement authority.** A green build plus a
  clean axiom audit cannot show that the challenge's statement still
  elaborates to what it did. The kernel stage makes that comparison itself,
  so `STATEMENT_AUTHORITY` is on and `grade()`/`make_verify()` can pay `1.0`.
  With it off, a kernel-accepted proof is ungradable unless a
  `statement_check` callable accepts it. A `statement_check` passed while it
  is on is an additional check, never a replacement.
- `scripts/math_eval.py` + `tests/test_math_eval.py`. Digest-pinned suite
  manifests, train/heldout leak and isolation audits, k-sample rollouts,
  and pass@k reported as a **[lower, upper] band** where every unverified
  sample widens the band instead of being counted as a pass or a fail.
  Receipt `selfforge-math-eval/1`, verdict `PASS`/`FAIL`/`INCONCLUSIVE`. A
  recorded-response replay is one rollout per task, so `--samples` above 1
  is refused rather than reporting a pass@k computed from copies of a single
  draw; suite paths that resolve outside the suite directory are refused.
- `tests/fixtures/lean/mini/` -- a Mathlib-free challenge/submission pair, so
  a CI job holding only the pinned Lean 4.5.0 toolchain can build and audit
  the kernel path without a Mathlib workspace.
- `data/receipts/g45_math_eval_smoke.json` -- a committed
  `selfforge-math-eval/1` receipt from running the harness on that fixture
  with no toolchain: one statically-refused rollout, one ungraded rollout,
  verdict `INCONCLUSIVE`. It is a harness smoke receipt, **not** a
  capability measurement, and it is regenerated byte-for-byte by
  `tests/test_g45_math_smoke_receipt.py`.

- `scripts/math_formal_gate.py` + `tests/test_math_formal_gate.py`, run by
  the `lean4-kernel-proofs` CI job. A suite task with
  `"verification": "formal_lan"` must get a valid Lean 4 kernel receipt in
  that run, from the proof in `responses.jsonl` next to its `suite.json`.
  Every suite in the repository is found automatically. No proof, a refused
  proof, no toolchain, or a stale receipt in `data/receipts/math_formal/`
  fails the job. `math_eval.py` applies the same rule to model runs: a
  marked task with no valid receipt can never be part of a `PASS`.
  `tests/fixtures/math_suite_formal/` holds one marked task with a dummy
  proof; it shows the wiring works and says nothing about model capability.

- The **56-task benchmark pipeline enforces the receipt too**, not only the
  suite gate. `scripts/run_math_benchmark.py` grades the frozen split (and an
  optional `--lean-suite`); a task tagged `formal_lan` whose rollout was
  graded without a passing kernel receipt -- a refused proof, a wrong proof, a
  `sorry`, or a rollout that was never supplied -- makes the run exit 44, even
  when all 56 answered tasks are correct. A marked task it could not grade at
  all exits 3: ungraded is not a pass, and it is not a fabricated zero. The
  receipt per run is recorded as `formal_receipts` (`n_required`, `refused`,
  `unresolved`) next to the `lean_gate` block, and `--require-formal` refuses a
  run that checks no marked task, so a pipeline that quietly drops Lean cannot
  go green. `scripts/math_formal_receipt_gate.py` is the CI control: on the
  real kernel it drives the pipeline with
  `tests/fixtures/math_suite_formal/responses_missing_receipt.jsonl` (both
  theorems left `sorry`, every scored answer still right) and requires exit 44,
  then with the real dummy proof and requires exit 0. Both controls run in the
  `lean4-kernel-proofs` job, and `tests/test_math_formal_receipt_gate.py` pins
  each exit code, the "ungraded is inconclusive" rule, and the pipeline that
  checks nothing.

To add a formal task: mark it, add its proof to `responses.jsonl`, run
`python3 scripts/math_formal_gate.py --out-dir data/receipts/math_formal`
with the pinned Lean 4.5.0 on `PATH`, and commit the receipt. That toolchain
has no Mathlib, so tasks importing it need the M1 workspace first.

Claim to re-verify: the static statement check is a pre-filter, not the
authority. It stops at the first top-level `:=`/`where` (with a
`let`/`have`/`show` carve-out) and cannot see elaboration. Running real Lean
showed this matters: a submission that redefined `=` or `+` passed the static
stage, the build and the axiom audit for the text `1 + 1 = 3`. Two layers now
refuse that. The static stage treats `notation`, `infix`, `prefix`,
`postfix`, `attribute` and `deriving` as elaboration context, in the root
file and in submodules. The kernel stage compares every challenge declaration
after elaboration (`pp.all`), which also catches forms the text scan misses,
such as `@[inherit_doc] infix` or `@[instance] def`. A challenge declaration
with no name, `example` included, cannot be printed and compared, so it is
inconclusive. Comparator on a separate machine remains the independent check
(M5). The older `g45_math_eval_smoke.json` receipt was made without a
toolchain and says so.

## 6. Milestones

### M1 -- toolchain and a frozen benchmark

- Pending: a pinned Lean `v4.34.1` + Mathlib `d13f23b` workspace image with
  a prebuilt cache, a per-task CPU/memory/timeout budget, and a
  `selfforge-math-suite/1` manifest splitting `openai-math` into train and
  held-out with challenge digests.
- Refused when: no toolchain, no digest-pinned held-out split, or a
  challenge digest shared across splits.

### M2 -- baseline report

- Pending: run `math_eval.py` on the held-out split for every candidate base
  below and publish the `selfforge-math-eval/1` receipt.
- Candidate bases: SelfForge-9B, SelfForge-12B, SelfForge-35B,
  Qwen4-35B-A3B, Muse Glimmer, Nemotron Cascade, and dedicated Lean prover
  bases (DeepSeek-Prover-V2, Goedel-Prover).
- Every candidate base is abliterated with the abliteration/Heretic pipeline
  before evaluation and before training. A base that has not been through
  that pipeline is not a candidate.
- This is the "evaluation report" G45 must deliver before any capability
  claim. An `INCONCLUSIVE` verdict is a report, not a failure to report.

### M3 -- verified-proof SFT

- Pending: curate kernel-accepted proofs only (the reward is the filter),
  feed `prepare_corpus.py` / `gen5_dataset.py`, train with the existing
  QLoRA / mlx-lm recipes, and re-run M2 on the same frozen split.

### M4 -- RL against the kernel

- Pending: GRPO/DPG with `lean_proof_gate.make_verify` as `verify=`,
  zero-variance group pruning, and a build-timeout policy that cannot be
  gamed by slow proofs.
- Risk to design for: reward hacking against a checker is the whole game --
  statement tampering, axiom smuggling (`native_decide`, `implemented_by`,
  `set_option debug.skipKernelTC`), and timeout abuse are all in the static
  deny list, but only an independent Comparator run proves the deny list is
  sufficient.

### M5 -- go/no-go

- Pending: red-team the gate with a deliberately unsound proof set and
  re-check accepted proofs with Comparator on a separate machine before
  trusting the loop on cryptographic research statements.

## 7. Wiring map

```
fineenvs.py  ->  gen5-task/1 tasks.jsonl  ->  gen5_dataset.py / prepare_corpus.py
                                             |
                        lean_proof_gate.make_verify(root, workspace=...)
                                             |
        gen5_recipe.score_responses / gen5_verify.run_heldout  (reward = kernel)
                                             |
                       math_eval.py  ->  selfforge-math-eval/1 report
```

`promote_flagship.py` performs no gate checks of its own; nothing in this
track should reach it before an M2-style report exists for the exact
checkpoint being published.

## 8. One command runs the whole pipeline

`scripts/math_research_pipeline.py` is the end-to-end entry point. It composes
the four stages that used to be four separate invocations, in order, and exits
with the worst stage's code so a red stage cannot be averaged away:

```bash
python3 scripts/math_research_pipeline.py \
    --responses tests/fixtures/heldout_math/responses.jsonl \
    --out-dir /tmp/math-pipeline
```

| stage | what runs | refuses when |
|---|---|---|
| `frozen` | `heldout_math.load_heldout_math` | either pin moved (drift stops the run before a single rollout is spent) |
| `lean` | `math_formal_gate.run_gate` | a `formal_lan` proof is refused, absent, or the receipt is unreadable; no marked task at all |
| `refusal` | `refusal_audit.audit` | a full-refusal rate over the limit, or a partial refusal on a solvable task |
| `report` | `run_math_benchmark` | the run refuses, or it exits 0 without writing a report |

It writes `benchmark_report.json` (the deliverable) and
`math_pipeline_report.json` (every stage receipt plus the roll-up). Exit codes
stay the repo convention: 0 all pass, 44 any refusal, 3 any inconclusive. A
missing `lake` on `PATH` is one way to reach 3 -- the kernel stage cannot decide
-- but any ungraded rollout in the scored run reaches it too; 3 means "not
decided", not "no toolchain" specifically. A run with no stage codes at all
refuses rather than passing, because nothing ran and so nothing was established.

The per-suite kernel block records `n_kernel_checked` against
`n_formal_tasks` for exactly that reason: a suite of two proofs where Lean
accepted one reports `1/2`, never a bare `1` that reads like a clean sweep.
`benchmark_report_verdict` travels beside the scored body, because
`run_math_benchmark` writes that body before it decides 44/3 over a refused
`formal_lan` proof -- a populated body is not by itself a green result.

Two properties are deliberate and tested. The scored split and the kernel
suites are kept apart -- the 56 tasks are exact-answer, the formal suites are
disjoint Lean challenges, and `run_math_benchmark` already refuses an id
overlap -- so the kernel is not spent twice on the same proofs to make one JSON
look tidier. And a replay says `"source": "replay"`: with `--responses` the
report measures the recorded checkpoint, not the tree you are standing in, and
`math_eval.NOT_ESTABLISHED` rides along in both blocks.

The stage code is reachable without a clone. `math_formal_gate.find_suites`
lists manifests through git in a checkout and walks the filesystem in an
exported tree, with the same filter for `selfforge-math-suite/1`, so a tarball
or `git archive` export reproduces the run. The two listings are not identical:
git honours every `.gitignore` pattern, the walk only the bare `name/` form plus
a fixed tooling set, so a suite hidden behind a glob would be found in a clone
and missed in an export. No suite here is in that position and a test pins that
both listings return the same files, so a future tree that changes this fails
that test instead of silently grading less.

`tests/test_math_research_pipeline.py` pins the stage order, the roll-up rule
(including the empty run that must refuse), the drift-stops-everything rule, the
crash-is-a-refusal rule, the partial-kernel ratio, and -- with a real toolchain
-- one command going
green end to end.
