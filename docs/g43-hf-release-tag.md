# G43: the HF release tag behind the promotion gate

`scripts/release_tag.py` is where the code-enforced promotion gate meets the Hugging Face release.
A candidate releases as a model card committed to the repository's `main` and a git tag on that
commit, and nothing else. The gate decides first; Hugging Face is touched only after it promotes.

## The gate

`selfforge.rsi` holds the gate (`read_receipt`, `reasons`, `decide`). The receipt is the evidence:

```json
{"model": "35B", "candidate_score": 81.5, "coding_canary": 48, "prefix_leaks": 0}
```

| Check | Passes when | Reason code when it fails |
|---|---|---|
| Combined-157 score | `candidate_score` > `--incumbent-score` (a tie holds) | `combined_157_not_above_incumbent` |
| Coding canary | `coding_canary` >= 48 of 50 | `coding_canary_below_floor` |
| Prefix leaks | `prefix_leaks` == 0 | `prefix_leaks_present` |
| Fireworks promo | before 2027-01-07 UTC, or `--paid-fallback-usd 0` | `fireworks_promo_ended_without_zero_paid_fallback` |

The first three are the evidence checks and run in that order; the promo check applies only to a
candidate they passed. `selfforge.rsi gate` prints the same decision as JSON, so the CLI and the
release cannot drift apart. `candidate_score` is the Combined-157 solve count the full-157 evaluator
reports (`lora_sweep_leaderboard.py` names it `combined_157`); the incumbent score is the pinned
generation's.

Evidence that cannot be trusted is refused (exit 2) rather than decided: another model's receipt,
NaN or infinity, a boolean or float where a count is expected, `coding_canary` outside 0..50,
`canary_n` other than 50, a missing or duplicate field, a tag that is not a safe git ref.

## What a release does

| Step | Offline? | What happens |
|---|---|---|
| gate | yes | `decide` over the receipt; a held candidate exits 1 with one `REFUSED: <reason>` per failed check |
| card | yes | `render_card` through `selfforge.model_card`'s fixed fact-only template, then `card_problems`: the headings must be the four fixed sections and the text must carry no disclaimer, hedging or internal reference. A dirty card exits 2 |
| tag exists? | Hub | `list_repo_refs`; an existing tag is refused before anything is written |
| card commit | Hub | `create_commit` of `README.md`, skipped when those exact bytes are already on `main` |
| tag | Hub | `create_tag` on that commit (or on `main`'s head when nothing was committed) |

The receipt JSON on stdout records every check with its inputs, the card's SHA-256, and - after a
publish - the commit and the tag URL. A Hub failure after the card commit is safe to retry: the
retry finds the card on `main` and only tags.

## Commands

```bash
python3 scripts/release_tag.py negative-control
python3 scripts/release_tag.py plan --model 35B --receipt eval.json \
    --incumbent-score 81 --tag gen8.3 --out-dir data/run/release-plan
python3 scripts/release_tag.py publish --model 35B --receipt eval.json \
    --incumbent-score 81 --tag gen8.3 --paid-fallback-usd 0
```

- `plan` is the test release run: the same gate and card, no Hub access. It writes
  `release-plan.json`, and `README.md` only when the candidate promoted, so the directory holds
  exactly what would be published. The directory must be new.
- `publish --dry-run` is the publish command with no Hub access; the workflow's rehearsal uses it so
  a rehearsal proves the exact publish command line.
- `negative-control` feeds `main` one broken receipt per rule through `plan` and through `publish`
  against a recording Hub, which must see nothing for a refused release. Exit 0 only when every
  broken receipt is refused with its reason and the honest one releases. Run it after every edit to
  the gate; the workflow runs it before it trusts a candidate.
- `cards` renders the standing model cards and verifies them. For every model in
  `selfforge.rsi.MODELS` (30B-Dense, 35B, 12B-Dense) it validates
  `data/model-cards/<model>.facts.json` (`selfforge-model-card-facts/1`: the model, the three
  measurements and the `facts_source` provenance, nothing else), renders the card from
  `selfforge.model_card`'s fixed template, and requires the committed
  `data/model-cards/<model>/README.md` to be exactly those bytes with a clean lint. Exit 0
  verified, 1 a card needs manual work, 2 an invalid or missing fact sheet; `--out-dir` writes the
  renders to a new directory. CI runs it on every push, and both jobs of the release workflow run
  it before they trust a candidate.

## The fixed fact-only template

`selfforge/model_card.py` is one artifact: `TEMPLATE` (four fixed headings, every value a fact),
`FACT_FIELDS` (exactly the seven facts a card may carry), `facts_of` (a validated receipt or fact
sheet becomes the fact set; parameters and architecture are derived, never stored),
`render` (refuses a fact set that misses a field or carries an unknown one - no prose can enter a
card without editing the template itself), `lint` (the four fixed sections, no disclaimers,
hedging or internal references), and `verify` (lint-clean and byte-identical to the rendering -
the zero-manual-edits contract). `selfforge.rsi.render_card` and `card_problems` are thin paths to
it, so a release publishes exactly what `cards` and CI verify.

## The workflow

`.github/workflows/g43-hf-release-tag.yml` runs on `workflow_dispatch` and `workflow_call` only -
never on a pull request, because the release job holds `HF_TOKEN`. Every input reaches bash through
a `RELEASE_*` environment variable; no `${{ }}` lands inside a script.

- `gate`: `negative-control`, then `plan`. Its `promoted` output is `true` only on exit 0. A held
  candidate (exit 1) is a decision, not a failure: the job succeeds with `promoted=false`. Exit 2
  fails the job. The plan and, when promoted, the card are uploaded as `g43-release-plan`.
- `release`: `needs: gate` and `if: needs.gate.result == 'success' && needs.gate.outputs.promoted
  == 'true' && github.repository == 'joshuaswarren/SelfForge-Toolkit'`. It re-runs the gate through
  `publish` on the same receipt bytes, so the tag binds to the receipt the gate job promoted.
  `dry_run` (the default for a manual dispatch) runs the publish command with `--dry-run` instead,
  without installing `huggingface_hub` or mapping the token.

## In the pipeline

`gen6_pipeline.py` cannot release without the gate. Whenever the chain would promote into the
flagship repo (`--upload` with GGUF or MLX and `--promote-flagship`), the `release-evidence`
preflight requires `--release-receipt`, `--incumbent-score`, `--release-model` and `--release-tag`
together and refuses the run before step one otherwise. The plan then carries, in order:

```
upload -> promotion_gate (release_tag.py plan) -> promote_flagship -> release_tag (release_tag.py publish)
```

A held candidate stops at `promotion_gate` with a failed handoff receipt and nothing reaches the
flagship repo. `--paid-fallback-usd` is forwarded to all three. `colab_g4_notebook.py` forwards the
four evidence flags.

## Limits

- The gate validates evidence, not signatures: a receipt is as trustworthy as the producer that
  wrote it. Publish only receipts from the trusted full-157 evaluator.
- `candidate_score` is compared as given; the release does not recompute Combined-157 from the
  suite rows (`gen83_compare_and_promote.py` and `lora_sweep_leaderboard.py` do that before a
  receipt is written).
- The card's "Candidate score" row is the receipt's `candidate_score`; the card carries no
  provenance beyond the model and the three measurements.
