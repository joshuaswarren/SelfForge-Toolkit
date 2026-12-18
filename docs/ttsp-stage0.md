# Stage 0: test-time self-pretraining (TTSP) and the held-out-perplexity gate

Source: Xiang, Khalifa, Wu, Gandhi, Haber, Kumar, [Self-Pretraining at Test Time Enables Self-Improvement](https://violetxi.github.io/self-pretraining/).
An already post-trained model explores an environment, writes documents about it, and trains on those documents by
plain next-token prediction (no chat template, no task prompt), plus a small replay loss on its own agentic
trajectories: `L = L_NTP(docs) + beta * L_replay`. For Gen-6 the "environment" is the agent-written technical documents
and receipts of this repo family. `scripts/ttsp.py` is the data, objective and gate side of that stage. It does not
train and it does not write documents.

## What the paper says, and what the code takes from it

| Paper finding | Where it lands |
|---|---|
| Only agent-written documents help; raw environment text and raw tool observations at the same budget do not beat the base model | `build_corpus` refuses `kind=raw_document|raw_observation` with an error instead of filtering them |
| Documents are trained as plain text; trajectories are not imitated | `next_token_nll` has no chat template and no prompt mask; only padding is masked |
| Replay (own agentic trajectories, 10-30% of batch tokens, `beta` 0.01-0.2) protects tool calling | `TtspConfig.validate` pins `beta` and `replay_token_frac` to those ranges; `ttsp_loss` requires a replay batch when `beta > 0`; `mix_batches` builds the mix |
| A few million document tokens can hurt; gains are log-linear past about 10M | the gate's `enough_document_tokens` floor defaults to 10,000,000 |
| Lower held-out document perplexity tracks better quiz and RL results across checkpoints (CS 312: base 5.42, 10M tokens 2.65, 237M tokens 1.60) | `heldout_perplexity` + `ttsp_gate` before RL starts |

Numbers other than those in the table (5% perplexity-reduction margin, 16 docs / 50k tokens held-out floor, 10%
replay-perplexity regression allowance) are conservative defaults chosen here, not paper values. All are CLI/arg overrides.

## Pieces

- **Corpus** (`build_corpus`): exact-duplicate removal (lowest `doc_id` survives); drops any document whose text names a
  held-out RL/eval task id (counted, listed in the manifest); splits train / held-out by **lineage group**. Documents
  that share a parent or are linked by a parent chain (a note, its rewrite, the rewrite of the rewrite, anything written
  from the same source receipt) are one group and land on one side, so a held-out document is never a rewrite of a
  training document. The split is a hash of `(seed, group)`, so it does not depend on input order and existing
  documents keep their side when new ones are added. The manifest records token counts and the counting method
  (`chars/4` unless a tokenizer count is passed), `split_disjoint`, the audited task-id count, and the held-out set hash.
- **Objective** (`next_token_nll`, `ttsp_loss`): token-mean NLL on documents plus `beta` times token-mean NLL on replay,
  float32 log-softmax, padding masked, errors on empty batches or non-finite loss.
- **Perplexity** (`heldout_perplexity`): `exp(sum NLL / sum predicted tokens)` over all held-out documents (token-weighted,
  not a mean of per-document perplexities). Engine-agnostic: pass any `nll_fn(text) -> per-token NLL`.
  `hf_nll_fn(model, tokenizer, max_len)` is the Hugging Face scorer (BOS prepended, non-overlapping windows from a fresh
  context). A non-finite NLL or an unscorable document marks the receipt `ok=false`.
- **Gate** (`ttsp_gate` -> `ttsp-gate/1`): PASS only if every check holds: valid `ttsp-ppl/1` receipts for base and tuned;
  identical held-out document set and scored-token count; same tokenizer method; the set equals the manifest's;
  perplexity reduction at least the margin; held-out set large enough; split disjoint; task isolation audited
  against at least one id (an audit against zero ids is not evidence); training tokens at the floor; `beta` and replay
  fraction in range; and, unless waived with `--no-replay-guard`, held-out replay-trajectory perplexity did not regress
  past the allowance (the proxy for "tool calling survived"). Missing evidence fails.
- **Recipe wiring**: `RecipeConfig(require_ttsp_gate=True, ttsp_gate=<receipt>)`. `gen5_recipe.rl_step` then returns
  `ok=false` with the failed checks unless the receipt is a self-consistent PASS (`check_gate_receipt` rejects a receipt
  that says PASS while a check failed). Default is off and changes nothing; a supplied receipt is recorded either way.
- **Runner wiring**: `gen5_train.sh --ttsp-gate gate.json [--dryrun | --backend ...]` first runs
  `ttsp.py check-gate gate.json` and refuses with exit 44 (the runner's refusal code) unless the receipt is a readable,
  self-consistent PASS; this happens before the corpus, VRAM and CPU-fallback preflights and before anything launches.
  An empty value is refused, not read as "no gate". With `--dryrun` the smoke also drives a real `rl_step` with
  `require_ttsp_gate` on. Without the flag the runner behaves as before. The SFT/QLoRA/MLX backends are post-training
  launches, so the flag is what a caller sets when that launch is the RL stage downstream of Stage 0; the runner does not
  infer the stage.
- `rank_checkpoints`: passing gates ordered by tuned held-out perplexity; refuses to compare gates over different
  held-out sets.

## Run it

```
python3 scripts/ttsp.py build --docs notes/ --out ttsp/ --held-out-task-ids heldout_task_ids.txt
python3 scripts/ttsp.py ppl --model BASE_MODEL  --heldout ttsp/heldout.jsonl --out ppl-base.json
# ... TTSP training on ttsp/train.jsonl + replay (full-parameter or high-rank; see limits) ...
python3 scripts/ttsp.py ppl --model TUNED_MODEL --heldout ttsp/heldout.jsonl --out ppl-tuned.json
python3 scripts/ttsp.py gate --base ppl-base.json --tuned ppl-tuned.json --manifest ttsp/manifest.json \
    --base-replay rb.json --tuned-replay rt.json --out gate.json
scripts/gen5_train.sh --backend auto --model RL_START_MODEL --corpus data/rl --out runs/g6 --ttsp-gate gate.json
```

`--docs` is a directory (one agent-written document per `.md`/`.txt`) or a JSONL of
`{doc_id, text, kind, parents}`. Give `parents` whenever a document was written from another document or source file.

## Limits

- Nothing here was run on a real model or corpus. Tests use a toy corpus, fake scorers and a tiny random Llama for the
  HF scorer; the perplexity numbers in them are synthetic.
- The perplexity-to-RL link in the paper is a trend across checkpoints of one run (9B/27B models, three domains), and
  the page's own Part II preview contains a checkpoint (50M tokens, Equational Theories) with perplexity 1.276 vs 2.496
  for base and no RL gain (57.2% vs 57.4%). The gate is a necessary condition for starting RL from a TTSP checkpoint,
  not evidence that RL will go better.
- The page saw no further gain past ~100M document tokens on the 9B model (40.9% at 100M, 38.6% at 350M); the gate has
  only a lower token floor.
- The paper's floor of about 10M document tokens will fail any small receipt corpus; that is intended. Lowering it is an
  explicit flag, and the receipt records the threshold used.
- The paper reports that minimizing NTP loss on the documents was hard with LoRA-only or other parameter-efficient
  parameterisations. `train_qlora.py` is that kind of trainer; a Stage-0 trainer is not part of this change.
- Document generation (exploration, writing, recursive rewriting) is outside this module; so is the replay
  trajectory collector. The scorer for replay perplexity uses the same `ppl` path over rendered trajectories.
- `chars/4` token counts in a manifest are approximate. Use a real tokenizer count for anything that sets the 10M floor.
