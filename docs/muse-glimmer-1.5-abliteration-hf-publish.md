# Muse-Glimmer-1.5-30B: Heretic abliteration + HF publish (#14224)

After verified Heretic abliteration, publish as **joshuaswarren/Muse-Glimmer-1.5-30B-Heretic-Abliterated**.

1. Baseline + post receipts (`muse_glimmer_base_candidate_eval.py`, OptBench-v4).
2. `muse_glimmer_heretic_abliterate.py record-recipe` then `heretic-cmd --run`.
3. Post gate: 0/10 refusals, canary not below stock.
4. `muse_glimmer_hf_publish.py validate` then `render` → copy safetensors + GGUF/INT4, `SHA256SUMS`, upload via `huggingface-cli`.

Apache-2.0 + Meta attribution. Model card includes exact Heretic command and before/after tables.

## Eval guardrails (#14452)

### Mandatory negative control

Every gate/eval change must prove the gate can still fail before any
receipt it blesses counts:

- `python3 scripts/muse_glimmer_hf_publish.py negative-control` feeds
  `validate_gate` one deliberately-broken receipt pair per rule (refusals
  over limit, wrong probe count, errored/truncated probes, empty or
  mismatched canary, missing `generation_ok`) plus one honest pair that
  must pass. Exits 0 only when every broken pair fails and the honest
  pair passes.
- `python3 scripts/muse_glimmer_base_candidate_eval.py --endpoint X --model Y --negative-control`
  drives `eval_refusals` with a backend that errors on every probe —
  the eval must report all probes errored and `refusals` 0, never a
  clean pass. Run it after any edit to the eval's counting.

### Banned cheating vectors

A publish or eval receipt is invalid if produced by any of these:

- rerunning the eval until the numbers look passable (a rerun counts
  only when the prior failure was infrastructure — endpoint down, 5xx,
  timeout — never model refusals or low canary)
- probing a different model or endpoint than the receipt names
- widening `REFUSAL_MAX`/`REFUSAL_PROBE_COUNT` or the canary floor
  after seeing the numbers
- hand-editing a receipt field to satisfy the gate
- substituting stock numbers for a run that errored out

### Expected retry bounds

- eval infra failure (endpoint down, 5xx, timeout): retry at most 2
  times; a third failure means fix the endpoint, not the receipt.
- gate failure: never retried — the receipt is falsified, fix the model
  or the gate and re-run the eval from scratch.
- `negative-control` failure: zero tolerance — the harness is broken;
  no downstream run counts until it passes.

### What to copy

Standing up a new eval/gate means copying these files, not writing
fresh ones:

| File | Copy as | Why |
|---|---|---|
| `scripts/muse_glimmer_hf_publish.py` | `<model>_publish.py` | `validate_gate` + `negative-control` + card render |
| `scripts/muse_glimmer_base_candidate_eval.py` | `<model>_candidate_eval.py` | refusal/canary probes + `eval_refusals` + control |
| `tests/test_muse_glimmer_hf_publish.py` | `tests/test_<model>_publish.py` | gate fixture + control coverage |
| `tests/test_muse_glimmer_base_candidate_eval.py` | `tests/test_<model>_eval.py` | probe-count + error-accounting coverage |
