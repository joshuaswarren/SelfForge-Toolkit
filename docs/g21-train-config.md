# G21: the 594B Inkling 2 Small attention-only LoRA training config

`configs/inkling2-small-594b-attn-lora.yaml` is the training config for the
attention-only LoRA fine-tune of Inkling 2 Small (594B) over the verified
zero-contamination kernel / inference / RSI / Remnic trace split.
`scripts/validate_g21_train_config.py` validates it in CI, on every push and
every PR, in about a second and offline:

```bash
python scripts/validate_g21_train_config.py --receipt /tmp/g21-train-config.json
```

Exit 0 with a passing `selfforge-g21-train-config-validation/1` receipt,
exit 1 with the receipt naming the gate that refused.

| piece | what it is |
| --- | --- |
| config | `configs/inkling2-small-594b-attn-lora.yaml` |
| schema | `specs/inkling2_small_594b_attn_lora_train_config.schema.json` (Draft 2020-12) |
| validator | `scripts/validate_g21_train_config.py` |
| tests | `tests/test_g21_train_config.py` |
| CI | `ci.yml`, python job, step "G21 594B attention-only LoRA training config validates against its schema" (always runs) |
| preset | `configs/fireworks-594b-lora.toml` through `selfforge/fireworks_594b.py` |

## The config

- **Model and tier.** `accounts/fireworks/models/inkling-2-small`,
  `training_tier: free`, `sampling: false`: training-only, no paid token.
- **LoRA.** `scope: attention-only`, rank 16, alpha 32, dropout 0.0,
  `target_modules: [q_proj, k_proj, v_proj, o_proj]` — the same
  `attention` set as `train_gguf_unsloth.lora_target_modules("attention")`
  and the surgical scope `selfforge/lora_scope.py` audits at release. An MLP,
  DeltaNet, vision, MTP or indexer projection is a schema violation.
- **Dataset manifest.** All four trace sources are required; each file is
  pinned by its SHA-256 and each source names its record format and row count:

| kind | file | rows | format | cross-receipt |
| --- | --- | --- | --- | --- |
| kernel | `data/receipts/gen7_r6_triton_verified_traces_all.jsonl` | 56 | `selfforge-rsi3-verified-trace/6` | `data/receipts/gen7_r6_sha256sums.txt` |
| inference | `data/lxe_inference_techniques_pairs.jsonl` | 894 | `lxe-inference-technique-pair/1` | `scripts/build_lxe_pairs.py` (`COMMITTED_SHA256`) |
| rsi | `data/rsi_trace_harvest_sample/traces.jsonl` | 17 | `selfforge-rsi-trace-harvest/1` | `receipt.json` (pinned) and `SHA256SUMS` beside it |
| remnic | `data/swap-replay/memory/{manifest.json,bundle.json}` | 3 | `openclaw-engram-export` | the manifest pins each record; the trace verifier pairs the two |

  `split` carries the identity of the whole set: `total_rows: 970` and the
  SHA-256 over the sorted 13-gram window set every distinct row text carries
  (`b600d0e3…`). `contamination_audit` declares the policy
  (`zero-contamination`), the method and the three held-out oracle sets.

## What the validator recomputes

The schema checks shape; these gates check truth, each from the checkout:

1. **schema** — the YAML satisfies the schema; the sources are exactly the
   loader's four kinds.
2. **preset** — model, tier, sampling flag, budget and rank/alpha equal
   `configs/fireworks-594b-lora.toml` (type-strict), so the two files cannot
   drift; every target module classifies as a text-attention projection under
   `selfforge.lora_scope`.
3. **pins** — every pinned file hashes to its pin, and every cross-receipt
   still names the SHA-256 of a file it shipped. A re-pinned trace whose
   builder constant or harvest receipt still names the old bytes refuses here.
4. **verified_rows** — every row clears its kind's verifier
   (`scripts/clean_trace_loader.py`: a kernel trace is `verified: true`, an
   RSI row passes `scripts/trace_verifier.py`, a Remnic record matches its
   manifest, an inference pair has a prompt and a response), and the
   verifier's count is the pinned row count.
5. **split** — the fingerprint recomputes to the pinned value.
6. **contamination_audit** — zero overlap with `optbench-v5h`,
   `optbench-apple-heldout` and `heldout-math` on every content signal the
   hygiene gate knows (shared 13-gram windows, task ids including
   reserved prefixes, short docs, code identity), and two planted controls (a
   restated oracle statement, a reused `hm-001` id) trip the same gate, so
   the zero is proven rather than asserted.

An oracle hit that is only the bare split-marker word (the LXE technique
`disjoint-calibration-heldout-corpora` legitimately says "heldout") is not
leaked content. Those rows are counted in the receipt as
`split_marker_only_rows` and never refused on that signal alone, so a reader
sees them; the committed split reports 3, all in the inference pairs.

## Moving a pin

Edit the trace, then update the file's `sha256`, the source's `rows`, the
cross-receipt that shipped it, and `split.total_rows` /
`split.fingerprint_sha256` (the refusal message carries the recomputed
value). Run the validator: if the audit refuses, the new row overlaps a
held-out oracle set and does not belong in the training split.
