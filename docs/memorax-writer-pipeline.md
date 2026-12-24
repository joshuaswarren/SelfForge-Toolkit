# MemoraX memory-writer pipeline (WB #355)

Train a local 0.8B/4B memory-writer that speaks the remnic **5-field
grounded write contract** (remnic #4096, WB #357): every emitted memory is
exactly `{category, content, entityRef, confidence, quote}`, the `quote` is
a verbatim span of the current turn, and `{"memories": []}` is the
canonical abstention.

Config: `configs/memorax-writer.yaml`.

## Stage 1 — SFT (`memorax_writer_sft.py`)

Teacher-labeled transcript segments become `{prompt, completion}` pairs.
Every teacher memory is contract-checked **before** it enters the corpus —
ungrounded quotes, missing/extra fields, non-canonical categories and
out-of-range confidences reject the pair. `memories: []` segments teach
abstention.

```sh
python3 scripts/memorax_writer_sft.py \
  --in data/memorax_segments.jsonl --out data/memorax_sft_pairs.jsonl
```

## Stage 2 — Quality GRPO (`cross_judge_quality_grpo.py`)

Rollouts harvested per prompt group are scored by a **cross-family judge**
(same-family judging is rejected at admission). Reward = judge score for
contract-valid writes, 0 for contract-invalid, and bounded abstention
rewards against gold labels. Advantages are plain group-relative GRPO.

## Stage 2.5 — directional DPO (`directional_dpo.py`)

Between GRPO rounds, preference pairs are mined along ONE direction each:
`abstention` (emit-vs-abstain decisions vs gold), `grounding` (verbatim
quote vs fabricated), `brevity` (quality-tied short vs long). Directions
never mix inside a pair.

## Stage 3 — Efficiency GRPO (`efficiency_grpo.py`)

Length pressure lands only where it is safe: valid writes earn
`judge_score / (1 + 2·rel_len)` against the group's shortest valid sibling;
correct abstentions earn a fixed reward; invalid output earns nothing.

## Spec head (`spec_head_export.py`)

A ~130 MB **self-generated** low-rank speculative head scaffold for the 4B
writer: `W_down: 416×2560`, `W_up: 151936×416`, bf16, deterministic seeded
init — 128,540,672 bytes with a sha256-pinned manifest. The pipeline refits
it on the writer's own harvested hidden states.

```sh
python3 scripts/spec_head_export.py \
  --out artifacts/spec_head.bin --manifest artifacts/spec_head.json
```

## Retention floor (`retention_floor.py`)

After each stage, GPQA-Diamond and LiveCodeBench scores are gated against
pinned floors (gpqa-d 0.30, lcb 0.10). A missing suite is a FAIL, not a
pass — regression below floor stops checkpoint promotion.

```sh
python3 scripts/retention_floor.py --in evals.jsonl \
  --checkpoint egrpo --floor gpqa-d=0.30 --floor lcb=0.10
```

## Evaluation contract

Writer candidates are compared through remnic's `grounded-write-eval.ts`
harness — same parser, same downstream adapter, cross-family judge,
Pareto frontier over conformance / groundedness / abstention calibration /
judged quality / latency.
