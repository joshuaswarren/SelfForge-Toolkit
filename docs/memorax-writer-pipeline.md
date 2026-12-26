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

The builder copies more rules of the contract as it stands at remnic
#4097 `55bc84384`. A quote must carry evidence: 3 or more characters that are
no whitespace, one of them a letter or a digit of any script; a space or one
letter is a span of almost every turn. A quote has at most 1024 characters,
because remnic's envelope drops a longer one. A `<CURRENT_TURN>` or
`<PRIOR_TURNS>` tag inside a turn is shown as `[CURRENT_TURN]` or
`[PRIOR_TURNS]`, as remnic renders the prompt at inference, and a quote has to
be a span of the turn in that form: a teacher quote with the tag itself is
rejected. The completion carries `content` and `entityRef` trimmed, as the
remnic parser returns them. A segment whose `id` an earlier segment has is
rejected.

```sh
python3 scripts/memorax_writer_sft.py \
  --in data/memorax_segments.jsonl --out data/memorax_sft_pairs.jsonl
```

## Stage 2 — Quality GRPO (`cross_judge_quality_grpo.py`)

Rollouts harvested per prompt group are scored by a **cross-family judge**
(same-family judging is rejected at admission). Reward = judge score for
contract-valid writes, 0 for contract-invalid, and bounded abstention
rewards against gold labels. Advantages are plain group-relative GRPO.

`gold_abstain` labels the case. A harvest may write it on some rollouts of
a group only; the one label the group carries then holds for all of them. A
group with both `true` and `false` is refused.

## Stage 2.5 — directional DPO (`directional_dpo.py`)

Between GRPO rounds, preference pairs are mined along ONE direction each:
`abstention` (emit-vs-abstain decisions vs gold), `grounding` (verbatim
quote vs fabricated), `brevity` (quality-tied short vs long). Directions
never mix inside a pair.

What is `chosen` is what the GRPO stages pay. A write is chosen only when
it is contract-valid and grounded, and never on a gold-abstain case. An
abstention is chosen only when it is contract-valid. A `grounding` reject
has an ungrounded quote. The rollouts carry `judge_family` and
`writer_family`, which must differ, as in the GRPO stages. The run exits 1
when it emits no pair.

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

A mean at the floor passes: the comparison is made in decimal, so three
scores of 0.7 meet a floor of 0.7. A floor is above 0 and at most 1, and a
suite gets one `--floor`. Without `--checkpoint` the newest stage is gated
(`sft`, `qgrpo`, `egrpo`); a file with several checkpoint names of which
none is a stage name needs `--checkpoint`.

```sh
python3 scripts/retention_floor.py --in evals.jsonl \
  --checkpoint egrpo --floor gpqa-d=0.30 --floor lcb=0.10
```

## How a stage ends

A stage that ran says so with its exit code: `0` when it produced rows,
`1` when it ran and produced none — an empty harvest is not a shaped batch,
an SFT corpus with no accepted pair is not a result, a floor that is not met
fails. `2` is a bad input: the file is not there, a line is not JSON, a line
is not an object with the key the stage reads, a row is one the stage refuses,
or the output cannot be written. The reason goes to stderr and names the file
and, for a line, its number. A traceback is never an answer.

`main()` still raises, so a test can assert on the ValueError of a row; the
command line is where that becomes exit 2.

## Evaluation contract

Writer candidates are compared through remnic's `grounded-write-eval.ts`
harness — same parser, same downstream adapter, cross-family judge,
Pareto frontier over conformance / groundedness / abstention calibration /
judged quality / latency.
