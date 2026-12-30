# Replay curator and trace quality filter (WB #295)

`scripts/replay_curator.py` turns raw model traces into labeled replay rows for Gen-8.1. The
[recipe gate](gen81-recipe-gate.md) needs at least 30% general replay that the base model wrote itself. It reads the
labels of a row and cannot know whether they are true, so this tool sets each label from a field of the trace.

```bash
python3 scripts/replay_curator.py --base-model SelfForge-30B-Dense-gen7 \
    --traces all-attempts-*.jsonl general-log.jsonl --out curated/
python3 scripts/gen81_recipe_gate.py assemble --replay curated/general.jsonl --cuda ... --apple ... --out corpus/
python3 scripts/gen81_train.py task --retained curated/kernel.jsonl ...
```

Exit 0 when rows were written, 44 when none were. Both print one JSON object. `--out` must not exist yet.

## Input

JSONL files with one trace per line, of either shape:

| Shape | Fields |
|---|---|
| RSI-3 attempt | `prompt`, `source` (the answer), `proposer_model`, `verdict`, `meta.finish_reason` |
| prompt/response log | `prompt` and `response`, or `messages`; `model`; `finish_reason` |

`--base-model` must be the model that will be trained, exactly as the traces name it. A name that matches nothing is
refused, and the message lists the names in the files.

### Making the general log

`scripts/general_replay_log.py` makes the second kind of file. The model that will be trained must answer the prompts.

```bash
python3 scripts/general_replay_log.py prompts --oasst2 2023-11-05_oasst2_ready.messages.jsonl.gz --count 400 \
    --avoid eval-prompts.jsonl --out prompts.jsonl
python3 scripts/general_replay_log.py run --prompts prompts.jsonl --endpoint http://127.0.0.1:8080/v1 \
    --model NAME --out general-log.jsonl
```

`prompts` picks reviewed, human-written English first turns from
[OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) (Apache-2.0), spread evenly over coding,
reasoning and instruction. It leaves out kernel work, private data, copies, and text from OptBench, the general battery
and the `--avoid` files. A larger `--count` with the same seed keeps the prompts that were picked before.

`run` sends one request at a time. `model` and `finish_reason` are copied from the reply, never filled in, and failed
requests are logged too. It stops when another model answers, or after five failures in a row. Start it again to go on:
answers that were cut off are not asked again, because that would leave only short answers.

## Labels

Every kept row gets `replay: true` and `replay_source: base-self-generated`. `replay_kind` is one of:

* **general** goes to `general.jsonl`, for `assemble --replay`;
* **kernel** goes to `kernel.jsonl`, for `gen81_train.py task --retained`. A trace is kernel work when it has a
  `family`, `kernel_family`, `backend` or `target_arch`, or when its text has kernel code or asks for a kernel or
  shader. Labels that the trace already has are ignored.

The recipe gate refuses kernel rows in all three of its groups. They are correct answers, not verified wins over a
compiled baseline, so they carry no `grade` and no speedup.

## Quality filter

A trace is dropped, and counted under its reason, when:

* the request failed, or the line is not a JSON object;
* the model is not recorded, or it is another model;
* it is marked as anything other than a training split;
* the prompt was not recorded, or there is no answer at the end;
* the model did not stop by itself (`finish_reason` is not `stop`), or the answer was taken from its reasoning;
* a `<think>` block is still open;
* the answer repeats itself: 400 bytes or more that compress to under 12%;
* it is a kernel without a `pass` verdict, or any trace with another verdict;
* `eval_integrity_gate.py` finds a rigged kernel. Its `eager_wrapper` finding is allowed here, because it is about speed;
* it has a credential, an e-mail address or a home directory path in it;
* it is an exact duplicate, or has text or a task id from OptBench-v5, v5h or the Apple held-out set.

General rows also lose near duplicates, as they would in the recipe gate. Kernel rows do not: their prompts share a
long contract, and on the logs below the check would keep only 88 of the 632 correct kernels.

`report.json` has the counts, the SHA-256 of each input and output, and the models seen. `read` is always the kept
rows plus the dropped ones.

## Result on the RSI-3 attempt logs

Snapshot of 2026-12-23, `--base-model SelfForge-30B-Dense-gen7`, 23,371 traces:

| Kept | Rows | Distinct prompts |
|---|---|---|
| general | 0 | 0 |
| kernel | 632 | 37 |

All RSI-3 prompts ask for a kernel, so these logs hold no general replay. The recipe gate still needs a log of the base
model answering general prompts.

The loop limit comes from the same logs. Of 2,738 answers with 400 or more characters, every one that compresses to
under 12% is a loop. The most regular one that passed its verifier compresses to 31%.

## Limits

* The model name is what the trace says. The tool cannot check which weights really answered.
* An attempt after the first saw feedback that the logs do not keep. The row holds the first prompt and the final
  answer, with the attempt number in `turn`.
* Apple attempts do not record their prompt, so they are dropped. `apple_rsi3_bundle.py` handles Apple wins.
* General answers are not checked for being right. Only kernels have a verifier.
* The loop check misses mild loops, which compress to as much as 18% on these logs. Most of them were cut off, so the
  `finish_reason` rule drops them. The limit was not tested on general answers, because there are none yet.
* The privacy check knows a fixed list of patterns and also drops harmless examples such as `/home/user`.
