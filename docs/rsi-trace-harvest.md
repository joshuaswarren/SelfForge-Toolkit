# Local trace harvest for the three-model RSI loop (Goal G43)

`scripts/rsi_trace_harvest.py` collects inference traces from the three models of the RSI loop,
`selfforge.rsi.MODELS` (30B-Dense, 35B, 12B-Dense), where each one is served locally, and writes them as
RSI-3 attempt rows: the shape `scripts/trace_verifier.py`, `role_lora.py --rsi` and
`scripts/clean_trace_loader.py --rsi` read. The answer is also written as `response`, so the same file loads
as inference pairs (`clean_trace_loader.py --inference`) and `scripts/replay_curator.py` keeps a general
answer as general replay, because it reads `response` from a row that has no verdict.

```bash
python3 scripts/rsi_trace_harvest.py collect --config configs/rsi-trace-harvest.json --out traces.jsonl
python3 scripts/rsi_trace_harvest.py collect --out traces.jsonl --models 30B-Dense \
    --serve 30B-Dense=http://127.0.0.1:8231/v1
python3 scripts/rsi_trace_harvest.py verify traces.jsonl
```

Exit 0 done, 1 incomplete (a model without a row, or a finding), 44 refused. One JSON object on stdout.
Stdlib only.

## What a row is

| Field | Value |
|---|---|
| `schema` | `selfforge-rsi-trace-harvest/1` |
| `trace_id`, `task_id` | `<model>-<prompt id>-<digest>`, and the prompt id |
| `prompt`, `source`, `response` | the prompt and the answer; `source` is the RSI-3 name, `response` the inference-pair name |
| `proposer_model` | `SelfForge-<model>` unless the config names the proposer (`SelfForge-30B-Dense-gen7`) |
| `proposer_quant` | recorded when the config states it, never guessed |
| `turn` | 1 |
| `ts`, `elapsed_s` | UTC start of the request and its wall time, queueing included |
| `meta.model_slug`, `meta.served_model`, `meta.endpoint` | the loop model, the id the server reported, the endpoint without user info |
| `meta.finish_reason`, `meta.usage` | copied from the reply, never filled in |
| `meta.topic`, `meta.sampling` | the prompt's topic and the sampling with its seed (a hash of model and prompt id) |

There is no `verdict`: in this format a `pass` means a verifier passed the candidate, and the harvester runs
none. A cut-off answer is recorded with `finish_reason: length`; it is a valid trace and the replay curator
drops it ("stopped by length"). A row that would not clear the local trace verifier (no answer, a blank
answer) or that carries secret-shaped text (`commontraces_watch.scan_text`) is not written and is counted
under `dropped`.

## Which model answered

`GET /models` must name one model whose id names the slug (`selfforge-30b-dense-gen7` names `30B-Dense`;
`selfforge-135b-gen6` does not name `35B`), and every reply's `model` must be that id. A front door that
renames the model takes `served_as` in the config. A server that answers as anything else refuses the run
before a row is written; the rows that were already written stay.

## Resume and the file

`collect` appends. A (model, prompt) pair that already has a row is not asked again, so a stopped run goes
on where it stopped. A file that holds rows of one model from another server id is refused rather than
mixed, and so is a file that did not come from this tool, ends in a half line, or holds a damaged row.

`verify` runs the local trace verifier over the files and counts rows per model, by `meta.model_slug` or,
for the loop's own attempt rows, by the proposer name. It passes only when no row has a finding and every
model in `--models` (default: all three) has more than zero rows.

## Prompts

The built-in six are general (two each for coding, reasoning and instruction), so a kept answer is general
replay rather than a kernel answer without a verifier. `--prompts FILE` takes a JSONL of `id`/`prompt` rows
(`topic` optional), the shape `scripts/general_replay_log.py prompts` writes.

## Config

`configs/rsi-trace-harvest.json` is keyed by model slug: `endpoint`, and optionally `served_as`,
`proposer_model` and `proposer_quant`. `--serve SLUG=ENDPOINT` adds a model or replaces the endpoint of a
configured one. It records the layout used for the harvest receipt below: the 30B-Dense server that the
jw16 RSI-3 loops propose with (`llama-server`, Vulkan, Q4_K_M), and two CPU-only servers started for the
harvest:

```bash
llama-server -m SelfForge-35B-Gen6-Q2_K.gguf -ngl 0 --device none -c 2048 -t 4 -tb 4 \
    --host 127.0.0.1 --port 8235 --alias selfforge-35b-gen6
llama-server -m gemma-4-12B-it-Q8_0.gguf --lora SelfForge-12B-Dense-Gen8.2-F16-LoRA.gguf -ngl 0 --device none \
    -c 2048 -t 4 -tb 4 --host 127.0.0.1 --port 8232 --alias selfforge-12b-dense-gen8.2
```

SelfForge-12B-Dense is a LoRA adapter on `google/gemma-4-12B-it`; the base is the official
`ggml-org/gemma-4-12B-it-GGUF` (revision `501d13db`), the adapter `joshuaswarren/SelfForge-12B-Dense`
(revision `494e7bdf`). The adapter targets 24 attention projections (`attn_q`, `attn_k`, `attn_output` of
blocks 5, 11, 17, 23, 29, 35, 41, 47), all present in the base GGUF.

Serving facts measured on jw16-linux (M1 Max, 10 cores, 62 GB) on 2026-12-29:

- `--device none` matters: a Vulkan build keeps its compute buffers on the GPU with `-ngl 0` alone, and next
  to the GPU-served 30B-Dense that failed two 12B-Dense requests with `vk::Device::allocateMemory:
  ErrorOutOfDeviceMemory` (HTTP 500, counted by the harvester under `errors`, never written).
- The 35B Q2_K weights sit on a read-only NFS mount. Mmapped cold, prompt processing ran at 0.07 tokens/s
  (every expert weight a page fault over NFS); after streaming the 24.7 GB file into the page cache
  (about 35 minutes at the NAS's 12 MB/s) the same server decoded at 2.9 tokens/s on 4 threads.
- SelfForge-12B-Dense answers inside Gemma 4's thought channel (`<|channel>thought ...`), which llama.cpp
  splits into `message.reasoning_content`; the row keeps it as `reasoning_content`. With `--max-tokens 512`
  the turn can end inside the thought channel and the reply has no `content`; the harvester drops it as
  `empty answer` because the verifier requires a non-empty `source`. Give this model room
  (`--max-tokens 1536`) and expect about 2.4 tokens/s on 4 CPU threads.

## Harvest receipt

`data/rsi_trace_harvest_sample/` holds the harvest of 2026-12-29 from jw16-linux: `traces.jsonl` (17 rows),
`receipt.json` (the `verify` output) and `SHA256SUMS`. The 30B-Dense rows came from the server the jw16 RSI-3
loops propose with; the other two from temporary servers started for the harvest as above and stopped after it.

| Model | Served as | Rows | `finish_reason` | Elapsed s min / median / max | Completion tokens min / median / max |
|---|---|---|---|---|---|
| 30B-Dense | `selfforge-30b-dense-gen7` (Vulkan, Q4_K_M, shared with two live loops) | 6 | stop 6 | 55 / 107 / 251 | 22 / 89 / 202 |
| 35B | `selfforge-35b-gen6` (Q2_K, weights in RAM, compute on the GPU) | 5 | stop 2, length 3 | 18 / 235 / 796 | 30 / 512 / 512 |
| 12B-Dense | `selfforge-12b-dense-gen8.2` (Q8_0 + F16 LoRA, `--device none`, 1536 max tokens) | 6 | stop 4, length 2 | 241 / 411 / 679 | 590 / 991 / 1536 |

`verify` passes with no finding and every model above zero; `scripts/trace_verifier.py --rsi` passes the same
file; wiping one answer makes `verify` exit 1. The replay curator, run once per model as the base, keeps 6,
2 and 4 rows as general replay and drops the cut-off ones as "stopped by length". What the harvest shows
about the models: the 35B Gen-6 Q2_K rambles at temperature 1.0 and three of its six answers ran out of
tokens, the sixth never left its reasoning block and was dropped as `empty answer`; 12B-Dense spends 590 to
1536 tokens in its thought channel before it answers. Nothing here is graded for correctness.

The two 512-token 12B-Dense rows of a first pass (GPU compute buffers, before `--device none`) and the
collector summaries of every run are in the research notebook, not in the sample.

## Training trigger: the harvest as the input of the next RSI iteration

`corpus` turns a verified harvest into the input of the scheduled training triggers. For every loop model it
writes a Gen-6 corpus under `<out-dir>/<model>/` from that model's own rows, so the next iteration of each model
trains on what that model answered:

```bash
python3 scripts/rsi_trace_harvest.py corpus --out-dir corpus traces.jsonl
```

| File | Content |
|---|---|
| `train.jsonl` | the replay rows `replay_curator.py` keeps of the model's rows (`replay: true`, `replay_source: base-self-generated`, `replay_kind: general`, `model:` the proposer): the same gate as `curate`, so a cut-off answer (`finish_reason: length`), a loop or a chat without an answer is dropped and counted under `dropped` |
| `rl_prompts.jsonl` | the prompt of every kept trace in the shape `gen6_rl_dryrun.py` reads, with `verifier.kind: none`: the harvest is not graded, so Stage-2 RL has nothing to verify and the loader counts each row under `no_verifier` |
| `harvest.json` | the files with their sha256, the proposer, what was kept and dropped, and `next_rsi_iteration` |

`next_rsi_iteration` is the loop turn after the latest one the rows carry (the harvester writes `turn: 1`, so
the committed sample feeds iteration 2). The base the iteration trains is the one proposer name behind the
model's rows; two names mean two generations are mixed and the run is refused (44). Every file is verified
first: a finding, a model without a row, or a model without a kept row is `ok` false and nothing is written
(exit 1); `--out-dir` must not exist (44).

`scripts/g43_training_trigger_dryrun.py` runs this on `--harvest` (default `data/rsi_trace_harvest_sample/traces.jsonl`),
hands each model's corpus to `scripts/colab_g4_notebook.py` once, with `--model` set to that model's proposer, and
plans the Fireworks free-training request with the same files as its `dataset`. Its receipt,
`g43-training-trigger-dryrun.json`, names the input under `input_source`: the kind (`local-trace-harvest`), the
collector, each file with its sha256, what every model kept, and the iteration it feeds; each Colab G4 row
carries the `train.jsonl` and `rl_prompts.jsonl` digests the pipeline saw. A harvest that does not verify fails
the run (exit 1) and no trigger is invoked; nothing stands in for it. The real `colab-g4` scheduler runs the same
two steps: `corpus`, then `colab_g4_notebook.py --corpus corpus/<model> --model <proposer> ...`.

## Tests

`tests/test_rsi_trace_harvest.py` runs against fakes behind the `asker`/`lister` seams: rows pass
`trace_verifier.rsi_findings` and both `clean_trace_loader` kinds, the replay curator keeps them as general
replay, the slug check, the resume rules, every refusal, and the `verify` exit codes. `corpus` is covered on the
same fakes: the replay rows match what `replay_curator.py` keeps, cut-off answers are dropped and counted, the RL
shard carries no verifier, two proposers and an existing `--out-dir` refuse, and nothing is written unless every
model keeps a row. `tests/test_g43_training_trigger_dryrun.py` runs the trigger on the committed sample and
checks the receipt's `input_source` and the per-model Colab G4 rows, and that a damaged or one-model harvest
fails the run without invoking the trigger.

```sh
python3 -m pytest tests/test_rsi_trace_harvest.py tests/test_g43_training_trigger_dryrun.py -q
```

## Limits

- The model is what the server says it is; the harvester cannot check which weights answered.
- An answer is not checked for being right, and nothing is graded.
- `elapsed_s` includes time queued behind other requests on a shared server.
