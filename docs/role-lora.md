# Role-specialist LoRAs

One small base model stays loaded. Each role is a separate LoRA adapter next to it, and the server picks the adapter per
request. The adapters are never merged. `scripts/role_lora.py` builds the data, prints the training command, scores the
adapter against the base on held-out tasks, and writes the manifest.

| Role | Answer | Training source |
|---|---|---|
| `triage` | JSON: `action`, `severity`, `evidence` | labelled `role-trace/1` rows |
| `sentinel` | JSON: `verdict`, `kind`, `evidence` | labelled `role-trace/1` rows |
| `code_review` | JSON: `verdict`, `evidence` | labelled `role-trace/1` rows |
| `compaction` | handoff notes | OpenTeam event logs, or labelled rows |
| `kernel_proposal` | code | RSI-3 attempts that the verifier passed, or labelled rows |

This repo ships no training data for `triage`, `sentinel` or `code_review`, and no trained adapter. The numbers in
`configs/role-lora.json` are starting points that no training run has tested yet.

## 1. Build the data

```bash
python3 scripts/role_lora.py build --role compaction --openteam t1.jsonl.gz --openteam t8.jsonl.gz --out data/compaction
python3 scripts/role_lora.py build --role kernel_proposal --rsi attempts.jsonl --out data/kernel
python3 scripts/role_lora.py build --role triage --trace triage.jsonl --out data/triage
```

A labelled row looks like this. `evidence` must be an exact quote from the messages, and `verified_by` says what proved
the label. The allowed values are in `CHOICES` in the script.

```json
{"schema": "role-trace/1", "trace_id": "t1", "task_id": "incident-1", "role": "triage",
 "messages": [{"role": "user", "content": "job 17 failed: disk full"}],
 "target": {"action": "fix", "severity": "p1", "evidence": "disk full"}, "verified_by": "fix merged"}
```

A `code_review` row can add `accept`: every line that counts as the right place for the bug, for example the lines the fix
changed. Without it, only the quoted evidence line counts.

Each build redacts secrets, removes near-duplicates and rows that overlap the held-out benchmarks, and keeps each task in
one split only. Two rows that look alike but have different decisions both stay, because that pair teaches the difference.
`report.json` counts every dropped row with its reason.

**The output of private traces is private.** Redaction finds keys, tokens, e-mail addresses and home paths. It does not
find host names or project names. Never commit these files.

### OpenTeam compactions

[OpenTeam](https://github.com/Melodramass/OpenTeam) records the notes an agent writes when its context is full
(`context_summarized`). Its [public traces](https://huggingface.co/datasets/Melodramas/OPENTEAM) are MIT licensed.

One note sums up 2 to 3.4 million characters. In the 13 compactions of the pandoc `t1` and `t8` runs, a 30,000-character
window shows only 23% to 46% of a note's facts. An adapter trained on that pair would learn to invent the rest. So the
builder cuts the history into windows and keeps only the note lines whose facts the window shows.

Those two runs give 45 rows from 848 windows: 36 train, 2 valid and 7 held-out. That proves the path, but it is too little
to train a good adapter. Add the `t32` and `t128` logs and your own runs.

Two limits remain. The filter checks identifiers, numbers, paths and commands, not the meaning of a sentence. And all
published runs do the same task, so their held-out split tests a new run, not a new task.

## 2. Train

```bash
python3 scripts/role_lora.py recipe --role compaction --model BASE --data data/compaction --out runs/compaction
python3 scripts/role_lora.py recipe --role compaction --model BASE --data data/compaction --out runs/compaction --backend mlx
```

This prints the command for `train_qlora.py` (CUDA) or `train_mac.sh` (MLX). Both train on the final answer only and leave
the adapter unmerged. `train_qlora.py --answer-only` refuses a row that is longer than `--seq-len`, because truncation
would cut off the answer. mlx-lm uses its own default rank; only the CUDA command sets `lora_r` and `lora_alpha`.

## 3. Score

Serve the base with the adapter beside it, ask both, then compare:

```bash
mlx-serve --model BASE --lora-module compaction=runs/compaction/adapter   # see the mlx-serve docs for your model
python3 scripts/role_lora.py ask --heldout data/compaction/heldout.jsonl --endpoint http://127.0.0.1:8080/v1 \
  --base BASE --adapter compaction --out eval/compaction/answers.jsonl
python3 scripts/role_lora.py score --role compaction --heldout data/compaction/heldout.jsonl \
  --answers eval/compaction/answers.jsonl --out eval/compaction/score.json
```

| Role | Row score | Also reported |
|---|---|---|
| `triage` | action and severity both right, evidence quoted | each field alone |
| `sentinel` | verdict and kind both right, evidence quoted | precision, recall, false alarm rate |
| `code_review` | verdict right, and for a bug the quote is on an accepted line | precision, recall, false alarm rate, share located |
| `compaction` | fact recall × (1 − invented facts); 0 for an answer over a quarter of the input | recall, invented rate |
| `kernel_proposal` | the verifier passed the code | valid rate |

Code is not run here. For `kernel_proposal`, run `answers.jsonl` through your verifier and pass its results with
`--verdicts` (`{"id", "arm", "passed"}` per line).

The gate passes when the adapter wins on more rows than it loses, a sign test gives p < 0.05, and it breaks the answer
format no more often than the base. That needs at least 6 held-out rows. If both arms give the same answers, scoring stops:
the server is probably answering with the base both times.

The sign test counts rows. Several rows can come from one task, so `score.json` also gives the number of tasks. A pass on
one or two tasks is weak evidence.

## 4. Manifest and serving

```bash
python3 scripts/role_lora.py manifest --base BASE --adapter triage=runs/triage/adapter --adapter compaction=runs/compaction/adapter \
  --data compaction=data/compaction --score compaction=eval/compaction/score.json --out roles.json
```

The manifest holds the file hashes and the gate result of every adapter on one base. It refuses merged weights, DoRA,
adapters that replace whole modules, and a PEFT adapter that was trained on another base. The score is not tied to the
weights by a hash, so score the same files you list.

Before you serve, check that the files are still the ones the manifest lists. Run it in the folder where you made the
manifest, because relative paths stay relative:

```bash
python3 scripts/role_lora.py verify --manifest roles.json
```

It names every file that is missing, has changed or cannot be read, and exits 44. It also refuses an entry in
`mlx_serve_args` that is not a listed adapter with a passed gate, and an adapter without a hash for the exact config and
weight file that a server loads from its folder.

| Server | Status |
|---|---|
| mlx-serve | `mlx_serve_args` lists `--lora-module ROLE=DIR` for each role that passed. A request picks one with `"model": "ROLE"` |
| Darkhorse | loads one adapter per model today, so it can serve one role, not switch between them |
| omarchy-ane | has no LoRA support today |
