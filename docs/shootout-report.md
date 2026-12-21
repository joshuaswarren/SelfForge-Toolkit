# Shootout report renderer

`scripts/render_shootout_report.py` turns TIES micro-sweep / holdout receipts
and multi-model shootout receipts into one publication-ready Markdown report
plus a JSON receipt (`shootout-report/1`).

It consumes the JSON outputs already in the repo: `adapter_soup_lab.py` TIES
micro-sweep candidate lists, `soup_grid_eval.py` `grid_eval.json` reports,
`optbench_v5_confirm.py`-style holdout rows, and any multi-model shootout
receipt with per-task outcomes. Long-format task rows
(`{"model", "task_id", "solved"}`) are also accepted, as JSON or JSONL.

## Usage

```bash
python3 scripts/render_shootout_report.py \
    receipts/ties-sweep.json receipts/shootout.json \
    --out-md shootout.md --out-json shootout.json
```

`--alpha` (default `0.05`) sets the significance flag on the pairwise McNemar
column. With no `--out-*` flags the Markdown goes to stdout.

## Tables

1. **Matched accuracy** - accuracy on the task ids every model with per-task
   outcomes answered (the intersection across those models). Models without
   per-task outcomes fall back to their reported accuracy.
2. **Pairwise McNemar p-values** - exact two-sided McNemar over each pair's
   paired task outcomes (`winners_curse.mcnemar_exact_two_sided`), with the
   paired count and both discordant counts.
3. **Throughput (tok/s)** - `tok_per_s` (aliases: `tok_s`, `decode_tok_per_s`).
4. **Wall-clock solve (s)** - `wall_clock_s` (aliases: `wall_clock_seconds`,
   `solve_seconds`).
5. **Total tokens per solved task** - from `tokens_per_solved_task` or a
   `total_tokens_to_solve` block / number divided by the solved count.
6. **VRAM footprint (GiB)** - `vram_gib` (aliases: `vram_gb`, `peak_vram_gib`,
   `vram_mib` converted to GiB).

Missing metrics render `n/a`. The report contains no em-dashes and no license
text.

## Normalized JSON shape (`shootout-report/1`)

```json
{
  "schema": "shootout-report/1",
  "alpha": 0.05,
  "matched": {"n": 10, "task_ids": ["t0", "t1"]},
  "models": [
    {"name": "qwen4-35b", "sources": ["shootout.json"],
     "matched_passed": 9, "matched_n": 10, "matched_accuracy": 0.9,
     "accuracy": 0.9, "tok_per_s": 41.2, "wall_clock_s": 102.5,
     "tokens_per_solved": 4555.6, "vram_gib": 17.2}
  ],
  "pairwise": [
    {"a": "qwen4-35b", "b": "ties_80_20_d35", "n_paired": 10,
     "a_only": 8, "b_only": 0, "p_value": 0.0078125, "significant": true}
  ]
}
```

Duplicate model names across receipts are merged: the first non-empty field
wins and missing fields are filled from later receipts.
