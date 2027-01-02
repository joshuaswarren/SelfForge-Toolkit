# Partial measurement: retrained 12B-Dense on an L4 in int8 (2027-01-01T23:57Z session)

**This is not a gate bundle.** It is one real run of the unchanged Gen-8.2 harness
on the retrained checkpoint, in which three of the four suites completed and the
fourth was cut off. It is kept because the numbers are real and the loss is
instructive; the gate runs only on a complete bundle (see the parent README).

| field | value |
| --- | --- |
| adapter | `78dde5634d1e429ff4418340661c9802afac105e2a71629422b18c3dd2446c15` (Forge `dh-b3b95143…`, corpus `91768e0d…`); all 7 files verified against the merged receipt on the VM before load |
| harness | `sf82.tar` `e5775db3…`, toolkit `1fe9e6fb`, `run_colab_surgical_fa.eval_bf16_full_157`, batch 2 |
| precision | **int8** (`BitsAndBytesConfig(load_in_8bit=True)`, bitsandbytes 0.51.0), adapter in bf16 — *not* the baseline's bf16 |
| GPU | NVIDIA L4, 23,034 MiB (Colab) — *not* the baseline's RTX PRO 6000 Blackwell |
| base | `google/gemma-4-12B-it` @ `43c9d014…`, config sha verified against the trainer's receipt |
| session | Colab `g54-12b-eval-20270101T235726Z`, tier `subscription_included`, 9.65 included units, $0 |

## Results (int8, L4)

| suite | candidate | Gen-8.2 baseline (bf16, RTX PRO 6000) |
| --- | --- | --- |
| General-5 | **5/5** | 5/5 |
| Canary-50 | **50/50** | 50/50 |
| OptBench-v4 | **29/60** at turn 1, **32/60** after the 2-turn repair | 21/60 at turn 1, 47/60 after repair |
| OptBench-v5h | *not completed* | 31/42 |

Even with a perfect v5h the run tops out at 126/157, below the baseline's 133, so
this checkpoint cannot pass the gate on this measurement.

## What the v4 gap is made of

Per task against the baseline's `optbench_v4.jsonl` (same 60 ids): 15 tasks
regressed, 0 gained. The candidate is *better at turn 1* (29 vs 21) but gains
only +3 from the repair turn where the baseline gains +26.

- **10 correctness failures after repair** — 7 `uniform: output mismatch`
  (opt-003, -028, -045, -048, -053, -054, -056), 2 `extremes: output mismatch`
  (opt-013, -017), 1 shape `RuntimeError` (opt-040), 1 `subproc_timeout_90s`
  (opt-004). The baseline passed all ten with 4–64× speedups.
- **4 "correct but below the 1.5× bar"** (opt-036 1.138×, opt-043 1.016×,
  opt-051 1.055×, opt-059 1.098×) where the baseline measured 2.8–6.6× on the
  same task. The speedup bar is measured live on the eval GPU, so these four are
  plausibly the L4, not the model.

Generation wall 4,152 s vs the baseline's 222 s (L4 + int8 ≈ 19× slower); the v4
leg took 5,150 s.

## Why v5h is missing

v5h (42 two-turn tasks, 1536 new tokens, live slow-bench timing) was still
running at 116 minutes when the session orchestrator's poll window (200
iterations, about 3.5 h) expired at 03:36Z; it tarred what existed and stopped
the session. The orchestrator now polls for about 8.5 h. No `run_receipt.json`,
`complete.json` or `summary.json` exists for this run because the driver writes
them at the end; `eval.log` is the VM's stdout/stderr as fetched before the
stop.

## What would settle it

A complete run in the paired setting — bf16 on a ≥ 37 GiB tier (A100 / G4 /
H100) — is the measurement the gate should see. Given 10 correctness
regressions that are not explained by the GPU, a pass there is unlikely; a
complete int8/L4 run would only complete this record.
