# SelfForge Gen-8.3 release gate

**Batch decision: HOLD**

| Model | Decision | Contaminated | General-5 | Canary-50 | OptBench-v4 (Gen-8.3 vs 8.2) | Unseen-v5h (Gen-8.3 vs 8.2) |
|---|---|---:|---:|---:|---|---|
| 12B-Dense | HOLD | 0 | 5/5 | 50/50 | 32/60 vs 47/60; -15 (-25.00 pp); p=6.10352e-05 | 18/42 vs 31/42; -13 (-30.95 pp); p=0.00719738 |
| 30B-Dense | HOLD | n/a | n/a | n/a | n/a | n/a |
| 35B-A3B | HOLD | n/a | n/a | n/a | n/a | n/a |

Hold reasons:
- **12B-Dense:** optbench_v4: solve-count regression vs Gen-8.2 (-15)
- **12B-Dense:** optbench_v5h: solve-count regression vs Gen-8.2 (-13)
- **30B-Dense:** missing Gen-8.3 receipt
- **30B-Dense:** missing Gen-8.2 receipt
- **35B-A3B:** missing Gen-8.3 receipt
- **35B-A3B:** missing Gen-8.2 receipt
