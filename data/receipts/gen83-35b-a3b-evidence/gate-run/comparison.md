# SelfForge Gen-8.3 release gate

**Batch decision: HOLD**

| Model | Decision | Contaminated | General-5 | Canary-50 | OptBench-v4 (Gen-8.3 vs 8.2) | Unseen-v5h (Gen-8.3 vs 8.2) |
|---|---|---:|---:|---:|---|---|
| 12B-Dense | HOLD | n/a | n/a | n/a | n/a | n/a |
| 30B-Dense | HOLD | n/a | n/a | n/a | n/a | n/a |
| 35B-A3B | HOLD | 0 | 5/5 | 48/50 | 54/60 vs 50/60; +4 (+6.67 pp); p=0.125 | 37/42 vs 38/42; -1 (-2.38 pp); p=1 |

Hold reasons:
- **12B-Dense:** missing Gen-8.3 receipt
- **12B-Dense:** missing Gen-8.2 receipt
- **30B-Dense:** missing Gen-8.3 receipt
- **30B-Dense:** missing Gen-8.2 receipt
- **35B-A3B:** optbench_v5h: solve-count regression vs Gen-8.2 (-1)
