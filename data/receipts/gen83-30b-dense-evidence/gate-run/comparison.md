# SelfForge Gen-8.3 release gate

**Batch decision: HOLD**

| Model | Decision | Contaminated | General-5 | Canary-50 | OptBench-v4 (Gen-8.3 vs 8.2) | Unseen-v5h (Gen-8.3 vs 8.2) |
|---|---|---:|---:|---:|---|---|
| 12B-Dense | HOLD | n/a | n/a | n/a | n/a | n/a |
| 30B-Dense | HOLD | 0 | 5/5 | 47/50 | 51/60 vs 51/60; +0 (+0.00 pp); p=1 | 42/42 vs 41/42; +1 (+2.38 pp); p=1 |
| 35B-A3B | HOLD | n/a | n/a | n/a | n/a | n/a |

Hold reasons:
- **12B-Dense:** missing Gen-8.3 receipt
- **12B-Dense:** missing Gen-8.2 receipt
- **30B-Dense:** coding_canary_50: 47/50 below 48/50
- **35B-A3B:** missing Gen-8.3 receipt
- **35B-A3B:** missing Gen-8.2 receipt
