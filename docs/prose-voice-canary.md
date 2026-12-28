# Prose-voice canary

The canary asks one checkpoint for 20 short pieces of prose (4 emails, 3 Slack messages, 3 updates, 4 article
sections, 3 report sections, 3 social posts) and grades each one pass or fail against a fixed voice contract.

- Prompts: `data/prose_voice_canary_v1.jsonl`
- Contract and grader: `scripts/prose_voice_canary_run.py`
- Gate: `scripts/prose_voice_canary.py` and `scripts/promote_flagship.py` read the `results.jsonl` it writes

The retention score is passed / 20. The gate is 95%, which is 19 of 20. The score is absolute. It does not compare
the checkpoint with its base model.

## Result: SelfForge-35B Gen-8.1, 2026-12-28

| | |
|---|---|
| Checkpoint | `joshuaswarren/SelfForge-35B` at `9eb9c32426bda6dd1ac9534d368f7e18b93a7149` |
| File | `SelfForge-35B-Gen8.1-Q4_K_M.gguf`, SHA-256 `d4c95f4f75d79f4b...` (checked before the run) |
| Prompts and grader | frozen at `b5aafc2a91d17e244f22dfe45f6725ab83924c82`, before the first model call |
| Sampling | temperature 0, thinking off, one sample per prompt, no retries |
| **Retention score** | **0.55 (11 of 20): below the 95% gate** |

Receipt: `data/receipts/prose_voice_canary_gen8.1/` (`report.json`, and `results.jsonl` with every sample).

| Failed check | Samples | Prompts |
|---|---:|---|
| Length outside the allowed range (all were too short) | 5 | update-01, update-03, report-01, report-02, report-03 |
| Figure that is not in the request | 4 | slack-03, article-01, report-01, report-02 |
| Email sign-off | 2 | email-01, email-03 |

A sample can fail more than one check. No sample had an em dash, an emoji, a banned word, a title-case heading, a
bold-label list or long sentences. The checkpoint keeps the word-level style. It writes too little for updates and
reports: update-01 and update-03 only repeat the request.

## Limits

- Two samples failed on a strict reading only: article-01 for "2 a.m." and email-03 for `- Josh` in place of
  `-Josh`. If both passed, the score would be 0.65, still below the gate.
- Two of the figures are correct arithmetic on the request (1.3 seconds in report-01, 14 accounts in report-02).
  The contract does not allow them. Both samples also fail on length.
- The grader finds invented figures in digits. It does not find other invented facts, and some passing samples have
  them. For example, update-02 says that a renewal job failed.
- Below 95%, `scripts/prose_voice_canary.py` prints that the grader or the prompt is broken, not the model. All nine
  failed samples were read by hand. The length failures, the invented PR number in slack-03 and the wrong sign-off in
  email-01 are real misses of rules that the prompt states.
- There is no base-model run, so this result does not show that SelfForge training caused the failures.
- One sample per prompt gives a coarse score: each prompt is worth 5 points.

## Run it

Start `llama-server` with the published file, then:

```bash
python3 scripts/prose_voice_canary_run.py --endpoint http://127.0.0.1:8080/v1 --model NAME \
    --checkpoint-name "SelfForge-35B Gen-8.1" --checkpoint-repo joshuaswarren/SelfForge-35B \
    --checkpoint-commit 9eb9c32426bda6dd1ac9534d368f7e18b93a7149 \
    --weights SelfForge-35B-Gen8.1-Q4_K_M.gguf --weights-sha256 PUBLISHED_SHA256 \
    --toolkit-commit "$(git rev-parse HEAD)" --out-dir out/
```

The runner refuses to start if the file has another SHA-256 or the server loaded a file with another name.
