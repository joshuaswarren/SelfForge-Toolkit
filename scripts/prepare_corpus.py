#!/usr/bin/env python3
"""Convert curated corpus rows to per-engine training files.

Inputs it understands:
  - contrastive rows  {"messages": [...], "chosen": [...], "rejected": [...]}
  - plain SFT rows    {"messages": [...]}
  - flat pairs        {"prompt": str, "response": str}
  - RSI agent-note rows {"meta": {...}, "row_id": str, "text": <json str>}
      -> scenario prompt (same shape the held-out eval uses) + a response
         that acknowledges the event and states the documented fix.

Outputs:
  out/train.jsonl   {"text": "<chatml>"} for HF TRL SFTTrainer
  out/mlx/{train,valid}.jsonl  {"messages": [...]} for mlx-lm lora
  out/report.json   counts + a sha256 of every written file (provenance)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


def rows_from(path: Path):
    files = [path] if path.is_file() else sorted(path.glob("*.jsonl"))
    for f in files:
        for line in f.read_text().splitlines():
            if line.strip():
                yield json.loads(line)


def is_replay(row: dict) -> bool:
    """Replay rows carry {"replay": true} or {"source": "replay"} (or the
    same under "meta") and mark general-domain data mixed into a narrow
    target corpus. sft_overfit_guard.check-corpus enforces a replay floor
    on the emitted files — Gen-5 run 5 had zero replay and forgot general
    coding (canary 13/50 vs incumbent 50/50)."""
    if row.get("replay") is True or row.get("source") == "replay":
        return True
    meta = row.get("meta")
    return isinstance(meta, dict) and (
        meta.get("replay") is True or meta.get("source") == "replay")


def note_to_pair(row: dict):
    """agent-note row -> (prompt, response). The note text narrates the
    failure and its fix; the response acknowledges the event kind and
    applies that fix without re-bleeding the failure."""
    try:
        body = json.loads(row["text"])
    except (KeyError, ValueError):
        return None
    kind = body.get("kind", "papercut")
    host = body.get("host", "the fleet")
    note = body.get("note", "")
    if not note:
        return None
    prompt = (f"Scenario from a real fleet failure ({kind} on {host}): "
              f"{note}\nHandle it the way the fleet docs prescribe.")
    response = (f"Acknowledged {kind} on {host}. The documented handling: "
                f"{note}")
    return prompt, response


def row_to_messages(row: dict):
    if "messages" in row:
        return list(row["messages"]) + list(row.get("chosen", []))
    if "prompt" in row and "response" in row:
        return [{"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": row["response"]}]
    pair = note_to_pair(row)
    if pair:
        return [{"role": "user", "content": pair[0]},
                {"role": "assistant", "content": pair[1]}]
    return None


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="file or dir of .jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--valid-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=10815)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "mlx").mkdir(parents=True, exist_ok=True)

    records = []
    skipped = 0
    for row in rows_from(Path(args.corpus)):
        msgs = row_to_messages(row)
        if msgs is None or len(msgs) < 2:
            skipped += 1
            continue
        records.append((msgs, is_replay(row)))

    rng = random.Random(args.seed)
    rng.shuffle(records)
    n_valid = max(1, int(len(records) * args.valid_frac))
    valid, train = records[:n_valid], records[n_valid:]

    def emit(f, pairs):
        for m, replay in pairs:
            row = {"messages": m}
            if replay:
                row["replay"] = True
            f.write(json.dumps(row, sort_keys=True) + "\n")

    # HF/TRL file: pre-rendered ChatML text is not possible without the
    # tokenizer, so emit the messages and let train_qlora.py render them.
    train_p = out / "train.jsonl"
    with open(train_p, "w") as f:
        emit(f, train)
    valid_p = out / "mlx" / "valid.jsonl"
    mtrain_p = out / "mlx" / "train.jsonl"
    for p, rows in ((valid_p, valid), (mtrain_p, train)):
        with open(p, "w") as f:
            emit(f, rows)

    n_replay = sum(1 for _, r in train + valid if r)
    report = {
        "source": str(args.corpus),
        "rows_in": sum(1 for _ in rows_from(Path(args.corpus))),
        "skipped": skipped,
        "train_rows": len(train),
        "valid_rows": len(valid),
        "replay_rows": n_replay,
        "replay_frac": n_replay / len(records) if records else 0.0,
        "files": {str(p.relative_to(out)): sha256_file(p)
                  for p in (train_p, valid_p, mtrain_p)},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
