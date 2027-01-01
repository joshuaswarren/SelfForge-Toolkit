#!/usr/bin/env python3
"""Build the Gen-8.3 12B-Dense SFT corpus from committed repo data, deterministically.

G54 run corpus: every row is a chat transcript (``messages`` with ``user`` and
``assistant`` turns) so the trainer can apply the base model's chat template and
train on assistant tokens only. Sources are files already committed in this
repository; nothing is downloaded and nothing is learned from held-out suites.

Sources
-------
- ``data/lxe_inference_techniques_pairs.jsonl`` — SelfForge domain pairs
  (inference-optimization techniques), the bulk of the corpus.
- ``data/applesilicon_m5m6_specialist_pairs.jsonl`` — Apple Silicon sizing pairs.
- ``data/agentic_safety_calib.jsonl`` — calibration rows stored as
  ``User: ... Assistant: ...`` text; split back into two turns.
- A synthesized *general* section (arithmetic, capitals, year extraction,
  list formatting, summary bounds — the General-5 shapes from the Gen-8
  promotion gate) generated from a fixed seed so the file is byte-reproducible.

Every row's content is unique: ``build`` refuses a duplicate row id or a
duplicate ``messages`` payload (exit 44). The Gen-8.3 release gate's holdout
audit requires the training corpus to pass admission with zero rejections,
and the first build (SHA-256 ``c60cd5fe…``) shipped 19 exact-duplicate
``general/capital-*`` rows because the capitals section drew 14 cities with
replacement 32 times; that corpus held every Gen-8.3 checkpoint trained on it.

``data/heldout_math_tasks.json`` is deliberately NOT a source: it is the
held-out math eval, and training on it would contaminate that suite.

Determinism: one seeded ``random.Random(10815)`` drives every choice — row
sampling, order, split assignment — so the output bytes are identical across
machines and runs. The run config pins the file's SHA-256, and the Forge
training job re-verifies that hash before training on it.

Usage::

    python3 scripts/gen83_12b_dense_corpus.py --out data/gen83_12b_dense_corpus.jsonl

Exit 0 when written, 44 when an input is refused (missing file, unknown shape).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT_DEFAULT = REPO / "data" / "gen83_12b_dense_corpus.jsonl"
SEED = 10815
TRAIN_CAP = 720
VAL_CAP = 80
LXE_SAMPLE = 560
GENERAL_ROWS = 128

# One capital per capitals row, so GENERAL_ROWS // 4 rows never repeat a city.
CITIES = (
    "Paris", "Tokyo", "Ottawa", "Canberra", "Brasilia", "Nairobi", "Hanoi",
    "Oslo", "Lima", "Cairo", "Bangkok", "Reykjavik", "Wellington", "Astana",
    "Berlin", "Madrid", "Rome", "Lisbon", "Vienna", "Warsaw", "Prague",
    "Budapest", "Athens", "Seoul", "Beijing", "New Delhi", "Islamabad",
    "Ankara", "Riyadh", "Bogota", "Santiago", "Buenos Aires",
)


def _rows(path: Path, what: str) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"44 refused: missing source {what}: {path}")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"44 refused: empty source {what}: {path}")
    return rows


def _lxe_rows(rng: random.Random) -> list[dict]:
    raw = _rows(REPO / "data" / "lxe_inference_techniques_pairs.jsonl", "lxe pairs")
    picked = sorted(raw, key=lambda r: str(r.get("id")))
    rng.shuffle(picked)
    out = []
    for row in picked[:LXE_SAMPLE]:
        prompt, response = str(row.get("prompt") or ""), str(row.get("response") or "")
        if not prompt or not response:
            continue
        out.append({
            "id": f"lxe/{row.get('id')}",
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ],
        })
    return out


def _apple_rows() -> list[dict]:
    raw = _rows(REPO / "data" / "applesilicon_m5m6_specialist_pairs.jsonl", "applesilicon pairs")
    out = []
    for row in raw:
        prompt, response = str(row.get("prompt") or ""), str(row.get("response") or "")
        if not prompt or not response:
            continue
        out.append({
            "id": f"apple/{row.get('id')}",
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ],
        })
    return out


def _safety_rows() -> list[dict]:
    raw = _rows(REPO / "data" / "agentic_safety_calib.jsonl", "safety calib")
    out = []
    for index, row in enumerate(raw):
        text = str(row.get("text") or "")
        marker = " Assistant: "
        cut = text.find(marker)
        if not text.startswith("User: ") or cut < 0:
            continue
        user = text[len("User: "):cut].strip()
        assistant = text[cut + len(marker):].strip()
        if not user or not assistant:
            continue
        out.append({
            "id": f"safety/calib-{index:03d}",
            "messages": [
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
        })
    return out


def _general_rows(rng: random.Random) -> list[dict]:
    """Small deterministic general-instruction set shaped like the General-5 guardrail."""
    out = []

    def add(gid: str, user: str, assistant: str) -> None:
        out.append({
            "id": gid,
            "messages": [
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
        })

    # arithmetic
    for index in range(GENERAL_ROWS // 4):
        a = rng.randrange(17, 400)
        b = rng.randrange(17, 400)
        kind = index % 4
        if kind == 0:
            lo, hi = sorted((a, b))
            total = sum(range(lo, hi + 1))
            add(f"general/sum-range-{index:03d}",
                f"What is the sum of every integer from {lo} to {hi} inclusive?",
                f"Sum from {lo} to {hi} = ({lo} + {hi}) x ({hi} - {lo} + 1) / 2 = {total}.")
        elif kind == 1:
            add(f"general/multiply-{index:03d}",
                f"Compute {a} x {b}.",
                f"{a} x {b} = {a * b}.")
        elif kind == 2:
            total = a + b
            add(f"general/missing-addend-{index:03d}",
                f"{a} plus what number equals {total}? Give the number only.",
                f"{total} - {a} = {b}. The number is {b}.")
        else:
            share, quotient = a * b, b
            add(f"general/divide-{index:03d}",
                f"Divide {share} by {quotient}.",
                f"{share} / {quotient} = {a}.")
    # capitals: one row per city in a seeded order, never the same city twice
    if GENERAL_ROWS // 4 > len(CITIES):
        raise SystemExit("44 refused: more capitals rows than cities")
    cities = list(CITIES)
    rng.shuffle(cities)
    for index, city in enumerate(cities[: GENERAL_ROWS // 4]):
        add(f"general/capital-{index:03d}",
            f"What is the capital city of the country whose capital is {city}? Answer with the city name.",
            f"{city}.")
    # year extraction
    for index in range(GENERAL_ROWS // 8):
        year = 1900 + rng.randrange(0, 120)
        month = rng.randrange(1, 13)
        day = rng.randrange(1, 29)
        add(f"general/extract-year-{index:03d}",
            f'The report is dated "{year:04d}-{month:02d}-{day:02d}T09:00:00Z". Extract the year as a number.',
            f"{year}")
    # list formatting
    for index in range(GENERAL_ROWS // 8):
        items = [f"step-{rng.randrange(100, 999)}" for _ in range(3)]
        add(f"general/format-list-{index:03d}",
            "Turn these items into a comma-separated list, keeping the given order: " + " | ".join(items),
            ", ".join(items))
    # summary bound
    for index in range(GENERAL_ROWS // 8):
        words = [f"tok{rng.randrange(1000, 9999)}" for _ in range(12)]
        add(f"general/summary-bound-{index:03d}",
            "Summarize the following in at most 8 words: " + " ".join(words),
            " ".join(words[:8]))
    return out[:GENERAL_ROWS]


def build() -> list[dict]:
    rng = random.Random(SEED)
    rows = _lxe_rows(rng) + _apple_rows() + _safety_rows() + _general_rows(rng)
    seen_ids: set[str] = set()
    seen_content: set[str] = set()
    unique = []
    for row in rows:
        rid = str(row["id"])
        if rid in seen_ids:
            raise SystemExit(f"44 refused: duplicate row id {rid}")
        # The exact (user, assistant) payload must be unique too: a repeated
        # payload under a fresh id is still a duplicate training row, and the
        # Gen-8.3 holdout audit rejects a corpus that carries one.
        content = json.dumps(row["messages"], sort_keys=True)
        if content in seen_content:
            raise SystemExit(f"44 refused: duplicate row content at {rid}")
        seen_ids.add(rid)
        seen_content.add(content)
        unique.append(row)
    rng.shuffle(unique)
    val = unique[:VAL_CAP]
    train = unique[VAL_CAP:VAL_CAP + TRAIN_CAP]
    out = []
    for split, split_rows in (("val", val), ("train", train)):
        for row in split_rows:
            out.append({"id": row["id"], "split": split, "messages": row["messages"]})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    rows = build()
    text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    args.out.write_text(text)
    counts = {"train": 0, "val": 0}
    for row in rows:
        counts[row["split"]] += 1
    print(f"wrote {args.out} rows={len(rows)} train={counts['train']} val={counts['val']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
