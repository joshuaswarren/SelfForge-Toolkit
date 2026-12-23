#!/usr/bin/env python3
"""Curated M5/M6 Apple Silicon specialist pairs -> Gen-6-compatible SFT corpus.

Reads data/applesilicon_m5m6_specialist_pairs.jsonl (high-signal Q&A from our
receipts/docs on G17/G18 AGX, H18 dual-ANE, Honeykrisp/Vulkan, Coreglass
spill-cliff discipline). Optionally merges distilled rows from
build_applesilicon_corpus.py JSONL and replay rows for sft_overfit_guard.

Outputs the same layout as scripts/prepare_corpus.py:
  out/train.jsonl, out/mlx/{train,valid}.jsonl, out/report.json

Usage:
    python3 scripts/applesilicon_specialist_corpus.py --out /tmp/corpus
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sft_overfit_guard as guard  # noqa: E402

PAIR_SCHEMA = "applesilicon-specialist-pair/1"
CORPUS_SCHEMA = "applesilicon-specialist-corpus/1"
REFUSE = 44
DEFAULT_PAIRS = (
    Path(__file__).resolve().parent.parent
    / "data" / "applesilicon_m5m6_specialist_pairs.jsonl"
)
REQUIRED_PAIR_KEYS = ("id", "topic", "prompt", "response")
MIN_PROMPT_CHARS = 24
MIN_RESPONSE_CHARS = 48


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def validate_pair(row: dict, line_no: int = 0) -> None:
    missing = [k for k in REQUIRED_PAIR_KEYS if not row.get(k)]
    if missing:
        raise ValueError(
            f"pair line {line_no}: missing {missing} (schema {PAIR_SCHEMA})")
    if not isinstance(row.get("tags", []), list):
        raise ValueError(f"pair {row.get('id')}: tags must be a list")
    if not isinstance(row.get("sources", []), list):
        raise ValueError(f"pair {row.get('id')}: sources must be a list")
    kws = row.get("recall_keywords")
    if kws is not None and (
        not isinstance(kws, list) or not all(isinstance(x, str) and x for x in kws)
    ):
        raise ValueError(f"pair {row.get('id')}: recall_keywords must be a list of strings")


def content_fingerprint(pair: dict) -> str:
    blob = f"{pair['prompt'].strip()}\n{pair['response'].strip()}".lower()
    return hashlib.sha256(blob.encode()).hexdigest()


def validate_pairs_quality(pairs: list[dict]) -> dict:
    """JSONL hygiene: lengths, content dedup, topic coverage hooks for Gen-7 eval."""
    fps: dict[str, str] = {}
    topics: set[str] = set()
    with_keywords = 0
    for p in pairs:
        if len(p["prompt"]) < MIN_PROMPT_CHARS:
            raise ValueError(f"pair {p['id']}: prompt shorter than {MIN_PROMPT_CHARS}")
        if len(p["response"]) < MIN_RESPONSE_CHARS:
            raise ValueError(f"pair {p['id']}: response shorter than {MIN_RESPONSE_CHARS}")
        fp = content_fingerprint(p)
        if fp in fps:
            raise ValueError(
                f"duplicate content: {p['id']} matches {fps[fp]} (sha256 {fp[:12]})")
        fps[fp] = p["id"]
        topics.add(p["topic"])
        if p.get("recall_keywords"):
            with_keywords += 1
    required_topics = {"m5-g17c-agx", "h18-dual-ane", "coreglass-spill-cliff"}
    missing = required_topics - topics
    if missing:
        raise ValueError(f"corpus missing specialist topics: {sorted(missing)}")
    return {
        "pair_count": len(pairs),
        "unique_fingerprints": len(fps),
        "topics": sorted(topics),
        "pairs_with_recall_keywords": with_keywords,
    }


def load_pairs(path: Path) -> list[dict]:
    pairs = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        validate_pair(row, i)
        pairs.append(row)
    if not pairs:
        raise ValueError(f"no pairs in {path}")
    ids = [p["id"] for p in pairs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate pair id in curated file")
    validate_pairs_quality(pairs)
    return pairs


def pair_to_messages(pair: dict) -> list[dict]:
    sys_bits = []
    if pair.get("topic"):
        sys_bits.append(f"Apple Silicon specialist topic: {pair['topic']}.")
    msgs = []
    if sys_bits:
        msgs.append({"role": "system", "content": " ".join(sys_bits)})
    msgs.append({"role": "user", "content": pair["prompt"]})
    msgs.append({"role": "assistant", "content": pair["response"]})
    return msgs


def distill_raw_row(raw: dict, max_chars: int = 1200) -> dict | None:
    kind = raw.get("kind")
    repo = raw.get("repo", "?")
    if kind == "commit":
        title = raw.get("title") or raw.get("id", "")[:12]
        body = (raw.get("text") or "")[:max_chars]
        prompt = (
            f"Summarize the Apple Silicon relevance of {repo} commit "
            f"{title!r} for a fleet engineer.")
        response = body.strip() or title
    elif kind == "receipt":
        path = raw.get("path", "receipt")
        text = (raw.get("text") or "")[:max_chars]
        prompt = (
            f"What did receipt {path} in {repo} establish? "
            "Answer from measured facts only.")
        response = text.strip() or path
    else:
        return None
    rid = f"raw-{kind}-{repo}-" + hashlib.sha256(
        json.dumps(raw, sort_keys=True).encode()).hexdigest()[:12]
    return {
        "id": rid, "topic": f"distilled-{kind}", "tags": [repo, kind],
        "sources": [repo], "prompt": prompt, "response": response,
        "distilled": True,
    }



def replay_rows_needed_for_guard(
    n_train_domain: int, n_valid: int, min_replay_frac: float
) -> int:
    """Replay rows to add to train so sft_overfit_guard.check_corpus passes.

    check_corpus rglob-scans every *.jsonl under out/ (train.jsonl, mlx/train.jsonl,
    mlx/valid.jsonl). Train rows are duplicated in mlx/train.jsonl; valid has no replay.
    With R replay rows in train, overall replay_frac = 2R / (2(T+R) + V).
    """
    if min_replay_frac <= 0 or n_train_domain <= 0:
        return 0
    f = min_replay_frac
    if f >= 1:
        raise ValueError("min_replay_frac must be < 1")
    numer = 2 * f * n_train_domain + f * n_valid
    denom = 2 * (1 - f)
    return math.ceil(numer / denom)


def load_replay(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("messages"):
            continue
        rows.append({"messages": r["messages"], "replay": True})
    return rows


def build(
    *, pairs_path: Path, out: Path, raw_jsonl: Path | None = None,
    raw_limit: int = 0, replay_path: Path | None = None,
    min_replay_frac: float = 0.30, max_banned_frac: float = 0.05,
    valid_frac: float = 0.08, seed: int = 10815, strict_replay: bool = True,
) -> dict:
    curated = load_pairs(pairs_path)
    distilled: list[dict] = []
    if raw_jsonl and raw_jsonl.is_file():
        for line in raw_jsonl.read_text().splitlines():
            if not line.strip():
                continue
            d = distill_raw_row(json.loads(line))
            if d:
                distilled.append(d)
        if raw_limit > 0:
            distilled = distilled[:raw_limit]

    specialist_pairs = curated + distilled
    records: list[tuple[list[dict], bool, dict]] = []
    for p in specialist_pairs:
        meta = {"specialist": True, "pair_id": p["id"], "topic": p["topic"]}
        if p.get("sources"):
            meta["sources"] = list(p["sources"])
        if p.get("distilled"):
            meta["distilled"] = True
        records.append((pair_to_messages(p), False, meta))

    replay_rows = load_replay(replay_path) if replay_path else []
    n_spec = len(records)

    rng = random.Random(seed)
    domain = list(records)
    rng.shuffle(domain)
    n_valid = max(1, int(len(domain) * valid_frac)) if domain else 0
    valid = domain[:n_valid]
    train_domain = domain[n_valid:]

    n_valid_rows = len(valid)
    needed = replay_rows_needed_for_guard(
        len(train_domain), n_valid_rows, min_replay_frac) if train_domain else 0
    if needed and not replay_rows and strict_replay:
        raise SystemExit(
            f"REFUSE: {len(train_domain)} train specialist rows need >= "
            f"{min_replay_frac:.0%} replay ({needed} rows) — pass --replay pool.jsonl")
    if needed > len(replay_rows):
        raise SystemExit(
            f"REFUSE: replay pool has {len(replay_rows)} < {needed} needed")

    train = list(train_domain)
    if needed:
        pool = random.Random(seed).sample(replay_rows, needed)
        for r in pool:
            train.append((r["messages"], True, {"replay": True}))
    random.Random(seed + 1).shuffle(train)

    out.mkdir(parents=True, exist_ok=True)
    (out / "mlx").mkdir(parents=True, exist_ok=True)

    def emit(path: Path, split: list) -> None:
        with path.open("w") as fh:
            for msgs, replay, meta in split:
                row = {"messages": msgs, **meta}
                if replay:
                    row["replay"] = True
                fh.write(json.dumps(row, sort_keys=True) + "\n")

    train_p = out / "train.jsonl"
    valid_p = out / "mlx" / "valid.jsonl"
    mtrain_p = out / "mlx" / "train.jsonl"
    emit(train_p, train)
    emit(valid_p, valid)
    emit(mtrain_p, train)

    verdict = guard.check_corpus(
        out, min_replay_frac, max_banned_frac, strict=strict_replay)
    report = {
        "schema": CORPUS_SCHEMA,
        "pairs_source": str(pairs_path),
        "raw_jsonl": str(raw_jsonl) if raw_jsonl else None,
        "curated_pairs": len(curated),
        "distilled_pairs": len(distilled),
        "specialist_rows": n_spec,
        "replay_rows": sum(1 for _, r, _ in train if r),
        "train_rows": len(train),
        "valid_rows": len(valid),
        "replay_frac": verdict["replay_frac"],
        "guard": verdict,
        "topics": sorted({p["topic"] for p in specialist_pairs}),
        "files": {
            "train.jsonl": sha256_file(train_p),
            "mlx/train.jsonl": sha256_file(mtrain_p),
            "mlx/valid.jsonl": sha256_file(valid_p),
        },
        "ok": verdict["ok"],
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n")
    if strict_replay and not verdict["ok"]:
        raise SystemExit(REFUSE)
    return report


def load_yaml_config(path: Path) -> dict:
    cfg: dict = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, _, v = line.partition(":")
        k, v = k.strip(), v.strip().split("#", 1)[0].strip()
        if not v:
            continue
        if v.isdigit():
            cfg[k] = int(v)
        else:
            try:
                cfg[k] = float(v)
            except ValueError:
                cfg[k] = v.strip('"')
    return cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--raw-limit", type=int, default=0)
    ap.add_argument("--replay", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-replay-frac", type=float, default=0.30)
    ap.add_argument("--no-strict-replay", action="store_true")
    ap.add_argument("--valid-frac", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=10815)
    a = ap.parse_args(argv)
    report = build(
        pairs_path=a.pairs, out=a.out, raw_jsonl=a.raw,
        raw_limit=a.raw_limit, replay_path=a.replay,
        min_replay_frac=a.min_replay_frac, valid_frac=a.valid_frac,
        seed=a.seed, strict_replay=not a.no_strict_replay,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
