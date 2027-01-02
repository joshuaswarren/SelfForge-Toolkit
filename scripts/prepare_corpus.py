#!/usr/bin/env python3
"""Convert curated corpus rows to per-engine training files.

Inputs it understands:
  - contrastive rows  {"messages": [...], "chosen": [...], "rejected": [...]}
  - plain SFT rows    {"messages": [...]}
  - flat pairs        {"prompt": str, "response": str}
  - RSI agent-note rows {"meta": {...}, "row_id": str, "text": <json str>}
      -> scenario prompt (same shape the held-out eval uses) + a response
         that acknowledges the event and states the documented fix.

Corpus hygiene (opt-in, CS336-A4-style):
  --dedup exact   sha256 of normalized document text; first copy wins
  --dedup near    exact pass, then MinHash+LSH near-dedup: word shingles ->
                  128-perm signature, 16 bands propose candidate pairs, and
                  only pairs with true Jaccard >= --jaccard are merged
  --eval-corpus   held-out eval rows (.jsonl/.txt); any train row sharing a
                  single normalized word --ngram (default 13) with an eval
                  document is dropped before the split
  --forge-traces  forge-trace-harvest JSONL file(s) or dir(s): validate and
                  atomically append passing traces to corpus.jsonl +
                  provenance.json before building splits
All stages run in input order before the seeded shuffle, so output is a
pure function of (corpus, flags, seed) — deterministic across runs.

Outputs:
  out/train.jsonl   {"text": "<chatml>"} for HF TRL SFTTrainer
  out/mlx/{train,valid}.jsonl  {"messages": [...]} for mlx-lm lora
  out/report.json   counts + dedup/decontamination/token-budget blocks +
                    a sha256 of every written file (provenance)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import random
import struct
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path


# MinHash signature layout: 128 permutations split into 16 bands x 8 rows.
# The LSH S-curve knee sits near (1/16)^(1/8) ~= 0.71 Jaccard, loose enough
# that real >=0.85 pairs almost always share a band; the exact-Jaccard
# verify on the shingle sets is the actual gate, so recall is all LSH
# needs to provide.
_MH_PERMS = 128
_MH_BANDS = 16
_MH_PRIME = (1 << 61) - 1

# Each 72-bit lane holds 1 + h1 + i*h2 (< 2**68) without carrying.
_MH_PACK = struct.Struct("<" + "Qx" * _MH_PERMS)
_MH_INDICES = int.from_bytes(_MH_PACK.pack(*range(_MH_PERMS)), "little")
_MH_ONES = int.from_bytes(_MH_PACK.pack(*([1] * _MH_PERMS)), "little")
_MH_RESIDUES = _MH_ONES * _MH_PRIME
_MH_QUOTIENTS = _MH_ONES * (_MH_PERMS - 1)
_MH_COMPARE = _MH_ONES << 61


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


# --- corpus hygiene -------------------------------------------------------

def norm_text(text: str) -> str:
    """Dedup/decontam normalization: lowercase + whitespace collapse."""
    return " ".join(text.lower().split())


def doc_text(msgs) -> str:
    """Normalized document text: message contents in order, joined."""
    return norm_text(" ".join(str(m.get("content", "")) for m in msgs))


def exact_key(msgs) -> str:
    return hashlib.sha256(doc_text(msgs).encode()).hexdigest()


def _iter_word_ngrams(text: str, n: int):
    words = tuple(text.split())
    if len(words) < n:
        if words:
            yield words
        return
    for i in range(len(words) - n + 1):
        yield words[i:i + n]


def word_ngrams(text: str, n: int) -> frozenset:
    return frozenset(_iter_word_ngrams(text, n))


def _shingle_hash(shingle) -> tuple[int, int]:
    d = hashlib.blake2b(repr(shingle).encode(), digest_size=16).digest()
    return int.from_bytes(d[:8], "little"), int.from_bytes(d[8:], "little")


def minhash_sig(shingles: frozenset) -> list:
    """Minimize (h1 + i*h2) mod p for each permutation using packed integer lanes.

    Store residues in [1, p] so that folding the upper bits into the low 61
    wraps only if bit 61 is set. Reuse that bit to keep the minimum per lane
    without a cross-lane borrow. Subtract one when unpacking the signature.
    """
    if not shingles:
        return []
    sig = _MH_RESIDUES
    for s in shingles:
        h1, h2 = _shingle_hash(s)
        values = _MH_ONES * (h1 % _MH_PRIME + 1) + _MH_INDICES * (h2 % _MH_PRIME)
        values = (values & _MH_RESIDUES) + ((values >> 61) & _MH_QUOTIENTS)
        wraps = values & _MH_COMPARE
        values -= wraps - (wraps >> 61)
        smaller = ((sig | _MH_COMPARE) - values) & _MH_COMPARE
        sig ^= (sig ^ values) & (smaller - (smaller >> 61))
    return list(_MH_PACK.unpack((sig - _MH_ONES).to_bytes(_MH_PACK.size, "little")))


# Below this many documents the fork + pickle round-trip costs more than the
# signature math it would parallelize; the serial path is identical output.
_MH_PARALLEL_MIN_DOCS = 64


def minhash_sigs(shingle_sets: list, workers: int = 1) -> list:
    """One 128-perm signature per shingle set, in input order. With workers>1
    the per-document signatures compute across a fork pool — each is pure —
    so the result is identical to the serial map either way. The sets are
    inherited copy-on-write by the forked workers; only row indices cross as
    task arguments."""
    if workers <= 1 or len(shingle_sets) < _MH_PARALLEL_MIN_DOCS:
        return [minhash_sig(s) for s in shingle_sets]
    global _FORK_SHINGLE_SETS
    try:
        ctx = multiprocessing.get_context("fork")
        _FORK_SHINGLE_SETS = shingle_sets
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            chunksize = max(1, len(shingle_sets) // (workers * 8))
            return list(pool.map(_fork_minhash_index, range(len(shingle_sets)), chunksize=chunksize))
    except Exception:
        # No usable fork pool (restricted sandbox, spawn-only platform): the
        # serial map is the same computation — degrade, never diverge.
        return [minhash_sig(s) for s in shingle_sets]
    finally:
        _FORK_SHINGLE_SETS = None


# Fork-inherited worker state: with the fork start method, children inherit
# the parent's memory copy-on-write, so the shingle sets cost ZERO pickling —
# only the pair chunk (small int tuples) crosses per task.
_FORK_SHINGLE_SETS: list | None = None
_FORK_THRESHOLD = 0.0


def _verify_pairs_chunk(pairs: list) -> list:
    """Exact-Jaccard verify for candidate pairs against the inherited shingle
    sets. Returns the (a, b) pairs that pass; a pure function of its inputs."""
    shingle_sets = _FORK_SHINGLE_SETS or []
    threshold = _FORK_THRESHOLD
    out = []
    for a, b in pairs:
        sa, sb = shingle_sets[a], shingle_sets[b]
        inter = len(sa & sb)
        if inter and inter / (len(sa) + len(sb) - inter) >= threshold:
            out.append((a, b))
    return out


def _fork_minhash_index(i: int) -> list:
    return minhash_sig(_FORK_SHINGLE_SETS[i])


def _near_dup_pairs(buckets: dict) -> list:
    """Expand each distinct colliding membership once, in band encounter order."""
    memberships = dict.fromkeys(tuple(rows) for rows in buckets.values() if len(rows) > 1)
    pairs = {}
    for members in memberships:
        for pair in combinations(members, 2):
            pairs[pair] = None
    return list(pairs)


def _pair_passes(sa: frozenset, sb: frozenset, threshold: float) -> bool:
    inter = len(sa & sb)
    # len(a|b) == len(a)+len(b)-|a&b|: one set op instead of two.
    return bool(inter) and inter / (len(sa) + len(sb) - inter) >= threshold


def near_dup_drop(shingle_sets: list, threshold: float, *, workers: int = 1,
                  sigs: list | None = None):
    """Return (indices_to_drop, verified_pair_count). LSH bands propose
    candidate pairs; exact Jaccard on the shingle sets verifies them;
    union-find clusters merge so a transitive near-duplicate chain drops
    every member but the earliest one in input order."""
    rows_per_band = _MH_PERMS // _MH_BANDS
    buckets = defaultdict(list)
    if sigs is None:
        sigs = minhash_sigs(shingle_sets, workers)
    else:
        sigs = list(sigs)
    for idx, sig in enumerate(sigs):
        if not shingle_sets[idx]:
            continue
        for start in range(0, _MH_PERMS, rows_per_band):
            key = (start, tuple(sig[start:start + rows_per_band]))
            buckets[key].append(idx)

    parent = list(range(len(shingle_sets)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    verified = 0
    pairs = _near_dup_pairs(buckets)
    if workers > 1 and len(pairs) >= _MH_PARALLEL_MIN_DOCS:
        # Which pairs pass is a pure function of the two shingle sets; union
        # order over the passing set does not change the equivalence classes,
        # so chunked parallel verification merges identically in any order.
        global _FORK_SHINGLE_SETS, _FORK_THRESHOLD
        try:
            ctx = multiprocessing.get_context("fork")
            _FORK_SHINGLE_SETS = shingle_sets
            _FORK_THRESHOLD = threshold
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                chunksize = max(1, len(pairs) // (workers * 8))
                chunks = [pairs[i:i + chunksize]
                          for i in range(0, len(pairs), chunksize)]
                for passed in pool.map(_verify_pairs_chunk, chunks):
                    verified += len(passed)
                    for a, b in passed:
                        union(a, b)
        except Exception:
            verified = _verify_serial(shingle_sets, pairs, threshold, union)
        finally:
            _FORK_SHINGLE_SETS = None
            _FORK_THRESHOLD = 0.0
    else:
        verified = _verify_serial(shingle_sets, pairs, threshold, union)

    drop = {i for i in range(len(sigs)) if find(i) != i}
    return drop, verified


def _verify_serial(shingle_sets: list, pairs: list, threshold: float, union) -> int:
    verified = 0
    for a, b in pairs:
        if _pair_passes(shingle_sets[a], shingle_sets[b], threshold):
            verified += 1
            union(a, b)
    return verified


def eval_row_text(row: dict) -> str:
    """Text of a held-out eval row: messages, prompt/expect probes, flat
    text fields, or the raw row for agent-note shapes."""
    if "messages" in row:
        return " ".join(str(m.get("content", "")) for m in row["messages"])
    parts = [row[k] for k in ("prompt", "expect", "response", "text")
             if isinstance(row.get(k), str) and row[k]]
    if parts:
        return " ".join(parts)
    return json.dumps(row, sort_keys=True)


def eval_ngrams(path: Path, n: int) -> frozenset:
    """All normalized word n-grams across the held-out eval documents."""
    files = ([path] if path.is_file()
             else sorted(path.glob("*.jsonl")) + sorted(path.glob("*.txt")))
    grams = set()
    for f in files:
        if f.suffix == ".txt":
            grams.update(_iter_word_ngrams(norm_text(f.read_text()), n))
            continue
        for line in f.read_text().splitlines():
            if line.strip():
                grams.update(_iter_word_ngrams(
                    norm_text(eval_row_text(json.loads(line))), n))
    return frozenset(grams)


def ngrams_sha256(grams: frozenset) -> str:
    h = hashlib.sha256()
    for g in sorted(grams):
        h.update(repr(g).encode())
        h.update(b"\n")
    return h.hexdigest()


def _load_forge_trace_ingest():
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from selfforge import forge_trace_ingest
    return forge_trace_ingest


def _forge_corpus_dir(corpus_path: Path, *, for_ingest: bool) -> Path | None:
    if for_ingest:
        if corpus_path.is_dir() or (not corpus_path.exists() and corpus_path.suffix != ".jsonl"):
            return corpus_path
        return corpus_path.parent if corpus_path.name == "corpus.jsonl" else None
    if corpus_path.is_dir() and (corpus_path / "corpus.jsonl").is_file():
        return corpus_path
    if corpus_path.is_file() and corpus_path.name == "corpus.jsonl":
        return corpus_path.parent
    return None


def _eval_holdout_files(eval_corpus: str | None) -> list[Path]:
    if not eval_corpus:
        return []
    path = Path(eval_corpus)
    if not path.exists() or path.is_file():
        return [path]
    return sorted(path.glob("*.jsonl")) + sorted(path.glob("*.txt"))


def _run_forge_trace_stage(
    corpus_path: Path,
    forge_traces: list[str],
    eval_corpus: str | None,
) -> tuple[str | None, dict | None]:
    if forge_traces:
        fti = _load_forge_trace_ingest()
        corpus_dir = _forge_corpus_dir(corpus_path, for_ingest=True)
        if corpus_dir is None:
            raise fti.IngestRefused(
                "--forge-traces requires --corpus to be a directory or a corpus.jsonl path"
            )
        report = fti.ingest_traces(
            forge_traces,
            corpus_dir,
            holdouts=_eval_holdout_files(eval_corpus),
        )
        return "forge_trace_ingest", report

    corpus_dir = _forge_corpus_dir(corpus_path, for_ingest=False)
    if corpus_dir is None:
        return None, None
    prov_path = corpus_dir / "provenance.json"
    if not prov_path.is_file():
        return None, None
    fti = _load_forge_trace_ingest()
    try:
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        raise fti.IngestRefused(f"unreadable provenance.json: {exc}") from None
    if not isinstance(prov, dict) or prov.get("schema") != fti.SCHEMA:
        return None, None
    return "forge_trace_provenance", fti.verify_corpus_provenance(corpus_dir)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="file or dir of .jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--forge-traces", action="append", default=[],
                    help="forge-trace-harvest JSONL file or dir (repeatable): "
                         "validate and atomically append passing traces to "
                         "corpus.jsonl + provenance.json before building splits")
    ap.add_argument("--valid-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=10815)
    ap.add_argument("--dedup", choices=("none", "exact", "near"),
                    default="none",
                    help="exact: drop rows whose normalized text sha256 was "
                         "seen before; near: exact + MinHash-LSH near-dedup "
                         "on word shingles")
    ap.add_argument("--jaccard", type=float, default=0.85,
                    help="true Jaccard threshold for near-dedup merge "
                         "(default 0.85); LSH only proposes candidates")
    ap.add_argument("--shingle", type=int, default=5,
                    help="word shingle size for near-dedup Jaccard")
    ap.add_argument("--eval-corpus", default=None,
                    help="held-out eval file/dir (.jsonl/.txt): drop train "
                         "rows sharing any --ngram word n-gram with it")
    ap.add_argument("--ngram", type=int, default=13,
                    help="n-gram size for the decontamination firewall")
    ap.add_argument("--active-params", type=int, default=None,
                    help="trainable/active parameter count; the report "
                         "logs estimated tokens per active param")
    args = ap.parse_args(argv)

    if not 0 < args.jaccard <= 1:
        ap.error("--jaccard must be in (0, 1]")
    if args.shingle < 1 or args.ngram < 1:
        ap.error("--shingle and --ngram must be >= 1")
    # --valid-frac 1.5 sends every record to the valid slice and writes an
    # empty train.jsonl; --valid-frac nan crashes int() below. Both refuse.
    if not 0 <= args.valid_frac < 1:
        ap.error("--valid-frac must be in [0, 1)")

    corpus_path = Path(args.corpus)
    try:
        forge_key, forge_report = _run_forge_trace_stage(
            corpus_path, args.forge_traces, args.eval_corpus)
    except (OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True),
              file=sys.stderr)
        return 44

    out = Path(args.out)
    (out / "mlx").mkdir(parents=True, exist_ok=True)

    records = []
    skipped = 0
    for row in rows_from(corpus_path):
        msgs = row_to_messages(row)
        if msgs is None or len(msgs) < 2:
            skipped += 1
            continue
        records.append((msgs, is_replay(row)))

    # Hygiene runs in input order, before the seeded shuffle: the earliest
    # copy of each document survives and results are run-order-stable.
    exact_dupes = near_dupes = near_pairs = 0
    if args.dedup in ("exact", "near"):
        seen_keys = set()
        kept = []
        for rec in records:
            k = exact_key(rec[0])
            if k in seen_keys:
                exact_dupes += 1
            else:
                seen_keys.add(k)
                kept.append(rec)
        records = kept
    if args.dedup == "near":
        sets = [word_ngrams(doc_text(m), args.shingle) for m, _ in records]
        drop, near_pairs = near_dup_drop(sets, args.jaccard)
        near_dupes = len(drop)
        records = [r for i, r in enumerate(records) if i not in drop]

    eval_grams = frozenset()
    contaminated = 0
    if args.eval_corpus:
        eval_grams = eval_ngrams(Path(args.eval_corpus), args.ngram)
        kept = []
        for rec in records:
            if not eval_grams.isdisjoint(_iter_word_ngrams(doc_text(rec[0]), args.ngram)):
                contaminated += 1
            else:
                kept.append(rec)
        records = kept

    rng = random.Random(args.seed)
    rng.shuffle(records)
    # The valid slice must never consume the training set: max(1, ...) on
    # its own already empties train for a one-record corpus.
    n_valid = min(max(0, len(records) - 1),
                  max(1, int(len(records) * args.valid_frac)))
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
    # Token budget: chars//4 is the house estimate (see gen5_dataset.py
    # LENGTH_BUCKETS); no tokenizer dependency so this stays deterministic.
    chars = sum(len(doc_text(m)) for m, _ in train + valid)
    est_tokens = chars // 4
    report = {
        "source": str(args.corpus),
        "rows_in": sum(1 for _ in rows_from(Path(args.corpus))),
        "skipped": skipped,
        "train_rows": len(train),
        "valid_rows": len(valid),
        "replay_rows": n_replay,
        "replay_frac": n_replay / len(records) if records else 0.0,
        "dedup": {
            "mode": args.dedup,
            "exact_duplicates": exact_dupes,
            "near_duplicates": near_dupes,
            "near_pairs_verified": near_pairs,
            "jaccard_threshold": args.jaccard if args.dedup == "near" else None,
            "shingle": args.shingle if args.dedup == "near" else None,
        },
        "decontamination": {
            "eval_corpus": args.eval_corpus,
            "ngram": args.ngram,
            "eval_grams": len(eval_grams),
            "eval_grams_sha256": ngrams_sha256(eval_grams) if eval_grams else None,
            "contaminated_rows": contaminated,
        },
        "budget": {
            "dataset_chars": chars,
            "est_tokens": est_tokens,
            "active_params": args.active_params,
            "tokens_per_active_param": (
                round(est_tokens / args.active_params, 4)
                if args.active_params else None),
        },
        "files": {str(p.relative_to(out)): sha256_file(p)
                  for p in (train_p, valid_p, mtrain_p)},
    }
    if forge_key is not None:
        report[forge_key] = forge_report
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
