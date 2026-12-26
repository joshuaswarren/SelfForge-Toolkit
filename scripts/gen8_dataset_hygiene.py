#!/usr/bin/env python3
"""Gen-8 training-trace hygiene gate: dedup + benchmark contamination firewall.

One gate for every Gen-8 training corpus — harvested RSI-3 kernel traces
(5060 Ti Triton legs, Apple vulkan/metal legs), SFT/GRPO shard JSONLs, or
message-pair corpora — before it feeds training:

1. **Exact dedup** — sha256 over normalized row text; first copy wins.
2. **Near dedup** — MinHash-LSH over word 5-gram shingles (the
   ``prepare_corpus`` implementation, imported): union-find clusters at
   ``--jaccard`` (default 0.85) drop all but the earliest member.
3. **Contamination firewall** — every surviving row's normalized word
   n-grams (``--n-gram``, default 13, matching the held-out-eval firewall)
   must be disjoint from each benchmark's gram set, and its task ids must
   not collide with a benchmark task id. Benchmarks are declared as
   ``--bench name:path`` (a JSONL file, a directory of them, or .txt), or
   built from the in-repo registries with ``--bench-v5`` (180 public
   tasks) / ``--bench-v5h`` (42 held-out tasks) / ``--bench-apple-heldout``
   (OptBench-Apple: 20 held-out Apple Silicon tasks + 24 architecture
   knowledge items). OptBench-v4 exports and
   the Coding Canary-50 task file arrive the same way — ``--bench
   optbench-v4:v4.jsonl --bench canary-50:canary50.jsonl``.

A contaminated row is never redacted or "cleaned" — it moves to
``quarantine.jsonl`` with its reason, so the clean set stays byte-honest.

Outputs in ``--out-dir``:
    clean.jsonl        rows that pass, input order preserved
    quarantine.jsonl   every dropped row + {"reason": ...}
    report.json        gen8-dataset-hygiene/1 receipt: counts, per-bench
                       hits (row index + matched gram samples + task ids),
                       gram-set sha256s for provenance

Usage:
    python3 scripts/gen8_dataset_hygiene.py \
        --traces traces/spark-5060ti.jsonl traces/16m1mbp.jsonl \
        --bench-v5 --bench-v5h --bench-apple-heldout \
        --bench optbench-v4:benchmarks/v4.jsonl \
        --bench canary-50:benchmarks/coding_canary_50.jsonl \
        --out-dir hygiene/gen8-traces
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_corpus as pc  # noqa: E402 — stdlib only, shared hygiene helpers

SCHEMA = "gen8-dataset-hygiene/1"
DEFAULT_NGRAM = 13
DEFAULT_JACCARD = 0.85
NEAR_SHINGLE_N = 5

# Text-bearing row fields. A row with none of them is checked whole. A row with
# one is checked on these fields alone, so every field that the packager reads
# for a prompt or an answer must be here: a GRPO shard row keeps its answer in
# ``completion``, an Apple trace its baseline in ``baseline_source``, and the
# replay log its chain of thought in ``reasoning_content``.
_TEXT_KEYS = (
    "prompt", "spec", "expect", "response", "text", "title", "summary",
    "prompt_md", "instruction", "problem", "completion",
    "candidate_source", "optimized_code", "source", "code",
    "ref_impl", "bench_impl", "baseline_code", "baseline_source",
    "ref_impl_code", "ref_source", "solution", "reasoning_content",
)
_ID_KEYS = ("task_id", "task", "id")


# ---------------------------------------------------------------------------
# Row text + ids
# ---------------------------------------------------------------------------

def row_text(row: Mapping[str, Any]) -> str:
    """All hygiene-relevant text on a row: messages first, then named text
    fields, then the whole row as fallback so nothing slips through."""
    return pc.norm_text(" ".join(row_docs(row)))


def _leaves(value: Any) -> Iterator[str]:
    """Every key and value as plain text. ``json.dumps`` would escape newlines
    and quotes, and multi-line code would then match nothing."""
    if isinstance(value, Mapping):
        for key in sorted(value):
            yield str(key)
            yield from _leaves(value[key])
    elif isinstance(value, list):
        for item in value:
            yield from _leaves(item)
    else:
        yield str(value)


def _chat_parts(msgs: Sequence[Mapping[str, Any]]) -> Iterator[Any]:
    """What each message says: reasoning, content and tool calls. A tool call's
    id is left out, because it differs between copies of the same chat."""
    for m in msgs:
        yield m.get("reasoning_content")
        yield m.get("content")
        for call in m.get("tool_calls") or ():
            function = call.get("function") or call
            args = function.get("arguments")
            if isinstance(args, str):  # raw harness traces send JSON, which escapes newlines
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            yield function.get("name")
            yield args


def _chat_text(msgs: Sequence[Mapping[str, Any]]) -> str:
    return " ".join(leaf for part in _chat_parts(msgs) if part for leaf in _leaves(part))


def _is_chat(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(m, Mapping) and "role" in m for m in value)


def row_docs(row: Mapping[str, Any]) -> list[str]:
    """Field-granular documents: each text field is its own doc so a short
    leakable field (an 11-word spec) is checkable on its own terms."""
    msgs = row.get("messages")
    parts = [_chat_text(msgs)] if isinstance(msgs, list) else []
    parts += [v for k in _TEXT_KEYS if isinstance(v := row.get(k), str)]
    parts = [p for p in parts if p.strip()] or [" ".join(_leaves(row))]
    # A prompt or an answer can itself be a chat (TRL's conversational rows).
    return parts + [_chat_text(v) for k in _TEXT_KEYS if _is_chat(v := row.get(k))]


def row_ids(row: Mapping[str, Any]) -> frozenset:
    ids = set()
    for k in _ID_KEYS:
        v = row.get(k)
        if isinstance(v, (str, int)) and str(v).strip():
            ids.add(str(v).strip().lower())
    return frozenset(ids)


# ---------------------------------------------------------------------------
# Benchmark side
# ---------------------------------------------------------------------------

def _bench_doc_grams(docs: Sequence[str], n: int) -> tuple[set, list[str]]:
    """Per-doc n-grams plus a short-doc list: a doc under n words can never
    yield an n-gram match, so it is checked by normalized substring instead."""
    grams: set = set()
    short: list[str] = []
    for doc in docs:
        norm = pc.norm_text(doc)
        if not norm:
            continue
        if len(norm.split()) < n:
            short.append(norm)
        else:
            grams |= pc.word_ngrams(norm, n)
    return grams, short


def load_bench(path: str | Path, n: int = DEFAULT_NGRAM) -> dict[str, Any]:
    """A benchmark corpus -> {ids, grams, short_docs, docs} from .jsonl / dir / .txt."""
    p = Path(path)
    files = ([p] if p.is_file()
             else sorted(p.glob("*.jsonl")) + sorted(p.glob("*.txt")))
    if not files:
        raise ValueError(f"benchmark path {p} has no .jsonl/.txt files")
    ids: set[str] = set()
    docs: list[str] = []
    for f in files:
        text = f.read_text()
        if not text.strip():
            raise ValueError(f"benchmark file {f} is empty: it would pass every row")
        if f.suffix == ".txt":
            docs.append(text)
            continue
        for line in text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ids |= row_ids(row)
            docs.extend(row_docs(row))
    grams, short = _bench_doc_grams(docs, n)
    return {"ids": frozenset(ids), "grams": frozenset(grams),
            "short_docs": short, "docs": len(docs)}


def _registry_bench(tasks: Sequence[Any], name: str,
                    n: int = DEFAULT_NGRAM) -> dict[str, Any]:
    """Task objects -> the leak surface: id + spec/ref/bench code, each as its
    own doc so short fields stay checkable. Field-level so non-public splits
    (v5h held-out) are covered too — `to_public_row` would rightly refuse.
    The generated prompt is left out: it is the spec plus boilerplate that every
    OptBench prompt shares, which flagged all public prompts as leaks."""
    ids, docs = set(), []
    for t in tasks:
        ids.add(str(t.task_id).lower())
        docs.extend([t.spec, t.ref_impl, t.bench_impl])
    grams, short = _bench_doc_grams(docs, n)
    return {"ids": frozenset(ids), "grams": frozenset(grams),
            "short_docs": short, "docs": len(docs), "name": name}


def bench_v5(n: int = DEFAULT_NGRAM) -> dict[str, Any]:
    import optbench_v5 as v5
    return _registry_bench(v5.load_tasks_v5(), "optbench-v5", n)


def bench_v5h(n: int = DEFAULT_NGRAM) -> dict[str, Any]:
    import optbench_v5h as v5h
    return _registry_bench(v5h.load_tasks_v5h(), "optbench-v5h", n)


def bench_apple_heldout(n: int = DEFAULT_NGRAM) -> dict[str, Any]:
    """OptBench-Apple leak surface: every task id, spec, reference (shader, MLX,
    Core ML builder and Python twin), generated prompt and knowledge question
    with its options and explanation. The whole split is held out, so all of
    it is firewall surface - the golden answers included."""
    import optbench_apple_heldout as apple
    ids, docs = set(), []
    for t in apple.load_tasks_apple():
        ids.add(str(t.task_id).lower())
        docs.extend([t.spec, t.ref_impl, t.ref_python, apple.task_prompt(t)])
    for k in apple.APPLE_KNOWLEDGE:
        ids.add(str(k["id"]).lower())
        # the question alone is a short doc (substring-matched, so a leaked
        # question is caught); question + options is the n-gram doc. A lone
        # option ("8", "512") is never a doc: it would match any text.
        docs.extend([k["question"], k["question"] + " " + " ".join(k["options"]), k["why"]])
    grams, short = _bench_doc_grams(docs, n)
    return {"ids": frozenset(ids), "grams": frozenset(grams),
            "short_docs": short, "docs": len(docs), "name": "optbench-apple-heldout"}


# ---------------------------------------------------------------------------
# Parallel row prep
#
# Every per-row artifact the gate needs — normalized text, the exact-dedup
# key, the 5-gram shingle set, the 128-perm MinHash signature, the n_gram
# contamination set, and the row ids — is a pure function of the row, so they
# all compute across a fork pool in input order. The serial remainder keeps
# only the order-dependent stages: first-copy-wins dedup selection, LSH
# banding, the verified-pair union-find, and the per-survivor hit assembly.
# ---------------------------------------------------------------------------

class _RowPrep(NamedTuple):
    key: str
    text: str
    shingles: frozenset
    sig: list
    grams: frozenset
    ids: frozenset


def _prep_row(args: tuple[Mapping[str, Any], int, bool]) -> _RowPrep:
    row, n_gram, want_near = args
    text = row_text(row)
    shingles = pc.word_ngrams(text, NEAR_SHINGLE_N) if want_near else frozenset()
    return _RowPrep(
        key=hashlib.sha256(text.encode()).hexdigest(),
        text=text,
        shingles=shingles,
        sig=pc.minhash_sig(shingles) if want_near else [],
        grams=pc.word_ngrams(text, n_gram),
        ids=row_ids(row),
    )


# Fork-inherited input: the row list crosses into workers copy-on-write, so
# only the row index is pickled per task (the _RowPrep results still return
# through the normal result pipe — that direction cannot be inherited).
_FORK_PREP_ROWS: Sequence[Mapping[str, Any]] | None = None
_FORK_PREP_NGRAM = 0
_FORK_PREP_NEAR = True


def _prep_index(i: int) -> _RowPrep:
    return _prep_row((_FORK_PREP_ROWS[i], _FORK_PREP_NGRAM, _FORK_PREP_NEAR))


def _prep_rows(rows: Sequence[Mapping[str, Any]], n_gram: int, workers: int,
               want_near: bool) -> list[_RowPrep]:
    global _FORK_PREP_ROWS, _FORK_PREP_NGRAM, _FORK_PREP_NEAR
    _FORK_PREP_ROWS = rows
    _FORK_PREP_NGRAM = n_gram
    _FORK_PREP_NEAR = want_near
    ctx = multiprocessing.get_context("fork")
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            chunksize = max(1, len(rows) // (workers * 8))
            return list(pool.map(_prep_index, range(len(rows)), chunksize=chunksize))
    except Exception:
        # No usable fork pool (restricted sandbox, spawn-only platform): the
        # serial map is the same computation — degrade, never diverge.
        return [_prep_row((r, n_gram, want_near)) for r in rows]
    finally:
        _FORK_PREP_ROWS = None
        _FORK_PREP_NGRAM = 0
        _FORK_PREP_NEAR = True


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------

def run_hygiene(
    trace_paths: Sequence[Path],
    benches: Mapping[str, Mapping[str, Any]],
    *,
    n_gram: int = DEFAULT_NGRAM,
    jaccard: float = DEFAULT_JACCARD,
    near_dedup: bool = True,
    near_dedup_workers: int = 0,
) -> dict[str, Any]:
    """Dedup + contamination gate over the trace rows. Returns the receipt.

    near_dedup_workers: 0 (default) lets the MinHash signature stage use a
    small fork pool; 1 forces the original serial path. The result is a pure
    function of the input either way — signatures are per-document and order
    is preserved."""
    rows: list[dict[str, Any]] = []
    for p in trace_paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))

    workers = near_dedup_workers if near_dedup_workers > 0 else min(8, (os.cpu_count() or 1))
    # A fork pool pays off only past a few dozen rows; below that the serial
    # per-row computations are identical and cheaper than the spawn + pickle.
    prepped = _prep_rows(rows, n_gram, workers, near_dedup) if workers > 1 and len(rows) >= 64 else None

    # exact dedup — first copy wins
    seen: set[str] = set()
    survivors: list[dict[str, Any]] = []
    exact_dups: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        key = prepped[i].key if prepped else hashlib.sha256(row_text(row).encode()).hexdigest()
        if key in seen:
            exact_dups.append({"index": i, "row": row})
        else:
            seen.add(key)
            survivors.append({"index": i, "row": row})

    # near dedup via MinHash-LSH (prepare_corpus implementation)
    near_dups: list[dict[str, Any]] = []
    verified_pairs = 0
    if near_dedup and len(survivors) > 1:
        if prepped:
            shingles = [prepped[s["index"]].shingles for s in survivors]
            sigs = [prepped[s["index"]].sig for s in survivors]
            drop_idx, verified_pairs = pc.near_dup_drop(shingles, jaccard, sigs=sigs)
        else:
            shingles = [pc.word_ngrams(row_text(s["row"]), NEAR_SHINGLE_N)
                        for s in survivors]
            drop_idx, verified_pairs = pc.near_dup_drop(shingles, jaccard, workers=workers)
        kept = []
        for j, s in enumerate(survivors):
            (near_dups if j in drop_idx else kept).append(s)
        survivors = kept

    # contamination firewall on the deduplicated survivors
    contaminated: list[dict[str, Any]] = []
    clean: list[dict[str, Any]] = []
    bench_hits: dict[str, int] = {name: 0 for name in benches}
    for s in survivors:
        row = s["row"]
        if prepped:
            prep = prepped[s["index"]]
            text, grams, ids = prep.text, prep.grams, prep.ids
        else:
            text = row_text(row)
            grams = pc.word_ngrams(text, n_gram)
            ids = row_ids(row)
        hits = []
        for name, b in benches.items():
            overlap = grams & b["grams"]
            id_hit = sorted(ids & b["ids"])
            short_hit = [d[:80] for d in b.get("short_docs", []) if d in text]
            if overlap or id_hit or short_hit:
                bench_hits[name] += 1
                hits.append({
                    "bench": name,
                    "matched_grams": len(overlap),
                    "sample_grams": [" ".join(g) for g in sorted(overlap)[:3]],
                    "task_id_hit": id_hit,
                    "short_doc_hit": short_hit[:3],
                })
        if hits:
            contaminated.append({"index": s["index"], "row": row,
                                 "reason": "contamination", "hits": hits})
        else:
            clean.append({"index": s["index"], "row": row})

    quarantine = (
        [{"index": d["index"], "row": d["row"], "reason": "exact-duplicate"}
         for d in exact_dups]
        + [{"index": d["index"], "row": d["row"], "reason": "near-duplicate"}
           for d in near_dups]
        + contaminated)

    bench_meta = {
        name: {"docs": b["docs"], "gram_count": len(b["grams"]),
               "task_ids": len(b["ids"]),
               "grams_sha256": pc.ngrams_sha256(b["grams"]),
               "hits": bench_hits[name]}
        for name, b in benches.items()
    }
    return {
        "schema": SCHEMA,
        "traces": [str(p) for p in trace_paths],
        "n_gram": n_gram, "jaccard": jaccard,
        "counts": {
            "input": len(rows),
            "exact_duplicates": len(exact_dups),
            "near_duplicates": len(near_dups),
            "near_dup_pairs_verified": verified_pairs,
            "contaminated": len(contaminated),
            "clean": len(clean),
        },
        "benches": bench_meta,
        "contamination": [
            {"index": c["index"], "task_ids": sorted(row_ids(c["row"])),
             "hits": c["hits"]} for c in contaminated],
        "clean": [c["row"] for c in clean],
        "quarantine": sorted(quarantine, key=lambda q: q["index"]),
    }


def write_outputs(report: Mapping[str, Any], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "clean.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in report["clean"]))
    (out / "quarantine.jsonl").write_text(
        "".join(json.dumps(
            {"reason": q["reason"], "hits": q.get("hits"), "row": q["row"]})
            + "\n" for q in report["quarantine"]))
    receipt = {k: v for k, v in report.items() if k not in ("clean", "quarantine")}
    (out / "report.json").write_text(json.dumps(receipt, indent=2) + "\n")


def _expand(paths: Sequence[str]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        hits = sorted(glob.glob(p))
        if hits:
            out.extend(Path(h) for h in hits)
        else:
            out.append(Path(p))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gen-8 training-trace hygiene gate")
    ap.add_argument("--traces", nargs="+", required=True,
                    help="training-trace JSONL files or globs")
    ap.add_argument("--bench", action="append", default=[], metavar="NAME:PATH",
                    help="benchmark corpus (JSONL file, dir of them, or .txt)")
    ap.add_argument("--bench-v5", action="store_true",
                    help="check against the in-repo OptBench-v5 public registry")
    ap.add_argument("--bench-v5h", action="store_true",
                    help="check against the in-repo OptBench-v5h held-out registry")
    ap.add_argument("--bench-apple-heldout", action="store_true",
                    help="check against the in-repo OptBench-Apple held-out registry "
                         "(20 Apple Silicon tasks + 24 knowledge items)")
    ap.add_argument("--n-gram", type=int, default=DEFAULT_NGRAM)
    ap.add_argument("--jaccard", type=float, default=DEFAULT_JACCARD)
    ap.add_argument("--no-near-dedup", action="store_true",
                    help="exact dedup only — skip the MinHash-LSH pass")
    ap.add_argument("--near-dedup-workers", type=int, default=0,
                    help="MinHash signature pool size (0 = min(8, cpu_count); 1 = serial)")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    benches: dict[str, Mapping[str, Any]] = {}
    if args.bench_v5:
        benches["optbench-v5"] = bench_v5(args.n_gram)
    if args.bench_v5h:
        benches["optbench-v5h"] = bench_v5h(args.n_gram)
    if args.bench_apple_heldout:
        benches["optbench-apple-heldout"] = bench_apple_heldout(args.n_gram)
    for spec in args.bench:
        name, sep, path = spec.partition(":")
        if not sep or not name:
            ap.error(f"--bench must be NAME:PATH, got {spec!r}")
        if name in benches:
            ap.error(f"benchmark {name!r} is given twice")
        benches[name] = load_bench(path, args.n_gram)
    if not benches:
        ap.error("declare at least one --bench/--bench-v5/--bench-v5h/--bench-apple-heldout")

    report = run_hygiene(_expand(args.traces), benches,
                         n_gram=args.n_gram, jaccard=args.jaccard,
                         near_dedup=not args.no_near_dedup,
                         near_dedup_workers=args.near_dedup_workers)
    c = report["counts"]
    if not c["input"]:
        ap.error("no trace rows to check")
    write_outputs(report, args.out_dir)
    print(f"{c['clean']}/{c['input']} clean "
          f"({c['exact_duplicates']} exact dup, {c['near_duplicates']} near dup, "
          f"{c['contaminated']} contaminated) -> {args.out_dir}")
    return 0 if c["contaminated"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
