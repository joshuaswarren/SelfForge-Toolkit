#!/usr/bin/env python3
"""Gen-8 training-trace hygiene gate: dedup + benchmark contamination firewall.

One gate for every Gen-8 training corpus — harvested RSI-3 kernel traces
(5060 Ti Triton legs, Apple vulkan/metal legs), SFT/GRPO shard JSONLs, or
message-pair corpora — before it feeds training:

1. **Exact dedup** — quarantine tag-only replies first, then keep the
   first copy by sha256 over normalized row text.
2. **Near dedup** — collapse renamed Python functions in otherwise identical
   examples, then apply MinHash-LSH over word 5-gram shingles (the
   ``prepare_corpus`` implementation, imported): union-find clusters at
   ``--jaccard`` (default 0.85) drop all but the earliest member.
3. **Contamination firewall** — every surviving row's normalized word
   n-grams (``--n-gram``, default 13, matching the held-out-eval firewall)
   must be disjoint from each benchmark's gram set, and its task ids must
   not collide with a benchmark task id. Check nested code against indexed
   references by normalized AST and token similarity, even with near dedup off.
   The CLI always protects OptBench-v5h, OptBench-Apple and the frozen
   held-out math split (``scripts/heldout_math.py``, 56 tasks). Add public
   OptBench-v5 tasks with ``--bench-v5`` or other benchmarks with
   ``--bench name:path`` (a JSONL file, a directory of them, or .txt).
   OptBench-v4 exports and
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
import re
import sys
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen8_code_similarity as code  # noqa: E402
import prepare_corpus as pc  # noqa: E402 — stdlib only, shared hygiene helpers

SCHEMA = "gen8-dataset-hygiene/1"
DEFAULT_NGRAM = 13
DEFAULT_JACCARD = 0.85
NEAR_SHINGLE_N = 5

# Dedup uses training fields in stable order. The firewall also checks nested metadata.
_TEXT_KEYS = (
    "prompt", "spec", "expect", "response", "text", "title", "summary",
    "prompt_md", "instruction", "problem", "completion",
    "candidate_source", "optimized_code", "source", "code",
    "ref_impl", "bench_impl", "baseline_code", "baseline_source",
    "ref_impl_code", "ref_source", "solution", "reasoning_content",
    "ref_python", "python_twin", "chosen", "rejected", "output", "answer",
)
_ID_KEYS = ("task_id", "task", "id")
_HELDOUT_ID = re.compile(r"(?:v5-hld|apl-hld|apl-knw)-\d+")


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


def _chat_text(msgs: Sequence[Mapping[str, Any]], normalize_code: bool) -> str:
    parts = (leaf for part in _chat_parts(msgs) if part for leaf in _leaves(part))
    return " ".join(map(code.normalized, parts) if normalize_code else parts)


def _is_chat(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(m, Mapping) and "role" in m for m in value)


def row_docs(row: Mapping[str, Any], *, normalize_code: bool = False) -> list[str]:
    """Field-granular documents: each text field is its own doc so a short
    leakable field (an 11-word spec) is checkable on its own terms."""
    msgs = row.get("messages")
    parts = [_chat_text(msgs, normalize_code)] if isinstance(msgs, list) else []
    for key in _TEXT_KEYS:
        if key not in row:
            continue
        value = row[key]
        if isinstance(value, str):
            parts.append(code.normalized(value) if normalize_code else value)
        elif isinstance(value, Mapping):
            leaves = _leaves(value)
            parts.append(" ".join(map(code.normalized, leaves) if normalize_code else leaves))
        elif _is_chat(value):
            parts.append(_chat_text(value, normalize_code))
    return [p for p in parts if p.strip()] or [" ".join(_leaves(row))]


def row_ids(row: Mapping[str, Any]) -> frozenset:
    def collect(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if k in _ID_KEYS and isinstance(v, (str, int)) and str(v).strip():
                    yield str(v).strip().lower()
                elif isinstance(v, (dict, list)):
                    yield from collect(v)
        elif isinstance(value, list):
            for v in value:
                yield from collect(v)

    return frozenset(collect(row))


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


def _benchmark(ids, docs, n):
    grams, short = _bench_doc_grams(docs, n)
    return {"ids": frozenset(ids), "grams": frozenset(grams), "short_docs": short,
            "docs": len(docs), "code": code.CodeIndex(docs), "grams_sha256": pc.ngrams_sha256(grams)}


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
    return _benchmark(ids, docs, n)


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
    return {**_benchmark(ids, docs, n), "name": name}


def bench_v5(n: int = DEFAULT_NGRAM) -> dict[str, Any]:
    import optbench_v5 as v5
    return _registry_bench(v5.load_tasks_v5(), "optbench-v5", n)


def bench_v5h(n: int = DEFAULT_NGRAM) -> dict[str, Any]:
    import optbench_v5h as v5h
    return {**_registry_bench(v5h.load_tasks_v5h(), "optbench-v5h", n),
            "split": v5h.HELDOUT_SPLIT, "prefixes": ("v5-hld-",)}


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
    return {**_benchmark(ids, docs, n), "name": "optbench-apple-heldout",
            "split": apple.APPLE_SPLIT, "prefixes": ("apl-hld-", "apl-knw-")}


def bench_heldout_math(n: int = DEFAULT_NGRAM) -> dict[str, Any]:
    """Frozen held-out math split leak surface: every task id and statement.

    The statement plus the answer-form line ``to_prompt`` appends is the doc. A
    bare result ("3350", "5/16") is deliberately *not* a doc of its own -- an
    integer that short matches any trace that happens to contain it -- while a
    statement restated with its answer still trips the n-gram check."""
    import heldout_math as hmath
    ids, docs = set(), []
    for t in hmath.load_heldout_math():
        ids.add(t.task_id.lower())
        docs.extend([t.statement, t.to_prompt()])
    return {**_benchmark(ids, docs, n), "name": "heldout-math",
            "split": hmath.SPLIT, "prefixes": (hmath.TASK_ID_PREFIX,)}


@lru_cache(maxsize=2)
def heldout_benches(n: int = DEFAULT_NGRAM) -> dict[str, dict[str, Any]]:
    return {"optbench-v5h": bench_v5h(n), "optbench-apple-heldout": bench_apple_heldout(n),
            "heldout-math": bench_heldout_math(n)}


# ---------------------------------------------------------------------------
# Parallel row prep
#
# Prepare only distinct rows. The fork pool preserves their original order.
# ---------------------------------------------------------------------------

class _RowPrep(NamedTuple):
    text: str
    shingles: frozenset
    sig: list
    grams: frozenset
    ids: frozenset
    ast_key: bytes | None
    sources: tuple[str, ...]


def _prep_row(args: tuple[Mapping[str, Any], int, bool], *, sign: bool = True) -> _RowPrep:
    row, n_gram, want_near = args
    text = row_text(row)
    shingles = pc.word_ngrams(text, NEAR_SHINGLE_N) if want_near else frozenset()
    ast_key = None
    if want_near and "def " in text:
        normalized = pc.norm_text(" ".join(row_docs(row, normalize_code=True)))
        ast_key = hashlib.sha256(normalized.encode()).digest()
    docs = dict.fromkeys(unicodedata.normalize("NFKC", s) for s in code.strings(row))
    extra = [s for doc in docs if (s := pc.norm_text(doc)) and s not in text]
    if extra:
        text += " " + " ".join(extra)
    return _RowPrep(
        text=text,
        shingles=shingles,
        sig=pc.minhash_sig(shingles) if want_near and sign else [],
        grams=pc.word_ngrams(text, n_gram),
        ids=row_ids(row),
        ast_key=ast_key,
        sources=code.sources(docs),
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
    try:
        ctx = multiprocessing.get_context("fork")
        _FORK_PREP_ROWS = rows
        _FORK_PREP_NGRAM = n_gram
        _FORK_PREP_NEAR = want_near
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

def contamination_hits(row, benches, n_gram=DEFAULT_NGRAM, prep=None):
    """Screen every string, including fields beside a recognized training field."""
    if prep is None:
        prep = _prep_row((row, n_gram, False))
    reserved = _HELDOUT_ID.findall(prep.text)
    hits = []
    for name, bench in benches.items():
        overlap = prep.grams & bench["grams"]
        ids = set(prep.ids & bench["ids"])
        if prefixes := bench.get("prefixes"):
            ids.update(task for task in reserved if task.startswith(prefixes))
        id_hit = sorted(ids)
        short_hit = [d[:80] for d in bench.get("short_docs", []) if d in prep.text]
        split = bench.get("split")
        split_hit = split and split in prep.text
        match = bench["code"].match(prep.sources) if prep.sources and "code" in bench else None
        if overlap or id_hit or short_hit or split_hit or match:
            hit = {"bench": name, "matched_grams": len(overlap),
                   "sample_grams": [" ".join(g) for g in sorted(overlap)[:3]],
                   "task_id_hit": id_hit, "short_doc_hit": short_hit[:3]}
            if match:
                hit["code_match"] = match
            if split_hit:
                hit["split"] = split
            hits.append(hit)
    return hits


def _think_tags_only(row: Mapping[str, Any]) -> bool:
    """Template routing and EOS tokens can make an empty target pass token floors."""
    messages = row.get("messages")
    if not messages or not _is_chat(messages):
        return False
    last = messages[-1]
    content = last.get("content")
    return (last["role"] == "assistant" and isinstance(content, str)
            and not (last.get("tool_calls") or last.get("reasoning_content") or last.get("reasoning"))
            and re.fullmatch(r"(?:</?think>\s*)+", content.strip()) is not None)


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

    near_dedup_workers: 0 (default) auto-selects a small fork pool for row
    preparation and candidate verification; 1 forces serial execution.
    Both paths preserve input order and produce the same report."""
    workers = near_dedup_workers if near_dedup_workers > 0 else min(8, (os.cpu_count() or 1))
    seen: set[bytes] = set()
    distinct: list[dict[str, Any]] = []
    exact_dups: list[dict[str, Any]] = []
    tags_only: list[dict[str, Any]] = []
    total = 0
    for p in trace_paths:
        with Path(p).open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                item = {"index": total, "row": row}
                total += 1
                if _think_tags_only(row):
                    tags_only.append({**item, "reason": "think-tags-only"})
                    continue
                key = hashlib.sha256(row_text(row).encode()).digest()
                (exact_dups if key in seen else distinct).append(item)
                seen.add(key)

    parallel = workers > 1 and len(distinct) >= 64
    if parallel:
        prepared = _prep_rows([s["row"] for s in distinct], n_gram, workers, near_dedup)
    else:
        prepared = [_prep_row((s["row"], n_gram, near_dedup), sign=False) for s in distinct]
    canonical: set[bytes] = set()
    survivors: list[dict[str, Any]] = []
    ast_dups: list[dict[str, Any]] = []
    for item, prep in zip(distinct, prepared):
        if prep.ast_key is not None:
            if prep.ast_key in canonical:
                ast_dups.append(item)
                continue
            canonical.add(prep.ast_key)
        item["prep"] = prep
        survivors.append(item)

    drop_idx: set[int] = set()
    verified_pairs = 0
    if near_dedup and len(survivors) > 1:
        shingles = [s["prep"].shingles for s in survivors]
        options = {"sigs": [s["prep"].sig for s in survivors]} if parallel else {}
        drop_idx, verified_pairs = pc.near_dup_drop(shingles, jaccard, workers=workers, **options)

    near_dups: list[dict[str, Any]] = []
    contaminated: list[dict[str, Any]] = []
    clean: list[dict[str, Any]] = []
    bench_hits: dict[str, int] = {name: 0 for name in benches}
    for j, s in enumerate(survivors):
        if j in drop_idx:
            near_dups.append(s)
            continue
        row = s["row"]
        hits = contamination_hits(row, benches, n_gram, s["prep"])
        if hits:
            for hit in hits:
                bench_hits[hit["bench"]] += 1
            contaminated.append({"index": s["index"], "row": row,
                                 "reason": "contamination", "hits": hits})
        else:
            clean.append({"index": s["index"], "row": row})

    quarantine = (
        [{"index": d["index"], "row": d["row"], "reason": "exact-duplicate"}
         for d in exact_dups]
        + [{"index": d["index"], "row": d["row"], "reason": "ast-duplicate"}
           for d in ast_dups]
        + [{"index": d["index"], "row": d["row"], "reason": "near-duplicate"}
           for d in near_dups]
        + tags_only + contaminated)

    bench_meta = {
        name: {"docs": b["docs"], "gram_count": len(b["grams"]),
               "task_ids": len(b["ids"]),
               "grams_sha256": b.get("grams_sha256") or pc.ngrams_sha256(b["grams"]),
               "hits": bench_hits[name]}
        for name, b in benches.items()
    }
    return {
        "schema": SCHEMA,
        "traces": [str(p) for p in trace_paths],
        "n_gram": n_gram, "jaccard": jaccard,
        "counts": {
            "input": total,
            "think_tags_only": len(tags_only),
            "exact_duplicates": len(exact_dups),
            "ast_duplicates": len(ast_dups),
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
    ap.add_argument("--bench-v5h", "--bench-apple-heldout", action="store_true",
                    help="check both held-out registries (always enabled)")
    ap.add_argument("--fp8-parity", nargs=2, type=Path, metavar=("M6", "BLACKWELL"),
                    help="require bitwise paired FP8 JSONL and protect both sets of eval cases")
    ap.add_argument("--n-gram", type=int, default=DEFAULT_NGRAM)
    ap.add_argument("--jaccard", type=float, default=DEFAULT_JACCARD)
    ap.add_argument("--no-near-dedup", action="store_true",
                    help="skip AST and MinHash deduplication, but still check holdout similarity")
    ap.add_argument("--near-dedup-workers", type=int, default=0,
                    help="MinHash signature pool size (0 = min(8, cpu_count); 1 = serial)")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    if args.n_gram < 1 or not 0 < args.jaccard <= 1:
        ap.error("expected positive --n-gram and 0 < --jaccard <= 1")
    benches: dict[str, Mapping[str, Any]] = heldout_benches(args.n_gram).copy()
    if args.bench_v5:
        benches["optbench-v5"] = bench_v5(args.n_gram)
    if args.fp8_parity:
        from gen8_fp8_parity import paired_rows
        try:
            paired = paired_rows(*args.fp8_parity)
        except (OSError, ValueError) as error:
            ap.error(str(error))
        benches["fp8-parity"] = _benchmark(
            {r["task_id"].strip().lower() for r in paired},
            [doc for row in paired for doc in row_docs(row)], args.n_gram)
    for spec in args.bench:
        name, sep, path = spec.partition(":")
        if not sep or not name:
            ap.error(f"--bench must be NAME:PATH, got {spec!r}")
        if name in benches:
            ap.error(f"benchmark {name!r} is given twice")
        benches[name] = load_bench(path, args.n_gram)

    report = run_hygiene(_expand(args.traces), benches,
                         n_gram=args.n_gram, jaccard=args.jaccard,
                         near_dedup=not args.no_near_dedup,
                         near_dedup_workers=args.near_dedup_workers)
    if args.fp8_parity:
        report["fp8_parity"] = {"matched": len(benches["fp8-parity"]["ids"])}
    c = report["counts"]
    if not c["input"]:
        ap.error("no trace rows to check")
    write_outputs(report, args.out_dir)
    print(f"{c['clean']}/{c['input']} clean "
          f"({c['exact_duplicates']} exact dup, {c['ast_duplicates']} AST dup, {c['near_duplicates']} near dup, "
          f"{c['think_tags_only']} tag-only, {c['contaminated']} contaminated) -> {args.out_dir}")
    return 0 if c["contaminated"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
