#!/usr/bin/env python3
"""Checkpoint-trajectory contamination audit for held-out eval documents.

Two independent signals per document:

1. Loss drop. Between consecutive checkpoints, take the document's loss ratio
   and divide it by the median ratio of its category over the same interval
   (medians in log space). A drop of --min-drop (default 5%) or more is flagged.
   The category baseline matters: early in training every loss falls quickly,
   so a raw 5% rule would flag nearly everything.
2. Text overlap. The share of the document's distinct word n-grams that also
   appear in the training text. --min-overlap (default 0.10) or more is flagged.

Either signal excludes a document; the verdict says which one fired. Requiring
both would miss real leaks: training text can be paraphrased or only partly
searched, and a document can be read long before the next checkpoint.

The loss method follows the public description at
https://www.primeintellect.ai/pretraining (INTELLECT-5-mini). That page gives no
overlap threshold; 0.10 is this tool's choice. The report lists every document's
overlap, so another threshold can be applied afterwards.

Limits
- The loss signal cannot see text that was read before the first checkpoint.
- If more than half of a category leaks in the same interval, its median moves
  too and hides the drop.
- A category with fewer than --min-category documents has no usable baseline.
  Its documents are reported as "unscreened", not as clean.
- Every extra checkpoint gives a short, noisy document another chance to cross
  the threshold by accident. Expect some clean documents to be excluded.
- Loss filtering removes text this model found easy. When comparing models,
  score all of them on the same remaining documents.

Inputs (JSONL)
    --losses     {"doc_id": str, "category": str, "checkpoint": int, "loss": float}
                 with one row for every document at every checkpoint
    --eval-docs  {"doc_id": str, "text": str}
    --train      training rows, any shape gen8_dataset_hygiene accepts

Exit status: 0 every document is clean; 1 some are excluded or unscreened;
2 bad input.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from itertools import pairwise
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen8_dataset_hygiene as hygiene  # noqa: E402
import prepare_corpus as pc  # noqa: E402
from pre_rl_coverage_screen import read_jsonl  # noqa: E402

SCHEMA = "checkpoint-contamination-audit/1"
DEFAULT_MIN_DROP = 0.05
DEFAULT_MIN_OVERLAP = 0.10
DEFAULT_MIN_CATEGORY = 5
VERDICTS = ("loss_and_overlap", "loss_only", "overlap_only", "unscreened", "clean")
_EPS = 1e-9  # a drop of exactly the threshold counts, despite float rounding
_LOG_EXP_MAX = 700.0  # math.exp raises OverflowError past ~709.7; clamp below that
_SEED_WORDS = 4  # 4 and 5 were fastest on this repository's text; the result does not depend on it


def load_losses(rows: Iterable[Mapping[str, Any]]) -> tuple[dict[str, dict[int, float]], dict[str, str]]:
    """Long-format loss rows -> ({doc: {checkpoint: loss}}, {doc: category})."""
    losses: dict[str, dict[int, float]] = defaultdict(dict)
    categories: dict[str, str] = {}
    for row in rows:
        doc, cat, step, loss = (row.get(f) for f in ("doc_id", "category", "checkpoint", "loss"))
        if not isinstance(doc, str) or not doc or not isinstance(cat, str) or not cat:
            raise ValueError(f"loss row needs a doc_id and a category: {dict(row)}")
        if type(step) is not int:
            raise ValueError(f"{doc}: checkpoint must be an integer step, got {step!r}")
        if type(loss) not in (int, float):
            raise ValueError(f"{doc}: loss at checkpoint {step} must be finite and > 0, got {loss!r}")
        try:
            loss_f = float(loss)
        except OverflowError:
            # a whole number past the float range overflows isfinite itself;
            # it is refused under the same named error as any other bad loss
            raise ValueError(f"{doc}: loss at checkpoint {step} must be finite and > 0, got {loss!r}") from None
        if not math.isfinite(loss_f) or loss_f <= 0:
            raise ValueError(f"{doc}: loss at checkpoint {step} must be finite and > 0, got {loss!r}")
        if categories.setdefault(doc, cat) != cat:
            raise ValueError(f"{doc}: listed under two categories")
        if step in losses[doc]:
            raise ValueError(f"{doc}: two losses for checkpoint {step}")
        losses[doc][step] = loss_f
    steps = set().union(*losses.values())
    if len(steps) < 2:
        raise ValueError("need losses at two or more checkpoints")
    for doc, by_step in losses.items():
        if missing := steps - by_step.keys():
            # A gap would silently merge two intervals and could hide a drop.
            raise ValueError(f"{doc}: no loss for checkpoints {sorted(missing)}")
    return dict(losses), categories


def loss_drops(losses: Mapping[str, Mapping[int, float]], categories: Mapping[str, str],
               min_category: int = DEFAULT_MIN_CATEGORY) -> dict[str, list[dict[str, Any]] | None]:
    """Per document, the drop against its category for each checkpoint interval.
    None means that the category is too small to give a baseline."""
    members: dict[str, list[str]] = defaultdict(list)
    for doc in losses:
        members[categories[doc]].append(doc)
    out: dict[str, list[dict[str, Any]] | None] = {}
    for docs in members.values():
        if len(docs) < min_category:
            out.update(dict.fromkeys(docs))
            continue
        out.update({d: [] for d in docs})
        for a, b in pairwise(sorted(losses[docs[0]])):
            ratio = {d: losses[d][b] / losses[d][a] for d in docs}
            if bad := {d: r for d, r in ratio.items() if not math.isfinite(r) or r <= 0.0}:
                # both losses are finite and positive, but their quotient left the
                # float range (1e300 -> 5e-324 underflows to 0, 1.0 -> 1e308
                # overflows to inf); the log would crash or lie
                raise ValueError(
                    f"the loss change from checkpoint {a} to {b} overflows the float range "
                    f"for {sorted(bad)}: refuse the receipt instead of a half-audited verdict")
            change = {d: math.log(ratio[d]) for d in docs}
            typical = statistics.median(change.values())
            for d in docs:
                # exp of an interval change past ~709.7 raises OverflowError; the
                # verdict cannot change either way (no drop that negative is ever
                # flagged), so clamp and stay inside the float range
                delta = min(change[d] - typical, _LOG_EXP_MAX)
                out[d].append({"from": a, "to": b, "drop": 1.0 - math.exp(delta)})
    return out


def overlaps(eval_docs: Mapping[str, str], train_docs: Iterable[tuple[str, str]],
             n: int = hygiene.DEFAULT_NGRAM) -> dict[str, dict[str, Any]]:
    """Per eval document, the share of its n-grams found in (source, text) pairs.
    A document shorter than n words is matched whole, on word boundaries."""
    if n < 1:
        raise ValueError(f"n-gram length must be >= 1, got {n}")
    # An n-gram holds exactly one k-word seed that starts at a multiple of n - k + 1.
    # So only training n-grams around a sampled seed from an eval document can match.
    k = min(_SEED_WORDS, n)
    step = n - k + 1
    seeds: set[tuple] = set()
    index: dict[tuple, tuple[str] | list[str]] = {}
    total: dict[str, int] = {}
    short: dict[str, str] = {}
    for doc, text in eval_docs.items():
        norm = pc.norm_text(text)
        if not norm:
            raise ValueError(f"{doc}: empty text")
        grams = pc.word_ngrams(norm, n)
        total[doc] = len(grams)
        words = norm.split()
        if len(words) < n:
            short[doc] = f" {norm} "
        else:
            # Most n-grams have one owner: share its tuple, and make a list only for a second owner.
            owner = (doc,)
            for g in grams:
                docs = index.setdefault(g, owner)
                if docs is not owner:
                    if type(docs) is tuple:
                        docs = index[g] = [*docs]
                    docs.append(doc)
            seeds.update(zip(*(words[j:] for j in range(k)), strict=False))

    found: dict[str, set[tuple]] = defaultdict(set)
    best: dict[str, tuple[int, str]] = {}
    for source, text in train_docs:
        norm = pc.norm_text(text)
        words = norm.split()
        hits = defaultdict(set)
        for at, seed in enumerate(zip(*(words[j::step] for j in range(k)), strict=False)):
            if seed in seeds:
                p = at * step
                for i in range(max(0, p - step + 1), min(p, len(words) - n) + 1):
                    g = tuple(words[i:i + n])
                    for doc in index.get(g, ()):
                        hits[doc].add(g)
        padded = f" {norm} "
        for doc, whole in short.items():
            if whole in padded:
                hits[doc].add((whole,))
        for doc, grams in hits.items():
            found[doc] |= grams
            if len(grams) > best.get(doc, (0, ""))[0]:
                best[doc] = (len(grams), source)
    return {d: {"overlap": len(found[d]) / total[d] if d in found else 0.0,
                "best_source": best[d][1] if d in best else None} for d in eval_docs}


def audit(losses: Mapping[str, Mapping[int, float]], categories: Mapping[str, str],
          eval_docs: Mapping[str, str], train_docs: Iterable[tuple[str, str]], *,
          min_drop: float = DEFAULT_MIN_DROP, min_overlap: float = DEFAULT_MIN_OVERLAP,
          min_category: int = DEFAULT_MIN_CATEGORY, n_gram: int = hygiene.DEFAULT_NGRAM) -> dict[str, Any]:
    """Combine both signals into one verdict per document."""
    if not 0 < min_drop < 1 or not 0 < min_overlap <= 1:
        raise ValueError("min_drop must be in (0, 1) and min_overlap in (0, 1]")
    if min_category < 3:
        raise ValueError("min_category must be >= 3: with fewer, a leaked document sets its own baseline")
    if odd := losses.keys() ^ eval_docs.keys():
        raise ValueError(f"documents without both a loss row and a text: {sorted(odd)[:5]}")
    drops = loss_drops(losses, categories, min_category)
    text = overlaps(eval_docs, train_docs, n_gram)
    documents = {}
    for doc in sorted(losses):
        by_interval = drops[doc]
        flagged = [i for i in by_interval or () if i["drop"] >= min_drop - _EPS]
        copied = text[doc]["overlap"] >= min_overlap - _EPS
        if flagged:
            verdict = "loss_and_overlap" if copied else "loss_only"
        elif copied:
            verdict = "overlap_only"
        else:
            verdict = "unscreened" if by_interval is None else "clean"
        documents[doc] = {
            "category": categories[doc], "verdict": verdict,
            "max_drop": max(i["drop"] for i in by_interval) if by_interval else None,
            "flagged_intervals": flagged, **text[doc],
        }
    tally = Counter(d["verdict"] for d in documents.values())
    return {
        "schema": SCHEMA,
        "settings": {"min_drop": min_drop, "min_overlap": min_overlap,
                     "min_category": min_category, "n_gram": n_gram},
        "checkpoints": sorted(next(iter(losses.values()))),
        "counts": {v: tally[v] for v in VERDICTS},
        "documents": documents,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Flag eval documents the model may have trained on")
    ap.add_argument("--losses", type=Path, required=True)
    ap.add_argument("--eval-docs", type=Path, required=True)
    ap.add_argument("--train", type=Path, nargs="+", required=True)
    ap.add_argument("--min-drop", type=float, default=DEFAULT_MIN_DROP)
    ap.add_argument("--min-overlap", type=float, default=DEFAULT_MIN_OVERLAP)
    ap.add_argument("--min-category", type=int, default=DEFAULT_MIN_CATEGORY)
    ap.add_argument("--n-gram", type=int, default=hygiene.DEFAULT_NGRAM)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        losses, categories = load_losses(read_jsonl(args.losses))
        texts: dict[str, str] = {}
        for row in read_jsonl(args.eval_docs):
            doc, body = row.get("doc_id"), row.get("text")
            if not isinstance(doc, str) or not isinstance(body, str):
                raise ValueError("every eval document needs a string doc_id and text")
            if doc in texts:
                raise ValueError(f"duplicate eval doc_id {doc!r}")
            texts[doc] = body
        train = ((f"{path}#row{i}", part) for path in args.train
                 for i, row in enumerate(read_jsonl(path), 1) for part in hygiene.row_docs(row))
        report = audit(losses, categories, texts, train, min_drop=args.min_drop,
                       min_overlap=args.min_overlap, min_category=args.min_category, n_gram=args.n_gram)
        report["inputs_sha256"] = {str(p): pc.sha256_file(p)
                                   for p in (args.losses, args.eval_docs, *args.train)}
    except (OSError, ValueError) as e:
        ap.error(str(e))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "clean_doc_ids.txt").write_text(
        "".join(f"{d}\n" for d, r in report["documents"].items() if r["verdict"] == "clean"), encoding="utf-8")
    print(", ".join(f"{n} {v}" for v, n in report["counts"].items()) + f" -> {args.out_dir}")
    return 0 if report["counts"]["clean"] == len(report["documents"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
