#!/usr/bin/env python3
"""Leak-free surface-feature logistic baseline for learned critic/reward evals
(Workbook #240).

Any learned critic, reward model or verifier score must beat a trivial
baseline that reads ONLY the candidate text — no label, no gold answer, no
sibling rollouts, nothing the learned model could not also have seen. If a
critic's score cannot beat "how long is the rollout and how does it look",
the eval's claimed gains are the surface features, not the critic.

This script is that bar:

* ``surface_features`` — a fixed, leak-free feature map over raw text:
  lengths, ratios, structure flags. Nothing label- or gold-derived can
  enter here; adding a feature that reads anything but the candidate text
  breaks the contract.
* ``fit_logistic`` — a small stdlib logistic regression (batch gradient
  descent, standardized features, L2). Deterministic: same rows, same
  weights.
* ``evaluate`` — stratified k-fold CV of the baseline over the eval rows,
  and, when the rows carry a ``critic_score``, the same metrics for the
  learned score plus the margin and a pass/fail verdict.

Metrics: AUC (Mann-Whitney rank, threshold-free — the primary bar for a
scalar score), accuracy at the 0.5 threshold, and log-loss.

Usage:
    python3 scripts/critic_baseline_check.py --input eval_rows.jsonl \
        --text-field response --label-field solved --score-field critic_score \
        --json receipts/critic_baseline.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA = "critic-surface-baseline/1"
FEATURE_NAMES = (
    "char_len", "word_len", "line_count", "avg_word_len", "max_word_len",
    "digit_ratio", "upper_ratio", "punct_ratio", "space_ratio",
    "unique_word_ratio", "code_fence", "question_marks", "newline_ratio",
    "repeated_line_ratio",
)
_WORD_RE = re.compile(r"\w+")


# ---------------------------------------------------------------------------
# Leak-free surface features — ONLY the candidate text may enter this map.
# ---------------------------------------------------------------------------

def surface_features(text: str) -> dict[str, float]:
    """A fixed surface description of ``text``. Leak-free by construction:
    every entry is computable from the text alone."""
    words = _WORD_RE.findall(text)
    n_chars = max(1, len(text))
    n_words = len(words)
    lines = text.split("\n")
    alpha = [c for c in text if c.isalpha()]
    return {
        "char_len": float(len(text)),
        "word_len": float(n_words),
        "line_count": float(len(lines)),
        "avg_word_len": (sum(len(w) for w in words) / n_words) if n_words else 0.0,
        "max_word_len": float(max((len(w) for w in words), default=0)),
        "digit_ratio": sum(c.isdigit() for c in text) / n_chars,
        "upper_ratio": (sum(c.isupper() for c in alpha) / len(alpha)) if alpha else 0.0,
        "punct_ratio": sum(not c.isalnum() and not c.isspace() for c in text) / n_chars,
        "space_ratio": sum(c.isspace() for c in text) / n_chars,
        "unique_word_ratio": (len({w.lower() for w in words}) / n_words) if n_words else 0.0,
        "code_fence": 1.0 if "```" in text else 0.0,
        "question_marks": float(text.count("?")),
        "newline_ratio": text.count("\n") / n_chars,
        "repeated_line_ratio": (
            1.0 - len(set(lines)) / len(lines)) if len(lines) > 1 else 0.0,
    }


# ---------------------------------------------------------------------------
# Stdlib logistic regression — standardized features, batch GD, deterministic.
# ---------------------------------------------------------------------------

def _standardize(X: list[list[float]]) -> tuple[list[list[float]], list[float], list[float]]:
    if not X:
        return [], [0.0] * len(FEATURE_NAMES), [1.0] * len(FEATURE_NAMES)
    n, d = len(X), len(X[0])
    mean = [sum(row[j] for row in X) / n for j in range(d)]
    std = [max(1e-9, math.sqrt(sum((row[j] - mean[j]) ** 2 for row in X) / n))
           for j in range(d)]
    return [[(row[j] - mean[j]) / std[j] for j in range(d)] for row in X], mean, std


def _sigmoid(z: float) -> float:
    """1/(1+e^-z): exp is only ever called on a non-positive argument, so a
    standardized feature far from the training set saturates instead of
    raising OverflowError."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def fit_logistic(X: list[list[float]], y: list[int], *,
                 epochs: int = 400, lr: float = 0.5,
                 l2: float = 1e-3) -> tuple[list[float], float, list[float], list[float]]:
    """Batch gradient descent on standardized features. Returns
    (weights, bias, mean, std) so callers can re-standardize held-out rows."""
    Xs, mean, std = _standardize(X)
    d = len(X[0]) if X else len(mean)
    w = [0.0] * d
    b = 0.0
    n = max(1, len(Xs))
    for _ in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for row, yi in zip(Xs, y):
            p = _sigmoid(sum(wj * xj for wj, xj in zip(w, row)) + b)
            err = p - yi
            for j in range(d):
                gw[j] += err * row[j]
            gb += err
        for j in range(d):
            w[j] -= lr * (gw[j] / n + l2 * w[j])
        b -= lr * gb / n
    return w, b, mean, std


def _feature_vector(feats: dict[str, float]) -> list[float]:
    """One design-matrix row for an already-computed feature map."""
    return [feats[n] for n in FEATURE_NAMES]


def _predict_from_features(feature_maps, w: list[float], b: float,
                           mean: list[float], std: list[float]) -> list[float]:
    out = []
    for feats in feature_maps:
        x = [(feats[FEATURE_NAMES[j]] - mean[j]) / std[j] for j in range(len(FEATURE_NAMES))]
        z = sum(wj * xj for wj, xj in zip(w, x)) + b
        out.append(_sigmoid(z))
    return out


def predict_proba(texts: list[str], w: list[float], b: float,
                  mean: list[float], std: list[float]) -> list[float]:
    return _predict_from_features([surface_features(t) for t in texts], w, b, mean, std)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def auc(scores: list[float], labels: list[int]) -> float | None:
    """Mann-Whitney AUC; None when one class is absent (AUC undefined)."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = ties = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                ties += 1.0
    return (wins + 0.5 * ties) / (len(pos) * len(neg))


def accuracy(scores: list[float], labels: list[int], threshold: float = 0.5) -> float:
    if not labels:
        return 0.0
    return sum(1 for s, y in zip(scores, labels) if (s >= threshold) == bool(y)) / len(labels)


def logloss(scores: list[float], labels: list[int]) -> float:
    if not labels:
        return 0.0
    eps = 1e-9
    return -sum(
        y * math.log(min(1 - eps, max(eps, s)))
        + (1 - y) * math.log(min(1 - eps, max(eps, 1 - s)))
        for s, y in zip(scores, labels)
    ) / len(labels)


def _metrics(scores: list[float], labels: list[int]) -> dict[str, Any]:
    return {"n": len(labels), "auc": auc(scores, labels),
            "accuracy": round(accuracy(scores, labels), 4),
            "logloss": round(logloss(scores, labels), 4)}


# ---------------------------------------------------------------------------
# Evaluation — stratified k-fold CV for the baseline, direct for the learned.
# ---------------------------------------------------------------------------

def _stratified_folds(labels: list[int], k: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    pos = [i for i, y in enumerate(labels) if y == 1]
    neg = [i for i, y in enumerate(labels) if y == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    folds = [[] for _ in range(k)]
    for pool in (pos, neg):
        for i, idx in enumerate(pool):
            folds[i % k].append(idx)
    return folds


def _finite_score(value: Any) -> float:
    """A learned critic score must be a finite number. Infinity wins every AUC
    comparison (sp > sn for every sn), so it cannot pass through as a perfect
    score; a row it poisons is malformed input, not a measurement."""
    try:
        s = float(value)
    except (TypeError, ValueError, OverflowError):
        s = math.nan
    if not math.isfinite(s):
        raise ValueError(f"critic_score must be a finite number, got {value!r}")
    return s


def evaluate(rows: list[dict[str, Any]], *, text_field: str = "text",
             label_field: str = "label", score_field: str = "critic_score",
             folds: int = 5, seed: int = 0,
             min_margin: float = 0.0) -> dict[str, Any]:
    """CV baseline over ``rows`` plus the learned-score comparison."""
    texts: list[str] = []
    labels: list[int] = []
    if any(score_field in r for r in rows) and not all(score_field in r for r in rows):
        raise ValueError(f"score field {score_field!r} is present on some rows only")
    learned: list[float] | None = [] if any(score_field in r for r in rows) else None
    for r in rows:
        if text_field not in r or label_field not in r:
            raise ValueError(f"row missing {text_field!r}/{label_field!r}: {sorted(r)}")
        texts.append(str(r[text_field]))
        labels.append(1 if r[label_field] else 0)
        if learned is not None:
            learned.append(_finite_score(r[score_field]))
    if len(rows) < 2:
        raise ValueError("need at least 2 rows for a baseline")

    k = max(2, min(folds, min(sum(labels), len(labels) - sum(labels)) or folds))
    k = max(2, min(k, len(labels)))
    fold_idx = _stratified_folds(labels, k, seed)
    # One feature pass per row: the folds below reuse it instead of re-scanning
    # the whole text for every fold a row trains in.
    feats = [surface_features(t) for t in texts]
    oof = [0.0] * len(texts)  # out-of-fold baseline scores — no row sees itself
    for held in fold_idx:
        held_set = set(held)
        train = [i for i in range(len(texts)) if i not in held_set]
        X = [_feature_vector(feats[i]) for i in train]
        w, b, mean, std = fit_logistic(X, [labels[i] for i in train])
        for i, p in zip(held, _predict_from_features([feats[i] for i in held], w, b, mean, std)):
            oof[i] = p

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "features": list(FEATURE_NAMES),
        "folds": k,
        "baseline": _metrics(oof, labels),
    }
    if learned is not None:
        lm = _metrics(learned, labels)
        b_auc, l_auc = report["baseline"]["auc"], lm["auc"]
        margin = round(l_auc - b_auc, 4) if (l_auc is not None and b_auc is not None) else None
        report["learned"] = lm
        report["margin_auc"] = margin
        report["verdict"] = ("insufficient_data" if margin is None
                             else "beats_baseline" if margin > min_margin
                             else "fails_baseline")
    else:
        report["verdict"] = "baseline_only"
    return report


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Leak-free surface-feature logistic baseline vs a learned critic score")
    ap.add_argument("--input", type=Path, required=True,
                    help="JSONL eval rows: text + label (+ optional learned score)")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--label-field", default="label")
    ap.add_argument("--score-field", default="critic_score",
                    help="learned critic/reward score column; absent = baseline-only report")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-margin", type=float, default=0.0,
                    help="required learned-minus-baseline AUC margin for beats_baseline")
    ap.add_argument("--json", type=Path, help="write the report here")
    a = ap.parse_args(argv)

    try:
        report = evaluate(load_rows(a.input), text_field=a.text_field,
                          label_field=a.label_field, score_field=a.score_field,
                          folds=a.folds, seed=a.seed, min_margin=a.min_margin)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["verdict"] in ("beats_baseline", "baseline_only") else 1


if __name__ == "__main__":
    raise SystemExit(main())
