"""Leak-free surface-feature logistic baseline for critic evals (Workbook #240)."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import critic_baseline_check as cb  # noqa: E402


def test_surface_features_use_only_the_text():
    f = cb.surface_features("```py\nx = 1\n```\nWhat?")
    assert f["code_fence"] == 1.0
    assert f["question_marks"] == 1.0
    assert f["char_len"] == len("```py\nx = 1\n```\nWhat?")
    assert set(f) == set(cb.FEATURE_NAMES)  # fixed map — nothing label-shaped


def test_logistic_learns_a_separable_signal():
    rng = random.Random(0)
    X = [[float(rng.random() > 0.5), rng.random()] for _ in range(60)]
    y = [int(row[0] > 0.5) for row in X]
    # names must align with FEATURE_NAMES length — pad to the real arity
    X = [row + [0.0] * (len(cb.FEATURE_NAMES) - 2) for row in X]
    w, b, mean, std = cb.fit_logistic(X, y, epochs=300, lr=0.5)
    preds = []
    for row in X:
        xs = [(row[j] - mean[j]) / std[j] for j in range(len(row))]
        z = sum(wj * xj for wj, xj in zip(w, xs)) + b
        preds.append(1.0 / (1.0 + pow(2.718281828, -z)))
    assert cb.accuracy(preds, y) > 0.9


def test_auc_perfect_random_and_undefined():
    assert cb.auc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert cb.auc([0.1, 0.9, 0.8, 0.2], [1, 1, 0, 0]) == 0.5
    assert cb.auc([0.5, 0.6], [1, 1]) is None  # single class


def _surface_correlated_rows(n=80, seed=0):
    """Labels correlated with a surface feature (long text = solved) so the
    baseline should score well; the leak-free check is that this bar exists."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        label = i % 2
        text = ("x " * (200 if label else 5)) + f"row{i}"
        rows.append({"text": text, "label": label})
    rng.shuffle(rows)
    return rows


def test_baseline_catches_surface_correlated_labels():
    rep = cb.evaluate(_surface_correlated_rows(), folds=4)
    assert rep["baseline"]["auc"] is not None
    assert rep["baseline"]["auc"] > 0.95  # the trivial model sees the leak


def test_learned_score_margin_verdicts():
    rows = _surface_correlated_rows(40)
    for r in rows:  # a learned score no better than the surface leak
        r["critic_score"] = 1.0 if len(r["text"]) > 100 else 0.0
    rep = cb.evaluate(rows, folds=4, min_margin=0.01)
    assert rep["learned"]["auc"] == 1.0
    # both saturate — no margin, so the critic FAILS the bar
    assert rep["verdict"] == "fails_baseline"


def test_baseline_only_report_when_no_score_field():
    rep = cb.evaluate(_surface_correlated_rows(30), folds=3)
    assert rep["verdict"] == "baseline_only"
    assert "learned" not in rep


def test_evaluate_rejects_missing_fields_and_tiny_input():
    with pytest.raises(ValueError):
        cb.evaluate([{"text": "only"}])
    with pytest.raises(ValueError):
        cb.evaluate([{"text": "a", "label": 1}])


def test_cli_exit_codes(tmp_path):
    rows = _surface_correlated_rows(30)
    p = tmp_path / "rows.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    assert cb.main(["--input", str(p)]) == 0            # baseline_only
    for r in rows:
        r["critic_score"] = 0.5                        # flat score = no margin
    p.write_text("\n".join(json.dumps(r) for r in rows))
    assert cb.main(["--input", str(p), "--min-margin", "0.05"]) == 1


def test_sigmoid_saturates_instead_of_overflowing():
    # std floors at 1e-9, so a held-out row far outside the training range
    # gives |z| >> 709 and a bare math.exp(-z) raises OverflowError.
    assert cb._sigmoid(1e18) == 1.0
    assert cb._sigmoid(-1e18) == 0.0
    probs = cb.predict_proba(["x " * 10_000_000], [1.0] * len(cb.FEATURE_NAMES), 0.0,
                             [0.0] * len(cb.FEATURE_NAMES), [1e-9] * len(cb.FEATURE_NAMES))
    assert probs == [1.0]  # z ~ +1e16 saturates at 1, not OverflowError


def test_predict_proba_far_from_training_distribution_no_crash():
    # uniform training features -> std = 1e-9 -> a 10M-char text is ~1e16 stddevs out
    X = [[0.0] * len(cb.FEATURE_NAMES) for _ in range(10)]
    y = [i % 2 for i in range(10)]
    w, b, mean, std = cb.fit_logistic(X, y, epochs=10)
    probs = cb.predict_proba(["x " * 10_000_000], w, b, mean, std)
    assert len(probs) == 1 and 0.0 <= probs[0] <= 1.0


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan"),
                                 10 ** 400, "not-a-score", [1]])
def test_non_finite_learned_score_is_refused_not_scored(bad):
    # Infinity would win every AUC comparison and claim beats_baseline; NaN and
    # out-of-float-range values are not measurements either. The row is refused.
    rows = _surface_correlated_rows(10)
    for r in rows:
        r["critic_score"] = 0.5
    rows[3]["critic_score"] = bad
    with pytest.raises(ValueError):
        cb.evaluate(rows)


def test_cli_refuses_a_poisoned_score_with_exit_2(tmp_path):
    rows = _surface_correlated_rows(10)
    for r in rows:
        r["critic_score"] = 0.5
    rows[0]["critic_score"] = float("inf")
    p = tmp_path / "rows.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    assert cb.main(["--input", str(p)]) == 2  # refused, never "beats_baseline"


def test_finite_scores_still_evaluate():
    rows = _surface_correlated_rows(10)
    for r in rows:
        r["critic_score"] = 1.0 if len(r["text"]) > 100 else 0.0
    rep = cb.evaluate(rows, folds=2)
    assert rep["learned"]["auc"] == 1.0


def _reference_oof(rows, folds, seed):
    """The per-fold path this change replaced: features recomputed in every fold."""
    texts = [str(r["text"]) for r in rows]
    labels = [1 if r["label"] else 0 for r in rows]
    k = max(2, min(folds, min(sum(labels), len(labels) - sum(labels)) or folds))
    k = max(2, min(k, len(labels)))
    oof = [0.0] * len(texts)
    for held in cb._stratified_folds(labels, k, seed):
        train = [i for i in range(len(texts)) if i not in set(held)]
        X = [[cb.surface_features(texts[i])[n] for n in cb.FEATURE_NAMES] for i in train]
        w, b, mean, std = cb.fit_logistic(X, [labels[i] for i in train])
        for i, p in zip(held, cb.predict_proba([texts[i] for i in held], w, b, mean, std)):
            oof[i] = p
    return oof, labels


def test_each_row_is_featurized_once_not_once_per_fold(monkeypatch):
    rows = _surface_correlated_rows(40, seed=3)
    calls = []
    real = cb.surface_features

    def counting(text):
        calls.append(text)
        return real(text)

    monkeypatch.setattr(cb, "surface_features", counting)
    rep = cb.evaluate(rows, folds=5, seed=0)
    assert rep["folds"] == 5
    assert len(calls) == len(rows)     # one text scan per row
    assert len(calls) < 5 * len(rows)  # the old path rescanned once per fold


def test_the_reused_features_score_identically_to_the_per_fold_path():
    rows = _surface_correlated_rows(40, seed=3)
    rep = cb.evaluate(rows, folds=5, seed=0)
    oof, labels = _reference_oof(rows, 5, 0)
    assert rep["baseline"] == cb._metrics(oof, labels)


def test_predict_proba_still_scores_texts():
    rows = _surface_correlated_rows(12, seed=1)
    texts = [str(r["text"]) for r in rows]
    labels = [1 if r["label"] else 0 for r in rows]
    X = [[cb.surface_features(t)[n] for n in cb.FEATURE_NAMES] for t in texts]
    w, b, mean, std = cb.fit_logistic(X, labels)
    want = []
    for t in texts:
        f = cb.surface_features(t)
        x = [(f[cb.FEATURE_NAMES[j]] - mean[j]) / std[j] for j in range(len(cb.FEATURE_NAMES))]
        want.append(cb._sigmoid(sum(wj * xj for wj, xj in zip(w, x)) + b))
    assert cb.predict_proba(texts, w, b, mean, std) == want
