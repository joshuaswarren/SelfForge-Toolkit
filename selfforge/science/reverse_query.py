"""Filters and diversity metrics for reverse-synthesised prompts.

Reverse-query synthesis starts from a verified deliverable (a merged PR, a
verified CUDA/Vulkan kernel, a benchmark report) and writes the request a
developer could have typed to obtain it. Three things go wrong in practice:

1. the prompt reads like a specification (long, enumerated, exhaustive)
   instead of a short developer request;
2. the prompt leaks the answer (identifiers that only exist in the
   deliverable, verbatim code, the measured benchmark number);
3. the prompts collapse onto a few templates.

This module measures and filters each failure. It is NumPy/SciPy only and
makes no assumption about how the prompts were generated.
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import ks_2samp, norm, rankdata

_WORD = re.compile(r"\S+")
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
# A number may carry a unit suffix ("3.4x", "41ms") but is not part of an
# identifier ("float32") or a dotted version ("6.8.1").
_NUMBER = re.compile(r"(?<![A-Za-z_0-9.])\d+(?:\.\d+)?(?!\d|\.\d)")


def word_count(text: str) -> int:
    """Whitespace-delimited word count (the unit behind "median ~26 words")."""
    return len(_WORD.findall(text))


def words(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


# --------------------------------------------------------------------------
# 1. Length distribution matching
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LogNormalLength:
    """Log-normal model of prompt length in words."""

    median: float
    sigma_log: float

    @property
    def mu(self) -> float:
        return float(np.log(self.median))

    def logpdf_log(self, log_len: np.ndarray) -> np.ndarray:
        """Log density of ``ln(length)`` (a normal density)."""
        return norm.logpdf(log_len, self.mu, self.sigma_log)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return np.maximum(np.rint(np.exp(rng.normal(self.mu, self.sigma_log, n))), 1).astype(int)


def fit_lognormal(lengths: Sequence[int]) -> LogNormalLength:
    """Median and robust log-scale spread (1.4826 x median absolute deviation)."""
    z = np.log(np.maximum(np.asarray(lengths, dtype=np.float64), 1.0))
    med = float(np.median(z))
    sigma = float(1.4826 * np.median(np.abs(z - med)))
    return LogNormalLength(float(np.exp(med)), max(sigma, 0.05))  # floor keeps the density proper


@dataclass(frozen=True)
class LengthReport:
    n: int
    median: float
    target_median: float
    median_ratio: float
    ks_stat: float
    ks_pvalue: float
    wasserstein_log: float   # mean |quantile gap| of ln(length); 0.1 ~ 10% length mismatch


def length_report(lengths: Sequence[int], reference_lengths: Sequence[int]) -> LengthReport:
    """Compare a prompt set's length distribution with a reference sample."""
    a = np.log(np.maximum(np.asarray(lengths, dtype=np.float64), 1.0))
    b = np.log(np.maximum(np.asarray(reference_lengths, dtype=np.float64), 1.0))
    ks = ks_2samp(a, b)
    grid = np.linspace(0.005, 0.995, 199)
    w1 = float(np.mean(np.abs(np.quantile(a, grid) - np.quantile(b, grid))))
    ma, mb = float(np.exp(np.median(a))), float(np.exp(np.median(b)))
    return LengthReport(len(a), ma, mb, ma / mb, float(ks.statistic), float(ks.pvalue), w1)


def length_acceptance(
    lengths: Sequence[int],
    source: LogNormalLength,
    target: LogNormalLength,
    cap_quantile: float = 0.995,
) -> np.ndarray:
    """Acceptance probability that reshapes ``source`` lengths into ``target``.

    Rejection sampling with weight ``w = target/source`` and acceptance
    ``min(1, w / M)``. ``M`` is the ``cap_quantile`` of the weights over the
    pool, so a few extreme weights cannot collapse the yield.
    """
    z = np.log(np.maximum(np.asarray(lengths, dtype=np.float64), 1.0))
    log_w = target.logpdf_log(z) - source.logpdf_log(z)
    cap = np.quantile(log_w, cap_quantile)
    return np.exp(np.minimum(log_w - cap, 0.0))


def lognormal_matching_yield(source: LogNormalLength, target: LogNormalLength) -> float:
    """Exact yield of uncapped rejection sampling, ``1 / sup(target/source)``.

    Finite only when the target is narrower than the source on the log scale;
    otherwise the density ratio is unbounded and the function returns 0, which
    means a cap (and a small residual mismatch) is unavoidable.
    """
    ss, st = source.sigma_log, target.sigma_log
    if st >= ss:
        return 0.0
    z_star = (target.mu * ss ** 2 - source.mu * st ** 2) / (ss ** 2 - st ** 2)
    log_m = float(target.logpdf_log(np.array(z_star)) - source.logpdf_log(np.array(z_star)))
    return float(np.exp(-log_m))


def n_to_detect_median_gap(
    median_a: float,
    median_b: float,
    sigma_log: float,
    alpha: float = 0.05,
    power: float = 0.8,
) -> int:
    """Prompts per group for a two-sided test on log length to see the gap."""
    d = abs(np.log(median_a / median_b)) / sigma_log
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return int(np.ceil(2 * (z / d) ** 2))


def n_for_median_tolerance(
    sigma_log: float,
    tolerance_ratio: float = 1.10,
    confidence: float = 0.95,
) -> int:
    """Prompts needed to pin the median within a multiplicative tolerance.

    Uses the sample-median standard error ``1.2533 sigma / sqrt(n)`` on the log scale.
    """
    z = norm.ppf(0.5 + confidence / 2)
    return int(np.ceil((z * 1.2533 * sigma_log / np.log(tolerance_ratio)) ** 2))


# --------------------------------------------------------------------------
# 2. Spec-likeness features and a classifier two-sample test
# --------------------------------------------------------------------------
_SPEC_WORDS = re.compile(
    r"\b(must|shall|should|ensure|requirements?|constraints?|acceptance criteria|the following|"
    r"your task|you are|implement a|deliverables?|specification|additionally|furthermore)\b",
    re.I,
)
_LIST_LINE = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", re.M)
_CODEISH = re.compile(
    r"`[^`]+`|\b[a-z]+_[a-z0-9_]+\b|\b[a-z]+[A-Z][A-Za-z0-9]*\b|"
    r"[\w./-]+\.(?:c|h|cu|cpp|py|rs|glsl|comp)\b"
)

SPEC_FEATURES = (
    "log_words",
    "spec_words_per_100",
    "list_lines",
    "sentences",
    "code_tokens_per_100",
    "question",
    "first_person",
)


def spec_features(text: str) -> np.ndarray:
    """Surface features that separate short developer asks from spec-style prompts."""
    n = max(word_count(text), 1)
    return np.array([
        np.log(n),
        100.0 * len(_SPEC_WORDS.findall(text)) / n,
        float(len(_LIST_LINE.findall(text))),
        float(len(re.findall(r"[.!?](?:\s|$)", text))),
        100.0 * len(_CODEISH.findall(text)) / n,
        float("?" in text),
        float(bool(re.search(r"\b(i|i'm|we|we're|my|our)\b", text, re.I))),
    ])


def fit_logistic(
    x: np.ndarray,
    y: np.ndarray,
    l2: float = 1.0,
    iters: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """L2-regularised logistic regression by Newton steps on standardised features.

    Returns ``(weights, mean, scale)``; use :func:`predict_logistic`.
    """
    mean, scale = x.mean(0), x.std(0) + 1e-9
    xs = np.hstack([(x - mean) / scale, np.ones((len(x), 1))])
    w = np.zeros(xs.shape[1])
    reg = l2 * np.eye(xs.shape[1])
    reg[-1, -1] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(xs @ w, -30, 30)))
        grad = xs.T @ (p - y) + reg @ w
        hess = (xs * (p * (1 - p))[:, None]).T @ xs + reg + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w, mean, scale


def predict_logistic(
    model: tuple[np.ndarray, np.ndarray, np.ndarray],
    x: np.ndarray,
) -> np.ndarray:
    w, mean, scale = model
    xs = np.hstack([(x - mean) / scale, np.ones((len(x), 1))])
    return 1.0 / (1.0 + np.exp(-np.clip(xs @ w, -30, 30)))


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve (rank statistic, ties get half credit)."""
    labels = np.asarray(labels, dtype=bool)
    n1, n0 = int(labels.sum()), int((~labels).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def c2st_auc(
    features_real: np.ndarray,
    features_synth: np.ndarray,
    folds: int = 5,
    seed: int = 0,
) -> float:
    """Classifier two-sample test: cross-validated AUC of real vs synthetic.

    0.5 means a logistic model on the given features cannot tell the two
    sets apart; 1.0 means they are trivially separable.
    """
    x = np.vstack([features_real, features_synth])
    y = np.concatenate([np.zeros(len(features_real)), np.ones(len(features_synth))])
    idx = np.random.default_rng(seed).permutation(len(y))
    scores = np.empty(len(y))
    for f in range(folds):
        test = idx[f::folds]
        train = np.setdiff1d(idx, test)
        scores[test] = predict_logistic(fit_logistic(x[train], y[train]), x[test])
    return auc(scores, y)


def classifier_acceptance(p_synthetic: np.ndarray, cap_quantile: float = 0.95) -> np.ndarray:
    """Acceptance probability from a real-vs-synthetic classifier score.

    With balanced training classes the density ratio real/synthetic is
    ``(1 - s) / s`` for score ``s``. Rejection sampling with that weight moves
    the synthetic pool toward the real distribution on every feature the
    classifier sees; length matching is the one-feature special case.
    """
    s = np.clip(np.asarray(p_synthetic, dtype=np.float64), 1e-6, 1 - 1e-6)
    w = (1 - s) / s
    return np.minimum(w / np.quantile(w, cap_quantile), 1.0)


# --------------------------------------------------------------------------
# 3. Answer leakage
# --------------------------------------------------------------------------
def identifiers(text: str) -> set[str]:
    """Code-like identifiers: snake_case, camelCase, or names with digits."""
    out = set()
    for tok in _IDENT.findall(text):
        has_mixed_case = tok != tok.lower() and tok != tok.capitalize() and tok != tok.upper()
        if "_" in tok or any(c.isdigit() for c in tok) or has_mixed_case:
            out.add(tok)
    return out


@dataclass(frozen=True)
class LeakReport:
    leaked_identifiers: tuple[str, ...]   # in the prompt, new in the deliverable, absent from the context
    ngram_containment: float              # share of prompt word 5-grams copied from the deliverable
    leaked_numbers: tuple[str, ...]       # benchmark numbers restated in the prompt

    @property
    def leaks(self) -> bool:
        return bool(self.leaked_identifiers or self.leaked_numbers or self.ngram_containment > 0.0)


def _ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def leak_report(
    prompt: str,
    deliverable: str,
    context: str = "",
    receipt: str = "",
    ngram: int = 5,
) -> LeakReport:
    """Detect answer leakage from a deliverable into its reverse-synthesised prompt.

    ``context`` is what the developer could see before the work existed (the
    pre-change repository, the issue). Identifiers and numbers present there
    are fair to mention; those that first appear in the deliverable or its
    benchmark report are leaks.
    """
    novel = identifiers(deliverable) - identifiers(context)
    leaked_ids = tuple(sorted(identifiers(prompt) & novel))
    p_grams = _ngrams(words(prompt), ngram)
    d_grams = _ngrams(words(deliverable), ngram)
    containment = len(p_grams & d_grams) / len(p_grams) if p_grams else 0.0
    ctx_numbers = set(_NUMBER.findall(context))
    receipt_numbers = {x for x in _NUMBER.findall(receipt) if x not in ctx_numbers and len(x) >= 2}
    leaked_nums = tuple(sorted(set(_NUMBER.findall(prompt)) & receipt_numbers))
    return LeakReport(leaked_ids, float(containment), leaked_nums)


# --------------------------------------------------------------------------
# 4. Diversity
# --------------------------------------------------------------------------
def distinct_n(texts: Sequence[str], n: int = 2) -> float:
    """Unique word n-grams divided by total word n-grams over the corpus."""
    total, uniq = 0, set()
    for t in texts:
        toks = words(t)
        grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
        total += len(grams)
        uniq.update(grams)
    return len(uniq) / total if total else 0.0


def opener_entropy_bits(texts: Sequence[str], k: int = 2) -> tuple[float, float]:
    """Entropy of the first ``k`` words, and the share of the most common opener.

    Template collapse shows up as low entropy and a dominant opener.
    """
    openers = [" ".join(words(t)[:k]) for t in texts]
    _, counts = np.unique(openers, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum()), float(p.max())


def hashed_ngram_embeddings(
    texts: Sequence[str],
    dim: int = 2048,
    ngrams: tuple[int, ...] = (1, 2),
) -> np.ndarray:
    """L2-normalised bag of hashed word n-grams with sub-linear term weights.

    A dependency-free stand-in for a sentence encoder; swap in real
    embeddings for production use (every function below accepts any
    row-normalised matrix).
    """
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for i, t in enumerate(texts):
        toks = words(t)
        counts: dict[int, int] = {}
        for n in ngrams:
            for j in range(len(toks) - n + 1):
                h = zlib.crc32(" ".join(toks[j:j + n]).encode()) % dim
                counts[h] = counts.get(h, 0) + 1
        for h, c in counts.items():
            rows.append(i)
            cols.append(h)
            vals.append(1.0 + np.log(c))
    mat = sparse.csr_matrix((vals, (rows, cols)), shape=(len(texts), dim)).toarray()
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


def vendi_score(embeddings: np.ndarray) -> float:
    """Effective number of distinct items (Friedman & Dieng 2023).

    ``exp`` of the entropy of the eigenvalues of ``K/n`` with ``K`` the cosine
    similarity matrix. Ranges from 1 (all identical) to n (all orthogonal).
    """
    n, d = embeddings.shape
    gram = embeddings.T @ embeddings / n if d < n else embeddings @ embeddings.T / n
    lam = np.linalg.eigvalsh(gram)
    lam = lam[lam > 1e-12]
    return float(np.exp(-(lam * np.log(lam)).sum()))


def shingle_jaccard(texts: Sequence[str], n: int = 3) -> np.ndarray:
    """Pairwise Jaccard similarity of word ``n``-shingle sets (dense matrix).

    Short texts with fewer than ``n`` words fall back to their full normalized
    token tuple (or stripped lowercase text if token-empty) so identical short
    prompts still match with Jaccard 1.0.
    """
    vocab: dict[tuple[str, ...], int] = {}
    rows: list[int] = []
    cols: list[int] = []
    for i, t in enumerate(texts):
        toks = words(t)
        grams = _ngrams(toks, n)
        if not grams:
            grams = {tuple(toks)} if toks else {(t.strip().lower(),)}
        for g in grams:
            rows.append(i)
            cols.append(vocab.setdefault(g, len(vocab)))
    inc = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(texts), max(len(vocab), 1)))
    inter = (inc @ inc.T).toarray()
    sizes = inter.diagonal()
    union = sizes[:, None] + sizes[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def near_duplicate_groups(texts: Sequence[str], threshold: float = 0.5, n: int = 3) -> np.ndarray:
    """Group label per text; texts linked by Jaccard >= ``threshold`` share a label."""
    jac = shingle_jaccard(texts, n)
    _, labels = connected_components(sparse.csr_matrix(jac >= threshold), directed=False)
    return labels


def near_duplicate_rate(texts: Sequence[str], threshold: float = 0.5, n: int = 3) -> float:
    """Share of texts that are redundant given one representative per group."""
    labels = near_duplicate_groups(texts, threshold, n)
    return 1.0 - len(np.unique(labels)) / max(len(texts), 1)


def category_coverage(
    categories: Sequence[str],
    target_mix: dict[str, float] | None = None,
) -> tuple[float, float]:
    """Normalised entropy over categories, and KL(observed || target) in bits."""
    names, counts = np.unique(np.asarray(categories), return_counts=True)
    p = counts / counts.sum()
    n_cat = len(target_mix) if target_mix else len(names)
    ent = float(-(p * np.log2(p)).sum() / np.log2(n_cat)) if n_cat > 1 else 1.0
    kl = 0.0
    if target_mix:
        kl = float(
            sum(pi * np.log2(pi / max(target_mix.get(name, 0.0), 1e-12)) for name, pi in zip(names, p))
        )
    return ent, kl


def mmr_select(
    embeddings: np.ndarray,
    k: int,
    quality: np.ndarray | None = None,
    trade_off: float = 0.5,
) -> list[int]:
    """Greedy maximal-marginal-relevance subset of ``k`` rows.

    Each step adds the row maximising
    ``trade_off * quality - (1 - trade_off) * max cosine similarity to the picks``.
    """
    n = len(embeddings)
    quality = np.zeros(n) if quality is None else np.asarray(quality, dtype=np.float64)
    picked: list[int] = []
    max_sim = np.zeros(n)
    avail = np.ones(n, dtype=bool)
    for _ in range(min(k, n)):
        score = trade_off * quality - (1 - trade_off) * max_sim
        score[~avail] = -np.inf
        i = int(np.argmax(score))
        picked.append(i)
        avail[i] = False
        max_sim = np.maximum(max_sim, embeddings @ embeddings[i])
    return picked


# --------------------------------------------------------------------------
# 5. End-to-end filter
# --------------------------------------------------------------------------
@dataclass
class FilterResult:
    kept: np.ndarray                       # indices into the candidate list
    stage_counts: dict[str, int] = field(default_factory=dict)


def filter_reverse_queries(
    prompts: Sequence[str],
    deliverables: Sequence[str],
    target: LogNormalLength,
    contexts: Sequence[str] | None = None,
    receipts: Sequence[str] | None = None,
    dup_threshold: float = 0.5,
    rng: np.random.Generator | None = None,
    keep: int | None = None,
    realism_model=None,
) -> FilterResult:
    """Leak filter -> near-duplicate collapse -> realism -> length matching -> diverse subset.

    Order matters: leaks are removed first because they are disqualifying, and
    length matching runs on what survives so its yield is measured honestly.
    ``realism_model`` is an optional :func:`fit_logistic` model trained on
    :func:`spec_features` with label 1 = synthetic; when given, candidates are
    rejection-sampled by :func:`classifier_acceptance`.
    """
    rng = rng or np.random.default_rng(0)
    n = len(prompts)
    contexts = contexts or [""] * n
    receipts = receipts or [""] * n
    counts = {"candidates": n}
    idx = np.array(
        [
            i
            for i in range(n)
            if not leak_report(prompts[i], deliverables[i], contexts[i], receipts[i]).leaks
        ],
        dtype=int,
    )
    counts["after_leak_filter"] = len(idx)
    if len(idx):
        labels = near_duplicate_groups([prompts[i] for i in idx], dup_threshold)
        _, first = np.unique(labels, return_index=True)
        idx = idx[np.sort(first)]
    counts["after_dedup"] = len(idx)
    if realism_model is not None and len(idx):
        feats = np.array([spec_features(prompts[i]) for i in idx])
        idx = idx[rng.random(len(idx)) < classifier_acceptance(predict_logistic(realism_model, feats))]
        counts["after_realism"] = len(idx)
    if len(idx):
        lengths = np.array([word_count(prompts[i]) for i in idx])
        accept = length_acceptance(lengths, fit_lognormal(lengths), target)
        idx = idx[rng.random(len(idx)) < accept]
    counts["after_length_match"] = len(idx)
    if keep is not None and len(idx) > keep:
        emb = hashed_ngram_embeddings([prompts[i] for i in idx])
        idx = idx[np.array(mmr_select(emb, keep, trade_off=0.0))]
    counts["kept"] = len(idx)
    return FilterResult(kept=idx, stage_counts=counts)
