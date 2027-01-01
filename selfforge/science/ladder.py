"""Four-rung trajectory ladder: yield math, promotion gates, hint-strip leak detectors.

Rungs, from most to least teacher-dependent:

1. ``teacher``  frontier-teacher distillation: the teacher writes the trajectory.
2. ``hint``     hint-conditioned distillation: the student writes it while
                seeing a hint; the hint is stripped before the example is stored.
3. ``self``     self-rejection sampling: the student samples unaided and only
                verified trajectories are kept.
4. ``rl``       on-policy reinforcement learning on the verifier's reward.

Every rung stores only verified trajectories, so a rung is characterised by
its pass probability ``p`` and its cost per attempt ``c``; its cost per
verified trajectory is ``c / p``.
"""

from __future__ import annotations

import re
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .stats import wilson_interval

RUNGS = ("teacher", "hint", "self", "rl")


# --------------------------------------------------------------------------
# Rejection-sampling yield
# --------------------------------------------------------------------------
def rejection_yield(p, k: int):
    """Probability that at least one of ``k`` independent attempts verifies."""
    return 1.0 - (1.0 - np.asarray(p, dtype=np.float64)) ** k


def attempts_per_verified(p, k: int | None = None):
    """Expected attempts spent per verified trajectory.

    Stopping at the first success with at most ``k`` attempts spends
    ``(1-(1-p)^k)/p`` attempts and succeeds with probability ``1-(1-p)^k``, so
    the ratio is ``1/p`` for every cap ``k``: capping changes coverage, not
    the price of a verified trajectory.
    """
    p = np.asarray(p, dtype=np.float64)
    return np.where(p > 0, 1.0 / np.maximum(p, 1e-300), np.inf)


def accepted_task_weights(p_tasks: Sequence[float], k: int) -> np.ndarray:
    """Share of the accepted set contributed by each task (one accept per task).

    Self-rejection sampling over-represents easy tasks: task ``i`` enters with
    probability ``1-(1-p_i)^k`` instead of uniformly.
    """
    y = rejection_yield(np.asarray(p_tasks), k)
    return y / y.sum() if y.sum() > 0 else y


def selection_bias(p_tasks: Sequence[float], k: int) -> dict[str, float]:
    """How far the accepted set drifts toward easy tasks.

    coverage           share of tasks with a verified trajectory
    mean_pass_all      mean student pass rate over all tasks
    mean_pass_accepted mean student pass rate over accepted tasks
    effective_tasks    exp(entropy) of the accepted-task distribution
    """
    p = np.asarray(p_tasks, dtype=np.float64)
    w = accepted_task_weights(p, k)
    nz = w[w > 0]
    return dict(
        coverage=float(rejection_yield(p, k).mean()),
        mean_pass_all=float(p.mean()),
        mean_pass_accepted=float((w * p).sum()),
        effective_tasks=float(np.exp(-(nz * np.log(nz)).sum())) if nz.size else 0.0,
    )


def importance_weights_for_uniform_tasks(
    p_tasks: Sequence[float],
    k: int,
    clip: float = 10.0,
) -> np.ndarray:
    """Per-task loss weights ``1/yield`` that undo the easy-task bias (clipped, mean 1 over accepted tasks)."""
    y = rejection_yield(np.asarray(p_tasks), k)
    w = np.where(y > 0, 1.0 / np.maximum(y, 1e-12), 0.0)
    w = np.minimum(w, clip * w[w > 0].min()) if np.any(w > 0) else w
    return w / w[w > 0].mean() if np.any(w > 0) else w


# --------------------------------------------------------------------------
# Rung economics and gates
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RungEstimate:
    successes: int
    trials: int
    cost_per_attempt: float

    def cost_per_verified_bounds(self, confidence: float = 0.9) -> tuple[float, float]:
        """(optimistic, pessimistic) cost per verified trajectory from the Wilson interval."""
        lo, hi = wilson_interval(self.successes, self.trials, confidence)
        return (
            self.cost_per_attempt / hi if hi > 0 else np.inf,
            self.cost_per_attempt / lo if lo > 0 else np.inf,
        )


def rl_signal_probability(p: float, batch: int) -> float:
    """Probability that a batch holds both a success and a failure.

    A binary-reward policy gradient with a baseline is zero when every reward
    in the batch is equal, so this is the chance a batch carries any signal.
    """
    return float(1.0 - p ** batch - (1.0 - p) ** batch)


def rl_min_pass_rate(batch: int, signal_probability: float = 0.95) -> float:
    """Smallest pass rate ``p <= 0.5`` with ``rl_signal_probability >= target``."""
    if rl_signal_probability(0.5, batch) < signal_probability:
        return float("nan")
    return float(brentq(lambda p: rl_signal_probability(p, batch) - signal_probability, 1e-9, 0.5))


def choose_rung(
    estimates: Mapping[str, RungEstimate],
    rl_batch: int = 16,
    confidence: float = 0.9,
    min_trials: int = 20,
) -> str:
    """Pick the rung to spend the next batch on.

    * ``rl`` when the unaided student's Wilson lower bound clears
      :func:`rl_min_pass_rate` for the batch size;
    * otherwise the data rung (``teacher``, ``hint``, ``self``) with the lowest
      *pessimistic* cost per verified trajectory, among rungs that have at
      least ``min_trials`` probes. Under-probed rungs are skipped, so the
      caller must keep probing them (see ``probe_schedule``).

    A less teacher-dependent rung is therefore adopted only once it is cheaper
    even under its own lower confidence bound.
    """
    self_est = estimates.get("self")
    if self_est is not None and self_est.trials >= min_trials:
        lo, hi = wilson_interval(self_est.successes, self_est.trials, confidence)
        gate = rl_min_pass_rate(rl_batch)
        if not np.isnan(gate) and lo >= gate and hi <= 1.0 - gate and "rl" in estimates:
            return "rl"
    best, best_cost = "teacher", np.inf
    for name in ("teacher", "hint", "self"):
        est = estimates.get(name)
        if est is None or est.trials < min_trials:
            continue
        _, pessimistic = est.cost_per_verified_bounds(confidence)
        if pessimistic < best_cost:
            best, best_cost = name, pessimistic
    return best


def probe_schedule(step: int, every: int = 5) -> bool:
    """True when this step should spend a small probe batch on the other rungs."""
    return step % every == 0


# --------------------------------------------------------------------------
# Hint injection, stripping and leak detection
# --------------------------------------------------------------------------
_HINT_BLOCK = re.compile(r"<aux id=\"([0-9a-f]{16})\">.*?</aux>\s*", re.S)
_AUX_FRAGMENT = re.compile(r"</?aux\b|<aux\b", re.I)
# Phrases that point at a hint the stored prompt no longer contains. The word
# "hint" alone is not enough: systems code talks about prefetch, branch and
# madvise hints all the time.
_HINT_REFERENCE = re.compile(
    r"\b(?:as|like)\s+(?:the\s+)?hint(?:ed)?\s+(?:says|said|suggests|suggested|mentions|mentioned|indicates|notes)"
    r"|\b(?:according to|based on|following|per|thanks to|from|given)\s+(?:the|your|this)\s+(?:provided\s+|given\s+|above\s+)?hint\b(?!\s+(?:flag|bit|value|argument|parameter|to\b))"
    r"|\bthe\s+(?:provided|given|above|supplied)\s+hint\b"
    r"|\bhint\s+(?:above|provided|given)\b"
    r"|\b(?:the|your)\s+hint\s+(?:says|said|suggests|suggested|mentions|mentioned|indicates|tells|told|points)\b"
    r"|\bas\s+hinted\b|\byou\s+hinted\b|\bthe\s+reference\s+solution\b|\bas\s+(?:you\s+)?suggested\s+in\s+the\s+hint\b",
    re.I,
)


def make_canary() -> str:
    """64-bit random marker; the chance of it appearing unprompted is about 2**-64 per position."""
    return secrets.token_hex(8)


def inject_hint(prompt: str, hint: str, canary: str | None = None) -> tuple[str, str]:
    """Append a delimited hint block carrying a canary. Returns (hinted prompt, canary)."""
    canary = canary or make_canary()
    return f'{prompt}\n<aux id="{canary}">{hint} [{canary}]</aux>\n', canary


def strip_hint(hinted_prompt: str) -> str:
    """Remove every well-formed hint block. Malformed blocks are left for the detector to catch."""
    return _HINT_BLOCK.sub("", hinted_prompt).rstrip("\n")


def _word_tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def hint_copy_fraction(hint: str, response: str, n: int = 6) -> float:
    """Share of the hint's word ``n``-grams that reappear verbatim in the response."""
    h, r = _word_tokens(hint), _word_tokens(response)
    hg = {tuple(h[i:i + n]) for i in range(len(h) - n + 1)}
    rg = {tuple(r[i:i + n]) for i in range(len(r) - n + 1)}
    return len(hg & rg) / len(hg) if hg else 0.0


@dataclass(frozen=True)
class HintLeakReport:
    residual_marker: bool     # delimiter or canary survived in the stored prompt
    canary_echo: bool         # the response repeats the canary
    hint_reference: bool      # the response talks about a hint
    copy_fraction: float      # verbatim hint n-grams in the response
    copy_flag: bool

    @property
    def leaks(self) -> bool:
        return self.residual_marker or self.canary_echo or self.hint_reference or self.copy_flag


def detect_hint_leak(
    stored_prompt: str,
    response: str,
    hint: str,
    canary: str,
    copy_threshold: float | None = None,
    n: int = 6,
) -> HintLeakReport:
    """Strict leak check for one hint-conditioned training example.

    ``stored_prompt`` is the prompt after stripping. Any positive detector
    rejects the example: a false positive costs one trajectory, a false
    negative teaches the student to expect (or cite) hints it will not get.

    ``copy_threshold`` is off by default. A good hint is *meant* to shape the
    solution, so verbatim overlap with the hint is not a leak by itself; set a
    threshold only for hints that must not be quoted (for example hints that
    contain the reference solution).
    """
    residual = bool(_AUX_FRAGMENT.search(stored_prompt)) or canary in stored_prompt
    copy = hint_copy_fraction(hint, response, n)
    return HintLeakReport(
        residual_marker=residual,
        canary_echo=canary in response or bool(_AUX_FRAGMENT.search(response)),
        hint_reference=bool(_HINT_REFERENCE.search(response)),
        copy_fraction=copy,
        copy_flag=copy_threshold is not None and copy >= copy_threshold,
    )


def hint_information_bits(bits_without_hint: np.ndarray, bits_with_hint: np.ndarray) -> float:
    """Bits of the response that the hint explains for the student.

    The difference of the response's code length given the stripped prompt and
    given the hinted prompt (both under the student). It is the amount of
    information the stored example asks the student to supply unaided.
    """
    return float(np.sum(bits_without_hint) - np.sum(bits_with_hint))
