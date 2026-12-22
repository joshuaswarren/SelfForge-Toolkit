#!/usr/bin/env python3
"""Pedagogical RL building blocks (Chakraborty, Ziems, Huang, Jiang, Bedi and
Khattab, 2026, https://oasys-lab.org/papers/pedagogical-rl.pdf).

A teacher that sees the answer c writes demonstrations for a student that sees
only the problem x. Written from the paper's equations; no other implementation
was consulted. Three parts:

- Trajectories (Sec. 2.3). The teacher emits
  ``<think> h </think> <student_thinking> t </student_thinking> a``. h is private:
  it is never scored for reachability and never reaches the student, who learns
  ``<think> t </think> a``.
- Reward (Eq. 1 and 2). ``r = R * G``. G_jump falls when the teacher takes a step the
  student would not; G_leak falls when a step is only likely to someone who has seen
  c. Both are in [0, 1] and higher is better. The product means a rollout needs to be
  correct and reachable: neither can pay for the other.
- Assimilation (App. C.2). Imitation where each token is weighted by
  ``w = sigmoid(kappa * (log pi_S - b))``, so a token the student finds very
  surprising does not dominate the update.

`leak_flags` is an addition to the paper: a text check for the leaks a reader can see.
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

THINK = ("<think>", "</think>")
STUDENT = ("<student_thinking>", "</student_thinking>")
TAGS = (*THINK, *STUDENT)

# A token with probability below e**-100 counts as impossible. The floor keeps -inf
# log-probabilities from turning a difference or a gradient into NaN.
LOGP_FLOOR = -100.0
LOGP_TOLERANCE = 1e-2  # rounding allowed above log 1, and between the top and taken token


# ---- trajectories ---------------------------------------------------------------
class TrajectoryError(ValueError):
    """The text is not one private plan, one demonstration and one answer."""


@dataclass(frozen=True)
class Trajectory:
    private: str
    student_thinking: str
    answer: str

    def __post_init__(self):
        for name in ("private", "student_thinking", "answer"):
            text = getattr(self, name)
            if not text.strip():
                raise TrajectoryError(f"{name} is empty")
            found = next((tag for tag in TAGS if tag in text), None)
            if found:
                raise TrajectoryError(f"{name} contains {found}")

    def teacher_text(self) -> str:
        return (f"{THINK[0]}\n{self.private}\n{THINK[1]}\n"
                f"{STUDENT[0]}\n{self.student_thinking}\n{STUDENT[1]}\n{self.answer}")

    def student_target(self, think_open: bool = False) -> tuple[str, tuple[int, int]]:
        """What the student learns to write, and the character span of its reasoning.

        Score G on this text, not on the teacher's: the student is asked how likely it
        would be to write this. `think_open` is for chat templates that already emit
        the opening tag.
        """
        head = "" if think_open else f"{THINK[0]}\n"
        text = f"{head}{self.student_thinking}\n{THINK[1]}\n{self.answer}"
        return text, (len(head), len(head) + len(self.student_thinking))


def parse_teacher(text: str, think_open: bool = False) -> Trajectory:
    """Read one teacher rollout. Anything but the exact layout raises TrajectoryError,
    so a truncated or malformed rollout cannot be scored as a demonstration."""
    if think_open:
        text = THINK[0] + text
    for tag in TAGS:
        if text.count(tag) != 1:
            raise TrajectoryError(f"expected one {tag}, found {text.count(tag)}")
    layout = r"\s*{}(.*?){}\s*{}(.*?){}(.*)".format(*map(re.escape, TAGS))
    match = re.fullmatch(layout, text, re.DOTALL)
    if match is None:
        raise TrajectoryError("the blocks are out of order or have text between them")
    return Trajectory(*(part.strip() for part in match.groups()))


def span_mask(offsets: Sequence[tuple[int, int]], span: tuple[int, int]) -> torch.Tensor:
    """Tokens that overlap a character span, from a tokenizer's offset mapping."""
    return torch.tensor([start < span[1] and end > span[0] and end > start for start, end in offsets])


_PRIVILEGED = re.compile(
    r"\b(?:given|provided|reference|supplied) (?:final )?(?:answer|solution)\b"
    r"|\banswer key\b|\bthe (?:teacher|hint)\b"
    r"|\banswer (?:is|was) (?:already )?(?:given|provided)\b"
    r"|\b(?:told|shown) the (?:final )?(?:answer|solution)\b", re.IGNORECASE)
_ANNOUNCES = r"\banswer\b[^.!?\n]{{0,20}}?(?:\bis\b|\bmust be\b|\bshould be\b|[:=])[^.!?\n]{{0,20}}?(?<![\w.]){}(?!\w|\.\d)"


def leak_flags(demo: Trajectory, problem: str, answer: str) -> list[str]:
    """Leaks visible in the demonstration's own words; empty when there are none.

    Flags a mention of privileged information the problem itself does not mention, and
    an opening sentence that announces the answer. Stating the answer at the end of a
    derivation is what a demonstration should do, so that is not a leak. A leak phrased
    any other way needs `g_leak`, which reads the student's probabilities.
    """
    if not answer.strip():
        raise ValueError("answer is empty")
    thinking, known = demo.student_thinking, problem.lower()
    flags = [f"mentions {phrase!r}" for phrase in
             dict.fromkeys(match.group().lower() for match in _PRIVILEGED.finditer(thinking)) if phrase not in known]
    opening = re.split(r"(?<=[.!?])\s|\n", thinking.strip(), maxsplit=1)[0]
    if re.search(_ANNOUNCES.format(re.escape(answer.strip())), opening, re.IGNORECASE):
        flags.append("opens with the answer")
    return flags


# ---- reward ---------------------------------------------------------------------
@dataclass(frozen=True)
class RewardConfig:
    """Paper settings by default. `jump_weight` and `leak_weight` are the exponents of the
    geometric mean: (1, 0) is G_jump alone, (0, 1) G_leak alone, (1, 5) the molecule task."""

    beta: float = 0.5         # spike emphasis: near 0 is the mean gap, large is the maximum
    lam: float = 1.0
    gamma: float = 0.3
    window: int = 10
    max_leak_gap: float = 10.0
    jump_weight: float = 1.0
    leak_weight: float = 0.0

    def __post_init__(self):
        for name in ("beta", "lam", "gamma", "max_leak_gap"):
            _positive(name, getattr(self, name))
        if self.window < 1:
            raise ValueError("window is at least 1")
        weights = (self.jump_weight, self.leak_weight)
        if not all(math.isfinite(w) and w >= 0 for w in weights) or sum(weights) == 0:
            raise ValueError("jump_weight and leak_weight are finite, not negative, and not both 0")


def _positive(name: str, value: float) -> None:
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} is a finite number above 0, not {value}")


def _logp(name: str, values) -> torch.Tensor:
    """Log-probabilities as float32 in [LOGP_FLOOR, 0]. NaN or a real positive is a caller's bug."""
    values = torch.as_tensor(values).float()
    if values.numel() and (values.isnan().any() or values.max() > LOGP_TOLERANCE):
        raise ValueError(f"{name} holds values that are not log-probabilities")
    return values.clamp(LOGP_FLOOR, 0.0)


def _pair(name_a: str, a, name_b: str, b) -> tuple[torch.Tensor, torch.Tensor]:
    a, b = _logp(name_a, a).detach(), _logp(name_b, b).detach()
    if a.ndim != 1 or a.shape != b.shape or a.numel() == 0:
        raise ValueError(f"{name_a} and {name_b} are 1-D, the same length and not empty")
    return a, b


def next_token_logprobs(logits: torch.Tensor, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(taken, top) log-probabilities of tokens 1..T-1, from [..., T, V] logits and [..., T] ids."""
    logp = F.log_softmax(logits[..., :-1, :].float(), dim=-1)
    taken = logp.gather(-1, input_ids[..., 1:].unsqueeze(-1)).squeeze(-1)
    return taken, logp.max(dim=-1).values


def g_jump(student_logp, top_logp, config: RewardConfig = RewardConfig()) -> float:
    """Eq. 1 over the demonstration's tokens, scored by the student given x alone.

    The gap is how much likelier the student's own first choice was. A smooth maximum
    of the gaps keeps one unreachable step from hiding behind many easy ones.
    """
    taken, top = _pair("student_logp", student_logp, "top_logp", top_logp)
    gaps = top - taken
    if gaps.min() < -LOGP_TOLERANCE:
        raise ValueError("top_logp is below student_logp: the two are not from the same positions")
    smooth_max = (torch.logsumexp(config.beta * gaps.clamp(min=0), 0) - math.log(gaps.numel())) / config.beta
    return math.exp(-config.lam * max(smooth_max.item(), 0.0))


def g_leak(privileged_logp, student_logp, config: RewardConfig = RewardConfig()) -> float:
    """Eq. 2 over the reasoning tokens only: leave the final answer out.

    Both arguments are the same student scoring the same tokens, with and without c.
    The worst window of `window` tokens counts. A shorter span is one window.
    """
    informed, taken = _pair("privileged_logp", privileged_logp, "student_logp", student_logp)
    gaps = informed - taken
    worst = gaps.unfold(0, min(config.window, gaps.numel()), 1).mean(dim=-1).max().item()
    return math.exp(-config.gamma * min(max(worst, 0.0), config.max_leak_gap))


def pedagogical_reward(task_reward: float, *, jump: float | None = None, leak: float | None = None,
                       config: RewardConfig = RewardConfig()) -> float:
    """R * (G_jump^a * G_leak^b)^(1/(a+b)). A score the config uses must be given."""
    if not (math.isfinite(task_reward) and task_reward >= 0):
        raise ValueError("task_reward is finite and not negative: a negative one would reward unreachable steps")
    total, exponent = config.jump_weight + config.leak_weight, 0.0
    for name, score, weight in (("jump", jump, config.jump_weight), ("leak", leak, config.leak_weight)):
        if weight == 0:
            continue
        if score is None or not 0 <= score <= 1:
            raise ValueError(f"the config weighs {name}, so it needs a score in [0, 1], not {score}")
        if score == 0:
            return 0.0
        exponent += weight / total * math.log(score)
    return task_reward * math.exp(exponent)


def centered_advantages(rewards: Sequence[float]) -> torch.Tensor:
    """r_i - mean(r) over one prompt's rollouts (Algorithm 1, line 7).

    These weigh the log-probability of the whole teacher rollout, private plan included.
    """
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    return rewards - rewards.mean()


# ---- assimilation ---------------------------------------------------------------
@dataclass(frozen=True)
class GateConfig:
    """w = sigmoid(kappa * (logp - threshold)). The paper tunes both per task and publishes
    no values, so there are no defaults."""

    kappa: float
    threshold: float  # the log-probability at which a token keeps half its weight

    def __post_init__(self):
        _positive("kappa", self.kappa)
        if not (math.isfinite(self.threshold) and self.threshold <= 0):
            raise ValueError("threshold is a log-probability: finite and at most 0")


def surprisal_weights(student_logp, config: GateConfig) -> torch.Tensor:
    """The gate in [0, 1], never part of the gradient."""
    return torch.sigmoid(config.kappa * (_logp("student_logp", student_logp).detach() - config.threshold))


def assimilation_loss(student_logp: torch.Tensor, mask: torch.Tensor, config: GateConfig,
                      gate_logp: torch.Tensor | None = None) -> torch.Tensor:
    """Mean over demonstrations of sum(w * nll) / sum(w). Shapes are [T] or [batch, T].

    `mask` marks the target tokens. The gate reads `gate_logp`, the student's
    log-probabilities from before the update, or the current ones when it is not given.
    """
    mask = mask.bool()
    if student_logp.shape != mask.shape or (gate_logp is not None and gate_logp.shape != mask.shape):
        raise ValueError("student_logp, mask and gate_logp have the same shape")
    if not mask.any(dim=-1).all():
        raise ValueError("every demonstration needs at least one target token")
    # padding may hold anything, so it is replaced before the checks and the gradient
    live = _logp("student_logp", student_logp.masked_fill(~mask, 0.0))
    gate = live.detach() if gate_logp is None else _logp("gate_logp", gate_logp.masked_fill(~mask, 0.0)).detach()
    # softmax(log w) is w / sum(w), and it holds when every w is too small for a float
    log_w = F.logsigmoid(config.kappa * (gate - config.threshold)).masked_fill(~mask, -torch.inf)
    return -(torch.softmax(log_w, dim=-1) * live).sum(dim=-1).mean()


def sft_example(problem: str, demo: Trajectory, task_reward: float, answer: str,
                success: float = 1.0, think_open: bool = False) -> dict[str, str] | None:
    """The student's training pair, or None when the demonstration did not succeed or leaks.

    The pair holds the plain problem and the demonstration: no c, and no private plan.
    """
    if not task_reward >= success or leak_flags(demo, problem, answer):
        return None
    return {"prompt": problem, "completion": demo.student_target(think_open)[0]}
