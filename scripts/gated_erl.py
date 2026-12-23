#!/usr/bin/env python3
"""Gated Experiential Reinforcement Learning (ERL, arXiv:2602.13949) plus the
Gen-8 state-guided repair layer (workbook #211, arXiv:2612.26329).

Workbook #87 stays intact (gate, ErlExperience, L_distill on x -> y2). The
Gen-8 additions are written from the STIR paper's text interface and the
Apache-2.0 erikcik/cad-print-lora matched-control analysis:

- ``AgentState``: the 8-field structured execution-evidence packet
  (Intent, Control, Evidence, Decisions, Artifacts, SideEffects, Lineage,
  Provenance) that replaces raw stderr dumps in the reflect input.
- Context-preserving masked GRPO: the <=768-token public-evidence
  ``[repair_hint]`` stays in the student context (loss_mask 0) and only the
  student's own tokens carry loss (loss_mask 1). The 768-token cap is strict.
- Sparse STIRs: verified slot replacement of failed slots in sparse-success
  groups, plus the matched-control paired-bootstrap gate (accepted G vs
  rejected E).
"""
from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import torch
import torch.nn.functional as F

SCHEMA = "gated-erl/1"
DEFAULT_PASS_THRESHOLD = 1.0

AGENT_STATE_SCHEMA = "agent-state/1"
AGENT_STATE_FIELDS = (
    "Intent",
    "Control",
    "Evidence",
    "Decisions",
    "Artifacts",
    "SideEffects",
    "Lineage",
    "Provenance",
)
# Student-visible subset for the in-context [repair_hint]: Lineage and
# Provenance stay in the audit record.
REPAIR_HINT_FIELDS = (
    "Intent",
    "Control",
    "Evidence",
    "Decisions",
    "Artifacts",
    "SideEffects",
)
REPAIR_HINT_TAG = "repair_hint"
REPAIR_HINT_MAX_TOKENS = 768

MASKED_GRPO_SCHEMA = "gated-erl-grpo-masked/1"
# Reference sparse-repair layout: two context tokens, one student token, a
# context gap, one student token. Context stays in the forward pass.
MASKED_GRPO_EXAMPLE_LOSS_MASK = (0, 0, 1, 0, 1)

SPARSE_STIRS_SCHEMA = "sparse-stirs/1"
PAIRED_BOOTSTRAP_SCHEMA = "matched-control-paired-bootstrap/1"


class GatedErlError(ValueError):
    pass


class RepairHintTooLong(GatedErlError):
    """The public-evidence [repair_hint] exceeded the strict 768-token cap."""

    def __init__(self, tokens: int, max_tokens: int = REPAIR_HINT_MAX_TOKENS) -> None:
        super().__init__(f"repair_hint is {tokens} tokens; cap is {max_tokens}")
        self.tokens = int(tokens)
        self.max_tokens = int(max_tokens)


# --------------------------------------------------------------- AgentState


@dataclass(frozen=True)
class AgentState:
    """Structured execution evidence replacing a raw stderr dump.

    The eight packet fields are Intent, Control, Evidence, Decisions,
    Artifacts, SideEffects, Lineage and Provenance. Build one with
    ``build_agent_state``; the wire form is ``agent_state_packet`` (the eight
    capitalized keys plus the schema tag).
    """

    intent: str
    control: dict[str, Any] = field(default_factory=dict)
    evidence: tuple[str, ...] = ()
    decisions: tuple[str, ...] = ()
    artifacts: tuple[str, ...] = ()
    side_effects: tuple[str, ...] = ()
    lineage: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    schema: str = AGENT_STATE_SCHEMA


def _text_lines(name: str, values: Sequence[str] | None) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise GatedErlError(f"{name} must be a sequence of lines, not a string")
    out: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise GatedErlError(f"{name} entries must be strings, got {type(value).__name__}")
        out.append(value)
    return tuple(out)


def _mapping(name: str, values: Mapping[str, Any] | None) -> dict[str, Any]:
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise GatedErlError(f"{name} must be a mapping")
    return dict(values)


def build_agent_state(
    *,
    intent: str,
    control: Mapping[str, Any] | None = None,
    evidence: Sequence[str] | None = None,
    decisions: Sequence[str] | None = None,
    artifacts: Sequence[str] | None = None,
    side_effects: Sequence[str] | None = None,
    lineage: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> AgentState:
    """Build a validated 8-field AgentState packet."""
    if not isinstance(intent, str) or not intent.strip():
        raise GatedErlError("AgentState.Intent must be a non-empty string")
    return AgentState(
        intent=intent.strip(),
        control=_mapping("Control", control),
        evidence=_text_lines("Evidence", evidence),
        decisions=_text_lines("Decisions", decisions),
        artifacts=_text_lines("Artifacts", artifacts),
        side_effects=_text_lines("SideEffects", side_effects),
        lineage=_mapping("Lineage", lineage),
        provenance=_mapping("Provenance", provenance),
    )


def agent_state_packet(state: AgentState) -> dict[str, Any]:
    """Wire form: schema tag plus the eight capitalized packet fields."""
    if not isinstance(state, AgentState):
        raise GatedErlError("agent_state_packet expects an AgentState")
    return {
        "schema": state.schema,
        "Intent": state.intent,
        "Control": dict(state.control),
        "Evidence": list(state.evidence),
        "Decisions": list(state.decisions),
        "Artifacts": list(state.artifacts),
        "SideEffects": list(state.side_effects),
        "Lineage": dict(state.lineage),
        "Provenance": dict(state.provenance),
    }


def parse_agent_state(payload: Mapping[str, Any]) -> AgentState:
    """Strict inverse of ``agent_state_packet``: all eight fields, no extras."""
    if not isinstance(payload, Mapping):
        raise GatedErlError("AgentState packet must be a mapping")
    keys = set(payload) - {"schema"}
    missing = [name for name in AGENT_STATE_FIELDS if name not in keys]
    extra = sorted(str(name) for name in keys - set(AGENT_STATE_FIELDS))
    if missing:
        raise GatedErlError(f"AgentState packet missing fields: {', '.join(missing)}")
    if extra:
        raise GatedErlError(f"AgentState packet has unknown fields: {', '.join(extra)}")
    schema = payload.get("schema", AGENT_STATE_SCHEMA)
    if schema != AGENT_STATE_SCHEMA:
        raise GatedErlError(f"AgentState schema {schema!r} != {AGENT_STATE_SCHEMA!r}")
    return build_agent_state(
        intent=payload["Intent"],
        control=payload["Control"],
        evidence=payload["Evidence"],
        decisions=payload["Decisions"],
        artifacts=payload["Artifacts"],
        side_effects=payload["SideEffects"],
        lineage=payload["Lineage"],
        provenance=payload["Provenance"],
    )


def agent_state_from_stderr(
    stderr: str,
    *,
    intent: str,
    command: str | None = None,
    exit_code: int | None = None,
    provenance: Mapping[str, Any] | None = None,
    max_evidence_lines: int = 40,
) -> AgentState:
    """Wrap legacy raw stderr as the Evidence field of a structured packet.

    The tail of stderr is kept (tracebacks end there); Control carries the
    command and exit code when the caller knows them.
    """
    if max_evidence_lines <= 0:
        raise GatedErlError("max_evidence_lines must be positive")
    lines = [line for line in (stderr or "").splitlines() if line.strip()]
    if not lines and stderr:
        lines = [stderr]
    control: dict[str, Any] = {}
    if command is not None:
        control["command"] = command
    if exit_code is not None:
        control["exit_code"] = int(exit_code)
    return build_agent_state(
        intent=intent,
        control=control,
        evidence=lines[-max_evidence_lines:],
        provenance=dict(provenance or {}),
    )


def _render_lines(name: str, value: Any) -> list[str]:
    if isinstance(value, str):
        return [f"{name}: {value}"]
    if isinstance(value, Mapping):
        if not value:
            return [f"{name}: (none)"]
        lines = [f"{name}:"]
        for key in sorted(value, key=str):
            lines.append(f"  {key}: {value[key]}")
        return lines
    items = list(value)
    if not items:
        return [f"{name}: (none)"]
    return [f"{name}:"] + [f"  - {item}" for item in items]


def render_agent_state(state: AgentState, *, public_only: bool = False) -> str:
    """Stable text form of the 8-field packet (or the public-evidence subset)."""
    packet = agent_state_packet(state)
    names = REPAIR_HINT_FIELDS if public_only else AGENT_STATE_FIELDS
    lines = ["[AgentState:public]" if public_only else "[AgentState]"]
    for name in names:
        lines.extend(_render_lines(name, packet[name]))
    return "\n".join(lines)


# ------------------------------------------------------------- [repair_hint]


def count_tokens(
    text: str,
    *,
    tokenize: Callable[[str], Sequence[Any]] | None = None,
) -> int:
    """Token count for the strict repair-hint cap.

    Defaults to whitespace-delimited words; pass the model tokenizer
    (``tokenize(text) -> ids``) for exact accounting.
    """
    if tokenize is not None:
        return len(list(tokenize(text)))
    return len(text.split())


def render_repair_hint(
    state: AgentState,
    *,
    max_tokens: int = REPAIR_HINT_MAX_TOKENS,
    tokenize: Callable[[str], Sequence[Any]] | None = None,
) -> str:
    """Render the student-visible public-evidence ``[repair_hint]`` block.

    The cap is strict: more than ``max_tokens`` tokenizer tokens raises
    ``RepairHintTooLong``. The 768 default keeps the hint from turning into
    an over-helpful teacher answer the student can copy.
    """
    if max_tokens <= 0:
        raise GatedErlError("max_tokens must be positive")
    body = render_agent_state(state, public_only=True)
    text = f"[{REPAIR_HINT_TAG}]\n{body}\n[/{REPAIR_HINT_TAG}]"
    tokens = count_tokens(text, tokenize=tokenize)
    if tokens > max_tokens:
        raise RepairHintTooLong(tokens, max_tokens)
    return text


def repair_hint_ids(
    text: str,
    tokenize: Callable[[str], Sequence[int]],
    *,
    max_tokens: int = REPAIR_HINT_MAX_TOKENS,
) -> list[int]:
    """Tokenize a [repair_hint] block and enforce the same strict cap."""
    if max_tokens <= 0:
        raise GatedErlError("max_tokens must be positive")
    ids = list(tokenize(text))
    if len(ids) > max_tokens:
        raise RepairHintTooLong(len(ids), max_tokens)
    return ids


# ------------------------------------------------------- context-preserving GRPO


@dataclass(frozen=True)
class MaskedGrpoExample:
    """One prompt + [repair_hint] + student response laid out for masked GRPO.

    ``loss_mask`` is aligned with the prediction positions (same length as
    ``input_ids``): 1 means the next-token target at that position is a
    student token and carries loss; 0 means the token stays in the context
    (prompt, the <=768-token public-evidence hint, or the trailing token with
    no target). ``labels`` is the shifted next-token target, ``-100`` off-mask.
    """

    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    loss_mask: tuple[int, ...]
    prompt_tokens: int
    hint_tokens: int
    response_tokens: int
    schema: str = MASKED_GRPO_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_loss_mask(loss_mask: Sequence[int]) -> tuple[int, ...]:
    """Normalize a 0/1 loss_mask; refuse empty masks and non-binary entries."""
    if isinstance(loss_mask, (str, bytes)) or not isinstance(loss_mask, Sequence):
        raise GatedErlError("loss_mask must be a sequence of 0/1 flags")
    out: list[int] = []
    for index, value in enumerate(loss_mask):
        if isinstance(value, bool):
            out.append(int(value))
        elif isinstance(value, int) and value in (0, 1):
            out.append(int(value))
        else:
            raise GatedErlError(f"loss_mask[{index}] must be 0 or 1, got {value!r}")
    if not out:
        raise GatedErlError("loss_mask must not be empty")
    return tuple(out)


def build_loss_mask(spans: Sequence[tuple[int, int]], total_len: int) -> tuple[int, ...]:
    """0/1 loss mask of ``total_len`` with ones inside the [start, end) spans.

    ``build_loss_mask([(2, 3), (4, 5)], 5) == (0, 0, 1, 0, 1)``.
    """
    if total_len <= 0:
        raise GatedErlError("total_len must be positive")
    mask = [0] * total_len
    for span in spans:
        if len(span) != 2:
            raise GatedErlError("each span must be a (start, end) pair")
        start, end = span
        if not (0 <= start < end <= total_len):
            raise GatedErlError(f"span ({start}, {end}) outside 0..{total_len}")
        for index in range(start, end):
            mask[index] = 1
    return tuple(mask)


def build_masked_grpo_example(
    prompt_ids: Sequence[int],
    hint_ids: Sequence[int],
    response_ids: Sequence[int],
    *,
    max_hint_tokens: int = REPAIR_HINT_MAX_TOKENS,
    ignore_index: int = -100,
) -> MaskedGrpoExample:
    """Assemble prompt + [repair_hint] + student response for masked GRPO.

    Unlike the context-stripped ``labels_distill_xy2`` loss the hint stays in
    the forward context (loss_mask 0) while only the student response tokens
    carry loss (loss_mask 1). The hint is capped strictly at <= 768 tokens.
    """
    if max_hint_tokens <= 0:
        raise GatedErlError("max_hint_tokens must be positive")
    prompt = [int(token) for token in prompt_ids]
    hint = [int(token) for token in hint_ids]
    response = [int(token) for token in response_ids]
    if len(hint) > max_hint_tokens:
        raise RepairHintTooLong(len(hint), max_hint_tokens)
    if not response:
        raise GatedErlError("response_ids must contain at least one token")
    if not prompt and not hint:
        raise GatedErlError("prompt_ids + hint_ids need at least one context token")
    input_ids = prompt + hint + response
    total = len(input_ids)
    labels = [ignore_index] * total
    loss_mask = [0] * total
    response_start = len(prompt) + len(hint)
    # Position p predicts input_ids[p + 1]; response tokens start at response_start.
    for position in range(response_start - 1, total - 1):
        labels[position] = input_ids[position + 1]
        loss_mask[position] = 1
    return MaskedGrpoExample(
        input_ids=tuple(input_ids),
        labels=tuple(labels),
        loss_mask=tuple(loss_mask),
        prompt_tokens=len(prompt),
        hint_tokens=len(hint),
        response_tokens=len(response),
    )


def group_relative_advantages(
    rewards: Sequence[float],
    *,
    eps: float = 1e-6,
) -> tuple[float, ...]:
    """GRPO group-relative advantage: ``(r_i - mean) / (std + eps)``."""
    values = [float(reward) for reward in rewards]
    if not values:
        raise GatedErlError("rewards must not be empty")
    if not all(math.isfinite(value) for value in values):
        raise GatedErlError(f"rewards must be finite, got {values}")
    # A NaN eps gives NaN advantages, a negative one flips their sign, and 0 divides a tie by 0.
    if not 0 < eps < math.inf:
        raise GatedErlError(f"eps must be finite and positive, got {eps}")
    try:
        mean = sum(values) / len(values)
        scale = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
        advantages = tuple((v - mean) / (scale + eps) for v in values)
    except OverflowError:
        scale, advantages = math.inf, ()
    # Finite rewards near the float limit overflow the sum or the square. An infinite
    # scale turns every advantage into 0: finite, but the group trains nothing.
    if not all(map(math.isfinite, (scale, *advantages))):
        raise GatedErlError("rewards are too large to normalize")
    return advantages


def masked_grpo_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: torch.Tensor | Sequence[int],
    *,
    advantages: torch.Tensor | float | None = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Token-level GRPO loss restricted to ``loss_mask == 1`` positions.

    logits are ``[T, V]`` or ``[B, T, V]``; labels match ``logits.shape[:-1]``
    (shifted next-token targets, ``ignore_index`` elsewhere); loss_mask is the
    same shape (or ``[T]`` broadcast across the batch), values 0/1. Context
    tokens (mask 0, including the [repair_hint]) stay in the forward pass but
    never contribute. ``advantages`` is a scalar or ``[B]`` (group-relative
    advantage per sequence). Returns the NLL mean over active tokens, weighted
    by the advantage when given, and 0 when no token is active.

    The trained rows are upcast to float32 first. In bfloat16 a probability
    above about 0.998 rounds to 1 and its gradient to 0, and in float16 the
    token count overflows past 65,504. Raises on a non-finite advantage, and
    on a trained token whose NLL is not finite.
    """
    if logits.dim() == 2:
        logits_b = logits.unsqueeze(0)
        labels_b = torch.as_tensor(labels, device=logits.device).reshape(1, -1)
    elif logits.dim() == 3:
        logits_b = logits
        labels_b = torch.as_tensor(labels, device=logits.device)
        if labels_b.dim() == 1:
            labels_b = labels_b.unsqueeze(0).expand(logits_b.size(0), -1)
    else:
        raise GatedErlError("logits must be [T, V] or [B, T, V]")
    if labels_b.shape != logits_b.shape[:2]:
        raise GatedErlError("labels must match logits' batch and time dims")
    mask_b = torch.as_tensor(loss_mask, device=labels_b.device)
    if mask_b.dim() == 1:
        mask_b = mask_b.unsqueeze(0)
    if mask_b.shape != labels_b.shape:
        if mask_b.dim() == 2 and mask_b.size(0) == 1 and labels_b.dim() == 2:
            mask_b = mask_b.expand_as(labels_b)
        else:
            raise GatedErlError("loss_mask must match labels")
    if bool(((mask_b != 0) & (mask_b != 1)).any()):
        raise GatedErlError("loss_mask must contain only 0 and 1")
    active = (mask_b == 1) & (labels_b != ignore_index)
    dtype = torch.promote_types(logits_b.dtype, torch.float32)
    nll = F.cross_entropy(logits_b[active].to(dtype), labels_b[active], reduction="none")
    if not bool(torch.isfinite(nll).all()):
        raise GatedErlError("a trained token has a non-finite NLL: check its logits and label")
    if advantages is not None:
        adv = torch.as_tensor(advantages, dtype=dtype, device=logits_b.device)
        if adv.dim() != 0 and adv.shape != (logits_b.size(0),):
            raise GatedErlError("advantages must be a scalar or a [B] tensor")
        if not bool(torch.isfinite(adv).all()):
            raise GatedErlError("advantages must be finite")
        nll = nll * adv.reshape(-1, 1).expand(labels_b.shape)[active]
    loss = nll.sum() / max(1, nll.numel())
    # Finite advantages near the float32 limit overflow the product or the sum.
    if not bool(torch.isfinite(loss)):
        raise GatedErlError("the loss is not finite: the advantages are too large")
    return loss


# ------------------------------------------------------------- sparse STIRs


@dataclass(frozen=True)
class GroupSlot:
    """One sampled response inside a GRPO group."""

    response: str
    reward: float
    prompt: str = ""
    state: AgentState | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "response": self.response,
            "reward": float(self.reward),
            "state": agent_state_packet(self.state) if self.state is not None else None,
        }


@dataclass(frozen=True)
class SparseStirsResult:
    """Outcome of ``sparse_stirs_replace`` over one GRPO group."""

    slots: tuple[GroupSlot, ...]
    replaced: tuple[int, ...]
    rejected: tuple[int, ...]
    kind: str
    applied: bool
    schema: str = SPARSE_STIRS_SCHEMA

    @property
    def rewards(self) -> tuple[float, ...]:
        return tuple(float(slot.reward) for slot in self.slots)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "kind": self.kind,
            "applied": self.applied,
            "replaced": list(self.replaced),
            "rejected": list(self.rejected),
            "slots": [slot.to_dict() for slot in self.slots],
        }


def classify_group(
    rewards: Sequence[float],
    *,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
) -> str:
    """Classify a GRPO group: ``sparse_success``, ``all_fail`` or ``all_pass``."""
    values = [float(reward) for reward in rewards]
    if not values:
        raise GatedErlError("group must not be empty")
    passed = [value >= float(pass_threshold) for value in values]
    if all(passed):
        return "all_pass"
    if not any(passed):
        return "all_fail"
    return "sparse_success"


def sparse_stirs_replace(
    slots: Sequence[GroupSlot],
    *,
    repair: Callable[[int, GroupSlot], str | None],
    verify: Callable[[int, GroupSlot, str], bool],
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    max_replacements: int | None = None,
) -> SparseStirsResult:
    """STIRs: replace failed slots of a sparse-success group with verified repairs.

    Only sparse-success groups (at least one pass and one fail) are touched;
    all-fail groups belong to the shared-hint mode and all-pass groups need
    no repair. Each failed slot asks ``repair(slot_index, slot)`` for a
    candidate response; the candidate replaces the slot only after
    ``verify(slot_index, slot, candidate)`` confirms it (checked sandbox
    reentry). An unverified candidate or a ``None`` answer leaves the slot
    untouched and lands in ``rejected``.
    """
    items = list(slots)
    if not items:
        raise GatedErlError("group must not be empty")
    if max_replacements is not None and max_replacements < 0:
        raise GatedErlError("max_replacements must be >= 0")
    kind = classify_group([slot.reward for slot in items], pass_threshold=pass_threshold)
    if kind != "sparse_success":
        return SparseStirsResult(
            slots=tuple(items), replaced=(), rejected=(), kind=kind, applied=False,
        )
    out = list(items)
    replaced: list[int] = []
    rejected: list[int] = []
    attempts = 0
    for index, slot in enumerate(items):
        if float(slot.reward) >= float(pass_threshold):
            continue
        if max_replacements is not None and attempts >= max_replacements:
            break
        attempts += 1
        candidate = repair(index, slot)
        if candidate is None or not verify(index, slot, candidate):
            rejected.append(index)
            continue
        out[index] = GroupSlot(
            response=candidate,
            reward=float(pass_threshold),
            prompt=slot.prompt,
            state=slot.state,
        )
        replaced.append(index)
    return SparseStirsResult(
        slots=tuple(out), replaced=tuple(replaced), rejected=tuple(rejected),
        kind=kind, applied=True,
    )


# ------------------------------------- matched-control paired-bootstrap gate


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Matched-control paired-bootstrap gate result (accepted G vs rejected E)."""

    n: int
    n_dropped: int
    mean_g: float
    mean_e: float
    diff: float
    lo: float
    hi: float
    alpha: float
    n_boot: int
    seed: int
    passed: bool
    worse: bool
    schema: str = PAIRED_BOOTSTRAP_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _align_pairs(
    accepted: Mapping[str, float] | Sequence[float],
    rejected: Mapping[str, float] | Sequence[float],
) -> tuple[list[float], list[float], int]:
    if isinstance(accepted, Mapping) and isinstance(rejected, Mapping):
        shared = sorted(set(accepted) & set(rejected), key=str)
        g = [float(accepted[key]) for key in shared]
        e = [float(rejected[key]) for key in shared]
        dropped = len(set(accepted) ^ set(rejected))
        return g, e, dropped
    if isinstance(accepted, Mapping) or isinstance(rejected, Mapping):
        raise GatedErlError("both arms must be mappings by item, or both sequences")
    g = [float(x) for x in accepted]
    e = [float(x) for x in rejected]
    if len(g) != len(e):
        raise GatedErlError(f"paired arms must have equal length ({len(g)} != {len(e)})")
    return g, e, 0


def paired_bootstrap_gate(
    accepted: Mapping[str, float] | Sequence[float],
    rejected: Mapping[str, float] | Sequence[float],
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
    min_items: int = 1,
    advantage_floor: float = 0.0,
) -> PairedBootstrapResult:
    """Matched-control paired-bootstrap gate: accepted arm G vs rejected arm E.

    The two arms are paired on the items both cover (matching the
    pre-registered matched-control analysis); unmatched items are dropped and
    counted in ``n_dropped``. The statistic is the mean paired difference
    ``d_i = G_i - E_i``; its percentile bootstrap interval over items with a
    fixed seed gates the result: ``passed`` is True only when ``n >= min_items``
    and the interval's lower bound clears ``advantage_floor``.
    """
    if n_boot < 1:
        raise GatedErlError("n_boot must be >= 1")
    if not (0.0 < float(alpha) < 1.0):
        raise GatedErlError("alpha must be in (0, 1)")
    if min_items < 1:
        raise GatedErlError("min_items must be >= 1")
    g, e, dropped = _align_pairs(accepted, rejected)
    n = len(g)
    if n == 0:
        raise GatedErlError("no matched items between accepted and rejected arms")
    diffs = [a - b for a, b in zip(g, e)]
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        boots.append(total / n)
    boots.sort()
    lo = boots[int(alpha / 2.0 * n_boot)]
    hi = boots[min(n_boot - 1, max(0, int((1.0 - alpha / 2.0) * n_boot) - 1))]
    diff = sum(diffs) / n
    return PairedBootstrapResult(
        n=n,
        n_dropped=dropped,
        mean_g=sum(g) / n,
        mean_e=sum(e) / n,
        diff=diff,
        lo=lo,
        hi=hi,
        alpha=float(alpha),
        n_boot=int(n_boot),
        seed=int(seed),
        passed=(n >= min_items and lo > float(advantage_floor)),
        worse=hi < 0.0,
    )


# --------------------------------------------------- workbook #87 (unchanged)


ReflectFn = Callable[[str, str, str], tuple[str, str]]
StateReflectFn = Callable[[str, str, AgentState], tuple[str, str]]


@dataclass(frozen=True)
class ErlExperience:
    x: str
    y1: str
    stderr: str
    delta: str
    y2: str
    r1: float
    r2: float
    schema: str = SCHEMA
    state: AgentState | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.state is None:
            payload.pop("state", None)
        else:
            payload["state"] = agent_state_packet(self.state)
        return payload


def should_trigger_reflection(
    r_first: float,
    *,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
) -> bool:
    return float(r_first) < float(pass_threshold)


def distill_internalization_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    if logits.dim() != 2 or labels.dim() != 1 or logits.shape[0] != labels.shape[0]:
        raise GatedErlError("distill needs matching logits [T,V] and labels [T]")
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=ignore_index,
    )


def labels_distill_xy2(
    prompt_ids: Sequence[int],
    y2_ids: Sequence[int],
    *,
    ignore_index: int = -100,
) -> list[int]:
    seq = list(prompt_ids) + list(y2_ids)
    labels = [ignore_index] * len(seq)
    start = max(0, len(prompt_ids) - 1)
    for i in range(start, len(seq) - 1):
        labels[i] = seq[i + 1]
    return labels


def run_gated_experience(
    x: str,
    y1: str,
    r1: float,
    *,
    stderr: str,
    reward_y2: Callable[[str], float],
    reflect: ReflectFn,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    state: AgentState | None = None,
) -> tuple[ErlExperience | None, dict]:
    meta = {"reflection_triggered": False, "r1": float(r1)}
    if not should_trigger_reflection(r1, pass_threshold=pass_threshold):
        meta["gated"] = "passing_first_attempt"
        return None, meta
    delta, y2 = reflect(x, y1, stderr)
    r2 = float(reward_y2(y2))
    meta["reflection_triggered"] = True
    meta["r2"] = r2
    rec = ErlExperience(
        x=x,
        y1=y1,
        stderr=stderr,
        delta=delta,
        y2=y2,
        r1=float(r1),
        r2=r2,
        state=state,
    )
    return rec, meta


def run_gated_experience_state(
    x: str,
    y1: str,
    r1: float,
    *,
    state: AgentState,
    reward_y2: Callable[[str], float],
    reflect: StateReflectFn,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
) -> tuple[ErlExperience | None, dict]:
    """Gen-8 reflect path: the teacher sees the AgentState packet, not raw stderr."""
    if not isinstance(state, AgentState):
        raise GatedErlError("run_gated_experience_state needs an AgentState")
    meta = {"reflection_triggered": False, "r1": float(r1)}
    if not should_trigger_reflection(r1, pass_threshold=pass_threshold):
        meta["gated"] = "passing_first_attempt"
        return None, meta
    delta, y2 = reflect(x, y1, state)
    r2 = float(reward_y2(y2))
    meta["reflection_triggered"] = True
    meta["r2"] = r2
    rec = ErlExperience(
        x=x,
        y1=y1,
        stderr="\n".join(state.evidence),
        delta=delta,
        y2=y2,
        r1=float(r1),
        r2=r2,
        state=state,
    )
    return rec, meta


def experience_jsonl_line(rec: ErlExperience) -> str:
    return json.dumps(rec.to_dict(), ensure_ascii=False)


GEN8_TRAINER_SCHEMA = "gen8-trainer-config/1"


@dataclass(frozen=True)
class Gen8TrainerConfig:
    """Default Gen-8 trainer config (#15801).

    ``scaled_fp16_momentum`` is default-ON: the optimizer's first-moment
    buffer is held as FP16 at the 1,024x scale from
    ``scripts/scaled_fp16_momentum.py``, halving that state's bytes with
    no second persistent copy. Set it False only to fall back to the
    stock FP32 buffer for a debugging A/B.
    """
    optimizer: str = "adamw"  # "adamw" | "sgd"
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    momentum: float = 0.9  # sgd only
    momentum_scale: float = 1024.0
    scaled_fp16_momentum: bool = True  # opt-out flag; default-ON

    def to_dict(self) -> dict[str, Any]:
        return {"schema": GEN8_TRAINER_SCHEMA, **asdict(self)}


def build_optimizer(params, config: Gen8TrainerConfig = Gen8TrainerConfig()):
    """Construct the Gen-8 trainer optimizer from config.

    Default: the scaled-FP16 momentum variant (ScaledFP16AdamW or
    ScaledSGDMomentum). Opt-out (``scaled_fp16_momentum=False``) returns
    the plain torch optimizer with the same hyperparameters.
    """
    kwargs = {"lr": config.learning_rate, "weight_decay": config.weight_decay}
    if config.optimizer == "adamw":
        plain_cls, scaled_name = torch.optim.AdamW, "ScaledFP16AdamW"
    elif config.optimizer == "sgd":
        plain_cls, scaled_name = torch.optim.SGD, "ScaledSGDMomentum"
        kwargs["momentum"] = config.momentum
    else:
        raise GatedErlError(f"unknown Gen-8 optimizer {config.optimizer!r}")
    if not config.scaled_fp16_momentum:
        return plain_cls(params, **kwargs)
    import scaled_fp16_momentum  # sibling script; lazy so gated_erl stays torch-only
    return getattr(scaled_fp16_momentum, scaled_name)(
        params, momentum_scale=config.momentum_scale, **kwargs)
