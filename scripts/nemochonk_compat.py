"""Pure helpers for NemoChonk serving and OpenAI-compatible request boundaries."""
from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable

NEMOCHONK_MIN_CAPABILITY = 90
B12X_CAPABILITIES = frozenset({120, 121})
NEMOCHONK_BASE_ARGS = (
    "--tokenizer-mode", "mistral",
    "--config-format", "mistral",
    "--enable-auto-tool-choice",
    "--tool-call-parser", "mistral",
    "--reasoning-parser", "mistral",
)
REASONING_EFFORT_LEVELS = ("low", "high", "max")

_TOOL_CALL_ID_RE = re.compile(r"^[A-Za-z0-9]{9}$")
_BASE62_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_BASE62_9_SPACE = 62**9
_EFFORT_ALIASES = {
    "none": "low", "off": "low", "minimal": "low", "low": "low",
    "moderate": "high", "medium": "high", "high": "high",
    "xhigh": "max", "max": "max", "maximum": "max", "ultra": "max",
}


def _capability_value(capability: tuple[int, int]) -> int:
    if (
        not isinstance(capability, (tuple, list))
        or len(capability) != 2
        or any(isinstance(part, bool) or not isinstance(part, int) for part in capability)
    ):
        raise TypeError("capability must be a (major, minor) integer pair")
    major, minor = capability
    if major < 0 or not 0 <= minor <= 9:
        raise ValueError("capability values must be non-negative and minor must be at most 9")
    return major * 10 + minor


def nemochonk_serve_args(
    capability: tuple[int, int], *, packed_moe: bool = False
) -> list[str]:
    """Return vLLM arguments for NemoChonk at a CUDA compute capability.

    The model floor is SM90. SM120 and SM121 select the b12x linear backend;
    the b12x MoE backend is explicit because it requires packed-weight MoE.
    """
    value = _capability_value(capability)
    if not isinstance(packed_moe, bool):
        raise TypeError("packed_moe must be a bool")
    if value < NEMOCHONK_MIN_CAPABILITY:
        raise ValueError(
            f"NemoChonk requires compute capability >= 9.0; got {capability[0]}.{capability[1]}"
        )
    args = list(NEMOCHONK_BASE_ARGS)
    if value in B12X_CAPABILITIES:
        args.extend(("--linear-backend", "b12x"))
        if packed_moe:
            args.extend(("--moe-backend", "b12x"))
    return args


def _base62_9(value: str) -> str:
    number = int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest(), "big") % _BASE62_9_SPACE
    chars = []
    for _ in range(9):
        number, remainder = divmod(number, 62)
        chars.append(_BASE62_ALPHABET[remainder])
    return "".join(reversed(chars))


def _validate_tool_call_id(tool_call_id: str) -> None:
    if not isinstance(tool_call_id, str):
        raise TypeError("tool_call_id must be a string")
    if not tool_call_id:
        raise ValueError("tool_call_id must not be empty")


class ToolCallIdNormalizer:
    """Map arbitrary IDs to nine base62 characters and restore them later.

    Reserve every already-valid ID from a conversation before normalizing its
    invalid IDs. This prevents a generated ID from shadowing a valid ID that
    appears later in the history. Repeated source IDs are stable, and hash
    collisions receive deterministic retry inputs.
    """

    def __init__(self, *, reserved_ids: Iterable[str] = ()) -> None:
        reserved = list(reserved_ids)
        for tool_call_id in reserved:
            _validate_tool_call_id(tool_call_id)
        self._reserved = {value for value in reserved if _TOOL_CALL_ID_RE.fullmatch(value)}
        self._forward: dict[str, str] = {}
        self._reverse: dict[str, str] = {}

    def normalize(self, tool_call_id: str) -> str:
        _validate_tool_call_id(tool_call_id)
        previous = self._forward.get(tool_call_id)
        if previous is not None:
            return previous
        if _TOOL_CALL_ID_RE.fullmatch(tool_call_id):
            owner = self._reverse.get(tool_call_id)
            if owner is not None and owner != tool_call_id:
                raise ValueError(
                    "valid tool_call_id collides with an earlier generated ID; "
                    "reserve all valid conversation IDs before normalizing"
                )
            self._forward[tool_call_id] = tool_call_id
            self._reverse[tool_call_id] = tool_call_id
            return tool_call_id

        attempt = 0
        while True:
            retry_input = tool_call_id if attempt == 0 else f"{tool_call_id}\0{attempt}"
            candidate = _base62_9(retry_input)
            if candidate not in self._reserved and candidate not in self._reverse:
                break
            attempt += 1
        self._forward[tool_call_id] = candidate
        self._reverse[candidate] = tool_call_id
        return candidate

    def restore(self, normalized_id: str) -> str:
        """Return the source ID, raising for IDs not produced by this normalizer."""
        _validate_tool_call_id(normalized_id)
        try:
            return self._reverse[normalized_id]
        except KeyError as exc:
            raise KeyError(f"unknown normalized tool_call_id: {normalized_id!r}") from exc


def _effort_level(value: str | int | float | None, *, field: str) -> str:
    if value is None:
        return "high"
    if isinstance(value, bool):
        raise TypeError(f"{field} must be a level name or a number from 0 to 1")
    if isinstance(value, (int, float)):
        numeric = float(value)
        if not math.isfinite(numeric) or not 0 <= numeric <= 1:
            raise ValueError(f"{field} numeric value must be finite and between 0 and 1")
        if numeric < 1 / 3:
            return "low"
        if numeric < 2 / 3:
            return "high"
        return "max"
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a level name or a number from 0 to 1")
    normalized = value.strip().lower()
    if normalized in _EFFORT_ALIASES:
        return _EFFORT_ALIASES[normalized]
    try:
        numeric = float(normalized)
    except ValueError as exc:
        raise ValueError(f"unknown {field}: {value!r}") from exc
    return _effort_level(numeric, field=field)


def validate_reasoning_effort_floor(
    requested: str | int | float | None,
    minimum: str | int | float = "low",
) -> str:
    """Return the canonical effort, rejecting values below the required floor."""
    level = _effort_level(requested, field="reasoning_effort")
    floor = _effort_level(minimum, field="reasoning_effort floor")
    if REASONING_EFFORT_LEVELS.index(level) < REASONING_EFFORT_LEVELS.index(floor):
        raise ValueError(f"reasoning_effort {level!r} is below required floor {floor!r}")
    return level
