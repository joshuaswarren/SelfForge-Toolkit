"""Dory 2.0: loop-cache hygiene and gate quantization floors.

Dory 2.0 lands two safety rules for looped models:

Last-loop KV ban
    During RLVR or OPD logprob passes the final loop iteration's KV
    cache must not be reused.  The last pass already carries the
    verdict signal; serving its cache back into earlier-position
    scoring lets the answer leak into the advantage estimate.  Other
    loops, and any SFT-style pass, may reuse their caches freely.

Gate dtype floor
    Loop gates and Householder reflection gates must be stored at
    ``Q8_0`` or better (``F16``, ``F32``).  Anything below Q8_0
    collapses the gate's selective weight onto a quantization grid
    coarse enough to flip loop routing decisions, so the loader
    refuses it by name.
"""
from __future__ import annotations

from typing import Any

BANNED_KV_MODES = frozenset({"rlvr", "opd"})

# Quantization qualities from worst to best.  The floor for loop and
# Householder gates is Q8_0.
GATE_QUALITY_ORDER = ("Q2_K", "Q4_0", "Q4_K", "Q8_0", "F16", "F32")
GATE_QUALITY_FLOOR = "Q8_0"
_FLOOR_INDEX = GATE_QUALITY_ORDER.index(GATE_QUALITY_FLOOR)

GATE_KINDS = ("loop", "householder")


def last_loop_kv_banned(mode: str, loop_index: int, total_loops: int) -> bool:
    """True when the given loop's KV must not be reused for ``mode``."""
    if mode not in BANNED_KV_MODES:
        return False
    return loop_index == total_loops - 1


class LoopKVCache:
    """Per-loop KV store that honours the last-loop ban on reuse."""

    def __init__(self, total_loops: int) -> None:
        if total_loops <= 0:
            raise ValueError(f"total_loops must be positive, got {total_loops!r}")
        self.total_loops = total_loops
        self._cache: dict[int, Any] = {}

    def store(self, loop_index: int, kv: Any) -> None:
        if not (0 <= loop_index < self.total_loops):
            raise ValueError(f"loop_index {loop_index!r} outside 0..{self.total_loops - 1}")
        self._cache[loop_index] = kv

    def fetch(self, loop_index: int, mode: str) -> Any:
        """Serve the cached KV unless the mode bans this loop's reuse."""
        if last_loop_kv_banned(mode, loop_index, self.total_loops):
            raise KeyError(
                f"last-loop KV reuse is banned for {mode!r} logprob passes "
                f"(loop {loop_index} of {self.total_loops})"
            )
        return self._cache[loop_index]


def validate_gate_dtype(gate_kind: str, dtype: str) -> str:
    """Return the dtype if it meets the floor, else raise naming the gate."""
    if gate_kind not in GATE_KINDS:
        raise ValueError(f"unknown gate kind {gate_kind!r}: expected one of {GATE_KINDS}")
    if dtype not in GATE_QUALITY_ORDER:
        raise ValueError(f"unknown gate dtype {dtype!r}: expected one of {GATE_QUALITY_ORDER}")
    if GATE_QUALITY_ORDER.index(dtype) < _FLOOR_INDEX:
        raise ValueError(
            f"{gate_kind} gate dtype {dtype} is below the {GATE_QUALITY_FLOOR} floor; "
            f"refusing to load - requantize the gate to {GATE_QUALITY_FLOOR} or F16/F32"
        )
    return dtype


def enforce_gate_dtypes(gates: dict[str, str]) -> dict[str, str]:
    """Validate every loop/Householder gate dtype, returning them on success."""
    checked: dict[str, str] = {}
    for gate_kind, dtype in gates.items():
        checked[gate_kind] = validate_gate_dtype(gate_kind, dtype)
    return checked
