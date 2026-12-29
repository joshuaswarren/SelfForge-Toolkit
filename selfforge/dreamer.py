"""Local Remnic-Dreamer transitions and density reward (https://supermemory.ai/learner-1/).

A delta is an ordered JSON array of writes. Times are integer seconds on a
stream-local clock. A positive TTL keeps the target active on [at, at + ttl);
zero forgets immediately. Expiry applies to the targeted version only.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import chain
import re

MAX_WRITES = 32
_FIELDS = {
    "new": {"op", "id", "text"},
    "update": {"op", "id", "text", "previous"},
    "extend": {"op", "id", "text", "parent"},
    "derive": {"op", "id", "text", "parents"},
    "forget": {"op", "target", "ttl"},
}


def _identifier(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
        raise ValueError(
            "expected a 1-64 character alphanumeric, underscore or dash ID"
        )
    return value


@dataclass(frozen=True)
class Memory:
    text: str
    previous: str | None = None
    parents: tuple[str, ...] = ()  # one for extend, two or more for derive
    expires_at: int | None = None


@dataclass(frozen=True)
class State:
    at: int = 0
    active: dict[str, Memory] = field(default_factory=dict)
    history: dict[str, Memory] = field(default_factory=dict)  # superseded versions
    forgotten: frozenset[str] = frozenset()  # reserve IDs without their contents

    def advance(self, at: int) -> State:
        if type(at) is not int or at < self.at:
            raise ValueError("expected nondecreasing integer seconds")
        expired = {
            key
            for key, m in chain(self.active.items(), self.history.items())
            if m.expires_at is not None and at >= m.expires_at
        }
        return replace(
            self,
            at=at,
            forgotten=self.forgotten | expired,
            active={k: v for k, v in self.active.items() if k not in expired},
            history={k: v for k, v in self.history.items() if k not in expired},
        )

    def apply(self, delta: list[dict]) -> State:
        """Verify and replay atomically, including references within this step."""
        if not isinstance(delta, list) or len(delta) > MAX_WRITES:
            raise ValueError(f"delta must be an array of at most {MAX_WRITES} writes")
        active, history = self.active.copy(), self.history.copy()
        forgotten = set(self.forgotten)
        for write in delta:
            op = write.get("op") if isinstance(write, dict) else None
            if not isinstance(op, str) or write.keys() != _FIELDS.get(op):
                raise ValueError("unknown operation or incorrect fields")
            if op == "forget":
                target, ttl = _identifier(write["target"]), write["ttl"]
                if type(ttl) is not int or ttl < 0:
                    raise ValueError("ttl must be nonnegative integer seconds")
                if target not in active or active[target].expires_at is not None:
                    raise ValueError("forget requires an active, unscheduled target")
                if ttl:
                    active[target] = replace(active[target], expires_at=self.at + ttl)
                else:
                    del active[target]
                    forgotten.add(target)
                continue

            key, text = _identifier(write["id"]), write["text"]
            if key in active or key in history or key in forgotten:
                raise ValueError("memory ID already used")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("memory text must be a nonempty string")
            previous, parents = None, ()
            if op == "update":
                previous = _identifier(write["previous"])
                if previous not in active:
                    raise ValueError("previous version must be active")
                history[previous] = active.pop(previous)
            elif op == "extend":
                parents = (_identifier(write["parent"]),)
            elif op == "derive":
                if not isinstance(write["parents"], list):
                    raise ValueError("parents must be an array")
                parents = tuple(_identifier(p) for p in write["parents"])
                if len(set(parents)) != len(parents) or len(parents) < 2:
                    raise ValueError("derive requires two or more distinct parents")
            if not all(p in active for p in parents):
                raise ValueError("parent must be active")
            active[key] = Memory(text, previous, parents)
        return State(self.at, active, history, frozenset(forgotten))


def _fact(text: str) -> str:
    # Keep case, punctuation and qualifiers: even a small change can alter status.
    return " ".join(text.split())


def verify_reference(state: State, reference: list[dict]) -> State:
    """Check a trusted minimal delta, including obvious redundancy, before use."""
    result = state.apply(reference)
    seen = {_fact(m.text) for m in state.active.values()}
    for write in reference:
        if write["op"] == "forget":
            if write["ttl"] and write["target"] not in result.active:
                raise ValueError("reference schedules expiry on a superseded version")
            continue
        fact = _fact(write["text"])
        if fact in seen or write["id"] not in result.active:
            raise ValueError("reference repeats or discards a fact")
        seen.add(fact)
    return result


def _signature(write: dict, ids: dict[str, str]) -> tuple:
    """Compare operation and edges, not spelling of freshly generated IDs."""
    op = write["op"]
    if op == "forget":
        return op, ids.get(write["target"]), write["ttl"]
    if op == "derive":
        links = frozenset(ids.get(p) for p in write["parents"])
    else:
        links = ids.get(write.get("previous", write.get("parent")))
    return op, _fact(write["text"]), links


def density_reward(state: State, reference: list[dict], candidate: list[dict]) -> float:
    """Local exact-match proxy for a semantic judge; the reference is Δ_t*.

    Each gold write earns credit once. Charge every unmatched write (including
    repetitions) one unit, normalized by *gold* size, not rollout length. An
    invalid rollout gets the floor; bad gold is a dataset error, never a reward.
    """
    verify_reference(state, reference)
    try:
        state.apply(candidate)
    except ValueError:
        return -1.0
    if not reference:
        return -1.0 if candidate else 1.0

    gold_ids = {key: key for key in state.active}
    aliases = gold_ids.copy()
    remaining = {}
    for write in reference:
        remaining[_signature(write, gold_ids)] = write
        if "id" in write:
            gold_ids[write["id"]] = write["id"]

    hits = 0
    for write in candidate:
        match = remaining.pop(_signature(write, aliases), None)
        if match is not None:
            hits += 1
            if "id" in write:
                aliases[write["id"]] = match["id"]
    extras = len(candidate) - hits
    return max(-1.0, (hits - extras) / len(reference))
