"""Verified traces: what the lab spends its sample budget on.

A ``VerifiedTrace`` is one RSI-3 verified win as the Gen-8 packager emits it
(``selfforge-gen8-sft/1``): the candidate kernel that beat the compiled
baseline, the task it solved, and - when Coreglass captured it - the compiler
counters on both sides of the fix.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SFT_SCHEMA = "selfforge-gen8-sft/1"


@dataclass(frozen=True)
class CoreglassCounters:
    """Compiler counters on both sides of a fix (Coreglass / ``n_spills`` metadata)."""

    n_spills_ref: int      # register spills of the reference (compiled baseline) kernel
    n_spills_cand: int     # register spills of the candidate kernel
    registers_ref: int
    registers_cand: int
    diff_lines: int        # size of the change (added + removed lines)

    @property
    def spills_removed(self) -> int:
        return max(0, self.n_spills_ref - self.n_spills_cand)

    def to_dict(self) -> dict[str, int]:
        return {"n_spills_ref": self.n_spills_ref, "n_spills_cand": self.n_spills_cand,
                "registers_ref": self.registers_ref, "registers_cand": self.registers_cand,
                "diff_lines": self.diff_lines}


@dataclass(frozen=True)
class VerifiedTrace:
    id: str
    task_id: str
    op: str
    family: str
    backend: str
    reward: float
    speedup: float | None
    prompt: str
    completion: str
    tokens: int
    coreglass: CoreglassCounters | None = None
    embedding: tuple[float, ...] | None = None    # optional unit vector for clustering
    token_ids: tuple[int, ...] | None = None      # optional ready-made token ids (synthetic pools)

    @property
    def group(self) -> tuple[str, str]:
        """Fixes of the same task compete for credit."""
        return (self.task_id, self.op)


def parse_coreglass(raw: Mapping[str, Any] | None) -> CoreglassCounters | None:
    """Read the counters out of a packager row.

    Accepted shapes: ``row["coreglass"]`` with ``ref`` / ``cand`` counter
    blocks and ``diff_lines``; or the Triton ``compiled`` metadata as the rsi3
    autoresearch records it (``n_spills`` / ``num_regs`` per side)."""
    if not isinstance(raw, Mapping):
        return None
    ref, cand = raw.get("ref") or {}, raw.get("cand") or {}
    if not isinstance(ref, Mapping) or not isinstance(cand, Mapping):
        return None
    try:
        return CoreglassCounters(
            n_spills_ref=int(ref.get("n_spills", 0) or 0),
            n_spills_cand=int(cand.get("n_spills", 0) or 0),
            registers_ref=int(ref.get("num_regs", ref.get("registers", 0)) or 0),
            registers_cand=int(cand.get("num_regs", cand.get("registers", 0)) or 0),
            diff_lines=max(0, int(raw.get("diff_lines", 0) or 0)),
        )
    except (TypeError, ValueError):
        return None


def _messages_to_text(messages: Any) -> tuple[str, str]:
    if isinstance(messages, Sequence) and messages and isinstance(messages[0], Mapping):
        user = [m.get("content", "") for m in messages if m.get("role") == "user"]
        assistant = [m.get("content", "") for m in messages if m.get("role") == "assistant"]
        if assistant:
            return "\n".join(map(str, user)), str(assistant[-1])
    if isinstance(messages, Sequence) and messages and isinstance(messages[0], str):
        return str(messages[0]), str(messages[-1])
    return "", ""


def trace_from_row(row: Mapping[str, Any]) -> VerifiedTrace:
    """Build a trace from a ``selfforge-gen8-sft/1`` row (or a bare ``{id, messages}``)."""
    prompt, completion = _messages_to_text(row.get("messages"))
    if not completion:
        prompt, completion = str(row.get("prompt", "")), str(row.get("completion", ""))
    if not row.get("id"):
        raise ValueError("trace row without an id")
    return VerifiedTrace(
        id=str(row["id"]), task_id=str(row.get("task_id", "")), op=str(row.get("op", "")),
        family=str(row.get("family", "")), backend=str(row.get("backend", "")),
        reward=float(row.get("reward", 1.0) or 0.0),
        speedup=(float(row["speedup_vs_compiled_baseline"])
                 if row.get("speedup_vs_compiled_baseline") is not None else None),
        prompt=prompt, completion=completion,
        tokens=int(row.get("total_tokens") or (len(prompt) + len(completion)) // 4),
        coreglass=parse_coreglass(row.get("coreglass") or row.get("compiled")),
    )


def load_pool(paths: str | Path | Sequence[str | Path]) -> list[VerifiedTrace]:
    """Load verified traces from JSONL files (one packager row per line).

    Rows of other schemas are skipped; a file with no usable rows raises, so a
    mistyped path can never masquerade as an empty pool."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    pool: list[VerifiedTrace] = []
    seen: set[str] = set()
    for p in map(Path, paths):
        text = p.read_text(encoding="utf-8")
        for ln, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p}:{ln}: invalid JSON ({exc.msg})") from exc
            if not isinstance(row, Mapping) or not row.get("id"):
                continue
            if row.get("schema") not in (None, SFT_SCHEMA):
                continue
            t = trace_from_row(row)
            if t.id in seen:
                continue
            seen.add(t.id)
            pool.append(t)
    if not pool:
        raise ValueError("no verified traces loaded")
    return pool


# ---------------------------------------------------------------------------
# Synthetic pool (simulation + tests): K latent kernel families with distinct
# token distributions, each fix optionally carrying Coreglass counters.
# ---------------------------------------------------------------------------

def synthetic_pool(n: int = 2000, vocab: int = 32, families: int = 8, seed: int = 0,
                   spill_rate: float = 0.5, dist_seed: int = 0) -> list[VerifiedTrace]:
    """``dist_seed`` fixes the families' token distributions (so a dev pool drawn with
    another ``seed`` shares the generative structure and differs only in sequences)."""
    import random

    # Family f owns token ids [f * per, (f + 1) * per): the previous token identifies
    # the family, so P(next | prev) is a per-family distribution a student can learn
    # from a handful of traces (hashed ids collide across families and invite
    # memorising spurious bigrams instead).
    per = max(1, vocab // families)
    dist_rng = random.Random(dist_seed)
    fam_dist = []
    for _ in range(families):
        w = [dist_rng.random() ** 3 for _ in range(per)]
        s = sum(w)
        fam_dist.append([x / s for x in w])
    rng = random.Random(seed)
    pool: list[VerifiedTrace] = []
    for i in range(n):
        f = rng.randrange(families)
        seq = [f * per + rng.choices(range(per), weights=fam_dist[f], k=1)[0] for _ in range(6)]
        text = " ".join(f"k{f}t{t}" for t in seq)
        emb = [0.0] * families
        emb[f] = 1.0
        cg = None
        if rng.random() < spill_rate:
            before = rng.randint(1, 24)
            removed = rng.randint(0, before)
            cg = CoreglassCounters(n_spills_ref=before, n_spills_cand=before - removed,
                                   registers_ref=255, registers_cand=rng.randint(80, 255),
                                   diff_lines=rng.randint(2, 40))
        pool.append(VerifiedTrace(
            id=f"sim-{i:06d}", task_id=f"sim-task-{rng.randrange(max(1, n // 8)):04d}",
            op=f"sim_op_{f}", family=f"sim_family_{f}", backend="cuda",
            reward=1.0, speedup=1.5 + rng.random(), prompt=f"/* family {f} */\n",
            completion=text, tokens=len(seq), coreglass=cg, embedding=tuple(emb), token_ids=tuple(seq)))
    return pool


_TOKEN_DIGEST_LIMIT = 1 << 16
_TOKEN_DIGESTS: dict[str, int] = {}


def tokenize(text: str, vocab: int) -> list[int]:
    """Deterministic token ids for a text (hash of each whitespace token mod vocab).

    A token's digest does not depend on the text around it, so the sha256 is
    paid once per distinct token per process and only the ``% vocab`` is
    per-call; a corpus's recurring vocabulary is hashed once, not once per
    occurrence. The cache is bounded and cleared whole on overflow - ids are
    identical either way."""
    cache = _TOKEN_DIGESTS
    out = []
    for tok in text.split():
        h = cache.get(tok)
        if h is None:
            if len(cache) >= _TOKEN_DIGEST_LIMIT:
                cache.clear()
            h = int(hashlib.sha256(tok.encode()).hexdigest(), 16)
            cache[tok] = h
        out.append(h % vocab)
    return out


def token_row(t: VerifiedTrace, vocab: int, seq_len: int) -> list[int]:
    """The padded/truncated id row one trace contributes to a token tensor."""
    ids = list(t.token_ids) if t.token_ids else tokenize(t.completion or t.prompt, vocab)
    if len(ids) < 2:
        h = int(hashlib.sha256(t.id.encode()).hexdigest(), 16)
        ids = [h % vocab, (h + 1) % vocab]
    while len(ids) < seq_len:
        ids = ids + ids[: seq_len - len(ids)]
    return ids[:seq_len]


def token_rows(traces: Sequence[VerifiedTrace], vocab: int, seq_len: int,
               cache: dict | None = None) -> list[list[int]]:
    """One row per trace, in order. ``cache`` memoizes by content so a caller
    that revisits the same traces - the runner re-derives rows per batch,
    per probe and per eval pass - pays one derivation per trace."""
    if cache is None:
        cache = {}
    rows = []
    for t in traces:
        key = ("row", vocab, seq_len, t.id, t.completion or t.prompt, t.token_ids)
        row = cache.get(key)
        if row is None:
            row = token_row(t, vocab, seq_len)
            cache[key] = row
        rows.append(row)
    return rows


def trace_vector(t: VerifiedTrace, dim: int = 32) -> list[float]:
    """One vector per trace: the provided embedding, else a hashed bag of tokens."""
    if t.embedding is not None:
        return list(t.embedding)
    v = [0.0] * dim
    for tok in tokenize(t.completion or t.op or t.id, dim):
        v[tok] += 1.0
    return v


def trace_vectors(traces: Sequence[VerifiedTrace], dim: int = 32,
                  cache: dict | None = None) -> list[list[float]]:
    """Clustering vectors for a trace sequence, memoized by content under
    ``cache`` like ``token_rows``."""
    if cache is None:
        cache = {}
    rows = []
    for t in traces:
        key = ("vec", dim, t.id, t.completion or t.op or t.id, t.embedding)
        row = cache.get(key)
        if row is None:
            row = trace_vector(t, dim)
            cache[key] = row
        rows.append(row)
    return rows


def iter_batches(traces: Sequence[VerifiedTrace], batch_size: int, seed: int,
                 vocab: int, seq_len: int) -> Iterable[tuple[list[int], list[float]]]:
    """Yield ``(trace indices, token sequences)`` batches in a seeded order."""
    import random

    order = list(range(len(traces)))
    random.Random(seed).shuffle(order)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        yield idx, [tokenize(traces[i].completion, vocab)[:seq_len] for i in idx]
