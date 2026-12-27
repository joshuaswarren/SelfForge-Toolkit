#!/usr/bin/env python3
"""Deterministic rollback promoter for dynamic n-gram memory (Workbook #212).

Clean-room implementation of the promotion/rollback contract described in
"Fast to Write, Slow to Learn" (Hart & Pennanen, doi.org/10.5281/zenodo.23604600)
— the two-layer TensorFold Memory design where instant n-gram notes sit under
a slow learning layer, and a mechanism "looks at the facts in use that stay
unchanged and finds the most useful of them" for promotion, while "a change
or take-back reaches the notes at once". No upstream code is used; the rules
below are written from the paper's public description so the same op journal
always produces the same promotions, rollbacks and live set.

Model:

- Facts live in a note store keyed by subject. Every note is versioned:
  ``teach`` creates v1, ``correct`` (a change of mind) appends v(n+1) that
  supersedes, and ``take_back`` retracts the newest live version. The live
  version is the non-retracted version with the greatest ``effective_date``
  (a correction dated in the past never outranks a newer-dated fact); ties
  break by arrival order.
- Retrieval is the n-gram part: subjects and queries map to normalized word
  n-gram sets and a lookup ranks live facts by overlap, so a differently
  worded question still reaches the same subject. The index is derived —
  replaying the journal rebuilds it identically.
- Promotion is deterministic: a live fact becomes eligible when it has not
  changed for at least ``min_stable`` journal positions AND has been used
  at least ``min_uses`` times. Each promotion pass ranks every eligible
  fact by (uses desc, age desc, fact_id asc) and promotes at most ``top_k``,
  pinning the live version.
- Rollback is immediate and deterministic: the moment a promoted fact's
  pinned version is superseded or retracted, the promoter emits a
  ``rollback`` order and clears the promotion — the note layer is correct
  at once; the order is what the slow layer replays when it catches up.
  Rollback events sort by (promotion_seq, fact_id) so bursts are stable.

Every entry point is a pure function of the op journal: replaying it twice
yields identical state and identical events, which is the determinism the
slow layer's correction pass relies on.

Usage:
    python3 scripts/ngram_rollback_promoter.py --journal ops.jsonl --receipt out.json
    python3 scripts/ngram_rollback_promoter.py --journal ops.jsonl --events
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "ngram-rollback-promoter/1"
DEFAULT_MIN_STABLE = 4
DEFAULT_MIN_USES = 2
DEFAULT_TOP_K = 8
DEFAULT_NGRAM = 2

_WS = re.compile(r"\s+")
_NONWORD = re.compile(r"[^\w\s]", re.UNICODE)


class PromoterError(ValueError):
    """A journal op or promoter argument is malformed."""


def _norm_words(text: str) -> list[str]:
    """Normalized word stream: lowercase, punctuation stripped, ws-collapsed."""
    return _WS.sub(" ", _NONWORD.sub(" ", text.lower())).split()


def word_ngrams(text: str, n: int = DEFAULT_NGRAM) -> frozenset[tuple[str, ...]]:
    """Word n-gram set of a text; a document shorter than n contributes its whole."""
    words = _norm_words(text)
    if not words:
        return frozenset()
    if len(words) < n:
        return frozenset([tuple(words)])
    return frozenset(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def _overlap(a: frozenset[tuple[str, ...]], b: frozenset[tuple[str, ...]]) -> float:
    """Jaccard-style containment of `a` inside `b` (0 when either is empty)."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass(frozen=True)
class NoteVersion:
    """One immutable version of a subject's fact."""

    fact_id: str          # f"{subject}#v{version}" — stable identity
    subject: str
    text: str
    version: int
    seq: int              # journal position that created it
    effective_date: str   # "" when undated; live ordering compares this first
    ngrams: frozenset[tuple[str, ...]]


@dataclass
class SubjectState:
    """Mutable per-subject state the journal folds into."""

    subject: str
    versions: list[NoteVersion] = field(default_factory=list)
    retracted: set[int] = field(default_factory=set)
    uses: int = 0
    promoted_version: int | None = None
    promotion_seq: int | None = None

    def live(self) -> NoteVersion | None:
        """Newest non-retracted version: greatest (effective_date, seq)."""
        live = [v for v in self.versions if v.version not in self.retracted]
        if not live:
            return None
        return max(live, key=lambda v: (v.effective_date, v.seq))

    def stable_for(self, now_seq: int) -> int:
        """Journal positions since the live version was written (0 if none)."""
        v = self.live()
        return 0 if v is None else now_seq - v.seq


@dataclass(frozen=True)
class Promotion:
    """A pinned promotion: fact_id at version promoted_seq, waiting on no one."""

    fact_id: str
    subject: str
    version: int
    seq: int              # journal position of the promotion decision
    uses: int


@dataclass(frozen=True)
class Rollback:
    """A deterministic demotion order for the slow layer."""

    fact_id: str
    subject: str
    version: int
    seq: int              # journal position that made the pin stale
    reason: str           # version_superseded | retracted


@dataclass(frozen=True)
class PromoterResult:
    """Fold of one journal: final state plus the ordered event log."""

    live_facts: dict[str, NoteVersion]
    promotions: tuple[Promotion, ...]
    rollbacks: tuple[Rollback, ...]
    pending_promotions: tuple[Promotion, ...]   # active pins after the last op
    ops_read: int
    events: tuple[dict[str, Any], ...]


class Promoter:
    """Deterministic promoter over a folded op journal.

    ``run`` replays every op in order; promotions and rollbacks are emitted
    as soon as their conditions hold, and both the final state and the event
    order depend only on the journal — never on wall time or iteration order.
    """

    def __init__(self, *, min_stable: int = DEFAULT_MIN_STABLE,
                 min_uses: int = DEFAULT_MIN_USES, top_k: int = DEFAULT_TOP_K,
                 ngram: int = DEFAULT_NGRAM) -> None:
        if min_stable < 1:
            raise PromoterError("min_stable must be >= 1")
        if min_uses < 1:
            raise PromoterError("min_uses must be >= 1")
        if top_k < 1:
            raise PromoterError("top_k must be >= 1")
        if ngram < 1:
            raise PromoterError("ngram must be >= 1")
        self.min_stable = min_stable
        self.min_uses = min_uses
        self.top_k = top_k
        self.ngram = ngram
        self.subjects: dict[str, SubjectState] = {}
        self.events: list[dict[str, Any]] = []
        self.promotions: list[Promotion] = []
        self.rollbacks: list[Rollback] = []
        self._seq = 0

    # ------------------------------------------------------------- ops

    def _subject_of(self, op: Mapping[str, Any]) -> str:
        subject = op.get("subject")
        if not isinstance(subject, str) or not subject.strip():
            raise PromoterError(f"op {self._seq}: subject must be a non-empty string")
        return subject.strip()

    def _text_of(self, op: Mapping[str, Any]) -> str:
        text = op.get("text")
        if not isinstance(text, str) or not text.strip():
            raise PromoterError(f"op {self._seq}: text must be a non-empty string")
        return text.strip()

    def _date_of(self, op: Mapping[str, Any]) -> str:
        d = op.get("effective_date")
        if d is None:
            return ""
        if not isinstance(d, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
            raise PromoterError(
                f"op {self._seq}: effective_date must be ISO YYYY-MM-DD, got {d!r}")
        return d

    def _write_version(self, subject: str, text: str, effective_date: str) -> NoteVersion:
        st = self.subjects.setdefault(subject, SubjectState(subject=subject))
        version = len(st.versions) + 1
        v = NoteVersion(
            fact_id=f"{subject}#v{version}",
            subject=subject,
            text=text,
            version=version,
            seq=self._seq,
            effective_date=effective_date,
            ngrams=word_ngrams(f"{subject} {text}", self.ngram),
        )
        st.versions.append(v)
        return v

    def _emit(self, kind: str, **fields: Any) -> None:
        self.events.append({"seq": self._seq, "kind": kind, **fields})

    def _rollback_stale(self) -> None:
        """Demote every promotion whose pinned version stopped being live."""
        stale: list[tuple[SubjectState, str]] = []
        for st in self.subjects.values():
            pv = st.promoted_version
            if pv is None:
                continue
            # The reason names what happened to the pin itself: a take-back
            # retracts the pinned version outright ("retracted") even when an
            # older version surfaces again; a newer live version means the pin
            # was only superseded.
            live = st.live()
            if pv in st.retracted:
                stale.append((st, "retracted"))
            elif live is None or live.version != pv:
                stale.append((st, "version_superseded"))
        # Deterministic burst order: oldest pin first, fact_id breaks ties.
        for st, reason in sorted(
                stale, key=lambda s: (s[0].promotion_seq or 0, s[0].subject)):
            rb = Rollback(
                fact_id=f"{st.subject}#v{st.promoted_version}",
                subject=st.subject,
                version=int(st.promoted_version or 0),
                seq=self._seq,
                reason=reason,
            )
            st.promoted_version = None
            st.promotion_seq = None
            self.rollbacks.append(rb)
            self._emit("rollback", fact_id=rb.fact_id, subject=rb.subject,
                       version=rb.version, reason=reason)

    def _promote_eligible(self) -> None:
        """Promote the top_k most useful stable live facts, in ranked order."""
        eligible: list[SubjectState] = []
        for st in self.subjects.values():
            if st.promoted_version is not None:
                continue
            live = st.live()
            if live is None:
                continue
            if st.stable_for(self._seq) >= self.min_stable and st.uses >= self.min_uses:
                eligible.append(st)
        eligible.sort(key=lambda st: (-st.uses, st.live().seq, st.subject))
        for st in eligible[: self.top_k]:
            live = st.live()
            if live is None:  # pragma: no cover - eligibility just checked it
                continue
            st.promoted_version = live.version
            st.promotion_seq = self._seq
            p = Promotion(fact_id=live.fact_id, subject=st.subject,
                          version=live.version, seq=self._seq, uses=st.uses)
            self.promotions.append(p)
            self._emit("promote", fact_id=p.fact_id, subject=p.subject,
                       version=p.version, uses=p.uses)

    def apply(self, op: Mapping[str, Any]) -> None:
        """Fold one journal op; rollbacks and promotions settle deterministically."""
        if not isinstance(op, Mapping):
            raise PromoterError(f"op {self._seq + 1}: expected a mapping")
        self._seq += 1
        kind = op.get("op")
        if kind in ("teach", "correct"):
            subject = self._subject_of(op)
            text = self._text_of(op)
            self._write_version(subject, text, self._date_of(op))
            self._emit("write", subject=subject,
                       version=len(self.subjects[subject].versions))
        elif kind == "take_back":
            subject = self._subject_of(op)
            st = self.subjects.get(subject)
            if st is None:
                raise PromoterError(f"op {self._seq}: take_back on unknown subject {subject!r}")
            live = st.live()
            if live is None:
                raise PromoterError(
                    f"op {self._seq}: take_back on fully retracted subject {subject!r}")
            st.retracted.add(live.version)
            self._emit("take_back", subject=subject, version=live.version)
        elif kind == "use":
            subject = self._subject_of(op)
            st = self.subjects.get(subject)
            if st is None or st.live() is None:
                raise PromoterError(f"op {self._seq}: use on unknown subject {subject!r}")
            st.uses += 1
        elif kind == "promote_pass":
            # The periodic "find the most useful" pass — the only point where
            # promotions are decided (the paper's background/night promotion;
            # rollbacks below are immediate on every op).
            self._rollback_stale()
            self._promote_eligible()
            return
        else:
            raise PromoterError(f"op {self._seq}: unknown op {kind!r}")
        # Rollbacks are immediate: a promoted fact whose pin goes stale is
        # demoted at the same journal position as the op that broke it.
        self._rollback_stale()

    def run(self, ops: Iterable[Mapping[str, Any]]) -> PromoterResult:
        for op in ops:
            self.apply(op)
        live = {s: st.live() for s, st in self.subjects.items() if st.live() is not None}
        pending = tuple(
            Promotion(
                fact_id=f"{st.subject}#v{st.promoted_version}",
                subject=st.subject,
                version=int(st.promoted_version or 0),
                seq=int(st.promotion_seq or 0),
                uses=st.uses,
            )
            for st in self.subjects.values()
            if st.promoted_version is not None
        )
        return PromoterResult(
            live_facts=live,
            promotions=tuple(self.promotions),
            rollbacks=tuple(self.rollbacks),
            pending_promotions=tuple(sorted(pending, key=lambda p: (p.seq, p.fact_id))),
            ops_read=self._seq,
            events=tuple(self.events),
        )


def live_view(result: PromoterResult) -> dict[str, Any]:
    """Canonical live-fact view for receipts and hashing."""
    return {
        subject: {
            "fact_id": v.fact_id,
            "version": v.version,
            "text": v.text,
            "effective_date": v.effective_date,
            "seq": v.seq,
        }
        for subject, v in sorted(result.live_facts.items())
    }


def _top_scored(scored: list[tuple[str, float]], top: int) -> list[tuple[str, float]]:
    scored.sort(key=lambda t: (-t[1], t[0]))
    return [(s, round(score, 6)) for s, score in scored[:top] if score > 0]


class FactIndex:
    """ngram -> subjects inverted index over one fold.

    A folded journal answers the same ranking question many times; scoring
    every live fact per query costs |live_facts| set intersections. The
    index pays one pass over the stored n-gram sets, then each lookup scores
    only the subjects that share at least one query n-gram — every other
    subject has overlap 0 and could never appear in the output.
    """

    __slots__ = ("_facts", "_postings", "_ngram")

    def __init__(self, result: PromoterResult, *, ngram: int = DEFAULT_NGRAM) -> None:
        if not isinstance(ngram, int) or isinstance(ngram, bool) or ngram < 1:
            raise PromoterError("ngram must be >= 1")
        postings: dict[tuple[str, ...], list[str]] = {}
        for subject, version in result.live_facts.items():
            for gram in version.ngrams:
                postings.setdefault(gram, []).append(subject)
        # Snapshot semantics: the index answers as of construction, so a
        # later fold mutation can neither KeyError a removed subject nor
        # serve a mutated ngram set against stale postings.
        self._facts = {s: frozenset(v.ngrams)
                       for s, v in result.live_facts.items()}
        self._postings = postings
        self._ngram = ngram

    def lookup(self, query: str, *, ngram: int | None = None,
               top: int = 3) -> list[tuple[str, float]]:
        """Identical output to :func:`lookup`; only overlapping subjects are scored."""
        if ngram is not None and ngram != self._ngram:
            # Postings are frozen at this index's width: another width can
            # neither be scored nor silently return an empty ranking.
            raise PromoterError(
                f"FactIndex was built with ngram={self._ngram}, "
                f"got ngram={ngram}")
        qg = word_ngrams(query, self._ngram)
        candidates: set[str] = set()
        for gram in qg:
            candidates.update(self._postings.get(gram, ()))
        # A negative `top` slices off the END of the full ranked list, where
        # zero-overlap subjects sit. Only their count matters: keep the first
        # len+top sorted candidates, matching the linear scan's slice.
        limit = top if top >= 0 else max(0, len(self._facts) + top)
        return _top_scored(
            [(s, _overlap(qg, self._facts[s])) for s in candidates], limit)


def lookup(result: PromoterResult | FactIndex, query: str, *, ngram: int | None = None,
           top: int = 3) -> list[tuple[str, float]]:
    """Rank live facts against a query by subject/text n-gram overlap.

    A :class:`FactIndex` scores only overlapping subjects and uses its own
    default n-gram width when the caller does not specify one.
    """
    if isinstance(result, FactIndex):
        return result.lookup(query, ngram=ngram, top=top)
    qg = word_ngrams(query, DEFAULT_NGRAM if ngram is None else ngram)
    return _top_scored(
        [(subject, _overlap(qg, v.ngrams)) for subject, v in result.live_facts.items()], top)


def state_sha256(result: PromoterResult) -> str:
    """Content hash of the canonical fold — two runs must agree byte-for-byte."""
    canon = json.dumps({
        "live": live_view(result),
        "pending": [[p.fact_id, p.version] for p in result.pending_promotions],
        "promotions": [[p.fact_id, p.version, p.seq] for p in result.promotions],
        "rollbacks": [[r.fact_id, r.version, r.seq, r.reason] for r in result.rollbacks],
    }, sort_keys=True)
    return hashlib.sha256(canon.encode()).hexdigest()


def load_journal(path: str | Path) -> list[dict[str, Any]]:
    ops = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            ops.append(json.loads(line))
    return ops


def receipt(result: PromoterResult, **settings: Any) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "ops_read": result.ops_read,
        "subjects": len(result.live_facts),
        "promotions": len(result.promotions),
        "rollbacks": len(result.rollbacks),
        "pending_promotions": [p.fact_id for p in result.pending_promotions],
        "settings": settings,
        "live": live_view(result),
        "state_sha256": state_sha256(result),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--journal", required=True,
                    help="JSONL op journal (teach/correct/take_back/use/promote_pass)")
    ap.add_argument("--receipt", default=None, help="write the fold receipt JSON here")
    ap.add_argument("--events", action="store_true",
                    help="print the ordered promote/rollback event log")
    ap.add_argument("--min-stable", type=int, default=DEFAULT_MIN_STABLE)
    ap.add_argument("--min-uses", type=int, default=DEFAULT_MIN_USES)
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--ngram", type=int, default=DEFAULT_NGRAM)
    args = ap.parse_args(argv)

    result = Promoter(
        min_stable=args.min_stable, min_uses=args.min_uses,
        top_k=args.top_k, ngram=args.ngram,
    ).run(load_journal(args.journal))

    if args.events:
        for ev in result.events:
            if ev["kind"] in ("promote", "rollback"):
                print(json.dumps(ev, sort_keys=True))
    rec = receipt(result, min_stable=args.min_stable, min_uses=args.min_uses,
                  top_k=args.top_k, ngram=args.ngram)
    if args.receipt:
        Path(args.receipt).parent.mkdir(parents=True, exist_ok=True)
        Path(args.receipt).write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({"ops_read": rec["ops_read"],
                      "subjects": rec["subjects"],
                      "promotions": rec["promotions"],
                      "rollbacks": rec["rollbacks"],
                      "state_sha256": rec["state_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
