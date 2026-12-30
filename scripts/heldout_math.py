#!/usr/bin/env python3
"""Frozen held-out math benchmark (Goal G45): 56 tasks, mutation-proof loader.

The split is a committed JSON fixture, ``data/heldout_math_tasks.json`` — 56
held-out math tasks across 8 domains, 7 each, every row carrying a
``statement`` and its ``expected`` result. Nothing here is generated at run
time: the fixture *is* the benchmark, so the score of a candidate on it is
reproducible by anyone with this commit.

Two conditions gate a load, both fail closed:

* **byte pin** — ``HELDOUT_MATH_SHA256`` is the SHA-256 of the fixture file
  exactly as committed, so a single edited character (an answer, a statement,
  even a re-indent) raises ``RuntimeError: fixture drift`` instead of quietly
  redefining the benchmark;
* **manifest pin** — ``HELDOUT_MANIFEST_SHA256`` is the SHA-256 of the
  canonical task table (id, domain, statement, expected, answer_kind). It is
  the semantic contract: the hygiene firewall and the eval receipts cite it,
  and a formatting-only rewrite of the fixture cannot change it without an
  explicit, reviewable bump of both constants.

On top of the pins the loader validates structure (schema, version, split,
unique ids, known domains, canonical answers: integers in canonical digits,
fractions in lowest terms with a nonzero denominator) and returns a
``MathSuite`` whose rows are frozen dataclasses held in a tuple, so the loaded
benchmark cannot be mutated in memory either: ``suite[0] = ...``,
``del suite[0]`` and ``task.expected = ...`` all raise ``TypeError``.

Grading is deterministic and answer-equivalence based, never string equality
alone: ``grade_answer`` reads ``\\boxed{...}`` / ``\\frac{a}{b}``, ignores
thousands commas and a trailing period, and compares exact rationals, so
``5/16``, ``10/32`` and ``\\boxed{\\frac{5}{16}}`` all pass task ``hm-036``
while ``0.3125`` and ``5/15`` do not.

Usage:
    python3 scripts/heldout_math.py --verify
    python3 scripts/heldout_math.py --list
    python3 scripts/heldout_math.py --list --domain geometry
    python3 scripts/heldout_math.py --receipt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

SCHEMA = "selfforge-heldout-math/1"
VERSION = "HeldoutMath-1.0"
SPLIT = "heldout"
TASK_ID_PREFIX = "hm-"

# Fixed domain set: the fixture must cover every one of them, so a domain
# cannot be dropped or silently renamed when tasks are edited.
DOMAINS: tuple[str, ...] = (
    "algebra", "combinatorics", "geometry", "modular",
    "numbertheory", "probability", "series", "word",
)
ANSWER_KINDS: tuple[str, ...] = ("integer", "fraction")

# A held-out split smaller than this is not a benchmark (Goal G45: 50+).
MIN_TASKS = 50

# No .absolute() resolution of symlinks: mutation runners hand the suite a
# symlinked tree, and resolving would load the unmutated original instead.
FIXTURE_PATH = (
    Path(__file__).absolute().parent.parent / "data" / "heldout_math_tasks.json"
)

# SHA-256 of data/heldout_math_tasks.json exactly as committed. Any edit --
# answer, statement, ordering, whitespace -- must fail this check.
HELDOUT_MATH_SHA256 = (
    "8b5534d808f7a1bfaf7f87d462d0cbf68b9be710efcce9cf7e1f6a5aca0efa3c"
)
# SHA-256 of the canonical task table (see manifest_sha256). The semantic pin:
# formatting changes leave it alone, real content changes do not.
HELDOUT_MANIFEST_SHA256 = (
    "7a9a2cf3234231f57115a6f5c9ff88e185997cf5eb148806a33afa9bc81bb44e"
)

_INT_RE = re.compile(r"[+-]?\d+")
_FRACTION_RE = re.compile(r"[+-]?\d+/[+-]?\d+")
_BOXED_RE = re.compile(r"\\boxed\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_FRAC_TEX_RE = re.compile(r"\\(?:d|t)?frac\s*\{\s*([^{}]*?)\s*\}\s*\{\s*([^{}]*?)\s*\}")


class FixtureDrift(RuntimeError):
    """The fixture on disk is not the committed fixture."""


@dataclass(frozen=True, slots=True)
class MathTask:
    """One held-out task. Frozen: every field is a mutation target."""

    task_id: str
    domain: str
    statement: str
    expected: str
    answer_kind: str

    def __post_init__(self) -> None:
        if not re.fullmatch(rf"{TASK_ID_PREFIX}\d{{3}}", self.task_id):
            raise ValueError(f"bad task id {self.task_id!r}: want {TASK_ID_PREFIX}NNN")
        if self.domain not in DOMAINS:
            raise ValueError(f"{self.task_id}: unknown domain {self.domain!r}")
        if self.answer_kind not in ANSWER_KINDS:
            raise ValueError(f"{self.task_id}: unknown answer_kind {self.answer_kind!r}")
        text = self.statement.strip()
        if not text:
            raise ValueError(f"{self.task_id}: empty statement")
        if text != self.statement:
            raise ValueError(f"{self.task_id}: statement is not trimmed")
        canonical = canonical_answer(self.expected, self.answer_kind, self.task_id)
        if canonical != self.expected:
            raise ValueError(
                f"{self.task_id}: expected {self.expected!r} is not canonical "
                f"(want {canonical!r})"
            )

    def to_row(self) -> dict[str, str]:
        return {
            "task_id": self.task_id,
            "domain": self.domain,
            "statement": self.statement,
            "expected": self.expected,
            "answer_kind": self.answer_kind,
        }

    def to_prompt(self) -> str:
        """The prompt a candidate sees: the statement plus the answer format."""
        want = ("a fraction in lowest terms" if self.answer_kind == "fraction"
                else "an integer")
        return f"{self.statement}\n\nAnswer with {want}."


class MathSuite(Sequence[MathTask]):
    """An immutable, deterministically ordered list of held-out tasks.

    ``tasks`` is a tuple and the rows are frozen, so there is no in-place edit
    path: assignment, deletion, sort and append all raise ``TypeError`` rather
    than quietly rewriting what a candidate is scored against.
    """

    __slots__ = ("_path", "_sha256", "_tasks")

    def __init__(self, tasks: Sequence[MathTask], *, path: Path, sha256: str) -> None:
        self._tasks: tuple[MathTask, ...] = tuple(tasks)
        self._path = path
        self._sha256 = sha256

    def __getitem__(self, index):  # type: ignore[override]
        return self._tasks[index]

    def __len__(self) -> int:
        return len(self._tasks)

    def __iter__(self) -> Iterator[MathTask]:
        return iter(self._tasks)

    def __repr__(self) -> str:
        return f"MathSuite({len(self._tasks)} tasks, sha256={self._sha256[:16]})"

    def __setitem__(self, index, value) -> None:
        raise TypeError("held-out math suite is frozen: tasks cannot be replaced")

    def __delitem__(self, index) -> None:
        raise TypeError("held-out math suite is frozen: tasks cannot be deleted")

    def __setattr__(self, name, value) -> None:
        # __init__ assigns through object.__setattr__; everything else is a
        # mutation of a benchmark that must not move.
        if name in MathSuite.__slots__ and not hasattr(self, name):
            object.__setattr__(self, name, value)
            return
        raise TypeError("held-out math suite is frozen: attributes are read-only")

    @property
    def path(self) -> Path:
        return self._path

    @property
    def sha256(self) -> str:
        return self._sha256

    @property
    def tasks(self) -> tuple[MathTask, ...]:
        return self._tasks

    def by_id(self) -> dict[str, MathTask]:
        return {t.task_id: t for t in self._tasks}

    def domains(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for t in self._tasks:
            counts[t.domain] = counts.get(t.domain, 0) + 1
        return {d: counts[d] for d in DOMAINS if d in counts}

    def filter(self, *, domain: str | None = None) -> list[MathTask]:
        if domain is None:
            return list(self._tasks)
        if domain not in DOMAINS:
            raise ValueError(f"unknown held-out math domain {domain!r}")
        return [t for t in self._tasks if t.domain == domain]

    def manifest(self) -> list[list[str]]:
        return [[t.task_id, t.domain, t.statement, t.expected, t.answer_kind]
                for t in self._tasks]


# ---------------------------------------------------------------------------
# Canonical answers
# ---------------------------------------------------------------------------

def canonical_answer(value: Any, kind: str, task_id: str = "") -> str:
    """The one accepted spelling of an answer for its kind.

    Integers render as canonical digits (no ``+``, no leading zeros), fractions
    in lowest terms with a positive denominator. Anything that is not exactly
    that shape raises: ``"4/8"``, ``"0.5"``, ``" 7"`` and ``"1/0"`` are all
    refused, so a hand edit cannot slip a second representation in.
    """
    where = f"{task_id}: " if task_id else ""
    if not isinstance(value, str):
        raise ValueError(f"{where}answer must be a string, got {type(value).__name__}")
    if kind not in ANSWER_KINDS:
        raise ValueError(f"{where}unknown answer_kind {kind!r}")
    if kind == "integer":
        if not _INT_RE.fullmatch(value):
            raise ValueError(f"{where}integer answer {value!r} is not canonical digits")
        canonical = str(int(value))
        if canonical == "-0":
            canonical = "0"
        if canonical != value:
            raise ValueError(
                f"{where}integer answer {value!r} is not canonical (want {canonical!r})"
            )
        return canonical
    if not _FRACTION_RE.fullmatch(value):
        raise ValueError(f"{where}fraction answer {value!r} is not n/d")
    num, den = (int(part) for part in value.split("/"))
    if den == 0:
        raise ValueError(f"{where}fraction answer {value!r} has a zero denominator")
    reduced = Fraction(num, den)
    if reduced.denominator == 1:
        raise ValueError(
            f"{where}fraction answer {value!r} is integral; use answer_kind integer"
        )
    want = f"{reduced.numerator}/{reduced.denominator}"
    if want != value:
        raise ValueError(f"{where}fraction answer {value!r} is not lowest terms (want {want!r})")
    return want


# ---------------------------------------------------------------------------
# Loading + pins
# ---------------------------------------------------------------------------

def file_sha256(path: Path | str = FIXTURE_PATH) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def manifest_sha256(tasks: Sequence[MathTask] | None = None) -> str:
    """Deterministic SHA-256 over the canonical task table."""
    rows = [[t.task_id, t.domain, t.statement, t.expected, t.answer_kind]
            for t in (tasks if tasks is not None else load_heldout_math().tasks)]
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _parse_document(doc: Any, path: Path) -> list[MathTask]:
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: fixture root must be an object")
    for key, want in (("schema", SCHEMA), ("version", VERSION), ("split", SPLIT)):
        got = doc.get(key)
        if got != want:
            raise ValueError(f"{path}: {key} is {got!r}, want {want!r}")
    rows = doc.get("tasks")
    if not isinstance(rows, list):
        raise ValueError(f"{path}: 'tasks' must be a list")
    if len(rows) < MIN_TASKS:
        raise ValueError(f"{path}: {len(rows)} tasks < required {MIN_TASKS}")
    tasks = []
    seen: set[str] = set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: task #{i} is not an object")
        extra = set(row) - {"task_id", "domain", "statement", "expected", "answer_kind"}
        if extra:
            raise ValueError(f"{path}: task #{i} has unknown fields {sorted(extra)}")
        missing = {"task_id", "domain", "statement", "expected", "answer_kind"} - set(row)
        if missing:
            raise ValueError(f"{path}: task #{i} is missing {sorted(missing)}")
        task = MathTask(**{k: row[k] for k in (
            "task_id", "domain", "statement", "expected", "answer_kind")})
        if task.task_id in seen:
            raise ValueError(f"{path}: duplicate task id {task.task_id!r}")
        seen.add(task.task_id)
        tasks.append(task)
    # Deterministic order and coverage: the ids are a contiguous run and every
    # domain is represented, so a dropped or reordered task is a load error.
    tasks.sort(key=lambda t: t.task_id)
    want_ids = [f"{TASK_ID_PREFIX}{i:03d}" for i in range(1, len(tasks) + 1)]
    got_ids = [t.task_id for t in tasks]
    if got_ids != want_ids:
        raise ValueError(f"{path}: task ids are not {want_ids[0]}..{want_ids[-1]} contiguous")
    uncovered = set(DOMAINS) - {t.domain for t in tasks}
    if uncovered:
        raise ValueError(f"{path}: domains not covered: {sorted(uncovered)}")
    return tasks


def load_heldout_math(
    *,
    path: Path | str = FIXTURE_PATH,
    expected_sha256: str = HELDOUT_MATH_SHA256,
    expected_manifest_sha256: str = HELDOUT_MANIFEST_SHA256,
) -> MathSuite:
    """Load the frozen held-out math split, or raise on any drift."""
    p = Path(path)
    if not p.is_file():
        raise FixtureDrift(f"{VERSION} fixture missing: {p}")
    got = file_sha256(p)
    if got != expected_sha256:
        raise FixtureDrift(
            f"{VERSION} fixture drift in {p.name}: {got[:16]} != pinned "
            f"{expected_sha256[:16]} (the held-out split is frozen; regenerate "
            f"and bump HELDOUT_MATH_SHA256 only with a reviewable change)"
        )
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FixtureDrift(f"{p}: fixture is not valid JSON ({exc})") from exc
    tasks = _parse_document(doc, p)
    rows = [[t.task_id, t.domain, t.statement, t.expected, t.answer_kind] for t in tasks]
    manifest = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if manifest != expected_manifest_sha256:
        raise FixtureDrift(
            f"{VERSION} manifest drift: {manifest[:16]} != pinned "
            f"{expected_manifest_sha256[:16]}"
        )
    return MathSuite(tasks, path=p, sha256=got)


# ---------------------------------------------------------------------------
# Deterministic grading
# ---------------------------------------------------------------------------

def _strip_wrappers(text: str) -> str:
    """\boxed{...} if present (last one wins), else the whole text."""
    boxes = _BOXED_RE.findall(text)
    out = boxes[-1] if boxes else text
    out = _FRAC_TEX_RE.sub(r"\1/\2", out)
    return out.replace("\\left", "").replace("\\right", "").replace("$", "")


def normalize_answer(text: str) -> str:
    """A model answer -> a bare rational string, or ``""`` if unreadable.

    Deterministic and total: removes ``\boxed{}``/``\frac{}{}`` wrappers,
    currency, percent signs, thousands commas, internal spaces and a trailing
    period. It never guesses — two candidate numbers in one answer yields
    ``""`` rather than a coin flip.
    """
    if not isinstance(text, str):
        return ""
    s = _strip_wrappers(text).strip()
    s = s.replace("$", "").replace("%", "").replace(",", "")
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    if not s:
        return ""
    if _INT_RE.fullmatch(s):
        return str(int(s))
    if _FRACTION_RE.fullmatch(s):
        num, den = (int(part) for part in s.split("/"))
        if den == 0:
            return ""
        return f"{num}/{den}"
    return ""


def _as_rational(value: str) -> Fraction | None:
    if "/" in value:
        num, den = (int(part) for part in value.split("/"))
        return Fraction(num, den)
    if value:
        return Fraction(int(value))
    return None


def grade_answer(task: MathTask, answer: str) -> bool:
    """True iff ``answer`` is exactly the task's expected result.

    Rational equality, not string equality: `10/32` passes a `5/16` task, but
    `0.3125`, `5/15` and an empty answer do not. Never raises.
    """
    got = normalize_answer(answer)
    if not got:
        return False
    want = _as_rational(task.expected)
    have = _as_rational(got)
    return want is not None and have is not None and want == have


# ---------------------------------------------------------------------------
# Receipt + CLI
# ---------------------------------------------------------------------------

def build_receipt(suite: MathSuite | None = None) -> dict[str, Any]:
    s = suite if suite is not None else load_heldout_math()
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "split": SPLIT,
        "fixture": s.path.name,
        "fixture_sha256": s.sha256,
        "manifest_sha256": HELDOUT_MANIFEST_SHA256,
        "tasks": len(s),
        "domains": s.domains(),
        "answer_kinds": {
            kind: sum(1 for t in s if t.answer_kind == kind) for kind in ANSWER_KINDS
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Frozen held-out math benchmark")
    ap.add_argument("--verify", action="store_true",
                    help="check the fixture against its pins (default action)")
    ap.add_argument("--list", action="store_true", help="print task ids and statements")
    ap.add_argument("--domain", choices=DOMAINS, default=None,
                    help="restrict --list to one domain")
    ap.add_argument("--receipt", action="store_true",
                    help="print the selfforge-heldout-math/1 summary receipt")
    ap.add_argument("--fixture", type=Path, default=FIXTURE_PATH,
                    help="fixture path (must still match the pins)")
    args = ap.parse_args(argv)

    try:
        suite = load_heldout_math(path=args.fixture)
    except (FixtureDrift, ValueError) as exc:
        print(f"held-out math: FAIL {exc}", file=sys.stderr)
        return 1

    if args.list:
        for t in suite.filter(domain=args.domain):
            print(f"{t.task_id} [{t.domain}] {t.statement}")
        return 0
    if args.receipt:
        print(json.dumps(build_receipt(suite), indent=2))
        return 0
    print(json.dumps(build_receipt(suite), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
