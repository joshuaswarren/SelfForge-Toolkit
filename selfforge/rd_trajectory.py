"""R&D optimization trajectory: one JSONL row per closed RSI loop turn.

A turn of the RSI-1 / RSI-3 loops runs six stages in order:

    hypothesis -> coreglass_profile -> patch -> bit_parity -> matched_abba -> decision

A ``selfforge-rd-trajectory/1`` row records all six, with the hardware the turn was
measured on and the commit the patch applies to. Every field below is required and no
other field is allowed, so a row has one shape:

    schema             "selfforge-rd-trajectory/1"
    trajectory_id      label, unique in a file
    loop               "rsi1" | "rsi3"
    hardware_id        label of the measured device
    commit_sha         full 40-hex git SHA the patch applies to (the "before" side)
    hypothesis         {text, fingerprint}         fingerprint == fingerprint(text)
    coreglass_profile  {report_sha256, counters}   counters: name -> number, one or more
    patch              {diff, sha256}              sha256 of the diff text
    bit_parity         {ok, base_digest, patch_digest, max_abs_err}
    matched_abba       {rounds, unit, higher_is_better, before_median, after_median} | null
    decision           {verdict, min_speedup, dead_end}

Parity evidence is the two output digests (``ok`` must say whether they are equal), or
``max_abs_err``, or both. The decision is not free: ``decide`` derives it from the
measurements, and a row that records a different one is invalid.

    parity failed                 revert, dead_end "parity_mismatch", matched_abba null
    speedup <= 1                  revert, dead_end "no_gain"
    1 < speedup < min_speedup     revert, dead_end null (a real gain under the bar)
    speedup >= min_speedup        keep,   dead_end null

Speedup is after/before when higher is better, else before/after, compared as exact
decimals. A blocked turn (the patch did not apply, the build failed, the host was
down) measured nothing and is not a trajectory.

    python3 -m selfforge.rd_trajectory validate trajectories.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from collections.abc import Callable, Iterable
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, TypedDict

SCHEMA = "selfforge-rd-trajectory/1"
LOOPS = ("rsi1", "rsi3")
VERDICTS = ("keep", "revert")
DEAD_ENDS = ("parity_mismatch", "no_gain")


class Hypothesis(TypedDict):
    text: str
    fingerprint: str


class CoreglassProfile(TypedDict):
    report_sha256: str
    counters: dict[str, float]


class Patch(TypedDict):
    diff: str
    sha256: str


class BitParity(TypedDict):
    ok: bool
    base_digest: str | None
    patch_digest: str | None
    max_abs_err: float | None


class MatchedAbba(TypedDict):
    rounds: int
    unit: str
    higher_is_better: bool
    before_median: float
    after_median: float


class Decision(TypedDict):
    verdict: Literal["keep", "revert"]
    min_speedup: float
    dead_end: Literal["parity_mismatch", "no_gain"] | None


class Trajectory(TypedDict):
    schema: str
    trajectory_id: str
    loop: Literal["rsi1", "rsi3"]
    hardware_id: str
    commit_sha: str
    hypothesis: Hypothesis
    coreglass_profile: CoreglassProfile
    patch: Patch
    bit_parity: BitParity
    matched_abba: MatchedAbba | None
    decision: Decision


class TrajectoryError(ValueError):
    """A row or file that does not conform; ``problems`` lists every reason."""

    def __init__(self, problems: Iterable[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


# ---- field rules ------------------------------------------------------------


def _label(value: object) -> bool:
    return isinstance(value, str) and value != "" and value == value.strip() and value.isprintable()


def _text(value: object) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        value.encode("utf-8")  # JSON can spell half a surrogate pair; a hash of it cannot be taken
    except UnicodeEncodeError:
        return False
    return True


def _number(value: object) -> bool:
    # bool is an int in Python and NaN/inf are floats; neither is a measurement. An
    # integer past 64 bits is none either, and Python refuses to print a long one.
    return (type(value) is int and abs(value) < 2**63) or (type(value) is float and math.isfinite(value))


def _positive(value: Any) -> bool:
    return _number(value) and value > 0


def _hex(length: int) -> Callable[[object], bool]:
    pattern = re.compile(f"[0-9a-f]{{{length}}}")
    return lambda value: isinstance(value, str) and pattern.fullmatch(value) is not None


def _optional(rule: Callable[[Any], bool]) -> Callable[[Any], bool]:
    return lambda value: value is None or rule(value)


def _counters(value: object) -> bool:
    return isinstance(value, dict) and bool(value) and all(
        _label(name) and _number(count) for name, count in value.items())


_Rules = dict[str, tuple[Callable[[Any], bool], str]]
_OBJECT = (lambda value: True, "")  # a stage object: its own rules are in _STAGES
_ROW: _Rules = {
    "schema": (lambda v: v == SCHEMA, f'must be "{SCHEMA}"'),
    "trajectory_id": (_label, "must be a one-line label with no surrounding space"),
    "loop": (lambda v: isinstance(v, str) and v in LOOPS, f"must be one of {', '.join(LOOPS)}"),
    "hardware_id": (_label, "must be a one-line label with no surrounding space"),
    "commit_sha": (_hex(40), "must be a full 40-character lowercase git SHA"),
    "hypothesis": _OBJECT,
    "coreglass_profile": _OBJECT,
    "patch": _OBJECT,
    "bit_parity": _OBJECT,
    "matched_abba": _OBJECT,
    "decision": _OBJECT,
}
_STAGES: dict[str, _Rules] = {
    "hypothesis": {
        "text": (_text, "must be non-empty UTF-8 text"),
        "fingerprint": (_hex(16), "must be 16 lowercase hex characters"),
    },
    "coreglass_profile": {
        "report_sha256": (_hex(64), "must be a lowercase SHA-256"),
        "counters": (_counters, "must map one or more counter names to finite numbers"),
    },
    "patch": {
        "diff": (_text, "must be non-empty UTF-8 text"),
        "sha256": (_hex(64), "must be a lowercase SHA-256"),
    },
    "bit_parity": {
        "ok": (lambda v: isinstance(v, bool), "must be true or false"),
        "base_digest": (_optional(_label), "must be a one-line label or null"),
        "patch_digest": (_optional(_label), "must be a one-line label or null"),
        "max_abs_err": (_optional(lambda v: _number(v) and v >= 0), "must be a finite number >= 0 or null"),
    },
    "matched_abba": {
        "rounds": (lambda v: _number(v) and type(v) is int and v >= 1, "must be an integer >= 1"),
        "unit": (_label, "must be a one-line label with no surrounding space"),
        "higher_is_better": (lambda v: isinstance(v, bool), "must be true or false"),
        "before_median": (_positive, "must be a finite number > 0"),
        "after_median": (_positive, "must be a finite number > 0"),
    },
    "decision": {
        "verdict": (lambda v: isinstance(v, str) and v in VERDICTS, f"must be one of {', '.join(VERDICTS)}"),
        "min_speedup": (lambda v: _number(v) and v >= 1, "must be a finite number >= 1"),
        "dead_end": (_optional(lambda v: isinstance(v, str) and v in DEAD_ENDS),
                     f"must be null or one of {', '.join(DEAD_ENDS)}"),
    },
}


def fingerprint(hypothesis: str) -> str:
    """The same idea re-phrased keeps its fingerprint: lowercase, collapse whitespace,
    first 16 hex of SHA-256. ``scripts/campaign_state.py`` fingerprints its dead ends
    the same way, so a hypothesis tagged here is found by ``deadend check``."""
    return hashlib.sha256(" ".join(hypothesis.lower().split()).encode("utf-8")).hexdigest()[:16]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def speedup(abba: MatchedAbba) -> Fraction:
    """How many times better the patch measured, from the two medians as written."""
    # str() first: the decimal that was written, not the binary float nearest to it
    before, after = Fraction(str(abba["before_median"])), Fraction(str(abba["after_median"]))
    return after / before if abba["higher_is_better"] else before / after


def decide(parity_ok: bool, abba: MatchedAbba | None, min_speedup: float) -> Decision:
    """The one decision the measurements allow (the table in the module docstring)."""
    verdict: Literal["keep", "revert"] = "revert"
    dead_end: Literal["parity_mismatch", "no_gain"] | None = None
    if not parity_ok:
        dead_end = "parity_mismatch"
    elif abba is None:
        raise TrajectoryError(["matched_abba: required when parity passed"])
    elif (gain := speedup(abba)) <= 1:
        dead_end = "no_gain"
    elif gain >= Fraction(str(min_speedup)):
        verdict = "keep"
    return {"verdict": verdict, "min_speedup": min_speedup, "dead_end": dead_end}


# ---- validation ---------------------------------------------------------------


def _shape(value: object, rules: _Rules, where: str, problems: list[str]) -> bool:
    if not isinstance(value, dict):
        problems.append(f"{where or 'row'}: must be an object")
        return False
    prefix = f"{where}." if where else ""
    problems += [f"{prefix}{key}: unknown field" for key in sorted(map(str, value.keys() - rules.keys()))]
    for key, (rule, expected) in rules.items():
        if key not in value:
            problems.append(f"{prefix}{key}: missing")
        elif not rule(value[key]):
            problems.append(f"{prefix}{key}: {expected}")
    return True


def _shape_problems(row: Any) -> list[str]:
    problems: list[str] = []
    if _shape(row, _ROW, "", problems):
        for stage, rules in _STAGES.items():
            if stage in row and not (stage == "matched_abba" and row[stage] is None):
                _shape(row[stage], rules, stage, problems)
    return problems


def _inconsistencies(row: Trajectory) -> list[str]:
    """What a well-shaped row gets wrong about itself."""
    problems: list[str] = []
    parity, abba = row["bit_parity"], row["matched_abba"]
    if row["hypothesis"]["fingerprint"] != fingerprint(row["hypothesis"]["text"]):
        problems.append("hypothesis.fingerprint: is not the fingerprint of hypothesis.text")
    if row["patch"]["sha256"] != _sha256(row["patch"]["diff"]):
        problems.append("patch.sha256: is not the SHA-256 of patch.diff")
    base, patch = parity["base_digest"], parity["patch_digest"]
    if (base is None) != (patch is None):
        problems.append("bit_parity: base_digest and patch_digest are recorded together or not at all")
    elif base is None and parity["max_abs_err"] is None:
        problems.append("bit_parity: needs both digests or max_abs_err")
    elif base is not None and parity["ok"] != (base == patch):
        problems.append("bit_parity.ok: must say whether base_digest equals patch_digest")
    if parity["ok"] and abba is None:
        problems.append("matched_abba: required when parity passed")
    elif abba is not None and not parity["ok"]:
        problems.append("matched_abba: must be null when parity failed; "
                        "a timing of a different answer is not a matched pair")
    else:
        expected = decide(parity["ok"], abba, row["decision"]["min_speedup"])
        if row["decision"] != expected:
            problems.append(f"decision: the measurements give verdict {expected['verdict']} "
                            f"with dead_end {json.dumps(expected['dead_end'])}")
    return problems


def validate(row: object) -> list[str]:
    """Every reason the row does not conform, as "field: reason"; empty when it does.
    Consistency is checked once the shape is right."""
    return _shape_problems(row) or _inconsistencies(row)  # type: ignore[arg-type]


def check(row: object) -> Trajectory:
    problems = validate(row)
    if problems:
        raise TrajectoryError(problems)
    return row  # type: ignore[return-value]


def build(*, trajectory_id: str, loop: str, hardware_id: str, commit_sha: str, hypothesis: str,
          coreglass_profile: dict[str, Any], patch_diff: str, bit_parity: dict[str, Any],
          matched_abba: dict[str, Any] | None, min_speedup: float) -> Trajectory:
    """A conforming row from what one turn measured, or TrajectoryError.

    The fingerprint, the patch hash and the decision are derived here; every other
    value is recorded as given. ``bit_parity`` needs ``ok`` and its evidence; the
    evidence fields it leaves out are recorded as null."""
    row: dict[str, Any] = {
        "schema": SCHEMA, "trajectory_id": trajectory_id, "loop": loop,
        "hardware_id": hardware_id, "commit_sha": commit_sha,
        "hypothesis": {"text": hypothesis,
                       "fingerprint": fingerprint(hypothesis) if isinstance(hypothesis, str) else None},
        "coreglass_profile": coreglass_profile,
        "patch": {"diff": patch_diff,
                  "sha256": _sha256(patch_diff) if isinstance(patch_diff, str) else None},
        "bit_parity": ({"ok": None, "base_digest": None, "patch_digest": None, "max_abs_err": None,
                        **bit_parity} if isinstance(bit_parity, dict) else bit_parity),
        "matched_abba": matched_abba,
        # stands in until the shape is known to be good enough to decide from
        "decision": {"verdict": "revert", "min_speedup": min_speedup, "dead_end": None},
    }
    if not _shape_problems(row) and row["bit_parity"]["ok"] == (matched_abba is not None):
        row["decision"] = decide(row["bit_parity"]["ok"], matched_abba, min_speedup)  # type: ignore[arg-type]
    return check(row)


def summary(rows: Iterable[Trajectory]) -> dict[str, int]:
    counts = {"n": 0, "keep": 0, "revert": 0, "dead_ends": 0}
    for row in rows:
        counts["n"] += 1
        counts[row["decision"]["verdict"]] += 1
        counts["dead_ends"] += row["decision"]["dead_end"] is not None
    return counts


# ---- JSONL ----------------------------------------------------------------------


def _no_constant(name: str) -> None:
    raise ValueError(f"{name} is not a JSON number")


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("an object repeats a key")
    return out


def loads(text: str) -> Trajectory:
    """One row from JSON text. NaN, Infinity and repeated keys are refused."""
    try:
        row = json.loads(text, parse_constant=_no_constant, object_pairs_hook=_no_duplicates)
    except (ValueError, RecursionError) as why:
        raise TrajectoryError([f"not strict JSON: {why}"]) from None
    return check(row)


def _line(row: Trajectory) -> str:
    return json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)


def dumps(row: object) -> str:
    """The row as one canonical line: sorted keys, no spaces."""
    return _line(check(row))


def _rows(text: str, path: Path) -> list[Trajectory]:
    rows: list[Trajectory] = []
    seen: set[str] = set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = loads(line)
        except TrajectoryError as why:
            raise TrajectoryError(f"{path}:{number}: {problem}" for problem in why.problems) from None
        if row["trajectory_id"] in seen:
            raise TrajectoryError([f"{path}:{number}: trajectory_id {row['trajectory_id']!r} appears twice"])
        seen.add(row["trajectory_id"])
        rows.append(row)
    return rows


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise TrajectoryError([f"{path}: is not UTF-8 text"]) from None


def load(path: str | os.PathLike[str]) -> list[Trajectory]:
    """Every row of a trajectory file, or TrajectoryError naming the file and line."""
    return _rows(_read(Path(path)), Path(path))


def write(path: str | os.PathLike[str], rows: Iterable[object]) -> int:
    """Replace the file with these rows. Nothing is written when a row is invalid or
    two rows share a trajectory_id; the swap is atomic."""
    lines: list[str] = []
    seen: set[str] = set()
    for number, candidate in enumerate(rows):
        try:
            row = check(candidate)
        except TrajectoryError as why:
            raise TrajectoryError(f"row {number}: {problem}" for problem in why.problems) from None
        if row["trajectory_id"] in seen:
            raise TrajectoryError([f"row {number}: trajectory_id {row['trajectory_id']!r} appears twice"])
        seen.add(row["trajectory_id"])
        lines.append(_line(row) + "\n")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.writelines(lines)
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return len(lines)


def append(path: str | os.PathLike[str], candidate: object) -> Trajectory:
    """Add one row to a file that is valid and does not hold its trajectory_id yet."""
    target = Path(path)
    row = check(candidate)
    text = _read(target) if target.exists() else ""
    if any(old["trajectory_id"] == row["trajectory_id"] for old in _rows(text, target)):
        raise TrajectoryError([f"{target}: trajectory_id {row['trajectory_id']!r} is already recorded"])
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as out:
        # a last line left without its newline must not run into this one
        out.write(("" if not text or text.endswith("\n") else "\n") + _line(row) + "\n")
    return row


# ---- CLI ------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m selfforge.rd_trajectory",
                                     description="Validate selfforge-rd-trajectory/1 JSONL files.")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("validate", help="exit 0 when every row of every file conforms, else 1")
    command.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args(argv)
    failed = False
    for path in args.files:
        try:
            counts = summary(load(path))
        except TrajectoryError as why:
            failed = True
            print("\n".join(why.problems), file=sys.stderr)
        except OSError as why:
            failed = True
            print(f"{path}: {why.strerror or why}", file=sys.stderr)
        else:
            print(f"{path}: {counts['n']} trajectories, {counts['keep']} keep, "
                  f"{counts['revert']} revert, {counts['dead_ends']} dead ends")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
