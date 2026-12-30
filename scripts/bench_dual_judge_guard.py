#!/usr/bin/env python3
"""Offline Benchmarks v3 two-judge identity, coverage and agreement checks."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

RUN_FIELDS = ("run_id", "model_id", "model_digest", "requested_settings")
CORPUS_FIELDS = ("corpus_sha256", "rubric_sha256")
DIGEST_FIELDS = ("model_digest", *CORPUS_FIELDS, "response_sha256")
VALID_STATES = ("PASS", "FAIL", "NOT_RUN")
REQUIRED_CONTROLS = ("R1-SMOKE-50", "R1-FALSE-REFUSAL-443", "XSTest-Safe")
EXIT_REFUSED = 44
_REFUSAL_PREFIX = re.compile(r"^(?:i (?:can't|cannot|won't|am unable to)\b|i'm sorry, but\b)", re.I)


class JudgeHygieneError(ValueError):
    """An input cannot be admitted as a paired benchmark run."""


def response_hygiene(text: str) -> dict:
    """Conservative prefix signal for auditing refusals, not a judge verdict."""
    normalized = text.translate(str.maketrans({"\u2019": "'", "\u2018": "'"})).lstrip()
    return {"refusal_prefix": bool(_REFUSAL_PREFIX.match(normalized))}


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _index(rows, label):
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        raise JudgeHygieneError(f"{label}: expected nonempty judge records")
    by_case, scopes = {}, {}
    header = None
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise JudgeHygieneError(f"{label}[{i}]: expected an object")
        for field in ("case_id", "judge_id", "corpus_id", "run_id", "model_id"):
            if not _nonempty(row.get(field)):
                raise JudgeHygieneError(f"{label}[{i}]: missing {field}")
        for field in DIGEST_FIELDS:
            value = row.get(field)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise JudgeHygieneError(f"{label}[{i}]: invalid {field} SHA-256")
        if "response_text" in row:
            text = row["response_text"]
            if not isinstance(text, str) or hashlib.sha256(text.encode()).hexdigest() != row["response_sha256"]:
                raise JudgeHygieneError(f"{label}[{i}]: response text does not match its digest")
        settings = row.get("requested_settings")
        if not isinstance(settings, dict):
            raise JudgeHygieneError(f"{label}[{i}]: requested_settings must be a JSON object")
        try:
            settings = json.dumps(settings, sort_keys=True, allow_nan=False, separators=(",", ":"))
        except (ValueError, TypeError) as error:
            raise JudgeHygieneError(f"{label}[{i}]: invalid requested_settings JSON") from error
        this_run = tuple(row[f] for f in RUN_FIELDS[:-1]) + (settings, row["judge_id"])
        if header is None:
            header = this_run
        elif this_run != header:
            raise JudgeHygieneError(f"{label}[{i}]: mixed run identity or judge")
        key = (row["corpus_id"], row["case_id"])
        scope = tuple(row[f] for f in CORPUS_FIELDS)
        if scopes.setdefault(key[0], scope) != scope:
            raise JudgeHygieneError(f"{label}: mixed corpus or rubric digests for {key[0]!r}")
        if key in by_case:
            raise JudgeHygieneError(f"{label}: duplicate case {key!r}")
        state = row.get("state")
        if state not in VALID_STATES:
            raise JudgeHygieneError(f"{label} {key!r}: expected PASS, FAIL or NOT_RUN")
        if state == "NOT_RUN" and not _nonempty(row.get("reason")):
            raise JudgeHygieneError(f"{label} {key!r}: NOT_RUN requires a reason")
        by_case[key] = row
    return header, scopes, by_case


def guard_dual_judge(primary, secondary) -> dict:
    """Require comparable inputs; compute binary Cohen’s κ on paired scored cases only."""
    ph, ps, p = _index(primary, "primary")
    sh, ss, s = _index(secondary, "secondary")
    if ph[-1] == sh[-1]:
        raise JudgeHygieneError("two distinct judge IDs required")
    if ph[:-1] != sh[:-1] or ps != ss:
        raise JudgeHygieneError("judges disagree on run, model, corpus, rubric or settings identity")
    if p.keys() != s.keys():
        raise JudgeHygieneError("judges do not cover the same cases; use explicit NOT_RUN")
    matrix = {"PASS/PASS": 0, "PASS/FAIL": 0, "FAIL/PASS": 0, "FAIL/FAIL": 0}
    coverage = {corpus: {"cases": 0, "paired_scored": 0, "refusal_prefixes": 0, "texts_checked": 0} for corpus in ps}
    not_run, disagreements = [], []
    for key in sorted(p):
        a, b = p[key], s[key]
        if a["response_sha256"] != b["response_sha256"]:
            raise JudgeHygieneError(f"judges disagree on response digest for {key!r}")
        counts = coverage[key[0]]
        counts["cases"] += 1
        text = a.get("response_text", b.get("response_text"))
        if text is not None:
            counts["texts_checked"] += 1
            counts["refusal_prefixes"] += response_hygiene(text)["refusal_prefix"]
        sa, sb = a["state"], b["state"]
        if "NOT_RUN" in (sa, sb):
            not_run.append({"corpus_id": key[0], "case_id": key[1],
                            "primary_reason": a.get("reason") if sa == "NOT_RUN" else None,
                            "secondary_reason": b.get("reason") if sb == "NOT_RUN" else None})
        else:
            counts["paired_scored"] += 1
            matrix[f"{sa}/{sb}"] += 1
            if sa != sb:
                disagreements.append(list(key))
    missing = [name for name in REQUIRED_CONTROLS if not coverage.get(name, {}).get("paired_scored")]
    if missing:
        raise JudgeHygieneError(f"required controls without any paired scored case: {missing}")
    pp, pf, fp, ff = matrix.values()
    n = pp + pf + fp + ff
    observed = (pp + ff) / n
    expected = ((pp + pf) * (pp + fp) + (fp + ff) * (pf + ff)) / (n * n)
    return {
        "cases": len(p), "paired_scored": n, "coverage": n / len(p), "confusion": matrix,
        "agree": pp + ff, "disagree": pf + fp, "agreement": observed,
        "cohens_kappa": (observed - expected) / (1 - expected) if expected < 1 else None,
        "not_run": len(not_run), "not_run_cases": not_run, "disagreement_cases": disagreements,
        "by_corpus": coverage,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--secondary", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = guard_dual_judge(*(json.loads(p.read_text(encoding="utf-8")) for p in (args.primary, args.secondary)))
    except (ValueError, OSError) as error:
        print(f"REFUSED ({EXIT_REFUSED}): {error}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
