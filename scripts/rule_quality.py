#!/usr/bin/env python3
"""rule_quality.py -- goodware false-positive quality gate for
auto-generated rules (ported from argus-vr-agent's rule_quality.py,
site mine Joshua #14477).

Before an auto-generated rule is promoted into a live gate set it must
pass two checks, both fail-closed:

  1. it compiles (a regex that does not parse is not a rule), and
  2. it scores ZERO hits against a known-good corpus -- the "goodware"
     corpus. One false positive on benign input and the rule holds; an
     unreadable corpus entry means the zero-FP claim was never verified,
     which also holds.

This module is the verdict function only. The gate set owner calls
``quality_gate`` at promotion time and keeps the rule out when
``promote`` is False.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path


def compile_rule(pattern: str) -> re.Pattern | None:
    """The compiled rule, or None when the candidate is not a valid
    pattern. An uncompilable rule can never promote."""
    try:
        return re.compile(pattern)
    except re.error:
        return None


def _hits(rule: re.Pattern, text: str) -> int:
    return len(rule.findall(text))


def quality_gate(pattern: str, goodware: Iterable[str | Path]) -> dict:
    """The promote/hold verdict for one auto-generated rule.

    ``goodware`` is the known-good corpus: entries may be file paths or
    raw text. A path entry is read as UTF-8 text; anything that fails to
    read or decode counts as ``unreadable`` and holds the rule (fail
    closed -- zero hits were not proven).

    Returns {compile_ok, goodware_checked, goodware_hits, unreadable,
    hit_locations, promote}. ``promote`` is True only for a compiled rule
    with zero hits and zero unreadable entries over a non-empty corpus.
    """
    verdict = {"compile_ok": False, "goodware_checked": 0,
               "goodware_hits": 0, "unreadable": 0, "hit_locations": [],
               "promote": False}
    rule = compile_rule(pattern)
    if rule is None:
        return verdict
    verdict["compile_ok"] = True

    corpus = list(goodware)
    if not corpus:
        return verdict  # no corpus: zero FP was never proven -> hold

    for i, entry in enumerate(corpus):
        is_path = isinstance(entry, Path)
        if not is_path and isinstance(entry, str) and "\n" not in entry:
            try:
                is_path = Path(entry).is_file()
            except OSError:
                is_path = False
        if is_path:
            try:
                text = Path(entry).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                verdict["unreadable"] += 1
                continue
            name = str(entry)
        else:
            text, name = str(entry), f"corpus[{i}]"
        n = _hits(rule, text)
        if n:
            verdict["goodware_hits"] += n
            verdict["hit_locations"].append({"entry": name, "hits": n})
        else:
            verdict["goodware_checked"] += 1

    verdict["promote"] = (verdict["goodware_hits"] == 0
                          and verdict["unreadable"] == 0)
    return verdict
