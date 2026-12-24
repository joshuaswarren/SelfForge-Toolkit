#!/usr/bin/env python3
"""The command-line edge of the MemoraX writer stages (WB #355): a bad input is a reason, not a traceback.

Every stage refuses a row it cannot admit with a ValueError that says which row and why, and
every stage reads a file that may be missing, cut off or holding a line that is not JSON. `main()`
lets those out, so the tests can assert on them. Run as a command, the same failures printed a
traceback and exited 1 — the code a stage returns when it ran and shaped nothing, so a caller
could not tell a broken input from an empty harvest.

`run` is what the command line does with them instead: the reason on stderr, and exit 2, the code
argparse gives a usage error. Exit 1 keeps meaning "the stage ran and produced nothing".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

# What a bad input raises on the way out of a stage: a missing or unreadable file (OSError), a
# row or a line the stage refuses (ValueError, and json's own JSONDecodeError under it), a line
# that is not shaped as the stage reads it (KeyError, TypeError) and JSON nested past the
# interpreter's limit (RecursionError).
BAD_INPUT = (OSError, ValueError, KeyError, TypeError, RecursionError)


def read_jsonl(path: str, *, key: str | None = None) -> list[Any]:
    """Every non-blank line of `path` as JSON, in order.

    With `key`, each line must be an object that has it, and the value of that key is returned
    instead of the line. A line that is not JSON, or that has no `key`, is a ValueError that
    names the file and the line number, so the reason says where to look."""
    rows: list[Any] = []
    with open(path, encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path}:{number}: not JSON ({exc})") from None
            if key is not None:
                if not isinstance(row, dict) or key not in row:
                    raise ValueError(f"{path}:{number}: every line must be an object with a '{key}' key")
                row = row[key]
            rows.append(row)
    return rows


def run(main: Callable[[list[str] | None], int], argv: list[str] | None = None) -> int:
    """`main(argv)`'s exit code, or 2 and the reason on stderr when the input was bad."""
    try:
        return main(argv)
    except BAD_INPUT as exc:
        print(f"{Path(sys.argv[0]).name}: error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
