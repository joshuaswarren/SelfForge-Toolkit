"""Small, local publication helpers for evaluation and training receipts."""
from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from itertools import combinations
from pathlib import Path
from typing import TextIO


def require_distinct_paths(paths: Mapping[str, Path]) -> None:
    """Refuse identical names, symlink aliases, and existing hardlink aliases."""
    for (left_label, left), (right_label, right) in combinations(paths.items(), 2):
        if left.resolve() == right.resolve() or (left.exists() and right.exists() and left.samefile(right)):
            raise ValueError(f"{left_label} and {right_label} refer to the same file")


@contextmanager
def atomic_texts(*paths: str | Path) -> Iterator[tuple[TextIO, ...]]:
    """Stage and flush all files before publishing each by rename, in argument order."""
    files: list[tuple[Path, Path, TextIO]] = []
    with ExitStack() as directories:
        with ExitStack() as writers:
            for path in paths:
                target = Path(path)
                if target.is_dir():
                    raise IsADirectoryError(f"{target}: evaluation output must be a file")
                target.parent.mkdir(parents=True, exist_ok=True)
                directory = directories.enter_context(
                    tempfile.TemporaryDirectory(prefix=".eval-stage-", dir=target.parent))
                staged = Path(directory) / "output"
                stream = writers.enter_context(staged.open("w", encoding="utf-8"))
                files.append((staged, target, stream))
            yield tuple(stream for _, _, stream in files)
            for _, _, stream in files:
                stream.flush()
                os.fsync(stream.fileno())
        for staged, target, _ in files:
            os.replace(staged, target)


@contextmanager
def atomic_text(path: str | Path) -> Iterator[TextIO]:
    """Publish one complete UTF-8 artifact; preserve its old file on write failure."""
    with atomic_texts(path) as (stream,):
        yield stream
