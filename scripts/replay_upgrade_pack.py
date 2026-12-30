#!/usr/bin/env python3
"""Replay the frozen eval results of a BaseModelUpgradePack (selfforge/upgrade_pack.py).

    python3 scripts/replay_upgrade_pack.py packs/gen8
    python3 scripts/replay_upgrade_pack.py gen8.tar --out replay/gen8.json

Prints a JSON report of the pass rates the pack froze: one entry per baseline, recomputed from the
frozen per-case results, plus an aggregate. Exit 0: the report matches the frozen results. 1:
refused, with the reason on stderr. 2: wrong arguments.
Export, verify, import and diff: python3 -m selfforge.upgrade_pack --help
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selfforge.upgrade_pack import replay_main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(replay_main())
