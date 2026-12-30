#!/usr/bin/env python3
"""Check a BaseModelUpgradePack (selfforge/upgrade_pack.py, specs/base_model_upgrade_pack.schema.json).

    python3 scripts/verify_upgrade_pack.py gen8.tar
    python3 scripts/verify_upgrade_pack.py packs/gen8 --json

Exit 0: every file matches the manifest and every check of the pack passed. 1: refused, reason on stderr.
2: wrong arguments. Export, import and diff: python3 -m selfforge.upgrade_pack --help
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selfforge.upgrade_pack import verify_main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(verify_main())
