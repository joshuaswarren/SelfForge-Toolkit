#!/usr/bin/env python3
"""CLI wrapper for the SelfForge-12B/35B distillation data exporter."""
from __future__ import annotations

import sys
from pathlib import Path

# ``scripts/`` is SelfForge's CLI surface; the implementation stays importable
# as selfforge.distill_export.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selfforge.distill_export import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
