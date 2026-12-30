#!/usr/bin/env python3
"""CLI wrapper for the CUDA/Metal 594B teacher-rollout unit verifier."""
from __future__ import annotations

import sys
from pathlib import Path

# ``scripts/`` is SelfForge's CLI surface; the implementation stays importable
# as selfforge.teacher_rollout_verifier.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selfforge.teacher_rollout_verifier import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
