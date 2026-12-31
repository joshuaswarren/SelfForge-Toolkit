#!/usr/bin/env python3
"""CLI for the local Fireworks 594B sampler verification and SFT pipeline."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selfforge.fireworks_rollouts import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
