#!/usr/bin/env python3
"""CLI for offline frontier teacher batch ingestion."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selfforge.frontier_batch_ingest import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
