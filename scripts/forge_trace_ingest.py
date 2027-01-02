#!/usr/bin/env python3
"""CLI for ingesting verified forge-trace-harvest traces into corpus.jsonl and provenance.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selfforge.forge_trace_ingest import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
